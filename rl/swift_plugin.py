"""ms-swift server rollouts and GRPO group sampling for SpaceExp."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import sys
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import replace
from math import isclose, isfinite
from pathlib import Path
from uuid import uuid4

from accelerate.utils import gather_object
from swift.infer_engine.protocol import (
    ChatCompletionResponse, ChatCompletionResponseChoice, ChatMessage, RolloutOutput, UsageInfo,
)
from swift.rewards import ORM, orms
from swift.rlhf_trainers import GRPOTrainer
from swift.rollout import MultiTurnScheduler, multi_turns
from swift.template import TEMPLATE_MAPPING, register_template
from swift.trainers.trainer_factory import TrainerFactory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_NAME = 'spaceexp_navigation'
DEFAULT_ROLLOUT_DIR = PROJECT_ROOT / 'outputs' / 'rl' / 'rollouts'
DEFAULT_MAX_TURNS = 30
DEFAULT_RENDER_CONCURRENCY = 2

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.protocols.qwen import PARAMETER_RE, TOOL_CALL_RE, QwenProtocol
from rl.navigation_env import GOAL_TYPES, REWARD_MODES, NavigationEnv, score_pose
from rl.navigation_template import NavigationQwenTemplate
from rl.prepare_data import build_prompt


logger = logging.getLogger(__name__)
TRAINING_REWARD_MODE = os.getenv('SPACEEXP_REWARD_MODE', 'binary')
if TRAINING_REWARD_MODE not in REWARD_MODES:
    raise ValueError(f'Unknown SPACEEXP_REWARD_MODE: {TRAINING_REWARD_MODE!r}')


async def _camera_call(function, *args, **kwargs):
    """Keep a blocking Blender call off the server loop and wait before cleanup."""
    call = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(call)
    except asyncio.CancelledError:
        await asyncio.gather(call, return_exceptions=True)
        raise


def _observation_payload(result: dict) -> dict:
    observation = {'observation_id': result['observation_id']}
    if 'actions' in result:
        # Match SFT's spelling for fully applied actions despite Blender's angle conversions.
        observation['actions'] = [
            {**action, 'applied_magnitude': action['magnitude']}
            if isclose(action['applied_magnitude'], action['magnitude'], rel_tol=1e-12) else action
            for action in result['actions']
        ]
    return {'ok': True, 'result': observation}


def _valid_call_format(text: str, message: dict) -> bool:
    """Catch malformed or duplicate fields silently skipped by the permissive Qwen parser."""
    calls = message.get('tool_calls', [])
    if not calls or message.get('content'):
        return False
    if len(calls) > 1 and any(call['function']['name'] == 'finish_task' for call in calls):
        return False
    for match in TOOL_CALL_RE.finditer(text.split('</think>', 1)[-1]):
        body = match.group(2)
        names = [param.group(1).strip() for param in PARAMETER_RE.finditer(body)]
        if PARAMETER_RE.sub('', body).strip() or len(names) != len(set(names)):
            return False
    return True


class NavigationScheduler(MultiTurnScheduler):
    def __init__(self, infer_engine=None, max_turns=None, **kwargs):
        super().__init__(infer_engine, DEFAULT_MAX_TURNS if max_turns is None else max_turns, **kwargs)
        if infer_engine is not None and infer_engine.template.template_meta.template_type != PLUGIN_NAME:
            raise ValueError(f'SpaceExp rollout requires --template {PLUGIN_NAME}')
        self.output_root = Path(os.getenv('SPACEEXP_ROLLOUT_DIR', str(DEFAULT_ROLLOUT_DIR))).expanduser().resolve()
        concurrency = int(os.getenv('SPACEEXP_RENDER_CONCURRENCY', str(DEFAULT_RENDER_CONCURRENCY)))
        if self.max_turns < 1 or concurrency < 1:
            raise ValueError('max_turns and SPACEEXP_RENDER_CONCURRENCY must be positive')
        self._slots = asyncio.Semaphore(concurrency)
        self.scene_config = {
            key: convert(os.environ[var])
            for key, var, convert in (
                ('blender', 'SPACEEXP_BLENDER', str), ('timeout', 'SPACEEXP_BLENDER_TIMEOUT', float),
                ('resolution', 'SPACEEXP_RENDER_RESOLUTION', int), ('samples', 'SPACEEXP_RENDER_SAMPLES', int),
            ) if var in os.environ
        }
        self._env: ContextVar[NavigationEnv] = ContextVar('spaceexp_navigation_env')
        self._protocol = QwenProtocol(enable_thinking=False)

    async def run(self, infer_request, request_config, **kwargs) -> RolloutOutput:
        output = self.output_root / uuid4().hex
        try:
            env = NavigationEnv(infer_request.data_dict, output, scene_config=self.scene_config)
            async with self._slots:
                token = self._env.set(env)
                try:
                    await _camera_call(env.__enter__)
                    return await super().run(infer_request, replace(request_config, return_details=True), **kwargs)
                finally:
                    self._env.reset(token)
                    await _camera_call(env.__exit__, *sys.exc_info())
        except Exception as error:
            # Preserve one response per request so the trainer can fail the batch on all ranks.
            logger.exception('SpaceExp rollout %s failed in %s', infer_request.uuid, output)
            response = ChatCompletionResponse(
                model=PLUGIN_NAME, usage=UsageInfo(0, 0, 0), id=infer_request.uuid or output.name,
                choices=[ChatCompletionResponseChoice(0, ChatMessage('assistant', ''), 'stop')],
            )
            return RolloutOutput(response=response, rollout_infos={
                'navigation_error': f'{type(error).__name__}: {error}', 'output_dir': str(output),
            })

    async def on_turn_end(self, infer_request, response_choice, current_turn) -> dict:
        if not response_choice.token_ids:
            raise RuntimeError('The rollout engine did not return sampled response tokens')
        env = self._env.get()
        text = response_choice.message.content
        message = self._protocol.parse(text)
        calls = message.get('tool_calls', [])
        if response_choice.finish_reason != 'length' and not _valid_call_format(text, message):
            env.format_ok = False
        tool_messages, observations, images = [], [], []
        for call in calls:
            function = call['function']
            output = await _camera_call(env.execute_tool, function['name'], function['arguments'])
            payload = _observation_payload(output.value['result']) if output.messages else output.value
            tool_messages.append({'role': 'tool', 'name': function['name'], 'tool_call_id': call['id'],
                                  'content': json.dumps(payload, ensure_ascii=False)})
            for observation in output.messages:
                parts = []
                for part in observation['content']:
                    if part['type'] == 'image_url':
                        images.append(part['image_url']['url'])
                        parts.append('<image>')
                    else:
                        parts.append(part['text'])
                observations.append({'role': 'user', 'content': ''.join(parts)})
            if env.result is not None:
                break

        if env.result is None:
            if current_turn >= self.max_turns:
                await _camera_call(env.end, 'max_steps')
            elif not calls or response_choice.finish_reason == 'length':
                await _camera_call(env.end, 'model_response')

        if env.result is not None:
            diagnostics = {key: env.result[key] for key in (
                'scene', 'pair_id', 'goal_type', 'termination', 'reward_mode', 'reward',
                'position_reward', 'rotation_reward', 'format_ok', 'format_reward',
                'position_error_m', 'direction_error_degrees', 'position_ok', 'direction_ok',
            )}
            return {'done': True, 'rollout_infos': {
                **diagnostics, 'finish_reason': response_choice.finish_reason,
                # RolloutOutput inlines the reserved "images" field as base64.
                # Both processes share these files. Preserve the exact prompt/observation order.
                'image_paths': list(infer_request.images), 'output_dir': str(env.output),
            }}

        infer_request.messages.extend(tool_messages + observations)
        infer_request.images.extend(images)
        return {'done': False}

    def step(self, infer_request, response_choice, current_turn) -> dict:
        return {'infer_request': infer_request}


class NavigationReward(ORM):
    score_key = 'reward'

    def _score(self, info: dict) -> float | None:
        # Recompute the gated reward from raw errors using the training configuration.
        position_error = info.get('position_error_m')
        direction_error = info.get('direction_error_degrees')
        termination = info.get('termination')
        if not isinstance(info.get('format_ok'), bool):
            return None
        if not isinstance(termination, str) or not all(
            isinstance(error, (int, float)) and isfinite(error) and error >= 0
            for error in (position_error, direction_error)
        ):
            return None
        scores = score_pose(position_error, direction_error, termination=termination,
                            reward_mode=TRAINING_REWARD_MODE, format_ok=info['format_ok'])
        return scores[self.score_key]

    def __call__(self, completions, *, rollout_infos=None, **kwargs) -> list[float]:
        infos = rollout_infos if rollout_infos is not None else [None] * len(completions)
        scores, errors = [], []
        if len(infos) != len(completions):
            errors.append('Number of rollout records does not match the number of completions')
        for info in infos:
            info = info or {}
            score = self._score(info)
            if score is None or 'navigation_error' in info:
                reason = info.get('navigation_error', 'Missing or invalid navigation reward')
                if 'navigation_error' not in info and not isinstance(info.get('format_ok'), bool):
                    reason = 'Missing or invalid format_ok. Restart the rollout server with rl/scripts/rollout.sh'
                errors.append(f"{reason} ({info.get('output_dir', 'rollout directory unavailable')})")
            else:
                scores.append(float(score))
        errors = gather_object(errors)
        if errors:
            raise RuntimeError(f'SpaceExp rollout batch failed: {errors[0]}')
        return scores


class PositionReward(NavigationReward):
    score_key = 'position_reward'


class RotationReward(NavigationReward):
    score_key = 'rotation_reward'


class FormatReward(NavigationReward):
    score_key = 'format_reward'


class NavigationGRPOTrainer(GRPOTrainer):
    def _postprocess_rollout_outputs(self, samples, outputs):
        """Restore shared files after HTTP and rank distribution, before template encoding."""
        results = super()._postprocess_rollout_outputs(samples, outputs)
        for sample in results:
            info = sample.rollout_infos
            if 'navigation_error' in info:
                continue
            # Report failures through NavigationReward so all ranks fail together.
            paths = info.pop('image_paths', None)
            if not isinstance(paths, list):
                info['navigation_error'] = 'Missing image_paths. Restart the server with rl/scripts/rollout.sh'
                continue
            expected = sum(m['content'].count('<image>') for m in sample.messages if m['role'] == 'user')
            if len(paths) != expected or paths[:2] != sample.images:
                info['navigation_error'] = 'Rollout images do not match the prompt or observation count'
                continue
            for path in paths:
                if not isinstance(path, str) or not os.path.isabs(path) or not os.path.isfile(path):
                    info['navigation_error'] = f'Rollout image unavailable to trainer: {str(path)[:300]}'
                    break
            else:
                sample.images = paths
        return results

    def _prepare_rollout_params(self):
        if not self.args.use_vllm or self.args.vllm_mode != 'server' or self.args.async_generate:
            raise ValueError('SpaceExp GRPO requires vLLM server mode with async_generate disabled on the trainer')
        if self.template.template_meta.template_type != PLUGIN_NAME:
            raise ValueError(f'SpaceExp GRPO requires --template {PLUGIN_NAME}')
        logger.info('SpaceExp training reward mode is %s', TRAINING_REWARD_MODE)
        self.args.vllm_server_pass_dataset = True
        super()._prepare_rollout_params()

    def _preprocess_inputs(self, samples):
        goal_type = os.getenv('SPACEEXP_GOAL_TYPE', 'first_person')
        if goal_type not in (*GOAL_TYPES, 'mixed'):
            raise ValueError(f'Unknown SPACEEXP_GOAL_TYPE: {goal_type!r}')
        if goal_type == 'mixed':
            goals = self._navigation_group_goals(samples)
        else:
            goals = [goal_type] * len(samples)
        for sample, goal in zip(samples, goals, strict=True):
            prompt = build_prompt(sample.extra, goal)
            sample.messages = prompt['messages']
            sample.images = prompt['images']
            sample.extra['goal_type'] = goal
            sample.extra['reward_mode'] = TRAINING_REWARD_MODE
        return super()._preprocess_inputs(samples)

    def _navigation_group_goals(self, samples) -> list[str]:
        ratio = float(os.getenv('SPACEEXP_MIX_RATIO', '0.5'))
        if not 0 <= ratio <= 1:
            raise ValueError('SPACEEXP_MIX_RATIO must be between 0 and 1')

        # Swift gathers samples in rank order and compares contiguous groups of completions.
        local_keys = [(sample.extra.get('scene'), sample.extra.get('pair_id')) for sample in samples]
        keys_by_rank = gather_object([local_keys])
        keys = [key for rank_keys in keys_by_rank for key in rank_keys]
        training = self.model.training
        size = self.num_generations if training else self.num_generations_eval
        if len(keys) % size:
            raise ValueError('Navigation generation batch must contain complete GRPO groups')

        step = self.state.global_step
        last_draws = getattr(self, '_navigation_draws', {})
        previous_step, draw = last_draws.get(training, (-1, 0))
        draw = draw + 1 if previous_step == step else 0
        last_draws[training] = (step, draw)
        self._navigation_draws = last_draws
        rng = random.Random(f'{self.args.seed}:{training}:{step}:{draw}')
        goals = []
        for start in range(0, len(keys), size):
            key = keys[start]
            if None in key or any(member != key for member in keys[start:start + size]):
                raise ValueError('Expected one navigation task per contiguous GRPO group')
            goal = 'first_person' if rng.random() < ratio else 'top_down'
            goals.extend([goal] * size)
        offset = sum(map(len, keys_by_rank[:self.accelerator.process_index]))
        return goals[offset:offset + len(samples)]


navigation_template = deepcopy(TEMPLATE_MAPPING['qwen3_5'])
navigation_template.template_type = PLUGIN_NAME
navigation_template.template_cls = NavigationQwenTemplate
register_template(navigation_template, exist_ok=True)
multi_turns[PLUGIN_NAME] = NavigationScheduler
orms[PLUGIN_NAME] = NavigationReward
orms['spaceexp_navigation_position'] = PositionReward
orms['spaceexp_navigation_rotation'] = RotationReward
orms['spaceexp_navigation_format'] = FormatReward
TrainerFactory.TRAINER_MAPPING['grpo'] = f'{__name__}.NavigationGRPOTrainer'
