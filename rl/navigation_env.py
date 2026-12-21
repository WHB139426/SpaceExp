"""Run one navigation rollout and score its final camera pose."""

from __future__ import annotations

import json
from contextlib import ExitStack
from math import atan2, degrees, dist
from pathlib import Path
from typing import NoReturn

import numpy as np
from jsonschema import Draft202012Validator

from agent.tools import create_tools
from agent.types import ToolOutput
from main_nav_batch import SCENE_CONFIG, reference_frame
from scene.client import CameraClient, reference_camera_state
from sft.dataset.navigation import LOOK_STEP_DEGREES, MOVE_STEP_M, TOOL_CONFIG


POSITION_THRESHOLD_M = 0.5
DIRECTION_THRESHOLD_DEGREES = 30.0
REWARD_MODES = ('binary', 'linear')
GOAL_TYPES = ('first_person', 'top_down')


class NavigationEnvironmentError(RuntimeError):
    """An environment failure that should invalidate the rollout."""


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if vector.shape != (3,) or not np.isfinite(length) or length <= 1e-12:
        raise ValueError('Expected a finite, nonzero direction vector')
    return vector / length


def score_pose(position_error_m: float, direction_error_degrees: float, *, termination: str,
               reward_mode: str = 'binary', format_ok: bool = True) -> dict[str, float]:
    """Gate both pose components on a format-valid trajectory and successful final pose."""
    if reward_mode not in REWARD_MODES:
        raise ValueError(f'Unknown navigation reward mode: {reward_mode!r}')
    position_reward = rotation_reward = 0.0
    if (format_ok and termination == 'finish_task' and position_error_m <= POSITION_THRESHOLD_M
            and direction_error_degrees <= DIRECTION_THRESHOLD_DEGREES):
        position_reward = rotation_reward = 0.5
        if reward_mode == 'linear':
            position_reward -= 0.10 * (position_error_m / POSITION_THRESHOLD_M)
            rotation_reward -= 0.10 * (direction_error_degrees / DIRECTION_THRESHOLD_DEGREES)
    return {
        'reward': position_reward + rotation_reward,
        'format_reward': float(format_ok),
        'position_reward': position_reward,
        'rotation_reward': rotation_reward,
    }


def compute_reward(final_camera: dict, target_camera: dict, *, goal_type: str,
                   termination: str, scene_up=None, reward_mode: str = 'binary',
                   format_ok: bool = True) -> dict:
    """Measure the final pose and score the rollout."""
    if goal_type not in GOAL_TYPES:
        raise ValueError(f'Unknown goal type: {goal_type!r}')
    position_error = dist(final_camera['position'], target_camera['position'])
    target = _unit(target_camera['forward'])
    if goal_type == 'top_down':
        up = _unit(scene_up)
        heading = _unit(final_camera['heading'])
        actual = _unit(heading - np.dot(heading, up) * up)
        target = _unit(target - np.dot(target, up) * up)
    else:
        actual = _unit(final_camera['forward'])
    direction_error = degrees(atan2(np.linalg.norm(np.cross(actual, target)), np.dot(actual, target)))
    return {
        **score_pose(position_error, direction_error, termination=termination, reward_mode=reward_mode,
                     format_ok=format_ok),
        'position_error_m': position_error,
        'direction_error_degrees': direction_error,
        'position_ok': position_error <= POSITION_THRESHOLD_M,
        'direction_ok': direction_error <= DIRECTION_THRESHOLD_DEGREES,
    }


class NavigationEnv:
    """Own a Blender worker and a fresh output directory for one selected goal."""

    def __init__(self, task: dict, output: str | Path, *, scene_config: dict | None = None):
        self.task = task
        self.goal_type = task['goal_type']
        if self.goal_type not in GOAL_TYPES:
            raise ValueError(f'Expected a selected goal type, got {self.goal_type!r}')
        self.output = Path(output).expanduser().resolve()
        self.config = {
            **SCENE_CONFIG, **(scene_config or {}), 'render_top_down': False,
            'move_step': MOVE_STEP_M, 'look_step': LOOK_STEP_DEGREES,
        }
        self.format_ok = True
        self.result: dict | None = None
        self._lifecycle: ExitStack | None = None

    def __enter__(self) -> NavigationEnv:
        self.output.mkdir(parents=True, exist_ok=False)
        try:
            scene_dir = Path(self.task['scene_dir']).resolve()
            cameras = json.loads((scene_dir / 'cameras.json').read_text(encoding='utf-8'))
            _, initial = reference_frame(scene_dir, self.task['initial_view'], cameras)
            target_path, target = reference_frame(scene_dir, self.task['target_view'], cameras)
            self.target_camera = reference_camera_state(target, target_path)
            config = {**self.config, 'scene_dir': str(scene_dir), 'initial_camera': initial, 'target_camera': target}
            with ExitStack() as stack:
                self.camera = stack.enter_context(CameraClient(
                    config['blender'], config, self.output, timeout=config['timeout'],
                ))
                self.tools = {tool.name: tool for tool in create_tools(
                    self.camera, move_step=MOVE_STEP_M, look_step=LOOK_STEP_DEGREES, **TOOL_CONFIG,
                )}
                self._validators = {name: Draft202012Validator(tool.parameters) for name, tool in self.tools.items()}
                # Save the start pose for scoring even if the first tool call ends the task.
                self.camera.observe()
                self._lifecycle = stack.pop_all()
        except Exception as error:
            self._raise_environment_error(error)
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        lifecycle, self._lifecycle = self._lifecycle, None
        if lifecycle is not None:
            try:
                lifecycle.__exit__(exc_type, exc, traceback)
            except Exception as error:
                self._raise_environment_error(error)

    def _invalid_call(self, reason: str) -> ToolOutput:
        # Keep the error sticky even if the model recovers on a later turn.
        self.format_ok = False
        return ToolOutput(value={'ok': False, 'error': reason})

    def execute_tool(self, name: str, arguments: dict) -> ToolOutput:
        """Return the tool payload and any first-person observation messages."""
        if self._lifecycle is None:
            raise RuntimeError('Navigation environment is not open')
        if self.result is not None:
            return ToolOutput(value={'ok': False, 'error': 'Task already ended'})
        tool = self.tools.get(name)
        if tool is None:
            return self._invalid_call(f'Unknown tool: {name}')
        validation_error = next(self._validators[name].iter_errors(arguments), None)
        if validation_error is not None:
            return self._invalid_call(validation_error.message)
        try:
            json.dumps(arguments, allow_nan=False)
        except (TypeError, ValueError):
            return self._invalid_call('Tool arguments must contain finite JSON values')

        try:
            output = tool.function(**arguments)
        except ValueError as error:
            if tool.terminal:
                return self._invalid_call(str(error))
            self._raise_environment_error(error)
        except Exception as error:
            self._raise_environment_error(error)
        if tool.terminal:
            self._finish(name, **output)
        if isinstance(output, ToolOutput):
            return ToolOutput(value={'ok': True, 'result': output.value}, messages=output.messages)
        return ToolOutput(value={'ok': True, 'result': output})

    def end(self, termination: str) -> dict:
        """Record a scheduler termination such as max_steps or model_response."""
        if termination not in ('max_steps', 'model_response'):
            raise ValueError(f'Unknown scheduler termination: {termination!r}')
        if self.result is not None:
            return self.result
        if self._lifecycle is None:
            raise RuntimeError('Navigation environment is not open')
        return self._finish(termination, status='failure' if termination == 'max_steps' else None)

    def _finish(self, termination: str, *, status: str | None, reason: str | None = None) -> dict:
        try:
            image = Path(self.camera.latest_observation['image'])
            final = json.loads(image.with_suffix('.json').read_text(encoding='utf-8'))
            reward_mode = self.task.get('reward_mode', 'binary')
            score = compute_reward(final, self.target_camera, goal_type=self.goal_type,
                                   termination=termination, scene_up=self.task['scene_up'],
                                   reward_mode=reward_mode, format_ok=self.format_ok)
            return self._save_result(termination=termination, status=status, reason=reason,
                                     final_camera=final, target_camera=self.target_camera,
                                     reward_mode=reward_mode, format_ok=self.format_ok, **score)
        except Exception as error:
            self._raise_environment_error(error)

    def _save_result(self, **values) -> dict:
        self.result = {**{key: self.task[key] for key in ('scene', 'pair_id', 'goal_type')}, **values}
        (self.output / 'result.json').write_text(json.dumps(self.result, indent=2, allow_nan=False) + '\n',
                                                encoding='utf-8')
        return self.result

    def _raise_environment_error(self, error: Exception) -> NoReturn:
        reason = f'{type(error).__name__}: {error}'
        try:
            self._save_result(termination='error', status=None, reason=reason,
                              reward=None, position_reward=None, rotation_reward=None)
        except OSError as log_error:
            error.add_note(f'Could not save environment result: {log_error}')
        raise NavigationEnvironmentError(f'{reason} (rollout directory: {self.output})') from error
