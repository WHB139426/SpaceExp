"""Load navigation tasks from the original manifest into ms-swift in memory."""

from __future__ import annotations

import argparse
import json
import sys
from math import hypot, isfinite
from pathlib import Path

from datasets import Dataset
from swift.dataset import DatasetLoader, DatasetMeta, register_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path('/data4/haibo/data/3D_Env')
INPUT_JSON = PROJECT_ROOT / 'outputs' / 'benchmark_rl_train_traj_multi_step.json'
DATASET_NAME = 'spaceexp_navigation'

if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools import create_tools
from sft.dataset.navigation import (
    GOAL_PROMPTS, LOOK_STEP_DEGREES, MOVE_STEP_M, SYSTEM_PROMPT, TOOL_CONFIG, USER_PROMPT,
)


def build_prompt(task: dict, goal_type: str) -> dict:
    """Build the selected prompt and image list before ms-swift groups rollouts."""
    goal_field = {'first_person': 'target_view', 'top_down': 'top_down_goal_image'}[goal_type]
    prompt = USER_PROMPT.format(goal_type=goal_type, goal_instruction=GOAL_PROMPTS[goal_type])
    return {
        'goal_type': goal_type,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': (
                '<initial_view><image></initial_view>\n'
                f'<goal_view><image></goal_view>\n{prompt}'
            )},
        ],
        'images': [task['initial_view'], task[goal_field]],
    }


def load_navigation_dataset(
    source: Path = INPUT_JSON,
    data_root: Path = DATA_ROOT,
    *,
    goal_type: str = 'first_person',
    limit: int | None = None,
) -> Dataset:
    source = source.expanduser().resolve()
    data_root = data_root.expanduser().resolve()
    rows = json.loads(source.read_text(encoding='utf-8'))['trajectories'][:limit]
    if not rows:
        raise ValueError(f'No trajectories selected from {source}')

    # Arrow would pad fields shared by heterogeneous tool schemas with nulls.
    tools = json.dumps([tool.schema() for tool in create_tools(
        None, move_step=MOVE_STEP_M, look_step=LOOK_STEP_DEGREES, **TOOL_CONFIG,
    )])
    seen = set()
    tasks = []
    for row in rows:
        scene_dir = data_root / row['scene']
        key = (row['scene'], row['pair_id'])
        if key in seen:
            raise ValueError(f'Duplicate trajectory for {key}')
        seen.add(key)

        scene_up = row['scene_up']
        up_length = hypot(*scene_up)
        if len(scene_up) != 3 or not isfinite(up_length) or up_length == 0:
            raise ValueError(f'{key}: invalid scene_up vector')

        initial_view = scene_dir / row['initial_view']
        target_view = scene_dir / row['target_view']
        top_down_goal = data_root / row['top_down']['goal_image']
        for path in (initial_view, target_view, top_down_goal,
                     scene_dir / 'cameras.json', scene_dir / 'reconstruction.ply'):
            if not path.is_file():
                raise FileNotFoundError(f'{key}: missing required file {path}')

        task = {field: row[field] for field in ('scene', 'pair_id', 'task_ids', 'distance_group', 'scene_up')}
        task.update({
            'scene_dir': str(scene_dir),
            'initial_view': str(initial_view),
            'target_view': str(target_view),
            'top_down_goal_image': str(top_down_goal),
        })
        tasks.append({
            **task, **build_prompt(task, goal_type),
            'tools': tools, 'chat_template_kwargs': {'enable_thinking': False},
        })
    return Dataset.from_list(tasks)


class NavigationDatasetLoader(DatasetLoader):
    def load(self, dataset_syntax, dataset_meta=None, *, use_hf=None) -> Dataset:
        return load_navigation_dataset(Path(dataset_syntax.dataset))


register_dataset(DatasetMeta(
    dataset_name=DATASET_NAME,
    dataset_path=str(INPUT_JSON),
    loader=NavigationDatasetLoader,
), exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT_JSON, help='RL trajectory manifest')
    parser.add_argument('--data-root', type=Path, default=DATA_ROOT, help='Scene and goal image root')
    parser.add_argument('--goal-type', choices=tuple(GOAL_PROMPTS), default='first_person',
                        help='Goal type to use for the initial prompt')
    parser.add_argument('--limit', type=int, help='Validate only the first N tasks')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    tasks = load_navigation_dataset(args.input, args.data_root, goal_type=args.goal_type, limit=args.limit)
    print(f'Loaded {len(tasks):,} navigation tasks in memory ({args.goal_type})')


if __name__ == '__main__':
    main()
