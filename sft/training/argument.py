"""Command-line arguments for navigation SFT."""

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence, List
from transformers import TrainingArguments as HFTrainingArguments


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default='/data4/haibo/weights/Qwen3.5-9B')
    tune_mm_llm: bool = field(default=True)
    tune_mm_mlp: bool = field(default=False)
    tune_mm_vision: bool = field(default=False)

@dataclass
class DataArguments:
    data_root: str
    trajectory_json: str
    observation_root: str
    trajectory_type: Literal['multi_step', 'single_step'] = 'multi_step'
    observation_source: Literal['render', 'frame'] = 'render'
    goal_type: Literal['first_person', 'top_down', 'mixed'] = 'first_person'
    mix_ratio: float = 0.5


@dataclass
class TrainingArguments(HFTrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=48 * 1024)
