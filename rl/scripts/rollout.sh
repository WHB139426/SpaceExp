#!/usr/bin/env bash
set -eo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
conda_root=/home/hw139426/workspace/miniconda3
space_rl_env="$conda_root/envs/space_rl"
if [[ "${CONDA_PREFIX:-}" != "$space_rl_env" ]]; then
    source "$conda_root/etc/profile.d/conda.sh"
    conda activate "$space_rl_env"
fi
set -u

model_path="$project_root/outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5"
gpu_devices="${CUDA_VISIBLE_DEVICES:-2}"
host=127.0.0.1
port=8010
tensor_parallel_size=1
gpu_memory_utilization=0.75
max_model_len=65536
max_num_seqs="${SPACEEXP_VLLM_MAX_NUM_SEQS:-16}"
max_images=64
max_turns=20

blender=/data4/haibo/software/blender/blender-4.5.13-linux-x64/blender
blender_timeout=300
render_concurrency="${SPACEEXP_RENDER_CONCURRENCY:-16}"
render_resolution=960
render_samples=16
rollout_dir="$project_root/outputs/rl/rollouts"

export CUDA_VISIBLE_DEVICES="$gpu_devices"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export SPACEEXP_ROLLOUT_DIR="$rollout_dir"
export SPACEEXP_BLENDER="$blender"
export SPACEEXP_BLENDER_TIMEOUT="$blender_timeout"
export SPACEEXP_RENDER_CONCURRENCY="$render_concurrency"
export SPACEEXP_RENDER_RESOLUTION="$render_resolution"
export SPACEEXP_RENDER_SAMPLES="$render_samples"

cd -- "$project_root"
exec swift rollout \
    --model "$model_path" \
    --model_type qwen3_5 \
    --torch_dtype bfloat16 \
    --external_plugins "$project_root/rl/swift_plugin.py" \
    --template spaceexp_navigation \
    --template_backend swift \
    --multi_turn_scheduler spaceexp_navigation \
    --max_turns "$max_turns" \
    --host "$host" \
    --port "$port" \
    --infer_backend vllm \
    --vllm_use_async_engine true \
    --vllm_tensor_parallel_size "$tensor_parallel_size" \
    --vllm_gpu_memory_utilization "$gpu_memory_utilization" \
    --vllm_max_num_seqs "$max_num_seqs" \
    --vllm_max_model_len "$max_model_len" \
    --max_length "$max_model_len" \
    --vllm_limit_mm_per_prompt "{\"image\":${max_images},\"video\":0}" \
    "$@"
