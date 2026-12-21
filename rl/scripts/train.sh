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

# Run GRPO with rollout.sh serving the same starting checkpoint on GPU 2.
model_path="$project_root/outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5"
gpu_devices="${CUDA_VISIBLE_DEVICES:-0,1}"
IFS=, read -r -a visible_gpus <<< "$gpu_devices"
num_processes="${NPROC_PER_NODE:-${#visible_gpus[@]}}"
master_port="${MASTER_PORT:-29511}"
rollout_host=127.0.0.1
rollout_port=8010
rollout_timeout=240
max_length=65536
max_completion_length=512

dataset=spaceexp_navigation
goal_type=mixed
mix_ratio=0.5  # Probability of a first-person goal per GRPO group.
seed=42
rollout_prompts=16
num_generations=8
temperature=0.7
top_p=0.95
reward_mode=linear  # 'linear' or 'binary'.
reward_funcs=(spaceexp_navigation spaceexp_navigation_position spaceexp_navigation_rotation spaceexp_navigation_format)
reward_weights=(1 0 0 0)  # NavigationReward already includes the format gate.

mini_batch_prompts=4  # One optimizer update per mini-batch.
batch_size=1  # Completions per training GPU per forward/backward pass.
generation_batch_size=$((rollout_prompts * num_generations))
update_batch_size=$((mini_batch_prompts * num_generations))
global_micro_batch_size=$((batch_size * num_processes))
if ((rollout_prompts % mini_batch_prompts != 0 || update_batch_size % global_micro_batch_size != 0)); then
    printf '%s\n' 'Use whole mini-batches per sampling round and whole micro-batches per optimizer update.' >&2
    exit 1
fi
grad_accum_steps=$((update_batch_size / global_micro_batch_size))
learning_rate=1e-6
epsilon=0.2
beta=0.005
num_train_epochs=1
max_steps=-1  # Use num_train_epochs to determine the training length.
deepspeed_config=zero3_offload
move_model_batches=8  # Gather ZeRO-3 weights in smaller groups for vLLM synchronization.

output_dir="$project_root/outputs/rl/train"
logging_steps=1
save_steps=20
save_total_limit=10

export CUDA_VISIBLE_DEVICES="$gpu_devices"
export NPROC_PER_NODE="$num_processes"
export MASTER_PORT="$master_port"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export SPACEEXP_GOAL_TYPE="$goal_type"
export SPACEEXP_MIX_RATIO="$mix_ratio"
export SPACEEXP_REWARD_MODE="$reward_mode"
export WANDB_PROJECT="${WANDB_PROJECT:-SpaceExp}"

cd -- "$project_root"
exec swift rlhf \
    --rlhf_type grpo \
    --model "$model_path" \
    --model_type qwen3_5 \
    --torch_dtype bfloat16 \
    --external_plugins "$project_root/rl/swift_plugin.py" \
    --template spaceexp_navigation \
    --template_backend swift \
    --dataset "$dataset" \
    --reward_funcs "${reward_funcs[@]}" \
    --reward_weights "${reward_weights[@]}" \
    --use_vllm true \
    --vllm_mode server \
    --async_generate false \
    --vllm_server_host "$rollout_host" \
    --vllm_server_port "$rollout_port" \
    --vllm_server_timeout "$rollout_timeout" \
    --max_length "$max_length" \
    --truncation_strategy delete \
    --max_completion_length "$max_completion_length" \
    --loss_scale default \
    --seed "$seed" \
    --data_seed "$seed" \
    --num_generations "$num_generations" \
    --generation_batch_size "$generation_batch_size" \
    --num_iterations 1 \
    --temperature "$temperature" \
    --top_p "$top_p" \
    --tuner_type full \
    --freeze_vit true \
    --freeze_aligner true \
    --gradient_checkpointing true \
    --deepspeed "$deepspeed_config" \
    --move_model_batches "$move_model_batches" \
    --per_device_train_batch_size "$batch_size" \
    --gradient_accumulation_steps "$grad_accum_steps" \
    --learning_rate "$learning_rate" \
    --lr_scheduler_type constant \
    --epsilon "$epsilon" \
    --beta "$beta" \
    --num_train_epochs "$num_train_epochs" \
    --max_steps "$max_steps" \
    --output_dir "$output_dir" \
    --logging_steps "$logging_steps" \
    --log_completions true \
    --log_entropy true \
    --report_to wandb \
    --save_strategy steps \
    --save_steps "$save_steps" \
    --save_total_limit "$save_total_limit" \
    --save_only_model false \
    "$@"
