# SpaceExp session handoff

## 新 session 先读这里

**交接快照为 2026-12-24 16:08（America/Los_Angeles）。** 项目根目录是 `/data4/haibo/code/SpaceExp`，场景数据在 `/data4/haibo/data/3D_Env`。下面的相对路径都从项目根目录算起。接手时先刷新进度，再回答用户。

**研究目标**是让多模态模型根据目标图在重建的室内场景中导航。模型用相机工具移动、转向和结束任务，Blender 返回第一视角观察。每对起终点有两种目标图，First-person 是目标视角照片，Top-down 是标出位置和朝向的俯视图。场景重建、benchmark、基座评测和 Qwen3.5-9B 的 SFT 已完成。当前研究问题是 **GRPO 能否提高固定测试集成功率，以及收益集中在哪些训练阶段**。

### 训练与评测进度

- **训练**。GPU 0、1 训练，GPU 2 运行 rollout 服务（8010）。v13 的日志到 **460/1148**，最近保存点为 `checkpoint-460`。v12 和 v13 属于同一次实验，v13 从 v12 的 `checkpoint-160` 恢复。画曲线时用 v12 的 1–160 步接 v13 的 161 步起，丢弃 v12 重复的 161–164 步。每 4 步采样一次，每轮 16 个 prompt × 8 条轨迹。训练奖励要求终点双达标，达标区间内线性衰减，整条轨迹任一轮格式错误即归零。[训练配置与中断记录](#11-多轮-grpo)
- **独立评测**。评测使用 GPU 2 和端口 8001。`rl/scripts/eval.sh` 当前队列为 **420 → 460 → 500**，全部来自 v13。420 和 460 已保存，若轮到 500 时尚未保存，脚本每 60 秒重查一次。前两轮 20–380 共十批均已完成，共 2,400 条 RL 评测轨迹，无运行异常。首轮 220、180 来自 v13，20–140 来自 v12。结果在 `outputs/rl/eval/<训练目录>/checkpoint-<步数>/`，与训练权重目录 `outputs/rl/train/` 分开。旧的手动 220 批次已删除。[评测交接](#rl-评测交接)

Train Step 是 GRPO 的累计优化器更新次数，SFT 记为 0。FP 和 TD 分别为 First-person、Top-down，各 120 条。Overall 按全部 240 条任务计算。PE、DE 和 Avg. Steps 均包含失败任务。Avg. Steps 按每条对话保存的 assistant 轮数取均值，包含 `finish_task`。

| Model | Train Step | FP SR ↑ | FP PE (m) ↓ | FP DE (°) ↓ | FP Avg. Steps | TD SR ↑ | TD PE (m) ↓ | TD DE (°) ↓ | TD Avg. Steps | Overall SR ↑ | Overall PE (m) ↓ | Overall DE (°) ↓ | Overall Avg. Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [SFT](outputs/nav_batch_qwen3.5-9b_both_20261207_102416_130021/) | 0 | 40.00% | 0.925 | 31.36 | 12.13 | 29.17% | 1.052 | 44.98 | 8.88 | 34.58% | 0.988 | 38.17 | 10.50 |
| [RL-20](outputs/rl/eval/v12-20261220-134504/checkpoint-20/) | 20 | 50.83% | 0.763 | 26.84 | 13.28 | 46.67% | 0.618 | 30.57 | 9.62 | 48.75% | 0.690 | 28.71 | 11.45 |
| [RL-60](outputs/rl/eval/v12-20261220-134504/checkpoint-60/) | 60 | 67.50% | 0.599 | 22.58 | 15.90 | 50.83% | 0.642 | 34.20 | 9.43 | 59.17% | 0.620 | 28.39 | 12.66 |
| [RL-100](outputs/rl/eval/v12-20261220-134504/checkpoint-100/) | 100 | 71.67% | 0.590 | 21.00 | 17.84 | 58.33% | 0.610 | 26.77 | 12.10 | 65.00% | 0.600 | 23.88 | 14.97 |
| [RL-140](outputs/rl/eval/v12-20261220-134504/checkpoint-140/) | 140 | 74.17% | 0.576 | 17.89 | 18.29 | 55.83% | 0.522 | 26.44 | 9.73 | 65.00% | 0.549 | 22.17 | 14.01 |
| [RL-180](outputs/rl/eval/v13-20261221-221711/checkpoint-180/) | 180 | 70.00% | 0.584 | 16.03 | 20.59 | 59.17% | 0.510 | 22.88 | 11.70 | 64.58% | 0.547 | 19.46 | 16.15 |
| [RL-220](outputs/rl/eval/v13-20261221-221711/checkpoint-220/) | 220 | 71.67% | 0.596 | 18.45 | 15.06 | 58.33% | 0.481 | 22.78 | 10.08 | 65.00% | 0.538 | 20.61 | 12.57 |
| [RL-260](outputs/rl/eval/v13-20261221-221711/checkpoint-260/) | 260 | 71.67% | 0.586 | 16.60 | 17.98 | 60.00% | 0.491 | 25.40 | 12.03 | 65.83% | 0.538 | 21.00 | 15.00 |
| [RL-300](outputs/rl/eval/v13-20261221-221711/checkpoint-300/) | 300 | 80.00% | 0.565 | 16.61 | 17.88 | 65.00% | 0.483 | 23.15 | 12.08 | 72.50% | 0.524 | 19.88 | 14.98 |
| [RL-340](outputs/rl/eval/v13-20261221-221711/checkpoint-340/) | 340 | 76.67% | 0.534 | 17.17 | 18.69 | 66.67% | 0.458 | 21.71 | 14.05 | 71.67% | 0.496 | 19.44 | 16.37 |
| [RL-380](outputs/rl/eval/v13-20261221-221711/checkpoint-380/) | 380 | 76.67% | 0.549 | 15.54 | 18.14 | 60.83% | 0.412 | 22.05 | 15.39 | 68.75% | 0.481 | 18.80 | 16.77 |

SFT 和十批已完成的 RL 评测使用相同的任务清单和评测设置。成功要求 `finish_task`、最终位置误差 ≤ 0.5 m、朝向误差 ≤ 30° 三者同时成立。**不要把 `summary.json` 的自报成功率当成 SR**。例如 RL-220 的自报值是 98.75%。按[评分与复算](#评分与复算)读取 `results.json`。RL-20 成功 117/240，比 SFT 多 34 条。RL-60 成功 142/240，比 SFT 多 59 条。RL-100 成功 156/240，之后到 RL-220 的各次评测相差不超过 1 条任务。RL-260、RL-300、RL-340、RL-380 分别成功 158、174、172、165 条。十个已完成的 RL 测试点中，RL-300 整体 SR 最高（72.50%），RL-380 的整体 PE 和 DE 最低（0.481 m、18.80°），RL-20 平均交互轮数最少。

### 接手时先只读核对

```bash
cd /data4/haibo/code/SpaceExp
ls -dt outputs/rl/train/v*/ | head -3
tail -n 1 outputs/rl/train/v13-20261221-221711/logging.jsonl
readlink -f outputs/rl/train/v13-20261221-221711/last-checkpoint
python3 - <<'PYTHON'
import json
from pathlib import Path
for path in sorted(Path('outputs/rl/eval').glob('*/checkpoint-*/summary.json')):
    s = json.loads(path.read_text())
    print(path.parent, s['finished'], '/', s['total'], s['termination_counts'])
PYTHON
```

若已有更新的 run，先检查其 `args.json` 的 `resume_from_checkpoint`，确认是否延续本实验。训练参数以各 run 的 `args.json`、当时代码和轨迹为准，评测权重和配置查各批的 `run.json`。脚本顶部参数可能已经变化。

**十批 RL 结果已复算并写入 [README 总表](README.md#导航评估) 和 [checkpoint 对比表](README.md#rl-checkpoint-对比)**。前两轮评测已完成。第三轮队列已配置，接手时先核实启动及完成状态。RL-380 比 RL-340 的 Top-down 少成功 7 条，First-person 成功数持平。不要把在线训练 SR 填入测试表。

接手无需重新启动任何进程。若发现进度不变，先检查宿主机进程、训练日志和当前评测目录的 `vllm.log`。仅在用户要求恢复且确认原进程已退出后，参考 [训练续跑](README.md#启动与续训) 或 [评测续跑](README.md#rl-批量评测)。直接执行 `bash rl/scripts/train.sh` 默认从 SFT 新开训练。

## 1. 用户偏好与最近的要求

- **每次汇报 RL checkpoint 的测试进度**，按 Train Step 升序列出 SFT 和已完成的 checkpoint。First-person、Top-down 和 Overall 均须记录 SR、PE（m）、DE（°）和 Avg. Steps。训练步数与导航平均交互轮数分别列出。同步更新 [README 对比表](README.md#rl-checkpoint-对比) 和本文开头的快照。
- **Reward 曲线默认采用 Raw Curve + Smoothed Curve**。每组实验用同一颜色叠画两条线。浅色细线显示原始 reward（不透明度 0.15，线宽 1.0），深色粗线显示指数移动平均（EMA，不透明度 1.0，线宽 2.5）。默认 EMA 的当前观测权重为 0.2，以首个原始值初始化，可用 `rewards.ewm(alpha=0.2, adjust=False).mean()`。横轴使用实际记录 reward 的 global step，续训日志先合并去重再连续平滑。图例或图注注明平滑方法和参数。
- 使用中文交流；**所有结果表格使用英文列名、模型名和类别名**。
- 代码尽量简洁。导航与生成脚本的配置放在文件顶部。SFT 训练路径和超参数集中写在 `sft/scripts/train.sh`，并经 `train.py` 传入 dataset。
- RL 启动尽量只需 `bash rl/scripts/rollout.sh` 和 `bash rl/scripts/train.sh`。临时验证脚本放在 `/tmp`，不要在项目里添加多余文件。
- 用户经常亲自修改入口配置、移动文件。不要恢复用户删除或移动的文件，不要重置工作区，不要自行提交、推送或执行 `update.sh`。
- 有明确授权的工作直接执行，不反复询问确认。不要擅自运行付费 API、全量 benchmark、重建或训练。
- **不再计算或展示“轨迹中曾到达目标就算成功”的指标（Ever SR）**。用户明确要求忽略它。
- 保留现有 near/medium/far **软配额**：每场景尽量 2/2/2，但可以出现 3/2/1。用户已明确决定不改成硬上限。
- 导航入口各自维护任务配置。SFT 数据集位于 `sft/dataset/navigation.py`，可独立运行检查样本。
- 聊天中的总表用英文表头，First-person 和 Top-down 并排，同一模型的各推理档位放相邻行。两侧均显示 Overall Success、Near、Medium、Far、Avg. Position Error、Avg. Direction Error、Avg. Steps。`Avg. Steps (Success)` 和 `Avg. Actions` 只在 README 明细或单独分析时保留。新一轮从 2026-12-03 开始，历史 First-person 结果与旧四模型表均保留原口径。

## 数据、SFT 与历史评测背景

- 两份完整轨迹清单各有 22,437 条，共 4,114 个场景，按起终点对齐。`benchmark_train_traj_real_multi_step.json` 同时保存真实帧 `frame_path` 和 Blender 图 `render_img_path`，并通过 `task_ids.top_down`、`top_down.goal_image` 支持俯视目标。`benchmark_train_traj_sim_single_step.json` 使用 `image_path`，保存第一视角目标。
- Multi-step 完整清单已按场景拆分。`outputs/benchmark_sft_train_traj_multi_step.json` 含 17,839 条、3,291 个场景。`outputs/benchmark_rl_train_traj_multi_step.json` 含 4,598 条、823 个场景。两份的场景集合互斥。两份都直接使用 `camera_actions`，当时仅做数据拆分。
- 当前 `sft/scripts/train.sh` 使用 SFT 子集、`multi_step + render + mixed` 和 `mix_ratio=0.5`。`mixed` 每次读取轨迹时抽取一种目标类型，数据集仍有 17,839 条。当前设置为 2 张 GPU、每卡 batch size 1、梯度累积 8、学习率 `2e-5`。训练已完成 1 个 epoch、1,115 次 optimizer 更新，最终 train loss 为 0.2365。`outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5/` 的根目录已导出 `model.safetensors`，并保留 `checkpoint-1115`。
- SFT 基座在 `/data4/haibo/weights/Qwen3.5-9B`。从项目根目录用 `bash sft/scripts/train.sh` 启动，输出目录已有 checkpoint 时入口会自动续训。`sft/dataset/navigation.py` 根据 `trajectory_type` 和 `observation_source` 自动选观测字段，起点和目标按清单读取。每条样本是一整段多模态对话，动作幅度保留一位小数，assistant 使用空 `<think>` 前缀。`sft/utils/qwen.py` 只监督工具调用到回合结束 token 的区段。训练无单独验证集，collator 默认截断到 49,152 tokens 并同步处理图片输入。当前默认更新语言模型和 LM head，冻结视觉编码器和 merger。
- 该次训练第 345 步 loss 和 `grad_norm` 分别为 0.366 和 14.42，后续回到约 0.24 和 0.35。保存的训练参数中 DeepSpeed 裁剪阈值为默认 `0`。现已将 `sft/configs/zero3.json` 顶层的 `gradient_clipping` 设为 `auto`，验证可读取 `train.sh` 的 `--max_grad_norm 1`，新启动或恢复训练时生效。W&B 记录裁剪前梯度范数。
- 12 月 7 日批次由用户确认为 Qwen3.5-9B SFT，使用统一后的 `camera_actions`。First-person 成功 48/120，Top-down 成功 35/120。240 条任务均自报成功，2,040 次动作工具调用均包含 4 个动作。`run.json` 仅保存服务名和地址，实际服务权重路径尚未记录。[微调批次](outputs/nav_batch_qwen3.5-9b_both_20261207_102416_130021/)
- 12 月 3–5 日的三个 Qwen 批次各有 240 条任务，均在两个动作工具同时开放时运行。First-person / Top-down 成功数为 Flash-Next Medium 21/120、8/120，27B Medium 11/120、4/120，9B 基座 3/120、0/120。两批 9B 使用同一测试清单，但工具配置有差异。完整分组、误差、轮次和动作统计见 [README 导航评估](README.md#导航评估)。
- 历史批次原件、独立归档副本和 [历史 First-person 表](outputs/performance_archive/pre_rerun_20261203/first_person_results.md) 均已保存。Terra 批量动作历史批次共 120 条，22 条因限流未完成，归档指标以 98 条计算。旧 SFT 对照的 First-person 成功数为 multi-step render 59/120、single-step render 38/120、multi-step frame 3/120。
- 可视化示例选自 test benchmark 的 `scene0355_00_0003`。同一对起终点的两种目标图、2.1 米参考路线及 8 张原视频帧见 [本地 JPG](outputs/analysis/benchmark_goal_types_and_route_scene0355_00_0003.jpg)。

## 2. 项目目的

项目目录：`/data4/haibo/code/SpaceExp`。

任务是图像目标导航：模型从一张 initial view 对应的真实相机位姿出发，通过相机工具控制虚拟相机，最终到达 target 的位置和朝向。

场景事先由视频通过 VGGT-Omega + DA3 重建。SpaceExp 运行时只加载已有 `reconstruction.ply` 和 `cameras.json`，由后台常驻 Blender 渲染，不调用重建模型。模型获得第一人称观察图。

每组 initial → target 有两个兄弟任务：

- `first_person`：目标图是原视频的第一人称帧，评估位置和完整 forward 方向。
- `top_down`：现有目标图是静态俯视地图，橙色星标和箭头标记目标位置与水平朝向。评估位置和水平 heading。

两种任务的交互观测均来自当前相机的第一视角。原视频参考路线用于生成训练样本。

## 3. 环境、实际入口和代码职责

| Purpose | Environment | Status |
|---|---|---|
| 导航评测、轨迹生成/回放、SFT | `spatial_agent`，位于 `/home/hw139426/workspace/miniconda3/envs/spatial_agent` | PyTorch `2.7.0+cu126`、Transformers `5.16.1`、DeepSpeed `0.17.1`、FlashAttention `2.8.3`。依赖入口是 [requirements.txt](requirements.txt)。 |
| 本地评测模型服务 | `vllm` | vLLM `0.34.0`，各模型启动命令在 README。 |
| ms-swift 在线 RL | `space_rl`，位于 `/home/hw139426/workspace/miniconda3/envs/space_rl` | Python `3.12.16`、PyTorch `2.11.0+cu130`、vLLM `0.23.0`、ms-swift `4.6.2`、Transformers `5.12.1`、TRL `0.29.1`、DeepSpeed `0.19.7`。按 [requirements-rl.txt](requirements-rl.txt) 安装，`pip check` 通过。 |

`conda activate space_rl` 使用原 Conda 路径。激活变量将临时目录、pip/Conda 下载缓存以及 Hugging Face、vLLM、Triton、TorchInductor 等缓存指向 `/data4/tmp/space_rl/`。曾因根分区空间不足安装失败，迁移下载和解包目录后已完成安装，旧 `/data4/haibo/{conda-envs,conda-pkgs,pip-tmp}` 已清除。此前用正常宿主权限验证了 CUDA 13.0、NVIDIA H200 NVL 上一次张量运算、Qwen3.5 模型类及主要依赖导入、临时目录写入。沙箱检查可能看不到 GPU。已使用 SFT 权重完成在线工具交互、训练更新和完整 checkpoint 保存。

Blender：`/data4/haibo/software/blender/blender-4.5.13-linux-x64/blender`

普通检查通常使用 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`；绘图可用 `MPLCONFIGDIR=/tmp/spaceexp-matplotlib`。

当前实际布局：

```text
SpaceExp/
├── main_nav.py                 # 抽一组任务；配置独立，不从其他 main 导入
├── main_nav_batch.py           # 按 MAX_CONCURRENT_TASKS 并发跑 benchmark，保存并支持续跑
├── generate_benchmark/
│   ├── generate_benchmark.py   # 帧筛选、配对、参考路线、两种目标图生成
│   ├── generate_train_trajectories_real_multi_step.py
│   ├── generate_train_trajectories_sim_single_step.py
│   ├── render_train_trajectories_real_multi_step.py
│   └── render_train_trajectories_sim_single_step.py
├── agent/
│   ├── loop.py                 # 模型调用、工具执行、图片预算、结束控制
│   ├── backend.py              # vLLM / OpenRouter Chat Completions、OpenAI Responses
│   ├── models.py               # 模型工厂
│   ├── tools.py                # 相机工具和终止工具的 schema/实现
│   └── protocols/             # qwen / glm / deepseek / openai
├── scene/
│   ├── client.py               # 普通 Python 端，管理 Blender 和通信
│   ├── blender_worker.py       # Blender 请求循环
│   ├── renderer.py             # 点云/网格、相机、地面、运动
│   ├── boundary.py             # 外边界及高度限制
│   └── trajectory.py           # 俯视背景和轨迹图
├── sft/
│   ├── dataset/navigation.py   # 选择目标与观测，构建整轨迹对话
│   ├── training/              # 参数、collator 和 Trainer 入口
│   ├── utils/qwen.py           # Qwen 对话编码和监督标签
│   ├── configs/zero3.json
│   └── scripts/train.sh
├── rl/                       # 内存数据加载、多轮环境、模板、ms-swift 插件及启动脚本
└── backup/
    ├── main_agent.py
    ├── main_env.py
    └── generate_top_down_views.py
```

`main_agent.py`、`main_env.py` 和 `generate_top_down_views.py` 位于 `backup/`。日常评估使用根目录的两个导航入口。

原 `agent/navigation.py` 先移到根目录，之后按用户要求彻底拆除：

- `merge_goal_tasks` 在 `generate_benchmark/generate_benchmark.py`。
- `select_navigation_tasks`、`navigation_goal` 分别存在两个导航入口里，入口相互独立。
- 根目录和 `agent/` 均没有 `navigation.py`。

最近检查到的配置（用户可能继续修改，以实际顶部配置为准）：

- `main_nav.py` 使用 `MODEL='qwen3.8-flash-next'` 和 `GOAL_MODE='both'`。从 `outputs/sub_benchmark_test.json` 抽一对，同一对的两个模式分别新建环境执行。
- `main_nav_batch.py` 使用 `MODEL='qwen3.5-9b'` 和 `GOAL_MODE='both'`，同样读取 subset，`RESUME_DIR=None`、`MAX_CONCURRENT_TASKS=1`、`enable_thinking=False`。
- 单任务和批量入口都是 `max_steps=50`。两者图片预算为 7，保留起点和目标图，`preserve_prompt_images=True`、`verbose=True`。
- 批量输出有 `run.json`、实际任务快照 `benchmark.json`、`results.json`、`summary.json` 和每条任务的 `tasks/`。`RESUME_DIR` 校验任务和配置，跳过已记录的成功、失败和 error，继续中断或尚无结果的任务。`summary.json` 里的 `complete` 表示所有任务都有记录，可能包含大量报错。

## 4. 模型、历史和工具

`agent/protocols/__init__.py` 的 `MODEL_ADAPTERS` 显式映射模型到 backend/protocol：

- Qwen3.5-9B、Qwen3.8-27B、Qwen3.8-Flash-Next → vLLM / Qwen。
- GLM-5.3-Flash → vLLM / GLM。
- DeepSeek-V4.1-Flash → vLLM / DeepSeek。
- Muse-Glimmer-30B、Nemotron 3.5 Super VL → vLLM 和各自的工具协议。Muse 用 `reasoning_strength`，Nemotron 用 `medium_effort` 等专有参数。
- 批量入口另有 `deepseek-v4.1-flash-openrouter`、`glm-5.3-flash-openrouter`、`kimi-k3.1-pro-openrouter`、`hy4-flash-openrouter`。它们用 `OPENROUTER_API_KEY`。代码里的 `reasoning_effort` 由 `OpenRouterBackend` 转成请求体的 `reasoning.effort`，backend 默认加 `provider.require_parameters=True`，批量入口当前配置 `provider.sort='price'`。历史批次以各自的快照为准。
- GPT-6 系列（含 Astra、6.1 Sol、6.1 Terra 等）→ OpenAI Responses。

MiMo 的接入代码已按用户要求移除。

每个模型自己的 `MODEL_GENERATION_CONFIGS[model]['server_config']` 包含地址和 timeout；不再使用全局 `MODEL_SERVER_CONFIG`。`create_model(model, model_config)` 只有两个参数。

常用本地端口为 Qwen3.8 8000、Qwen3.5 8001、GLM 8002、DeepSeek 8003。vLLM 0.34.0 启动命令在 [README](README.md#vllm-0340-启动命令)。本地工具环境可以检查仓库配置和日志，宿主服务的启动状态需另行核对。

本地 `conversation.json` 保留图片路径，发送请求时才转成 base64。GPT 使用 `store=False`，本地保存并回传 `response_items` 中的加密推理状态，另存可读 reasoning summary；不依赖 `previous_response_id`。

**提示词和 tool message 均使用英文。** 不引入 coding、搜索、任意文件读取等通用 agent 工具。

工具开关在两个入口各自的 `TOOL_CONFIG`。当前都开放 observe、finish_task、前进及四种转向。单任务入口开放 reset，批量入口关闭。后退、左右平移、垂直移动、实时 top-down 观察工具是可选项。静态 Top-down **目标图**由任务提供，和实时俯视观察工具独立。

- `camera_actions(actions)` 是当前唯一动作工具，由 `enable_actions` 控制。列表接收一项或多项原子动作，依序执行后返回一张第一视角图和逐项状态。受阻项保持原位，后续动作继续执行。默认 move 0.3 米、turn 15 度。旧清单的 `camera_action` 会在 SFT loader 和渲染回放中转成单项列表。
- 水平移动按相机的水平 heading，俯仰不会让 forward 穿入地面；yaw 绕 scene up，pitch 保留 heading；没有 roll action。
- `camera_reset` 回 initial 完整位姿，不清除历史和步数；轨迹图不连接 reset 的瞬移线。
- `finish_task(status, reason)` 标记 terminal，立即结束 loop；其 status 是模型自报，不是独立指标。
- `max_steps` 数的是**模型调用轮数**，不是 camera action 次数；一轮可有多个工具调用。最后一轮动作会执行，仍未结束则 `status='failure', termination='max_steps'`。
- 每个兄弟任务使用独立的轮数额度、对话和相机状态。批量每任务新建 Agent 和 Blender，复用无状态模型客户端。

## 5. 场景、数据路径和生成器

数据根目录：`/data4/haibo/data/3D_Env`。

场景格式：`<dataset>/<scene>/{reconstruction.ply,cameras.json,frames/,<scene>.mp4}`。

`train.json` / `test.json` 保存场景文件夹相对路径，不带 `.mp4`。ScanNet 的重复 scan 已按物理场景去重。测试集合有 ScanNet 142 个场景、ScanNet++ 50 个、ARKitScenes 150 个。

路径约定非常重要：

- `scene` 相对于 `DATA_ROOT`。
- `initial_view`、`target_view`、`reference_route` 相对于场景目录。
- `goal_image` **相对于 `DATA_ROOT`**，例如 `top_down_goals/scannetpp/6115eddb86/6115eddb86_0002.png`。
- 导航入口使用 **`DATA_ROOT / goal_image`**，不要改成相对于 benchmark JSON 的 `../../../data/...`。
- `preview` 相对于 benchmark JSON 所在目录。
- 俯视目标图位于 `/data4/haibo/data/3D_Env/top_down_goals/<dataset>/<scene>/<pair_id>.png`。
- SFT 的真实观测 `frame_path` 相对于场景目录。Blender 观测分别放在 `DATA_ROOT/train_traj_real_multi_step_renders` 和 `DATA_ROOT/train_traj_sim_single_step_renders`，`observation_root` 指向对应的渲染目录。Loader 兼容路径里自带的渲染目录名前缀。

训练数据从原视频 `reference_route` 抽 waypoint，两种生成器都保留起点和终点，目标范围 5–10 个点，路线更短时保留已有点。Multi-step 随机抽中间点，每次用一批动作移到下一点并匹配该帧朝向，可用真实帧或 Blender 图作为观测。Single-step 均匀抽点，逐个动作返回 Blender 图，并在终点匹配视线。两种清单以 `camera_observe` 开始、`finish_task` 结束，`route_actions` 保存动作和执行后位姿。离线渲染脚本将成功渲染的相对路径回写，训练用清单是筛掉不完整轨迹后再按共同起终点对齐的版本。三种观测配置的对照见 [轨迹示例 JPG](outputs/analysis/paired-navigation-trajectories.jpg)。

`generate_benchmark/generate_benchmark.py` 当前读取 `DATA_ROOT/'train.json'`，输出 `outputs/benchmark_train.json` 和训练预览。一次生成 first-person/top-down 两种任务，不再有独立的 `generate_top_down_goals.py` 或 `view_filter.py`。

核心选择规则：

- 每场景最多 6 对，软配额 near/medium/far 2/2/2，不强制凑齐；每对展开为两个任务，最多 12 条记录。
- 严格 `initial_frame_index < target_frame_index`，沿原视频时间顺序提取中间帧作为参考路线。
- 同一 initial 最多用于一对，同一 target 最多用一次；两种角色分别计算复用。
- 图片传统结构筛选（边缘、角点、4×4 覆盖、对比度等），只允许 Keep 作为端点；中间帧不丢弃。
- 按位置、朝向、pitch、高度分组去重，再软性增加端点分散度和降低路线网格重叠。
- 高度差 <=0.15 米，两端 roll 绝对值 <=5°；target 上仰最多 20°，两端绝对 pitch 还有 60° 约束。
- 近中远依据每场景候选距离的 1/3、2/3 分位数，不是全局固定距离阈值。
- 验证视频参考路线的位姿连续性和投影后的外边界，不检查内部家具碰撞；参考轨迹也不是最短路径。

既有测试 benchmark：

- `outputs/benchmark_test.json`：1860 对，3720 条记录。
- `outputs/sub_benchmark_test.json`：120 对，240 条记录；120 个不同场景；三个来源各 40 对，Near/Medium/Far 各 40 对。
- 上次训练生成日志：4317 候选场景，4115 accepted / 202 rejected；22523 对、45046 条任务。202 个被排除原因：98 无兼容配对、85 可用视角不足、19 无有效任务/路线。该次 `.report.json` 交接时已不在 outputs 根目录，不要假设仍存在。

原始 `results.json` / 单任务 `result.json` **目前没有 `distance_group`**。通过 `(scene,id)` 匹配批次内 `benchmark.json` 获取；单任务 `task.json` 中也有 `benchmark_task.distance_group`。分析 CSV 已含此字段。用户尚未要求修改生产代码自动写入它。

## 6. 渲染、俯视图及已知限制

- 地面由整段相机 up 方向和低点 RANSAC 联合估计，不固定世界 Z，也不只用第一帧 up。
- 初始相机使用指定视频帧的完整外参，包括 roll/pitch；渲染固定使用该 initial camera 的内参。
- 方形 960 渲染保留水平视场、扩展竖直视场，并非原视频的完全相同裁剪。
- 每个观察保存 PNG 和相机 JSON、`trajectory.json`，每步的 `*_top_down.png` 及最新 `top_down.png`。
- 历史轨迹无方向箭头；Start 绿色、Target 橙色、Current 红色，三者有朝向。
- 边界是点云外轮廓的二维网格，内缩 0.15 米；填充内部孔洞，保留外部凹口。高度限制默认离地 0.15..2.5 米。
- **没有完整的内部墙体/家具碰撞检测，且动作幅度没有固定上限。** 不能把当前指标等同于真实避障导航或把少轮数等同于最短安全路线。

`backup/generate_top_down_views.py` 读取完整 train/test benchmark，按场景复用俯视背景，覆盖 `/data4/haibo/data/3D_Env/top_down_goals/<dataset>/<scene>/<pair_id>.png`。当前版式是 960×960、橙色目标星标与水平箭头、左上角英文图例，无白边和坐标轴。历史的 `top_down_views/` 是按场景保存的俯视背景。

曾发生 Blender 300 秒超时，发生在首次模型调用之前。日志一度为空或停在渲染采样完成后；同场景独立测试原参数约 11–12 秒可完成。曾观察到内存等待，与后台 DeepSeek 加载可能有关，**未证实具体根因，未据此修改生产代码**。

DeepSeek 本地 checkpoint 48 shards 合计约 475.25 GiB，其中 Engram 表及 scales 约 188.833 GiB。CPU offload 会使用主机内存。vLLM 当时环境版本 0.30.0；进度条 48/48 可能先完成权重遍历，之后才真正复制/处理权重。当前工具隔离环境看不到宿主机 GPU/进程，不能将工具内 `nvidia-smi` 失败视为宿主机 GPU 故障。

## 7. 评估规则与当前总表

新一轮评测表在 [README 导航评估](README.md#导航评估)。当前共 25 组评测，批次目录可从表下说明定位。最近需要接续的记录如下。

| Model | Reasoning Effort | First-person | Top-down | Run Notes |
|---|---|---:|---:|---|
| Qwen3.5-9B (SFT) | Off | 48/120 | 35/120 | [12 月 7 日批次](outputs/nav_batch_qwen3.5-9b_both_20261207_102416_130021/) 是当前 SFT 评测基线。 |
| Qwen3.5-9B (RL-20) | Off | 61/120 | 56/120 | [评测结果](outputs/rl/eval/v12-20261220-134504/checkpoint-20/results.json) 240 条均自报成功，按终点复算成功 117 条。 |
| Qwen3.5-9B (RL-60) | Off | 81/120 | 61/120 | [评测结果](outputs/rl/eval/v12-20261220-134504/checkpoint-60/results.json) 全部完成，无异常，5 条 First-person 达 50 轮上限。 |
| Qwen3.5-9B (RL-100) | Off | 86/120 | 70/120 | [评测结果](outputs/rl/eval/v12-20261220-134504/checkpoint-100/results.json) 全部完成，无异常，7 条达 50 轮上限。 |
| Qwen3.5-9B (RL-140) | Off | 89/120 | 67/120 | [评测结果](outputs/rl/eval/v12-20261220-134504/checkpoint-140/results.json) 全部完成，无异常，8 条达 50 轮上限。 |
| Qwen3.5-9B (RL-180) | Off | 84/120 | 71/120 | [评测结果](outputs/rl/eval/v13-20261221-221711/checkpoint-180/results.json) 全部完成，无异常，15 条达 50 轮上限。 |
| Qwen3.5-9B (RL-220) | Off | 86/120 | 70/120 | [12 月 22 日批次](outputs/rl/eval/v13-20261221-221711/checkpoint-220/) 全部完成，无异常，3 条 First-person 达 50 轮上限。 |
| Qwen3.5-9B (RL-260) | Off | 86/120 | 72/120 | [评测结果](outputs/rl/eval/v13-20261221-221711/checkpoint-260/results.json) 全部完成，无异常，11 条达 50 轮上限。 |
| Qwen3.5-9B (RL-300) | Off | 96/120 | 78/120 | [评测结果](outputs/rl/eval/v13-20261221-221711/checkpoint-300/results.json) 全部完成，无异常，9 条达 50 轮上限。 |
| Qwen3.5-9B (RL-340) | Off | 92/120 | 80/120 | [评测结果](outputs/rl/eval/v13-20261221-221711/checkpoint-340/results.json) 全部完成，无异常，8 条达 50 轮上限。 |
| Qwen3.5-9B (RL-380) | Off | 92/120 | 73/120 | [评测结果](outputs/rl/eval/v13-20261221-221711/checkpoint-380/results.json) 全部完成，无异常，13 条达 50 轮上限。 |
| Qwen3.5-9B | On | 1/120 | 1/120 | [12 月 15 日批次](outputs/nav_batch_qwen3.5-9b_both_20261215_134806_449950/) 开启 thinking，50 轮上限。两组各 3 条达到输出 token 上限，计入分母。 |
| Qwen3.8-27B | Low | 13/120 | 0/120 | [12 月 9 日批次](outputs/nav_batch_qwen3.8-27b_both_20261209_093406_856913/) 使用 30 轮及统一动作工具，无报错。 |
| Qwen3.8-27B | XHigh | 27/120 | 5/120 | [12 月 9 日批次](outputs/nav_batch_qwen3.8-27b_both_20261209_093527_533852/) 与 Low 使用相同轮数和工具配置。2 条 Top-down 达输出上限，计入分母。 |
| GLM 5.3 Flash (OpenRouter) | Low | 21/120 | 4/120 | [12 月 7 日批次](outputs/nav_batch_glm-5.3-flash-openrouter_both_20261207_171322_004588/) 使用默认路由，6 条报错计入分母。 |
| DeepSeek V4.1 Flash 1017 (OpenRouter) | Low | 15/120 | 6/120 | [12 月 7 日批次](outputs/nav_batch_deepseek-v4.1-flash-openrouter_both_20261207_225407_827142/) 共 240 条记录，First-person 4 条、Top-down 13 条报错，计入分母。 |
| Muse-Glimmer-30B | Medium | 14/120 | 2/120 | [12 月 10 日批次](outputs/nav_batch_muse-glimmer-30b_both_20261210_234536_800195/) 共 240 条记录，First-person 37 条、Top-down 21 条达 30 轮上限。 |
| Muse-Glimmer-30B | XHigh | 4/120 | 2/120 | [12 月 10 日批次](outputs/nav_batch_muse-glimmer-30b_both_20261210_140657_640937/) 共 240 条记录，First-person 75 条、Top-down 67 条达 30 轮上限。 |

**GLM High 已按用户要求从总表移除。** 批次名为 `nav_batch_glm-5.3-flash-openrouter_both_20261209_092627_910175`，此前保存了 240 条记录，147 条报错，其中 127 条 OpenRouter 402 额度错误、20 条达到输出 token 上限。两档均未报错的同任务比较为 First-person High 10/53、Low 11/53，Top-down High 4/35、Low 2/35。High 按价格排序，Low 使用默认路由。12 月 10 日检查时在 `outputs/` 下未找到 High 批次目录，若要重新分析先定位现有文件。

### 评分与复算

1. 从批次 `benchmark.json` 读取实际任务清单，用 `(scene, id)` 与 `results.json` 对齐。跨批比较还应核对目标类型、起终点和 `distance_group`。只比较双方有可用结果时，按任务交集重算各组分母，并说明报错是否进入比较。
2. 用最终相机和目标相机的世界坐标算三维欧氏距离。First-person 算两条归一化 `forward` 的夹角。Top-down 将保存的 `final_camera.heading` 和目标 `forward` 投影到与 `scene_up` 垂直的地面平面再算夹角。使用保存的 heading 可避免视线接近竖直时投影不稳定。
3. 评测成功同时要求 `termination='finish_task'`、位置误差 ≤ 0.5 m、方向误差 ≤ 30°。`summary.json` 的 `self_reported_success_rate` 只统计模型自报。到过目标但最终离开，以及最终达标但因 `max_steps` 结束，都不计成功。
4. `Avg. Steps` 用每条 `conversation.json` 已保存的 assistant 轮数，含主动观察和结束轮。`Avg. Actions` 从 `trajectory.json` 数原子移动和转向，批量动作逐项计数，含受阻尝试。错误条目有最终位姿时仍可计入对应平均误差。
5. 当前总表每个目标类型按 120 条，Near、Medium、Far 各 40。普通运行错误计入分母并备注。未结束批次只给进度快照，按已记录任务计数。历史 Terra 批量动作归档的 120 条中有 22 条因限流未跑完，按其余 98 条计算并明示。

### 历史四模型批次

以下旧批次在 `outputs/performance_archive/pre_rerun_20261203/raw/` 有独立副本。

| Model | Batch Directory |
|---|---|
| Qwen3.5-9B | `nav_batch_qwen3.5-9b_both_20261110_195144_619807` |
| Qwen3.8-27B | `nav_batch_qwen3.8-27b_both_20261111_021221_177781` |
| Qwen3.8-Flash-Next | `nav_batch_qwen3.8-flash-next_both_20261110_004126_552062` |
| GPT-6.1-Terra | `nav_batch_gpt-6.1-terra_both_20261115_114818_848481` |

每批 240 条，same 120 pairs。已核对 benchmark 快照、initial/target poses、agent/tool/scene/system-prompt 设置。Qwen 都开 thinking，输出上限 16384；Terra effort medium。Terra first-person 用较旧任务提示词模板，不能声称四组所有 prompt 完全一致。

历史 32 行表曾将未保存 assistant 消息的失败调用补计一步，附录保留当时的数值。

不要混用旧的仅按位姿达标的计数：Flash-Next first-person 有一条 `42446167_0002` 在第 50 轮最终位姿达标但因 max_steps 终止，**正式表记失败，因此是 14/120（11.67%），不是 15/120（12.50%）**。

Terra top-down 的 120/120 已独立读取源场景 `cameras.json` 和保存的 trajectory 复核，最差位置误差约 0.415 米、最差 heading 误差约 7.07°。不是只相信 summary 自报。110/120 条只前进一次，没有 reset；解读需结合前述无内部碰撞和大幅度动作的设置。

## 8. 历史四模型完整分组表

附录保存了原 `navigation_four_models_both_0.5m_30deg_combined.md` 中的 32 行。按 First-person / Top-down 和 Overall、Near、Medium、Far 展开，子类的误差和步数分别统计。当前 `outputs/` 中未找到原合并报告，旧结果可直接查阅附录。

## 9. Terra 合并目录已完成完全隔离

该 both 批次来自两个已完成的独立运行：

- first-person：`outputs/old/nav_batch_gpt-6.1-terra_20261108_124742_523625`
- top-down：`outputs/old/nav_batch_gpt-6.1-terra_top_down_20261115_114818_848481`

合并后按同一 pair 的 first-person/top-down 相邻排序，补齐 `goal_type`、`pair_id`、`direction_metric`，保留真实结果、相机参数、每条任务原始 prompt 和来源信息。

**用户拒绝硬链接，要求新旧目录完全隔离。已执行，不要再次改回硬链接/软链接：**

- 7592 个图片、日志、NPZ 文件均改为独立副本，额外约 6.19 GiB；JSON 本来就是独立副本。
- 新目录 11573 个文件，无软链接、无多重硬链接，与两个旧目录没有共享 inode。
- 所有任务 JSON 路径指向新目录；240 个 render.log 的旧路径也已更新。
- run.json/merge.json 的来源只保留历史批次名称和校验信息，不依赖旧目录路径。
- 已核验约 24840 个本地引用；两个旧目录保留，内容未变。移走旧输出目录不影响新输出目录查看和分析。
- 公共场景仍可引用 DATA_ROOT；这不属于对旧 output 的依赖。
- Terra 根目录及 240 个任务的 result.json 已按 Flash-Next 的字段顺序统一；`goal_type` 在首条记录第 6 行。递归字段结构、类型、数组形状、UTF-8/两空格格式都已核对一致。

`summary.json` 的 success rate 是**模型自报**，不等于上述评估成功率。Terra 合并自报 230/240；正式几何+步数结果是 210/240。

## 10. ScanNet 原始数据对照与 GS 讨论（尚未实施 GS）

原始 ScanNet 数据目录：`/data4/haibo/data/scannet-dataset/<scene>/`。本地 `_vh_clean_2.ply` 是带颜色的清理、降采样三角网格，`.labels.ply` 是语义着色，不要混用。当前 VGGT `reconstruction.ply` 只有点、没有面。

曾固定 seed 42 从 test 选厨房 `scene0011_00`、卫生间 `scene0664_00`、办公室 `scene0643_00`、卧室 `scene0382_00`，做原视频/ScanNet 顶点点渲染/VGGT 点渲染/ScanNet 原生 mesh 对比，各 3 个第一视角和俯视图。无本地官方 .sens 或 camera trajectory，使用全局 Sim(3) 对齐；厨房对齐可靠性低，不能当作严格同位姿误差评估。

定性结论：ScanNet 原生 mesh 表面通常更连续、结构更稳定；VGGT 点较密但可有孔洞、重复和局部变形。原始 mesh 顶点较稀，直接按点渲染可能颗粒更多，不能据此认为几何更差。

这些对照图原先在 `outputs/scannet_pointcloud_comparison_20261113/`，**交接时此目录已不在原位置**。不要宣称它还存在，若用户需要先定位移动位置或按需重做；不要为了交接重跑。

关于 Gaussian Splatting，仅完成方案讨论和官方文档核对，未安装、未训练、未接入：

- 可从 RGB 视频抽帧，经 COLMAP 位姿/稀疏点估计，再逐场景优化 GS。
- 推荐先考虑 gsplat 的标准 3DGS，再与 MCMC 对照；Splatfacto 是完整流程备选；2DGS 更关注表面几何和 mesh 提取。
- 每个成功注册的输入帧可导出 pose，但不保证原视频每一帧都能注册；单目结果还需解决米制尺度。
- GS 可导出 .ply，但其字段含中心、scale、rotation、opacity、SH 颜色，不是普通 RGB 点云或 mesh。gsplat 示例默认保存 .pt checkpoint，PLY 可选导出。
- 需要专用 GS rasterizer；现有 Blender 普通点渲染不能恢复 GS 外观。相机要另存、与 GS 保持相同坐标/尺度，若优化了 pose，应导出优化后的版本。
- GS 图像保真度不等于准确几何，不自动提供室内碰撞或可靠可行走面。

官方参考：https://docs.gsplat.studio/main/examples/colmap.html 、https://docs.nerf.studio/nerfology/methods/splat.html 、https://github.com/hbb1/2d-gaussian-splatting 。实际实施前重新核对版本。

## 11. 多轮 GRPO

初始策略使用 `outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5/` 的导出权重。训练循环、loss 和权重同步由 ms-swift 4.6.2 处理。GPU 0、1 训练，GPU 2 运行 `swift rollout`，端口 8010。独立评测使用 `vllm serve`。启动和恢复命令见 [README](README.md#启动与续训)。

| File | Responsibility |
|---|---|
| `rl/prepare_data.py` | 读取 `outputs/benchmark_rl_train_traj_multi_step.json`，在内存中构建 4,598 条任务。通过 `--external_plugins rl/prepare_data.py --dataset spaceexp_navigation` 接入 ms-swift。保留起点图、两种目标图及构造环境和评分需要的元数据。目标的真实参考帧用于取目标位姿，Top-down 模式给模型的是地图。沿用 SFT 的英文提示、图片顺序和工具定义。参考动作和离线观测留在原清单，动作由当前策略在线生成。 |
| `rl/navigation_env.py` | 复用 `scene/client.py` 的 `CameraClient`、`reference_camera_state` 和 `agent/tools.py` 的 `create_tools`。处理每个 rollout 的相机、工作目录、动作、Blender 第一视角、终止和位姿奖励。在这里实现 `compute_reward()`。 |
| `rl/navigation_template.py` | 保留多轮 assistant 的结束 token，避免在 GRPO 中额外监督模板插入的结束符。 |
| `rl/swift_plugin.py` | 注册 `MultiTurnScheduler` 和奖励适配。每个 rollout 由 UUID 区分，执行工具后将状态和新图加入后续对话。通过 `rollout_infos` 将需要的图像、评分和诊断信息交给 trainer。注册训练模板、分组采样和四个奖励函数。 |
| `rl/scripts/rollout.sh` | 用 `swift rollout` 启动专用 vLLM 采样服务。脚本顶部放权重路径、GPU、端口、TP、显存占比、上下文长度、`max_turns`、Blender 路径和超时、并行渲染数。 |
| `rl/scripts/train.sh` | 用 `swift rlhf --rlhf_type grpo` 连接 rollout 服务。脚本顶部放与 rollout 一致的权重、数据和输出路径、训练 GPU、`goal_type`、`mix_ratio`、`seed`、`num_generations`、batch size、梯度累积、学习率、训练步数、DeepSpeed 和保存频率。 |
| `rl/scripts/eval.sh` | 从测试清单创建独立批次，通过 8001 串行部署各 checkpoint，调用 `main_nav_batch.py` 并保存结果。 |

### 目标类型与奖励

- `goal_type` 支持 `first_person`、`top_down`、`mixed`。`mixed` 下 `mix_ratio` 默认 0.5，是抽到 First-person 的概率，其余概率给 Top-down。训练时从同一份清单选择目标类型。
- **在 GRPO 分组前为每组抽一次目标类型**。同组 `num_generations` 条 rollout 必须共享起点、目标图、提示词和评分口径；各自维护独立相机。下次采样到同一对起终点可以重新抽取。插件按 rank 顺序汇总任务标识，检查每组成员一致后分配目标。逐条在 scheduler 内抽签会使同组成员看到不同的目标。
- **位置和朝向必须同时达标才给分**。有效调用 `finish_task` 后，最终三维位置误差 ≤ 0.5 m 和朝向误差 ≤ 30° 分别视为达标。First-person 用三维视线方向，Top-down 用水平朝向。达到轮数上限或模型自行结束时，总分为 0。模型自报的 `success` 只记日志。Blender 超时或崩溃作为环境错误处理，单独记录。评测成功要求有效调用 `finish_task` 且两项均达标。
- 分别记录位置和朝向达标、最终误差及结束原因。检查朝向达标但位置失败的频率，尤其是原地转向后提前结束。当前方案只对终点给奖励。
- **`rl/scripts/train.sh` 默认启用终点线性衰减奖励**。在线性模式下，达标时位置分为 `0.50 − 0.10 × d / 0.5`，朝向分为 `0.50 − 0.10 × θ / 30`。设 `reward_mode=binary` 时，两项同时达标后各得 0.5 分。两种模式下只要一项超出阈值，两项奖励及总分均为 0。trainer 使用原始误差和必需的 `format_ok` 标记重算奖励。用固定评测任务对比位置达标率、朝向达标率和完整成功率。
- **轨迹格式奖励**。v11 后加入乘法规则，`NavigationReward = R_nav × float(format_ok)`。任何一轮格式错误都让总分及两个分项归零。W&B 单独记录 `FormatReward`，四项权重为 `(1 0 0 0)`。新训练前重启旧 rollout 服务，缺失标记会报错。
- **SFT 测试基线**（仅按位姿计分，未检查历史格式）。对 12 月 7 日的 240 条已保存轨迹按当前等权重线性奖励重算，均分 0.3126，中位数 0，83 条两项均达标，157 条得零分。此前单项达标也给分的线性规则下均分为 0.4727。该批次上限为 50 轮，7 条 First-person 轨迹在第 20 轮之后才结束。[README 评分分布](README.md#sft-测试集奖励基线)
- `v8` 的训练日志使用此前阈值外也给部分分的规则，位置和朝向分别在 2.5 m 和 90° 归零。同一批 SFT 测试轨迹按那套规则计分时均分为 0.5952。[v8 训练日志](outputs/rl/train/v8-20261216-134058/logging.jsonl)

### v12 训练快照（2026-12-21）

[训练参数](outputs/rl/train/v12-20261220-134504/args.json) · [训练日志](outputs/rl/train/v12-20261220-134504/logging.jsonl) · [最新保存点](outputs/rl/train/v12-20261220-134504/last-checkpoint/)

- 截至 step 160/1148，已用 31 小时 7 分，日志峰值显存 132.75 GiB。已保存 `checkpoint-20` 至 `checkpoint-160`，间隔 20 步。后续接手时重新核对日志末行和 `last-checkpoint` 指向。
- v10 各分项可独立得分。v11 改为两项同时达标，学习率从 `2e-6` 降至 `1e-6`，每次更新从 2 个 prompt 增至 4 个。v12 新增格式乘法奖励，每轮 prompt 从 8 增至 16，推理和环境并发从 8 增至 16，GPU 2 显存预算从 0.75 增至 0.85。v11 和 v12 均用 G = 8、β = 0.005、ε = 0.2 和 `zero3_offload`。多项设置同时变化，无法单独归因。
- v12 每轮 128 条轨迹，4 次更新。前 40 轮的 5,120 条 `result.json` 重算均值与日志逐轮吻合。导航 SR 按有效 `finish_task` 和终点位姿双达标统计。2,996 条导航成功，其中 1 条格式出错，最终 2,995 条获得非零奖励。格式通过率为 5,117/5,120（99.94%）。
- 下表每段包含 10 轮采样、1,280 条轨迹。Reward 和 SR 统计采样轮次，KL 和 Entropy 取每次更新的日志均值。`Max Turns` 只计以 `max_steps` 结束的轨迹。

| Steps | Mean Reward | Navigation SR | Format Errors | Max Turns | Mean KL | Mean Entropy |
|---|---:|---:|---:|---:|---:|---:|
| 1–40 | 0.4353 | 47.97% | 1 | 27 | 0.00159 | 0.21618 |
| 41–80 | 0.5347 | 58.36% | 0 | 87 | 0.00589 | 0.21471 |
| 81–120 | 0.5689 | 62.11% | 0 | 144 | 0.01057 | 0.21185 |
| 121–160 | 0.6017 | 65.63% | 2 | 114 | 0.01365 | 0.20391 |

### v12 中断与 v13 续训（2026-12-22）

- v12 完成第 164 步，下一轮接收 rollout 响应时出现 `ChunkedEncodingError / IncompleteRead`。当时响应约 2.02 GiB。现有 [swift_plugin.py](rl/swift_plugin.py) 通过 `rollout_infos.image_paths` 回传路径，避免把整批图片作为 base64 嵌入响应。训练端和采样端需能读取同一批图片，使用旧服务时需重启 rollout 加载插件。
- [v13 参数](outputs/rl/train/v13-20261221-221711/args.json) 从 v12 的 `checkpoint-160` 恢复。合并本地日志时取 v12 的 1–160 步和 [v13 日志](outputs/rl/train/v13-20261221-221711/logging.jsonl) 的 161 步起，舍弃 v12 的 161–164 步和中断轮残留。按全局步数对齐，reward 每 4 步记录一次。两段使用同一个 W&B run `sr998382`。
- 12 月 22 日核对到 step 260/1148，[v13 保存点](outputs/rl/train/v13-20261221-221711/last-checkpoint/) 指向 `checkpoint-260`。当前 rollout 显存预算已调至 0.75。再次恢复训练时先核对 v13 最新保存点。

### 保存与排查

- v12 每份完整 checkpoint 约 118.46 GiB，8 份约 947.7 GiB。按 `save_total_limit=10` 估算，单个 run 保留的 checkpoint 约占 1.16 TiB，另计 rollout 输出和写入期间的临时峰值。
- 对保存步 N，用 `elapsed_time[N+1] − elapsed_time[N] − step_time[N+1]` 估计额外等待，含日志和同步开销。前 6 次均值约 110 秒，计入 step 140 后前 7 次均值约 112 秒。快照截止到 160，尚未用 161 的时间差计算第 8 次。以 step 100 为例，模型分片写入约 10 秒，其余写入时间主要花在 DeepSpeed 优化器状态上。
- W&B 查看 `train/reward`、`train/rewards/FormatReward/mean`、`train/frac_reward_zero_std`、`train/entropy/mean`、`train/kl` 和 `train/clip_ratio/region_mean`。分析 `completions.jsonl` 时按采样轮去重，注意同一批在多次更新间重复出现，核对每轮 128 条及其均分。排查框架行为可读 `space_rl` 中的 `swift/rollout/multi_turn.py`、`swift/rlhf_trainers/rollout_mixin.py` 和 `grpo_trainer.py`。

### RL 评测交接

从项目根目录运行 `bash rl/scripts/eval.sh`，详见 [README 批量评测](README.md#rl-批量评测)。当前脚本逐个检查权重，未保存的步数每 60 秒重查一次，只有 8001 空闲时才部署。此前手动跑的 220 目录已删除，所有 checkpoint 均使用 `outputs/rl/eval/<训练目录>/checkpoint-<步数>/`。以每批 `run.json` 的 `checkpoint` 确认权重。不要重复启动正在运行的队列。

| Training Run | Checkpoints | Status on 2026-12-24 |
|---|---|---|
| v13-20261221-221711 | 420 → 460 → 500 | Queue configured, 420 and 460 saved, 500 pending at step 460 |
| v13-20261221-221711 | 260 → 300 → 340 → 380 | [260 complete](outputs/rl/eval/v13-20261221-221711/checkpoint-260/summary.json), [300 complete](outputs/rl/eval/v13-20261221-221711/checkpoint-300/summary.json), [340 complete](outputs/rl/eval/v13-20261221-221711/checkpoint-340/summary.json), [380 complete](outputs/rl/eval/v13-20261221-221711/checkpoint-380/summary.json) |
| v13-20261221-221711 | 220 → 180 | [220 complete](outputs/rl/eval/v13-20261221-221711/checkpoint-220/summary.json), [180 complete](outputs/rl/eval/v13-20261221-221711/checkpoint-180/summary.json) |
| v12-20261220-134504 | 140 → 100 → 60 → 20 | [140 complete](outputs/rl/eval/v12-20261220-134504/checkpoint-140/summary.json), [100 complete](outputs/rl/eval/v12-20261220-134504/checkpoint-100/summary.json), [60 complete](outputs/rl/eval/v12-20261220-134504/checkpoint-60/summary.json), [20 complete](outputs/rl/eval/v12-20261220-134504/checkpoint-20/summary.json) |

- [RL-220 原始结果](outputs/rl/eval/v13-20261221-221711/checkpoint-220/results.json) 与 12 月 7 日 SFT 的 `benchmark.json`、`run.json.settings` 一致。测试上限 50 轮、温度 1.0，训练上限 20 轮、温度 0.7。按第 7 节复算，RL 成功 156/240（65.00%），SFT 成功 83/240（34.58%）。237/240 是 RL 自报成功数。两者都成功 63 条，仅 RL 成功 93 条，仅 SFT 成功 20 条，两者都失败 64 条。
- 后续检查各批 `summary.json` 的完成数和错误数，再从 `results.json`、每条任务的 `conversation.json` 和 `trajectory.json` 复算 README 明细。仅将完整实测结果加入总表，保留 checkpoint 步数。比较各批与 SFT 时按训练步数升序排列，训练曲线按 v12 和 v13 的续训边界去重。

12 月 5 日基座和 12 月 7 日 SFT 的 Qwen3.5-9B 批次工具配置有差异。若要单独量化 SFT 收益，用相同工具、轮数和图像预算评估两组权重，并记录服务实际加载的 checkpoint 路径。

## Appendix: saved 32-row result table

| Model | Goal Type | Category | Success / Total | Success Rate | Mean Position Error (m) | Mean Direction Error (°) | Avg. Steps | Avg. Steps (Success) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B | First-person | Overall | 0/120 | 0.00% | 1.731 | 63.95 | 23.33 | N/A |
| Qwen3.8-27B | First-person | Overall | 14/120 | 11.67% | 1.550 | 49.38 | 24.11 | 15.21 |
| Qwen3.8-Flash-Next | First-person | Overall | 14/120 | 11.67% | 1.427 | 38.34 | 25.01 | 16.21 |
| GPT-6.1-Terra | First-person | Overall | 90/120 | 75.00% | 0.527 | 13.61 | 19.93 | 18.79 |
| Qwen3.5-9B | First-person | Near | 0/40 | 0.00% | 1.169 | 56.62 | 24.53 | N/A |
| Qwen3.8-27B | First-person | Near | 9/40 | 22.50% | 0.880 | 35.09 | 21.43 | 17.00 |
| Qwen3.8-Flash-Next | First-person | Near | 12/40 | 30.00% | 0.828 | 26.53 | 20.45 | 17.08 |
| GPT-6.1-Terra | First-person | Near | 32/40 | 80.00% | 0.355 | 12.37 | 17.35 | 16.28 |
| Qwen3.5-9B | First-person | Medium | 0/40 | 0.00% | 1.508 | 67.81 | 20.70 | N/A |
| Qwen3.8-27B | First-person | Medium | 4/40 | 10.00% | 1.397 | 43.60 | 23.70 | 13.25 |
| Qwen3.8-Flash-Next | First-person | Medium | 2/40 | 5.00% | 1.359 | 37.87 | 25.20 | 11.00 |
| GPT-6.1-Terra | First-person | Medium | 30/40 | 75.00% | 0.355 | 10.81 | 20.40 | 19.93 |
| Qwen3.5-9B | First-person | Far | 0/40 | 0.00% | 2.515 | 67.43 | 24.75 | N/A |
| Qwen3.8-27B | First-person | Far | 1/40 | 2.50% | 2.373 | 69.45 | 27.20 | 7.00 |
| Qwen3.8-Flash-Next | First-person | Far | 0/40 | 0.00% | 2.094 | 50.62 | 29.38 | N/A |
| GPT-6.1-Terra | First-person | Far | 28/40 | 70.00% | 0.872 | 17.65 | 22.03 | 20.43 |
| Qwen3.5-9B | Top-down | Overall | 0/120 | 0.00% | 1.852 | 93.78 | 14.98 | N/A |
| Qwen3.8-27B | Top-down | Overall | 17/120 | 14.17% | 1.423 | 67.17 | 36.52 | 19.53 |
| Qwen3.8-Flash-Next | Top-down | Overall | 59/120 | 49.17% | 0.740 | 29.19 | 18.89 | 14.51 |
| GPT-6.1-Terra | Top-down | Overall | 120/120 | 100.00% | 0.092 | 1.49 | 5.21 | 5.21 |
| Qwen3.5-9B | Top-down | Near | 0/40 | 0.00% | 1.526 | 79.94 | 15.00 | N/A |
| Qwen3.8-27B | Top-down | Near | 7/40 | 17.50% | 0.902 | 68.42 | 32.73 | 18.43 |
| Qwen3.8-Flash-Next | Top-down | Near | 24/40 | 60.00% | 0.562 | 27.15 | 14.68 | 13.46 |
| GPT-6.1-Terra | Top-down | Near | 40/40 | 100.00% | 0.074 | 1.57 | 5.00 | 5.00 |
| Qwen3.5-9B | Top-down | Medium | 0/40 | 0.00% | 1.584 | 90.10 | 16.10 | N/A |
| Qwen3.8-27B | Top-down | Medium | 8/40 | 20.00% | 1.288 | 54.89 | 34.08 | 17.88 |
| Qwen3.8-Flash-Next | Top-down | Medium | 24/40 | 60.00% | 0.610 | 26.40 | 18.53 | 14.21 |
| GPT-6.1-Terra | Top-down | Medium | 40/40 | 100.00% | 0.097 | 1.22 | 5.18 | 5.18 |
| Qwen3.5-9B | Top-down | Far | 0/40 | 0.00% | 2.445 | 111.30 | 13.85 | N/A |
| Qwen3.8-27B | Top-down | Far | 2/40 | 5.00% | 2.078 | 78.20 | 42.75 | 30.00 |
| Qwen3.8-Flash-Next | Top-down | Far | 11/40 | 27.50% | 1.049 | 34.01 | 23.48 | 17.45 |
| GPT-6.1-Terra | Top-down | Far | 40/40 | 100.00% | 0.105 | 1.69 | 5.45 | 5.45 |
