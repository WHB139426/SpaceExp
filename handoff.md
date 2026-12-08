# SpaceExp session handoff

更新于 2026-12-07（America/Los_Angeles）。当前训练、评估和启动方式见 [README](README.md)。

## 1. 用户偏好与最近的要求

- 使用中文交流；**所有结果表格使用英文列名、模型名和类别名**。
- 代码尽量简洁。导航与生成脚本的配置放在文件顶部。SFT 训练路径和超参数集中写在 `sft/scripts/train.sh`，并经 `train.py` 传入 dataset。
- 用户经常亲自修改入口配置、移动文件。不要恢复用户删除或移动的文件，不要重置工作区，不要自行提交、推送或执行 `update.sh`。
- 有明确授权的工作直接执行，不反复询问确认。不要擅自运行付费 API、全量 benchmark、重建或训练。
- **不再计算或展示“轨迹中曾到达目标就算成功”的指标（Ever SR）**。用户明确要求忽略它。
- 保留现有 near/medium/far **软配额**：每场景尽量 2/2/2，但可以出现 3/2/1。用户已明确决定不改成硬上限。
- 导航入口各自维护任务配置。SFT 数据集位于 `sft/dataset/navigation.py`，可独立运行检查样本。
- 评估表用英文，同时提供 First-person、Top-down 和 Overall/Near/Medium/Far。新一轮从 2026-12-03 开始，历史 First-person 结果与旧四模型表均保留原口径。

## 当前 SFT、RL 与评估进度

- 两份完整轨迹清单各有 22,437 条，共 4,114 个场景，按起终点对齐。`benchmark_train_traj_real_multi_step.json` 同时保存真实帧 `frame_path` 和 Blender 图 `render_img_path`，并通过 `task_ids.top_down`、`top_down.goal_image` 支持俯视目标。`benchmark_train_traj_sim_single_step.json` 使用 `image_path`，保存第一视角目标。
- Multi-step 完整清单已按场景拆分。`outputs/benchmark_sft_train_traj_multi_step.json` 含 17,839 条、3,291 个场景。`outputs/benchmark_rl_train_traj_multi_step.json` 含 4,598 条、823 个场景。两份的场景集合互斥。两份都直接使用 `camera_actions`，当时仅做数据拆分。
- 当前 `sft/scripts/train.sh` 使用 SFT 子集、`multi_step + render + mixed` 和 `mix_ratio=0.5`。`mixed` 每次读取轨迹时抽取一种目标类型，数据集仍有 17,839 条。当前设置为 2 张 GPU、每卡 batch size 1、梯度累积 8、学习率 `2e-5`。训练已完成 1 个 epoch、1,115 次 optimizer 更新，最终 train loss 为 0.2365。`outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5/` 的根目录已导出 `model.safetensors`，并保留 `checkpoint-1115`。
- 该次训练第 345 步 loss 和 `grad_norm` 分别为 0.366 和 14.42，后续回到约 0.24 和 0.35。保存的训练参数中 DeepSpeed 裁剪阈值为默认 `0`。现已将 `sft/configs/zero3.json` 顶层的 `gradient_clipping` 设为 `auto`，验证可读取 `train.sh` 的 `--max_grad_norm 1`，新启动或恢复训练时生效。W&B 记录裁剪前梯度范数。
- 12 月 7 日批次由用户确认为 Qwen3.5-9B SFT，使用统一后的 `camera_actions`。First-person 成功 48/120，Top-down 成功 35/120。240 条任务均自报成功，2,040 次动作工具调用均包含 4 个动作。`run.json` 仅保存服务名和地址，实际服务权重路径尚未记录。[微调批次](outputs/nav_batch_qwen3.5-9b_both_20261207_102416_130021/)
- 12 月 3–5 日的三个 Qwen 批次各有 240 条任务，均在两个动作工具同时开放时运行。First-person / Top-down 成功数为 Flash-Next 21/120、8/120，27B 11/120、4/120，9B 3/120、0/120。两批 9B 的测试清单和其他 `run.json` 设置一致，动作工具配置有变化。完整分组、误差、轮次和动作统计见 [README 导航评估](README.md#导航评估)。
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

Python：`/home/hw139426/workspace/miniconda3/envs/spatial_agent/bin/python`

Blender：`/data4/haibo/software/blender/blender-4.5.13-linux-x64/blender`

普通检查通常使用 `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1`；绘图可用 `MPLCONFIGDIR=/tmp/spaceexp-matplotlib`。

当前实际布局：

```text
SpaceExp/
├── main_nav.py                 # 抽一组任务；配置独立，不从其他 main 导入
├── main_nav_batch.py           # 顺序跑完整个 benchmark，保存并支持续跑
├── generate_benchmark/
│   ├── generate_benchmark.py   # 帧筛选、配对、参考路线、两种目标图生成
│   ├── generate_train_trajectories_real_multi_step.py
│   ├── generate_train_trajectories_sim_single_step.py
│   ├── render_train_trajectories_real_multi_step.py
│   └── render_train_trajectories_sim_single_step.py
├── agent/
│   ├── loop.py                 # 模型调用、工具执行、图片预算、结束控制
│   ├── backend.py              # vLLM Chat Completions / OpenAI Responses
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
│   ├── dataset/navigation.py  # 选择目标与观测，构建整轨迹对话
│   ├── training/              # 参数、collator 和 Trainer 入口
│   ├── utils/qwen.py          # Qwen 对话编码和监督标签
│   ├── configs/zero3.json
│   └── scripts/train.sh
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
- `main_nav_batch.py` 使用 `MODEL='qwen3.5-9b'` 和 `GOAL_MODE='both'`，同样读取 subset，`RESUME_DIR=None`。
- 两者 `max_steps=50`、图片预算 7、`preserve_prompt_images=True`、`verbose=True`。

## 4. 模型、历史和工具

`agent/protocols/__init__.py` 的 `MODEL_ADAPTERS` 显式映射模型到 backend/protocol：

- Qwen3.5-9B、Qwen3.8-27B、Qwen3.8-Flash-Next → vLLM / Qwen。
- GLM-5.3-Flash → vLLM / GLM。
- DeepSeek-V4.1-Flash → vLLM / DeepSeek。
- GPT-6 系列（含 Astra、6.1 Sol、6.1 Terra 等）→ OpenAI Responses。

每个模型自己的 `MODEL_GENERATION_CONFIGS[model]['server_config']` 包含地址和 timeout；不再使用全局 `MODEL_SERVER_CONFIG`。`create_model(model, model_config)` 只有两个参数。

常用本地端口为 Qwen3.8 8000、Qwen3.5 8001、GLM 8002、DeepSeek 8003。vLLM 0.34.0 启动命令在 [README](README.md#vllm-0340-启动命令)。本地工具环境可以检查仓库配置和日志，宿主服务的启动状态需另行核对。

本地 `conversation.json` 保留图片路径，发送请求时才转成 base64。GPT 使用 `store=False`，本地保存并回传 `response_items` 中的加密推理状态，另存可读 reasoning summary；不依赖 `previous_response_id`。

**提示词和 tool message 均使用英文。** 不引入 coding、搜索、任意文件读取等通用 agent 工具。

当前工具开关都在各入口的 `TOOL_CONFIG`。默认开放 observe、finish_task、reset、前进及四种转向；后退、左右平移、垂直移动、top-down 观察工具目前关闭，但实现可选。

- `camera_actions(actions)` 是当前唯一动作工具，由 `enable_actions` 控制。列表接收一项或多项原子动作，依序执行后返回一张第一视角图和逐项状态。受阻项保持原位，后续动作继续执行。默认 move 0.3 米、turn 15 度。旧清单的 `camera_action` 会在 SFT loader 和渲染回放中转成单项列表。
- 水平移动按相机的水平 heading，俯仰不会让 forward 穿入地面；yaw 绕 scene up，pitch 保留 heading；没有 roll action。
- `camera_reset` 回 initial 完整位姿，不清除历史和步数；轨迹图不连接 reset 的瞬移线。
- `finish_task(status, reason)` 标记 terminal，立即结束 loop；其 status 是模型自报，不是独立指标。
- `max_steps` 数的是**模型调用轮数**，不是 camera action 次数；一轮可有多个工具调用。最后一轮动作会执行，仍未结束则 `status='failure', termination='max_steps'`。
- 每个兄弟任务有自己独立的 50 轮额度。批量每任务新 Agent、新 Blender；只复用无状态模型客户端。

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

## 7. 评估规则与历史四模型批次

以下旧批次在 `outputs/performance_archive/pre_rerun_20261203/raw/` 中有独立副本。

| Model | Batch Directory |
|---|---|
| Qwen3.5-9B | `nav_batch_qwen3.5-9b_both_20261110_195144_619807` |
| Qwen3.8-27B | `nav_batch_qwen3.8-27b_both_20261111_021221_177781` |
| Qwen3.8-Flash-Next | `nav_batch_qwen3.8-flash-next_both_20261110_004126_552062` |
| GPT-6.1-Terra | `nav_batch_gpt-6.1-terra_both_20261115_114818_848481` |

每批 240 条，same 120 pairs。已核对 benchmark 快照、initial/target poses、agent/tool/scene/system-prompt 设置。Qwen 都开 thinking，输出上限 16384；Terra effort medium。Terra first-person 用较旧任务提示词模板，不能声称四组所有 prompt 完全一致。

当前用户确认的表格口径：

1. 只评价**最终**位置和方向。
2. 位置：`norm(final.position - target.position) <= 0.5`，完整三维距离。
3. First-person：归一化 forward 的夹角 <=30°，不比较完整 SO(3) roll。
4. Top-down：将保存的 `final.heading` 和 target.forward 投影到 scene_up 的地面平面，再比较夹角 <=30°。**用保存的 heading，避免镜头接近垂直时投影 forward 不稳定。**
5. 要求 `termination='finish_task'`，按最终位姿判定几何成功。模型自报状态另记在 `summary.json`。
6. 当前表的 Steps 统计 `conversation.json` 里已保存的 assistant 轮次，包括模型主动调用的观察和 `finish_task`。Actions 从 `trajectory.json` 逐项统计移动和转向，包含受阻记录。历史 32 行表曾将未保存 assistant 消息的失败调用补计一步，附录保留当时的数值。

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

## 11. 待核对的结果

- 12 月 5 日和 7 日的 Qwen3.5-9B 批次有不同的工具配置。若后续需要量化微调本身的收益，使用同一个动作工具配置评估基座与微调权重，并记录实际加载的权重路径。

### 已确认的 ms-swift RL 方案

- 在 `rl/` 下接入 ms-swift 的多轮 GRPO，初始策略使用 Qwen3.5-9B SFT 导出权重。`prepare_data.py` 将 `benchmark_rl_train_traj_multi_step.json` 的 4,598 条轨迹转换成任务 JSONL，供 First-person 和 Top-down rollout 使用。参考动作清单可供回放检查，训练动作由策略在线生成。
- `navigation_env.py` 复用 `CameraClient` 和相机工具，每个 rollout 使用独立相机状态。每次执行一组 `camera_actions`，返回一张当前第一视角图。`swift_plugin.py` 注册 `MultiTurnScheduler` 和位姿奖励，`scripts/train.sh` 配置权重、数据和训练参数。
- 第一版奖励沿用评估标准。以 `finish_task` 终止，最终三维位置误差不超过 0.5 m、方向误差不超过 30° 时给 1 分，其余给 0 分。First-person 计算完整视线夹角，Top-down 计算水平朝向夹角。
- 先用同一任务跑两条独立 rollout，检查状态隔离、图片顺序和奖励，再验证一次 GRPO 更新。第一版保留完整交互历史。目前已确认方案，实施暂停。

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
