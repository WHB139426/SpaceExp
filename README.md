# SpaceExp

SpaceExp 在 ARKitScenes、ScanNet 和 ScanNet++ 的点云重建场景中运行图像目标导航。Agent 根据起点和目标参考图调用相机工具，Blender 按请求返回第一视角观察。目标可以是第一视角帧或俯视地图，`camera_actions` 接收单项或多项动作。

两套训练轨迹各包含 22,437 对相同的起终点。Multi-step 数据支持第一视角和俯视目标，已按场景拆为 17,839 条 SFT 轨迹和 4,598 条 RL 轨迹。Qwen3.5-9B 的 `multi_step + render + mixed` 训练已完成 1,115 步并导出权重，评测成功数为 First-person 48/120、Top-down 35/120。[多轮 GRPO](#多轮-grpo) 的 [RL-300](outputs/rl/eval/v13-20261221-221711/checkpoint-300/) 在相同测试集上成功 **174/240（72.50%）**，比 SFT 的 83/240（34.58%）提高 **37.92 个百分点**。项目进度与交接细节见 [handoff.md](handoff.md)。

| Purpose | Conda Environment | Dependencies |
|---|---|---|
| 导航、数据生成与 SFT | `spatial_agent` | [requirements.txt](requirements.txt) |
| 本地评测模型服务 | `vllm` | [vLLM 0.34.0 启动命令](#vllm-0340-启动命令) |
| 多轮 GRPO | `space_rl` | [requirements-rl.txt](requirements-rl.txt) |

## 运行导航

在项目根目录激活 `spatial_agent` 后运行导航入口。`main_nav.py` 随机选一组起终点，`main_nav_batch.py` 遍历所选目标类型的全部任务。两个入口当前都读取 `outputs/sub_benchmark_test.json`，默认 `GOAL_MODE = 'both'`。在对应文件顶部配置 `MODEL`、`GOAL_MODE`、`BENCHMARK_JSON` 和 `DATA_ROOT`。`MODEL_GENERATION_CONFIGS[MODEL]` 包含生成参数及服务地址，`AGENT_CONFIG` 控制步数和历史图片预算，`SCENE_CONFIG` 配置 Blender 路径及渲染参数。

```bash
python main_nav.py
python main_nav_batch.py
```

`main_nav.py` 当前选择 Qwen3.8-Flash-Next（上限 50 轮），`main_nav_batch.py` 当前选择 Qwen3.5-9B（关闭 thinking，上限 50 轮，任务并发 1）。两者的历史图片预算均为 7 张。选择本地模型时先启动对应的 vLLM 服务。选择 GPT 时设置 `OPENAI_API_KEY`，通过 Responses API 调用。各模型的 backend 和 protocol 在 `agent/protocols/__init__.py` 注册。`verbose=True` 打印每轮工具调用、可用推理摘要和 token usage。分析历史批次时，以该批次的 `run.json` 为准。

GLM 和 DeepSeek 的推理配置及工具协议参考 `../AgentHarness/protocols/`，仅迁入模型协议，共用现有相机工具、图像历史管理和 agent loop。
在对应导航入口选择 `MODEL`，通过该模型的 `server_config` 配置服务。

| Model | Protocol | Default Endpoint | Reasoning Effort |
|---|---|---|---|
| `glm-5.3-flash` | GLM tool-call tags | `http://127.0.0.1:8002/v1` | `low`, `high`, `max` |
| `deepseek-v4.1-flash` | DeepSeek DSML | `http://127.0.0.1:8003/v1` | Integer from 1 to 100; default 75 |

GLM 和 DeepSeek 的 `max_tokens` 默认均为 `16 * 1024`，可在各入口单独调整。
GLM 默认 `preserve_thinking=True`，协议传递 `clear_thinking=False`；DeepSeek 按原仓库使用
`thinking_mode="thinking"`，输出应包含结束推理的 `</think>`。它们的 `reasoning_effort` 含义与 Qwen/GPT 不同，分别配置。

`main_nav_batch.py` 也支持通过 OpenRouter 调用下列模型。设置 `OPENROUTER_API_KEY` 后，在入口选择 `MODEL`。

| Model | `MODEL` | OpenRouter Model ID |
|---|---|---|
| DeepSeek V4.1 Flash 1017 | `deepseek-v4.1-flash-openrouter` | `deepseek/deepseek-v4.1-flash-1017` |
| GLM 5.3 Flash | `glm-5.3-flash-openrouter` | `z-ai/glm-5.3-flash` |
| Kimi K3.1 Pro | `kimi-k3.1-pro-openrouter` | `moonshotai/kimi-k3.1-pro` |
| HY4 Flash | `hy4-flash-openrouter` | `tencent/hy4-flash` |

[OpenRouterBackend](agent/backend.py) 将代码中的 `reasoning_effort` 放到请求的 `reasoning.effort`。当前批量配置按价格排序 provider，backend 设置 `require_parameters=True`。比较历史结果时，同时核对推理档位、路由规则、轮数上限和工具配置。

GPT 使用 `store=False`，每轮由本地重传历史。每个 assistant 消息的 `response_items` 保存原始工具调用、消息 phase 和加密推理状态，供下一轮回传。`conversation.json` 也保存 `reasoning_summary`、`usage` 和 `response_id`。导航保留起点和目标参考图，将超出历史图片预算的较旧观察替换成文本。

起始帧和目标帧来自场景的 `frames/`，并在 `cameras.json` 中匹配相机记录。环境从起始帧的完整相机位姿启动，模型收到两张参考图和对应 `goal_type` 的英文提示。

批量导航运行 `python main_nav_batch.py`。该入口在文件顶部配置模型、agent、工具、场景、提示词、`DATA_ROOT`、`BENCHMARK_JSON`、`OUTPUT_DIR` 和 `RESUME_DIR`。`MAX_CONCURRENT_TASKS` 控制同时运行的任务数，设为 1 时串行执行。整个批次复用模型客户端，每条任务新建 Agent 和 Blender 环境，独立维护对话、相机和轨迹。任务完成后立即保存批次汇总，`results.json` 按 benchmark 顺序排列。单条运行异常记录为 `termination="error"`，其他任务继续执行。步数耗尽记为失败，`finish_task` 保留模型自报结果。配置或模型客户端初始化错误会直接报错。

批量输出结构如下，每条任务的输出内容与单任务入口一致：

```text
outputs/nav_batch_<model>_<goal_mode>_<timestamp>/
├── run.json                  # Configuration snapshot; excludes API keys.
├── benchmark.json            # Exact input task list.
├── results.json              # Latest result for every attempted task, in benchmark order.
├── summary.json              # Finished/pending counts, outcomes, termination reasons and reported success rate.
└── tasks/<source>/<scene>/<task_id>_<model>_<timestamp>/
    ├── task.json
    ├── initial_view.jpg
    ├── target_view.jpg
    ├── conversation.json
    ├── trajectory.json
    ├── result.json            # Outcome and final camera parameters, including on errors when available.
    ├── top_down.png
    └── ...                   # Observations, per-step camera JSON/maps and Blender log.
```

每完成一条任务就原子更新结果与汇总。`summary.json` 的 `complete` 表示所有任务都已尝试结束，`self_reported_success_rate` 记录已结束任务中模型自报成功的比例。失败包括模型报告的 failure 和步数耗尽，运行异常及没有调用结束工具的回答另行计数。Ctrl+C 保存中断任务与已有进度后退出。将 `RESUME_DIR` 设为对应批次目录可续跑，跳过已有结果的任务（包括失败及 error），重新执行中断或未保存结果的任务，并保留旧尝试目录。续跑会检查任务清单和运行配置一致，还可从每条任务的 `result.json` 重建丢失的批量汇总。首次运行保持 `RESUME_DIR=None`。

## Benchmark 生成

当前 `outputs/benchmark_train.json` 有 22,523 组起终点，`outputs/benchmark_test.json` 有 1,860 组，`outputs/sub_benchmark_test.json` 有 120 组。每组均包含一个 `first_person` 任务和一个 `top_down` 任务。

运行 `python generate_benchmark/generate_benchmark.py` 一次完成图片筛选、起终点配对、俯视目标图生成和两种任务合并。配置位于文件顶部；当前配置读取 `train.json`，写入 `outputs/benchmark_train.json`，预览保存到 `outputs/benchmark_train_previews/`。改为测试集时同时设置 `TEST_SPLIT`、`OUTPUT_JSON`、`PREVIEW_DIR`。使用随机种子 42 打乱并遍历所选 split 中全部已重建场景，包括 ARKitScenes、ScanNet 和 ScanNet++，没有场景数量上限。每个场景需有 `cameras.json` 和 `reconstruction.ply`。进度条按已处理场景计数，包括被排除的场景；报告中的 `complete` 表示已遍历全部候选场景。每个场景最多生成 6 组起终点配对（添加俯视兄弟后每组有 2 个任务变体），同一个 initial 最多用于 1 组配对，同一个 target 最多用于 1 组配对；起点和目标分别计算复用次数，同一帧仍可在不同任务中分别充当起点和目标。有效任务不足 6 条时保留已有结果，不因数量不足跳过整个场景；完全没有有效任务的场景仍排除，并在报告中记录原因。按位置、朝向、俯仰和高度分组去重，过滤模糊图像及异常姿态，约束起终点高度差不超过 0.15 米，并尽量平衡近、中、远距离及目标方位。所有任务必须满足原视频的 `initial_frame_index < target_frame_index`，参考路线也只沿视频时间向前。每条参考路线由连续视频位姿投影到起点高度，在该起点对应的外边界网格中逐段检查；不检查家具碰撞，也不将参考路线当作最短路径。生成过程不调用重建或语言模型，使用 Blender 渲染每个场景的俯视图背景。

`MAX_TARGET_PITCH_DEGREES=20` 单独限制目标视角最多向上看 20°：俯仰角相对于估计地面计算，正值朝上、负值朝下。只过滤 target，initial 仍受原有 `MAX_ABS_PITCH_DEGREES=60` 限制；两者仍沿用侧倾、清晰度等其他筛选。每条任务额外记录 `target_pitch_degrees`，报告保存上限参数与角度约定。这是姿态过滤，不是天花板语义识别，不能保证画面中完全不出现天花板。新规则在重新运行生成脚本后生效。

`MAX_ABS_ROLL_DEGREES=5` 要求 initial 和 target 的左右侧倾均在 ±5° 内，相对于估计的场景竖直方向判断。超限视角在候选去重之前排除，两端角度分别保存为 `initial_roll_degrees` 和 `target_roll_degrees`。这是选择近乎水平的原始帧，不旋转图片或修改相机外参；原有两端侧倾差不超过 `MAX_ROLL_DIFFERENCE_DEGREES=10` 的约束继续保留。

候选图片在网格去重前执行结构筛选，initial 和 target 都只允许 **Keep**，**Review / Reject 均排除**。
筛选逻辑直接位于 `generate_benchmark/generate_benchmark.py`：亮度归一化、边缘与角点检测、4×4 网格结构覆盖及局部信息量检查。
阈值集中在 `generate_benchmark/generate_benchmark.py` 顶部的 `VIEW_FILTER_CONFIG`，默认至少 30 个角点、6/16 个有效网格，综合分数不低于 45，并检查主要为平行线的画面。
不合格图片不能成为起终点；参考路线中间经过的原视频帧仍保留。有效端点不足时，该场景可能生成更少任务或被跳过。
生成报告的 `view_filter.scenes` 和 `view_filter.totals` 记录每场景和全局的 Keep / Review / Reject 数量、读取失败数及原因；数量统计在姿态筛选后、网格去重前。


任务清单写入 `OUTPUT_JSON`（当前为 `outputs/benchmark_train.json`），`scene` 相对于数据根目录，`initial_view`、`target_view` 和 `reference_route` 中的图片路径相对于场景目录。三栏预览保存到 `PREVIEW_DIR`（当前为 `outputs/benchmark_train_previews/`），可从其中的 `index.md` 查看；每张预览包含起点图片、目标图片和俯视参考路线。任务中的 `preview` 路径相对于 benchmark JSON 所在目录。`OUTPUT_JSON` 对应的 `.report.json` 保存筛选参数、候选随机顺序、入选和排除原因，以及建议的成功阈值（位置 0.3 米、视线夹角 15°）；近、中、远各 2 条的配额只作为选择偏好，报告记录每场景实际任务数和分布。重新生成时移除该场景上一次多余的任务预览。`main_nav.py` 从 `BENCHMARK_JSON` 指向的新位置读取任务。benchmark 生成不会修改数据集文件或自动运行导航评估。

在网格候选基础上，任务选择还分别检查已选 initial 集合和 target 集合的连续位姿：地面距离小于 `VIEW_DEDUP_DISTANCE=0.5` 米、高度差小于 `VIEW_DEDUP_HEIGHT=0.15` 米、光学视线夹角小于 `VIEW_DEDUP_ANGLE_DEGREES=30` 度同时满足时，拒绝该角色的近重复视角；位置接近但朝向或高度明显不同仍可保留。同一帧跨起点/目标角色使用仍然允许。起点优先远离已选起点；目标评分在原距离配额优先级下，结合方位和转角覆盖，奖励远离已选目标的位置，并惩罚与已选参考路线重叠的配对。目标距离除以候选位置的地面最大间距归一化，权重为 `TARGET_SPREAD_WEIGHT`。路线采用独立的 `ROUTE_GRID_SIZE=0.5` 米网格，每段以不超过半格的间隔采样；重叠率为共享格子数除以两条路线较小的格子数，短路线被长路线完全包含时记为 1，权重为 `ROUTE_OVERLAP_WEIGHT`。这是软评分，不保证路线完全不重叠，也不是内部碰撞检测。任务额外保存选取当时的 `target_spread_m` 和 `max_route_overlap`；首条任务分别为 `null` 和 0。报告记录近重复筛除次数及最大路线重叠率。

场景目录包含 `reconstruction.ply`、`cameras.json` 和参考帧所在的 `frames/`。Blender 使用已有点云，起始相机的完整姿态和内参取自起始帧记录。观察采用 `resolution` 指定的方形画面，保留原水平视场并扩展竖直视场。

## 模型工具

使用 `camera_observe()` 查看当前第一视角。移动和转向统一调用 `camera_actions(actions)`，通过 `TOOL_CONFIG['enable_actions']` 控制。需要在一次动作后观察时传入单项列表，例如 `[{"key":"move_forward","magnitude":0.5}]`。可以一次规划多个动作时，按执行顺序把它们放在同一列表。每个动作从前一项结束时的位姿开始，整个列表只返回一张第一视角图，执行状态按顺序保存在 `result.actions`。受阻动作保持相机原位，后续动作继续执行。俯视轨迹记录每次移动经过的位置。

可选工具 `finish_task(status, reason)` 用于主动结束任务，`status` 只能是 `success` 或 `failure`，`reason` 为简短英文依据。导航入口默认通过 `TOOL_CONFIG['enable_finish_task']` 开启此工具。有效调用会记录工具结果并立即结束本次 agent loop；无效参数返回工具错误，允许模型重试。同一轮在结束工具之后的其他调用会标记为未执行。终端输出和 `result.json` 记录工具返回的状态，例如：

```json
{"status": "success", "reason": "The current viewpoint matches the goal location and viewing direction.", "termination": "finish_task"}
```

`finish_task` 的成功或失败是模型自报结果。`max_steps` 按模型调用轮数计数，最后一轮的工具仍会执行并记录。若该轮有效调用 `finish_task`，则采用其结果。步数耗尽时任务记为 `status="failure"`、`termination="max_steps"`，并保存最后相机状态。未调用结束工具便输出最终文本时，`termination` 为 `model_response`。运行异常为 `error`，手动中断为 `interrupted`。这三种情况的 `status` 为 `null`。

导航的 `result.json` 还包含 `final_camera`，从最后一次成功保存的观察直接读取，不额外渲染。字段包括观察序号 `observation_id`、图片路径 `image`、世界坐标位置 `position`、镜头前方向 `forward`、镜头上方向 `up`、水平前进方向 `heading`、离地高度 `height_above_floor` 和渲染内参 `intrinsics`（分辨率、焦距、主点及像素比例）。纯观察、受阻动作及俯视图调用后的结束同样记录实际最终位姿。尚未产生任何观察便异常退出时，该字段为 `null`。这些参数只保存在本地结果中，不改变模型收到的工具结果。

单任务 `result.json`、批量每条任务的 `result.json` 和总表 `results.json` 均包含 `target_camera`。它保留 `cameras.json` 原始记录，包括 `extrinsic`、`intrinsic`、`W/H`、帧索引、时间与原图路径；另外保存目标图片绝对路径 `image`、世界坐标位置 `position`、单位视线 `forward`、单位镜头上方向 `up` 和 OpenCV 约定的 `camera_to_world`。`extrinsic_convention="world_to_camera_opencv"` 表明原始外参将世界坐标变换到相机坐标；`position/forward/up` 与 `final_camera` 使用相同世界坐标系，可直接用于位置与朝向误差计算。目标内参对应原始 target 图片，`final_camera.intrinsics` 对应渲染后的观察图片。尚未读取到目标相机就出错时，`target_camera` 为 `null`。续跑旧批次时，会从各任务的 `task.json` 补齐旧格式结果中的目标参数，不重跑模型或渲染。

两个导航入口各自通过 `TOOL_CONFIG` 控制工具和动作。`enable_observe`、`enable_actions`、`enable_reset` 分别控制观察、动作和重置。`enable_move_forward/backward/left/right/up/down` 分别控制六种平移，`enable_turn_left/right/up/down` 分别控制四种转向。当前允许前进和四种转向，`enable_top_down` 默认关闭，`enable_finish_task` 默认开启。被禁用的工具和动作会从模型的工具 schema 移除。

可选工具 `camera_reset()` 无参数，通过 `enable_reset` 控制，两个导航入口默认开启。它恢复本次任务起始视角的完整位姿，并新增一条 `command="reset"` 的第一视角观察。俯视图在重置位置断开轨迹。若重置后的渲染失败，相机恢复重置前的位姿。

可选工具 `camera_top_down()` 返回最新俯视图，显示起点、历史轨迹、当前位置及朝向，以及已配置的目标位置和朝向。它不移动相机、不增加轨迹记录；尚未取得任何观察时需先取得观察。两个入口的 `TOOL_CONFIG['enable_top_down']` 当前均为 `False`，设为 `True` 即可注册该工具；关闭后不出现在模型的工具列表中。普通观察和动作仍只返回第一视角，俯视图仅在模型主动调用此工具时提供。返回本步固定保存的图片，后续动作不会覆盖历史消息里的地图。

- `move_forward` / `move_backward`：沿当前水平前进方向前进或后退。初始方向来自配置初始帧视线在地面上的投影。
- `move_left` / `move_right`：相对于当前水平前进方向向左或向右平移，不转头。四种平移均保持相对场景向上轴的高度、镜头姿态和水平朝向；左右转头后，四种移动方向随之改变。
- `move_up` / `move_down`：沿场景 `up` 或其反方向垂直升降，保持镜头姿态和水平朝向，不跟随镜头俯仰或侧倾。
- `turn_left` / `turn_right`：绕场景向上轴旋转，同时更新水平前进方向和镜头朝向，保持位置和俯仰。
- `turn_up` / `turn_down`：只调整镜头俯仰，保持位置和水平前进方向；俯仰限制在 -90° 至 90°。
- `magnitude`：六种平移距离单位为米（一 scene unit 为一米），转角单位为度；省略时平移使用 `move_step`（默认 0.3 米），转动使用 `look_step`（默认 15 度）。

低头和抬头不会改变任何平移的方向；水平平移保持高度，只有 `move_up/down` 改变高度。镜头垂直朝上或朝下时仍保留已有水平前进方向。若第一帧本身垂直朝上或朝下，则根据其相机右轴确定初始水平前进方向。初始镜头位姿不自动调平。环境默认启用场景外边界空气墙，不检测家具和内部障碍物。观察与动作都由模型按需调用，不提供通用读图、规划、状态或 undo 工具。

## 会话输出

每条导航任务保存 `conversation.json`、观察 PNG、对应相机元数据 JSON 和 Blender 的 `render.log`。动作观察及配套文件使用 `0002_actions.png`、`0002_actions.json` 和 `0002_actions_top_down.png` 这样的文件名，普通观察使用 `0001_observe.png`。`top_down.png` 随轨迹更新。

导航输出保存在 `outputs/nav_<场景名>_<模型名>_<时间戳>/`，额外保存 `initial_view.jpg`、`target_view.jpg`（保留原图片扩展名）和 `task.json`。参考图直接复制原文件，`task.json` 保存对应相机记录供本地检查；目标相机矩阵不作为文本发送给模型；启用俯视图工具后，模型可以通过地图标记看到目标位置和朝向。

本地俯视图用蓝色渐变绘制历史轨迹，红色 X 和红色箭头表示当前位置及前进方向，绿色圆点表示起点。导航任务额外显示橙色目标星标及目标镜头视线在地面上的投影箭头；视线垂直地面时只显示位置。显示范围包含目标标记，当前位置和朝向绘制在最上层。

新会话的 `conversation.json` 在 `image_url.url` 中保存本地图片绝对路径。后端仅在发送请求时读取图片并转换为 Base64 data URL，保留聊天记录中的路径。导航参考图在清理较旧观察图片时始终保留。

`trajectory.json` 累计记录每次观察的位姿、离地高度和图像路径。动作观察的 `command` 为 `actions`，其中每项的 `magnitude` 是补全默认值后的幅度，`applied_magnitude` 是实际执行幅度。受阻时记录 `blocked=true`、英文 `reason` 和 `applied_magnitude=0`。这些逐项状态也会返回给模型。`action_positions` 记录列表执行前和每项动作结束后的位置。平移幅度以米为单位，转向幅度以度为单位。俯视图用红色箭头表示当前朝向，颜色条使用观察序号。

`SCENE_CONFIG` 的 `trajectory_resolution`、`trajectory_samples` 和 `trajectory_max_height` 分别控制俯视图背景的分辨率、采样数和地面以上的可见高度，用于裁掉天花板；`trajectory_dpi` 和 `trajectory_arrow_length` 控制图表输出 DPI 和朝向箭头长度。`up` 统一定义水平移动、左右转动和本地地图的向上方向；默认从场景估计，也可以手动覆盖，不改变初始相机位姿。每张相机元数据 JSON 中的 `top_down_frame` 保存投影坐标轴、原点、中心和范围。隐藏文件 `.top_down_background.png` 缓存背景，地图范围未变时不会重复渲染背景。

自动估计使用全部相机上方向的中位数作为竖直参考，并优先在点云高度较低的 20% 采样点中寻找地面平面；候选平面及最终拟合结果与参考方向的夹角均不超过 30°，同时检查相机和场景点是否位于其上方。若没有受足够点支持的平面，则保留多帧估计的竖直方向、近似地面高度，并在图中标注 `approximate floor`；相机方向本身缺乏稳定共识时直接报错，需手动配置 `up`。

`boundary_enforced=True` 默认启用移动限制。每次平移会逐格检查从当前位置到终点的完整线段，包含跨格拐角和沿网格线移动的情况；任一部分离开内缩区域就拒绝整步，不会跨越外部凹口后跳回场景内，也不会自动缩短动作或移动起点。转向和观察始终可用。若起点本身在内缩范围外，六种平移都会受阻，需检查边界参数或初始视点。

`SCENE_CONFIG` 的 `min_camera_height=0.15` 和 `max_camera_height=2.5` 限制相机中心距估计地面的高度，单位为米，必须有限且满足 `0 <= min < max`。启用 `boundary_enforced` 时，六种平移的整条路径都必须处于该高度区间内；垂直升降同时检查当前位置是否在水平允许区域。越界拒绝整步，不截短幅度，继续保存受阻观察和轨迹。初始位姿不会被调整；若其高度在区间外，平移会受阻，需调整配置，观察和转向仍可用。每张相机元数据 JSON 的 `height_limits` 保存上下限、地面参考点、竖直轴和启用状态。这些是配置的高度界限，并非自动检测的天花板，不检查局部低顶或家具。俯视图中纯升降的位置投影重合，实际高度变化记录在轨迹中。

`boundary_preview=True` 控制本地俯视图是否显示边界，关闭显示不会关闭移动限制。黄色线表示场景外轮廓，绿色线表示按 `camera_radius` 向内收缩后的允许移动范围。边界使用完整点云中距地面 -0.1 米至 `trajectory_max_height` 的点进行投影，填满所有封闭的内部空洞，保留与外部连通的凹口和 L 形结构，并选取与初始位置连通的区域；若起点不在轮廓内，则选取最近区域并标注起点异常。家具和内部障碍物不会因此变成碰撞体。

两个入口顶部的 `boundary_cell_size=0.05` 控制网格精度，`boundary_close_radius=0.15` 控制小缺口修补半径，`camera_radius=0.15` 控制内缩距离。设 `boundary_enforced=False` 会关闭水平和高度移动限制，保留按配置显示的边界预览。每个任务的 `boundary.npz` 保存外轮廓掩码、内缩掩码、坐标基、参数、起点标记和 `boundary_enforced` 状态，并用 `outer_only=True` 标明只使用外边界。

导航 agent 和轨迹绘图由普通 Python 运行，渲染端使用 Blender 自带的 `bpy` 和 NumPy。

## 俯视目标兄弟任务

`generate_benchmark/generate_benchmark.py` 为每组选中的 initial → target 自动生成两个任务变体，并写入同一个 JSON，
不再需要单独运行额外脚本。每个场景最多 6 对，即最多 12 条任务记录；配额和去重仍以配对为单位。
第一视角任务使用原 ID，兄弟任务的 `id` 添加 `_top_down`，两者共享 `pair_id`，用 `goal_type` 区分。
原始 `initial_view`、`target_view` 和参考路线继续保留。
俯视任务另外保存 `goal_image`、`direction_metric="horizontal_heading"` 和 `scene_up`；
第一视角任务保存 `direction_metric="forward_angle"`。`initial_view` 和 `target_view` 相对于场景目录；
`goal_image` 相对于 `DATA_ROOT`，例如 `top_down_goals/scannetpp/<scene>/<配对ID>.png`，
两个导航入口通过 `DATA_ROOT / goal_image` 读取；`preview` 相对于 benchmark JSON 所在目录。

图片保存到 `GOAL_IMAGE_DIR/<source>/<scene>/<配对ID>.png`，默认目录为 `/data4/haibo/data/3D_Env/top_down_goals/`。
分辨率、DPI、箭头长度和颜色由顶部 `GOAL_IMAGE_RESOLUTION`、`GOAL_DPI`、`GOAL_ARROW_LENGTH`、
`GOAL_START_COLOR`、`GOAL_TARGET_COLOR` 控制。生成 benchmark 时会画出起点和终点。现有 train/test 目标图由 `backup/generate_top_down_views.py` 刷新为 960×960 的铺满版式，橙色星标和箭头表示目标位置与水平朝向，英文图例置于左上角。该脚本读取两个完整 benchmark，并写入同一个 `top_down_goals/` 目录。
每个场景只渲染一次俯视背景，所有配对复用该背景叠加标记。

`PREVIEW_DIR/index.md` 同时链接第一视角配对预览和俯视目标图。报告中的 `goal_variants` 区分配对数、
任务总数和两种类型数量；每场景统计同时记录 `pairs`、`tasks`、`goal_types`。
重新生成时清理当前场景多余的配对预览和目标 PNG；生成失败或没有有效配对的场景也会清理其旧图。

两个导航入口都在顶部独立配置一个参数，无需切换 benchmark 文件：

```python
GOAL_MODE = 'first_person'  # 'first_person', 'top_down', or 'both'.
```

`main_nav_batch.py` 运行所选类型的全部任务。`both` 按每对先 first-person、后 top-down 的顺序提交任务和汇总结果。
`main_nav.py` 随机选择一个配对；`both` 连续运行该配对的两个版本。
每次都新建 Agent、Blender 环境和输出目录，恢复同一 initial pose，聊天和执行轨迹不共享。
单任务入口在 `both` 下即使第一个版本运行报错也会继续第二个版本，用户中断仍立即停止。
批量输出目录包含 `GOAL_MODE`，`run.json` 记录所选模式，`benchmark.json` 只保存实际选中的任务。
`summary.json` 保留总体统计，同时用 `by_goal_type` 分别统计两种任务，续跑会核对模式和任务清单。

两个入口根据每条任务的 `goal_type` 选择目标图片，并从顶部 `GOAL_PROMPTS` 只拼入对应提示。
旧任务缺少 `goal_type` 时按 `first_person` 处理；选择 `both` 时要求每组兄弟齐全且起终点一致。
模型仍只接收 initial 和 goal 两张参考图：first-person 任务发送原目标帧，top-down 任务发送地图。
本地额外保留 `target_view.*` 作 GT，地图另存为 `goal_image.png`，目标相机始终从原始 `target_view` 查找。
`task.json` 保存实际英文 prompt，结果保存 `goal_type`、`pair_id`、`direction_metric`，俯视任务还保存 `scene_up`。
后续客观评分应按 `direction_metric` 选择完整 forward 夹角或水平朝向夹角；summary 仍统计模型自报结果。

本地示例取自 `benchmark_test.json` 的 `scene0355_00_0003`，展示配对的目标图、2.1 米俯视参考路线和沿途 8 张第一视角视频帧。[查看 JPG](outputs/analysis/benchmark_goal_types_and_route_scene0355_00_0003.jpg)

## 导航评估

下表使用 `sub_benchmark_test.json` 中同一组 120 对起终点，每种目标类型包含 40 条 Near、40 条 Medium 和 40 条 Far。成功要求以 `finish_task` 结束，且最终三维位置误差 ≤ 0.5 m、方向误差 ≤ 30°。First-person 比较完整视线方向，Top-down 比较水平朝向。`Avg. Steps` 统计保存的 assistant 轮次，包含 `finish_task`。`Avg. Actions` 统计执行记录中的前进、平移和转向动作，批量列表逐项计数，包含受阻尝试。

| Model | Reasoning Effort | Goal Type | Overall Success | Near | Medium | Far | Avg. Position Error | Avg. Direction Error | Avg. Steps | Avg. Steps (Success) | Avg. Actions |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B (SFT) | Off | First-person | 40.00% (48/120) | 47.50% (19/40) | 35.00% (14/40) | 37.50% (15/40) | 0.92 m | 31.36° | 12.13 | 12.08 | 40.50 |
| Qwen3.5-9B (SFT) | Off | Top-down | 29.17% (35/120) | 37.50% (15/40) | 35.00% (14/40) | 15.00% (6/40) | 1.05 m | 44.98° | 8.88 | 8.23 | 27.50 |
| Qwen3.5-9B (RL-20) | Off | First-person | 50.83% (61/120) | 60.00% (24/40) | 42.50% (17/40) | 50.00% (20/40) | 0.76 m | 26.84° | 13.28 | 13.10 | 45.10 |
| Qwen3.5-9B (RL-20) | Off | Top-down | 46.67% (56/120) | 47.50% (19/40) | 50.00% (20/40) | 42.50% (17/40) | 0.62 m | 30.57° | 9.62 | 10.21 | 30.47 |
| Qwen3.5-9B (RL-60) | Off | First-person | 67.50% (81/120) | 62.50% (25/40) | 67.50% (27/40) | 72.50% (29/40) | 0.60 m | 22.58° | 15.90 | 13.85 | 55.77 |
| Qwen3.5-9B (RL-60) | Off | Top-down | 50.83% (61/120) | 57.50% (23/40) | 52.50% (21/40) | 42.50% (17/40) | 0.64 m | 34.20° | 9.43 | 9.39 | 29.70 |
| Qwen3.5-9B (RL-100) | Off | First-person | 71.67% (86/120) | 67.50% (27/40) | 72.50% (29/40) | 75.00% (30/40) | 0.59 m | 21.00° | 17.84 | 15.31 | 62.83 |
| Qwen3.5-9B (RL-100) | Off | Top-down | 58.33% (70/120) | 72.50% (29/40) | 60.00% (24/40) | 42.50% (17/40) | 0.61 m | 26.77° | 12.10 | 12.86 | 40.40 |
| Qwen3.5-9B (RL-140) | Off | First-person | 74.17% (89/120) | 75.00% (30/40) | 72.50% (29/40) | 75.00% (30/40) | 0.58 m | 17.89° | 18.29 | 16.02 | 65.23 |
| Qwen3.5-9B (RL-140) | Off | Top-down | 55.83% (67/120) | 65.00% (26/40) | 50.00% (20/40) | 52.50% (21/40) | 0.52 m | 26.44° | 9.73 | 9.55 | 30.90 |
| Qwen3.5-9B (RL-180) | Off | First-person | 70.00% (84/120) | 72.50% (29/40) | 70.00% (28/40) | 67.50% (27/40) | 0.58 m | 16.03° | 20.59 | 16.13 | 73.90 |
| Qwen3.5-9B (RL-180) | Off | Top-down | 59.17% (71/120) | 62.50% (25/40) | 57.50% (23/40) | 57.50% (23/40) | 0.51 m | 22.88° | 11.70 | 10.94 | 38.83 |
| Qwen3.5-9B (RL-220) | Off | First-person | 71.67% (86/120) | 67.50% (27/40) | 77.50% (31/40) | 70.00% (28/40) | 0.60 m | 18.45° | 15.06 | 12.08 | 51.83 |
| Qwen3.5-9B (RL-220) | Off | Top-down | 58.33% (70/120) | 62.50% (25/40) | 62.50% (25/40) | 50.00% (20/40) | 0.48 m | 22.78° | 10.08 | 9.56 | 32.33 |
| Qwen3.5-9B (RL-260) | Off | First-person | 71.67% (86/120) | 60.00% (24/40) | 75.00% (30/40) | 80.00% (32/40) | 0.59 m | 16.60° | 17.98 | 14.36 | 63.93 |
| Qwen3.5-9B (RL-260) | Off | Top-down | 60.00% (72/120) | 57.50% (23/40) | 67.50% (27/40) | 55.00% (22/40) | 0.49 m | 25.40° | 12.03 | 11.97 | 40.10 |
| Qwen3.5-9B (RL-300) | Off | First-person | 80.00% (96/120) | 75.00% (30/40) | 82.50% (33/40) | 82.50% (33/40) | 0.57 m | 16.61° | 17.88 | 14.98 | 63.30 |
| Qwen3.5-9B (RL-300) | Off | Top-down | 65.00% (78/120) | 62.50% (25/40) | 70.00% (28/40) | 62.50% (25/40) | 0.48 m | 23.15° | 12.08 | 11.59 | 40.33 |
| Qwen3.5-9B (RL-340) | Off | First-person | 76.67% (92/120) | 70.00% (28/40) | 80.00% (32/40) | 80.00% (32/40) | 0.53 m | 17.17° | 18.69 | 15.52 | 65.67 |
| Qwen3.5-9B (RL-340) | Off | Top-down | 66.67% (80/120) | 72.50% (29/40) | 67.50% (27/40) | 60.00% (24/40) | 0.46 m | 21.71° | 14.05 | 11.78 | 48.27 |
| Qwen3.5-9B (RL-380) | Off | First-person | 76.67% (92/120) | 80.00% (32/40) | 75.00% (30/40) | 75.00% (30/40) | 0.55 m | 15.54° | 18.14 | 14.54 | 64.13 |
| Qwen3.5-9B (RL-380) | Off | Top-down | 60.83% (73/120) | 60.00% (24/40) | 62.50% (25/40) | 60.00% (24/40) | 0.41 m | 22.05° | 15.39 | 13.90 | 53.67 |
| Qwen3.5-9B | Off | First-person | 2.50% (3/120) | 5.00% (2/40) | 2.50% (1/40) | 0.00% (0/40) | 1.87 m | 61.09° | 20.63 | 10.00 | 28.23 |
| Qwen3.5-9B | Off | Top-down | 0.00% (0/120) | 0.00% (0/40) | 0.00% (0/40) | 0.00% (0/40) | 1.99 m | 82.38° | 14.21 | — | 14.78 |
| Qwen3.5-9B | On | First-person | 0.83% (1/120) | 0.00% (0/40) | 2.50% (1/40) | 0.00% (0/40) | 2.12 m | 72.72° | 17.17 | 23.00 | 30.33 |
| Qwen3.5-9B | On | Top-down | 0.83% (1/120) | 2.50% (1/40) | 0.00% (0/40) | 0.00% (0/40) | 2.05 m | 87.94° | 11.03 | 4.00 | 14.30 |
| Qwen3.8-Flash-Next | Low | First-person | 9.17% (11/120) | 12.50% (5/40) | 12.50% (5/40) | 2.50% (1/40) | 1.42 m | 43.95° | 12.49 | 9.82 | 18.47 |
| Qwen3.8-Flash-Next | Low | Top-down | 2.50% (3/120) | 2.50% (1/40) | 5.00% (2/40) | 0.00% (0/40) | 1.56 m | 61.03° | 11.80 | 9.33 | 16.51 |
| Qwen3.8-Flash-Next | Medium | First-person | 17.50% (21/120) | 27.50% (11/40) | 15.00% (6/40) | 10.00% (4/40) | 1.36 m | 38.65° | 22.58 | 16.10 | 40.69 |
| Qwen3.8-Flash-Next | Medium | Top-down | 6.67% (8/120) | 7.50% (3/40) | 7.50% (3/40) | 5.00% (2/40) | 1.55 m | 57.47° | 20.24 | 22.75 | 34.76 |
| Qwen3.8-Flash-Next | XHigh | First-person | 17.50% (21/120) | 27.50% (11/40) | 17.50% (7/40) | 7.50% (3/40) | 1.38 m | 39.54° | 21.65 | 17.33 | 36.61 |
| Qwen3.8-Flash-Next | XHigh | Top-down | 4.17% (5/120) | 2.50% (1/40) | 10.00% (4/40) | 0.00% (0/40) | 1.37 m | 65.13° | 17.84 | 17.60 | 27.47 |
| GLM 5.3 Flash (OpenRouter) | Low | First-person | 17.50% (21/120) | 30.00% (12/40) | 17.50% (7/40) | 5.00% (2/40) | 1.44 m | 46.22° | 21.48 | 12.05 | 42.44 |
| GLM 5.3 Flash (OpenRouter) | Low | Top-down | 3.33% (4/120) | 2.50% (1/40) | 2.50% (1/40) | 5.00% (2/40) | 1.54 m | 70.40° | 19.28 | 17.00 | 33.87 |
| DeepSeek V4.1 Flash 1017 (OpenRouter) | Low | First-person | 12.50% (15/120) | 17.50% (7/40) | 15.00% (6/40) | 5.00% (2/40) | 1.42 m | 52.70° | 25.46 | 18.73 | 39.33 |
| DeepSeek V4.1 Flash 1017 (OpenRouter) | Low | Top-down | 5.00% (6/120) | 5.00% (2/40) | 10.00% (4/40) | 0.00% (0/40) | 1.21 m | 68.89° | 22.44 | 21.83 | 29.77 |
| Qwen3.8-27B | Low | First-person | 10.83% (13/120) | 22.50% (9/40) | 7.50% (3/40) | 2.50% (1/40) | 1.52 m | 49.38° | 19.62 | 14.92 | 25.27 |
| Qwen3.8-27B | Low | Top-down | 0.00% (0/120) | 0.00% (0/40) | 0.00% (0/40) | 0.00% (0/40) | 1.82 m | 88.47° | 23.54 | — | 29.75 |
| Qwen3.8-27B | Medium | First-person | 9.17% (11/120) | 15.00% (6/40) | 10.00% (4/40) | 2.50% (1/40) | 1.47 m | 48.85° | 22.83 | 16.27 | 27.98 |
| Qwen3.8-27B | Medium | Top-down | 3.33% (4/120) | 2.50% (1/40) | 2.50% (1/40) | 5.00% (2/40) | 1.74 m | 75.62° | 32.96 | 30.25 | 38.33 |
| Qwen3.8-27B | XHigh | First-person | 22.50% (27/120) | 27.50% (11/40) | 30.00% (12/40) | 10.00% (4/40) | 1.38 m | 40.19° | 21.58 | 15.07 | 34.46 |
| Qwen3.8-27B | XHigh | Top-down | 4.17% (5/120) | 5.00% (2/40) | 2.50% (1/40) | 5.00% (2/40) | 1.39 m | 69.03° | 17.60 | 9.80 | 24.48 |
| Muse-Glimmer-30B | Low (50 turns) | First-person | 6.67% (8/120) | 15.00% (6/40) | 2.50% (1/40) | 2.50% (1/40) | 1.70 m | 58.96° | 15.83 | 12.38 | 17.17 |
| Muse-Glimmer-30B | Low (50 turns) | Top-down | 2.50% (3/120) | 2.50% (1/40) | 2.50% (1/40) | 2.50% (1/40) | 1.75 m | 83.57° | 12.90 | 9.33 | 13.53 |
| Muse-Glimmer-30B | Medium | First-person | 11.67% (14/120) | 22.50% (9/40) | 7.50% (3/40) | 5.00% (2/40) | 1.66 m | 65.02° | 23.89 | 19.79 | 23.98 |
| Muse-Glimmer-30B | Medium | Top-down | 1.67% (2/120) | 2.50% (1/40) | 2.50% (1/40) | 0.00% (0/40) | 1.73 m | 80.12° | 20.15 | 23.00 | 20.38 |
| Muse-Glimmer-30B | XHigh | First-person | 3.33% (4/120) | 5.00% (2/40) | 2.50% (1/40) | 2.50% (1/40) | 1.77 m | 64.53° | 27.43 | 25.00 | 27.89 |
| Muse-Glimmer-30B | XHigh | Top-down | 1.67% (2/120) | 0.00% (0/40) | 5.00% (2/40) | 0.00% (0/40) | 1.82 m | 85.48° | 26.64 | 16.50 | 27.42 |
| Nemotron 3.5 Super VL | Medium | First-person | 5.83% (7/120) | 10.00% (4/40) | 0.00% (0/40) | 7.50% (3/40) | 1.83 m | 67.11° | 28.53 | 14.43 | 17.57 |
| Nemotron 3.5 Super VL | Medium | Top-down | 3.33% (4/120) | 2.50% (1/40) | 2.50% (1/40) | 5.00% (2/40) | 1.89 m | 86.68° | 32.89 | 22.00 | 14.35 |

12 月 22 日的 [RL-220 评测](outputs/rl/eval/v13-20261221-221711/checkpoint-220/results.json) 与 12 月 7 日的 SFT 基线使用相同的任务清单和评测设置。按最终位姿判定，First-person 多成功 38 条，Top-down 多成功 35 条。两批都成功 63 条，仅 RL 成功 93 条，仅 SFT 成功 20 条，两批都失败 64 条。RL 的 237 条自报成功中有 156 条达标，另有 3 条 First-person 任务达到 50 轮上限。复算时使用最终相机和目标相机，避免直接引用 `summary.json` 的自报成功率。

12 月 3–5 日的三组批次同时开放 `camera_action` 和 `camera_actions`。12 月 7 日的微调批次只开放统一后的 `camera_actions`，其中 2,040 次调用均包含 4 个动作。该批次以 `finish_task(success)` 结束全部 240 条任务，客观判定成功 83 条。批次记录保存服务名和地址，微调身份由用户确认，具体服务权重路径待核实。[Flash-Next 批次](outputs/nav_batch_qwen3.8-flash-next_both_20261203_191953_888092/) · [27B 批次](outputs/nav_batch_qwen3.8-27b_both_20261204_104246_920833/) · [12-05 9B 批次](outputs/nav_batch_qwen3.5-9b_both_20261205_122336_665012/) · [12-07 9B SFT 批次](outputs/nav_batch_qwen3.5-9b_both_20261207_102416_130021/)

12 月 15 日的 Qwen3.5-9B On 批次开启 thinking，使用统一后的 `camera_actions` 和 50 轮上限。240 条均有最终位姿。First-person 和 Top-down 各有 3 条触及 16,384 个输出 token 上限，均计入各组分母。[Qwen3.5-9B On 批次](outputs/nav_batch_qwen3.5-9b_both_20261215_134806_449950/)

Muse-Glimmer 和 Nemotron 使用同一份 benchmark 和统一后的 `camera_actions`。12 月 7 日的 Muse-Glimmer Low 批次上限为 50 轮，240 条任务均以 `finish_task` 结束。Nemotron 有 90 条达到 50 轮上限，另有 1 条 Top-down 任务触发输出 token 上限，均计入对应组的分母。[Muse-Glimmer Low 50 轮](outputs/nav_batch_muse-glimmer-30b_both_20261207_133323_139339/) · [Nemotron 批次](outputs/nav_batch_nemotron-3.5-super-vl_both_20261207_144337_898100/)

12 月 10 日的 Muse-Glimmer Medium 和 XHigh 批次使用同一份 benchmark、`camera_actions`、30 轮上限和 7 张图片预算。两批各有 240 条结果。达到轮数上限的任务在 Medium 批次为 First-person 37 条、Top-down 21 条，在 XHigh 批次为 First-person 75 条、Top-down 67 条，均计入对应组的分母。[Muse-Glimmer Medium 批次](outputs/nav_batch_muse-glimmer-30b_both_20261210_234536_800195/) · [Muse-Glimmer XHigh 批次](outputs/nav_batch_muse-glimmer-30b_both_20261210_140657_640937/)

12 月 7 日新增的 GLM 和 Flash-Next 批次均使用 `low` 推理档、30 轮上限和统一后的 `camera_actions`。此前的 Flash-Next 批次使用 `medium` 推理档、50 轮上限，并同时开放单动作和批量动作工具。GLM 有 6 条请求报错，First-person 2 条、Top-down 4 条，均计入各组分母。[GLM 批次](outputs/nav_batch_glm-5.3-flash-openrouter_both_20261207_171322_004588/) · [Flash-Next Low 批次](outputs/nav_batch_qwen3.8-flash-next_both_20261207_222739_592859/)

DeepSeek V4.1 Flash 1017 使用 OpenRouter 的 `low` 推理档和按价格排序的 provider 路由。17 条以错误终止，其中 First-person 4 条、Top-down 13 条，均计入对应组分母。15 条错误触及 16,384 个输出 token 的上限。12 月 8 日的 Flash-Next 使用 `xhigh` 推理档。两批均采用 30 轮上限和统一后的 `camera_actions`。[DeepSeek 批次](outputs/nav_batch_deepseek-v4.1-flash-openrouter_both_20261207_225407_827142/) · [Flash-Next XHigh 批次](outputs/nav_batch_qwen3.8-flash-next_both_20261208_124720_219254/)

12 月 9 日的 Qwen3.8-27B 使用 `low` 推理档、30 轮上限和统一后的 `camera_actions`。240 条均有结果，其中 First-person 43 条、Top-down 68 条达到轮数上限。此前的 `medium` 批次使用 50 轮上限，并同时开放单动作和批量动作工具。[27B Low 批次](outputs/nav_batch_qwen3.8-27b_both_20261209_093406_856913/) · [27B Medium 批次](outputs/nav_batch_qwen3.8-27b_both_20261204_104246_920833/)

12 月 9 日的 Qwen3.8-27B `xhigh` 与 `low` 批次都使用 30 轮上限和统一后的 `camera_actions`。XHigh 批次的两条 Top-down 任务因触及 16,384 个输出 token 上限而终止，计入 Top-down 分母。[27B XHigh 批次](outputs/nav_batch_qwen3.8-27b_both_20261209_093527_533852/)

历史批次和 First-person 对比表已归档。Terra 批量动作的历史 benchmark 共 120 条，其中 22 条遇到 API 限流，归档表按其余 98 条计算指标。[历史 First-person 表](outputs/performance_archive/pre_rerun_20261203/first_person_results.md)

历史 Qwen3.5-9B SFT 实验的 First-person 成功数为 `multi_step + render` 59/120、`single_step + render` 38/120、`multi_step + frame` 3/120。[历史 SFT 批次与明细](outputs/performance_archive/pre_rerun_20261203/first_person_results.md)

## Qwen3.5-9B 导航 SFT

### 轨迹数据

轨迹从 `benchmark_train.json` 中的第一视角 `reference_route` 和已记录相机位姿生成。两种生成器都保留起点和终点，目标抽取 5–10 个 waypoint。参考路线更短时保留所有点。训练用 JSON 都以 `camera_observe` 开始，以 `finish_task` 结束，并在 `route_actions` 中保存执行后的相机位姿。

| 轨迹 | 生成方式 | JSON |
|---|---|---|
| Multi-step | 随机选取中间 waypoint，按原视频顺序连接。每段用一组动作到达下一 waypoint 的地面位置，并匹配它的水平朝向和俯仰。沿途保持起始相机高度，沿用起始侧倾。 | `outputs/benchmark_train_traj_real_multi_step.json` |
| Single-step | 从参考路线按索引均匀采样。中间 waypoint 只约束地面位置，终点匹配目标视线。起始俯仰绝对值超过 30° 时先调平。后续前进至少 0.2 m 时，将 ≥120° 的水平转向均分成两步。前进 ≥1.6 m 时，均分成每步最多 1 m 的动作。 | `outputs/benchmark_train_traj_sim_single_step.json` |

清理后两份 JSON 各有 **22,437 条**轨迹，覆盖 **4,114 个**场景，起点和终点逐条对应。Near、Medium、Far 分别为 9,300、7,180、5,957 条。当前训练清单中的参考图和观测图路径均已核对。

Multi-step 清单用 `task_ids.top_down` 关联俯视任务，目标图路径保存在 `top_down.goal_image`，两个目标类型共用 `route_actions`。完整 multi-step 清单按场景拆为以下两份，同一场景只会分到其中一份。

| Split | Trajectories | Scenes | JSON |
|---|---:|---:|---|
| SFT | 17,839 | 3,291 | `outputs/benchmark_sft_train_traj_multi_step.json` |
| RL | 4,598 | 823 | `outputs/benchmark_rl_train_traj_multi_step.json` |

| 轨迹 | Step 总数 | 每条平均 Step | Step 最小–最大 | Action 总数 | 每条平均 Action | Action 最小–最大 |
|---|---:|---:|---:|---:|---:|---:|
| Multi-step | 187,939 | 8.38 | 3–11 | 572,260 | 25.51 | 4–36 |
| Single-step | 412,411 | 18.38 | 6–42 | 367,537 | 16.38 | 4–40 |

训练数据中的 Step 按 `route_actions` 里的工具调用计数，包含 `camera_observe` 和 `finish_task`。Action 指一次前进或转向，俯仰也计为转向。当前 multi-step 数据的每个 `camera_actions` 包含 4 个 action，共返回一张观测图。包含两张参考图后，每条对话平均有 9.38 张图片（multi-step）或 19.38 张图片（single-step）。同一个 case 的三种配置可见本地预览 `outputs/analysis/paired-navigation-trajectories.jpg`。

新生成的 single-step 轨迹用单项 `camera_actions` 列表记录每一步。SFT loader 和 Blender 回放在读取旧清单时会把 `camera_action` 转成单项列表，并继续使用原有步骤顺序、观测路径和渲染缓存。

### 生成与渲染

轨迹生成脚本的 `OUTPUT_JSON` 目前使用旧文件名 `benchmark_train_traj_frame.json` 和 `benchmark_train_traj.json`。准备新数据时，在对应脚本顶部设置 `BENCHMARK_JSON`、`DATA_ROOT` 和 `OUTPUT_JSON`，并将渲染脚本的 `TRAJECTORY_JSON` 指向生成的清单。生成器导出完整候选路线，当前训练清单是在渲染后筛除不完整轨迹，再按共同起终点对齐得到的。

```bash
python generate_benchmark/generate_train_trajectories_real_multi_step.py
python generate_benchmark/generate_train_trajectories_sim_single_step.py

OPENBLAS_NUM_THREADS=1 python generate_benchmark/render_train_trajectories_real_multi_step.py
OPENBLAS_NUM_THREADS=1 python generate_benchmark/render_train_trajectories_sim_single_step.py
```

渲染脚本用多个 Blender worker 回放动作、检查位姿并显示 `tqdm` 进度。`NUM_WORKERS` 和试跑上限 `MAX_TRAJECTORIES` 在脚本顶部设置。相同输入及渲染配置可重新运行，复用已成功且图片齐全的任务。脚本在完成或处理 `Ctrl+C` 时写出 `rendered.jsonl`，将成功轨迹的相对图片路径回写到输入 JSON。`SYNC_ONLY=True` 可利用已有结果同步图片路径。

### 启动训练

训练配置集中在 [sft/scripts/train.sh](sft/scripts/train.sh)。`data_root` 指向 `/data4/haibo/data/3D_Env`，两张参考图从其下的场景目录读取。按下表设置 `trajectory_type`、`observation_source`、`trajectory_json` 和 `observation_root`。表中 `$data_root` 代表上述目录，`trajectory_json` 在脚本中使用绝对路径。

| `trajectory_type` | `observation_source` | `trajectory_json`（`outputs/` 下） | `observation_root` | 观测字段 |
|---|---|---|---|---|
| `multi_step` | `render` | `benchmark_sft_train_traj_multi_step.json` | `$data_root/train_traj_real_multi_step_renders` | `render_img_path` |
| `multi_step` | `frame` | `benchmark_train_traj_real_multi_step.json` | `$data_root` | `frame_path` |
| `single_step` | `render` | `benchmark_train_traj_sim_single_step.json` | `$data_root/train_traj_sim_single_step_renders` | `image_path` |

[NavigationTrajectoryDataset](sft/dataset/navigation.py) 按配置自动选择观测字段，把一条轨迹组织成一段多模态对话。`goal_type` 支持 `first_person`、`top_down` 和 `mixed`。`mixed` 每次读取样本时以 `mix_ratio` 的概率使用第一视角目标，否则使用俯视地图，数据集长度保持为轨迹数量。俯视模式需要清单中的 `top_down.goal_image`。动作幅度在编码时保留一位小数。每个 assistant 工具调用使用 Qwen3.5 的空 `<think>` 前缀，loss 只覆盖工具调用到回合结束 token。训练没有单独的验证集，也没有推理时的步数和历史图片预算。Collator 默认在 49,152 tokens 截断，并同步调整图像输入。

从项目根目录启动训练。依赖见 [requirements.txt](requirements.txt)，`flash-attn` 需与训练环境中的 PyTorch 和 CUDA 匹配。

```bash
bash sft/scripts/train.sh
```

脚本当前使用 `multi_step + render + mixed`，`mix_ratio=0.5`。训练使用 2 张 GPU，每卡 batch size 1，梯度累积 8，每次完整更新处理 16 条轨迹。初始学习率配置为 `2e-5`，采用 3% warmup 和 cosine schedule，共训练 1 个 epoch。训练使用 BF16、FlashAttention 2、DeepSpeed ZeRO-3 和 gradient checkpointing，默认更新语言模型及 LM head，冻结视觉编码器和 merger。

[ZeRO-3 配置](sft/configs/zero3.json) 的 `gradient_clipping` 设为 `auto`，启动时读取 `--max_grad_norm 1`。W&B 每个 optimizer step 记录一次 loss 和裁剪前的 `grad_norm`，项目名为 `SpaceExp`。Checkpoint 每 50 步保存一次，保留最近一份，当前示例目录为 `outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5/`。再次启动同一配置时，训练入口会自动查找该目录下最近的 checkpoint。

下面的命令可检查样本的对话文本、图片路径、张量形状和监督标签。默认使用完整 multi-step 清单及 `render + mixed` 调试配置，可通过命令行指定其他清单或模式。

```bash
python sft/dataset/navigation.py --num-samples 1
```

## 多轮 GRPO

从 [Qwen3.5-9B SFT 导出权重](outputs/sft/Qwen3.5-9B-nav-multi_step-render-mixed-0.5/) 开始，用 [RL 清单](outputs/benchmark_rl_train_traj_multi_step.json) 中 823 个场景的 4,598 对起终点进行在线训练。[数据加载器](rl/prepare_data.py) 直接在内存中构建数据集。模型调用相机工具，Blender 在每批动作执行后返回一张第一视角图。

### 启动与续训

从项目根目录分别在两个终端运行。脚本会自动激活 `space_rl`，常用参数集中在各自脚本顶部。先启动 [rollout 服务](rl/scripts/rollout.sh)，待 `127.0.0.1:8010/health` 返回 `{"status":"ok"}` 后再启动 [训练](rl/scripts/train.sh)。

```bash
# Terminal 1
bash rl/scripts/rollout.sh
```

```bash
# Terminal 2
bash rl/scripts/train.sh
```

单独运行训练脚本默认从 SFT 新开一次训练。v13 从 v12 的 `checkpoint-160` 续训。若 v13 中断，在第二个终端用以下命令从 v13 恢复。`last-checkpoint` 指向该 run 最近一次保存的完整 checkpoint。恢复前确认路径和训练配置与目标实验一致。

```bash
bash rl/scripts/train.sh --resume_from_checkpoint outputs/rl/train/v13-20261221-221711/last-checkpoint
```

### 训练配置与日志

- GPU 0、1 用 BF16 和 `zero3_offload` 训练，冻结视觉编码器和对齐层。GPU 2 运行 `swift rollout`，显存利用率预算 0.75，vLLM 序列和活跃环境并发上限均为 16。每条轨迹最多 20 轮，上下文上限 65,536 tokens。
- 每轮采样 16 个 prompt，每个生成 8 条轨迹，共 128 条。每次更新使用 4 个 prompt 对应的 32 条轨迹。每卡微批次为 1，两卡梯度累积 16 次，每轮更新 4 次。一个 epoch 共 1,148 次更新。
- 恒定学习率 `1e-6`，温度 0.7，top-p 0.95，裁剪阈值 ε = 0.2，KL 系数 β = 0.005，`num_iterations=1`。KL 单独计入 loss，日志中的 reward 不扣 KL。
- 每次训练在 `outputs/rl/train/vN-时间戳/` 保存 `args.json`、`logging.jsonl` 和 `completions.jsonl`。W&B 项目默认为 `SpaceExp`。v12 和 v13 的 reward 每轮采样记录一次（step 1、5、9…），每个点是 128 条轨迹的均值。按采样轮统计时避免重复计入同一批轨迹。单条终点误差、格式标记和结束原因保存在 `outputs/rl/rollouts/<uuid>/result.json`。

### RL checkpoint 对比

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

同一组 240 条测试任务中，SFT 成功 83 条，RL-20 成功 117 条，RL-60 成功 142 条。RL-20 的 240 条轨迹均以 `finish_task` 结束，实际 SR 为 48.75%。前 20 步 Top-down 净增 21 条成功任务，First-person 净增 13 条。第 20 步到第 60 步的增长主要来自 First-person（净增 20 条）。

RL-60 到 RL-100 的整体 SR 从 59.17% 升至 65.00%，净增 14 条成功任务，其中 First-person 增加 5 条，Top-down 增加 9 条。RL-100 至 RL-220 的四个测试点整体 SR 在 64.58%–65.00% 之间。RL-100 到 RL-220 的整体 PE 从 0.600 m 降至 0.538 m，平均交互轮数从 14.97 降至 12.57。

RL-260、RL-300、RL-340 分别成功 158、174、172 条。相比 RL-220，RL-300 的 First-person 多成功 10 条，Top-down 多成功 8 条。RL-340 的整体 PE 和 DE 为 0.496 m 和 19.44°，平均交互轮数为 16.37。RL-300 和 RL-340 在 148 条任务上均成功，仅 RL-300 成功 26 条，仅 RL-340 成功 24 条。单次采样的总成功数只差 2 条。

RL-380 成功 165/240（68.75%），整体 PE 和 DE 降至 0.481 m 和 18.80°。与 RL-340 相比，First-person 均成功 92 条，Top-down 从 80 条降至 73 条。Top-down 的位置达标数从 91 降至 87，但位置超出 0.5 m 的任务平均 PE 从 1.062 m 降至 0.828 m。最终位置和朝向同时达标的 Top-down 任务有 74 条，其中 1 条达到轮数上限，未计入成功。分距离成功率、成功任务轮数和动作数见[导航评估](#导航评估)。

### RL 批量评测

在项目根目录运行 [eval.sh](rl/scripts/eval.sh)。脚本自动激活 `spatial_agent`，调用 `vllm` 环境中的服务程序，按 **420 → 460 → 500** 串行评测 v13，无需手动部署权重。

```bash
bash rl/scripts/eval.sh
```

- 输入为 `outputs/sub_benchmark_test.json`，每个 checkpoint 跑 240 条任务。使用 Qwen3.5-9B、thinking Off、温度 1.0、最多 50 轮、7 张会话图片和单任务并发。可先用 `bash rl/scripts/eval.sh --check` 检查输入、权重和服务。
- GPU 2 上的评测服务使用 8001 端口、显存预算 0.18、上下文 65,536、并发序列 1 和 eager 模式。训练 rollout 使用 8010。共享 GPU 时两者争用算力，启动前检查空闲显存。若 8001 已有服务，脚本退出并保留该服务。
- 结果保存到 `outputs/rl/eval/<训练目录>/checkpoint-<步数>/`。当前三个权重均来自 `v13-20261221-221711`，此前 20–380 的评测目录保留。每批 `run.json` 记录权重路径，`benchmark.json` 保存任务快照。由脚本启动的服务写入该批的 `vllm.log`。
- 按顺序检查权重。若轮到的步数尚未保存，脚本每 60 秒检查 v13 的 `last-checkpoint`，再核对训练步数和模型分片。等待期间不占用评测 GPU。若训练中断且未保存目标步，脚本会一直等待。若已越过该步且权重已被清理，脚本会报错。
- 中断后重新运行同一命令。脚本检查任务和设置，跳过完整无异常的批次，继续未完成任务并重试 `error`。连续 3 条任务报错或补跑后仍有错误会停止。正常的导航失败保留在分母中。

### Checkpoint 保存

每 20 步保存一次，保留最近 10 份。`save_only_model=false` 会保存模型、DeepSpeed 优化器状态、调度器及随机数状态，支持续训。v12 每份约 **118.46 GiB**，其中 BF16 模型权重约 17.53 GiB。10 份约 **1.16 TiB**，还需为写入新 checkpoint 和 rollout 图像预留空间。

2026-12-21 已核对 [v12 日志](outputs/rl/train/v12-20261220-134504/logging.jsonl)。前 7 次保存（step 20–140）平均额外耗时约 **112 秒**，范围 107–123 秒。估算方法和训练阶段统计见 [RL 交接记录](handoff.md#11-多轮-grpo)。

### 目标与奖励

混合目标训练中，`mix_ratio` 默认 0.5，表示选第一视角目标的概率。同组 rollout 共用一次目标选择，各自维护独立相机。只有有效调用 `finish_task` 且最终三维位置误差 ≤ 0.5 m、朝向误差 ≤ 30° 同时成立时才给分。任一项超出阈值时，两项奖励和总分均为 0。俯视目标按水平朝向评分。达到轮数上限或模型自行结束时，总分为 0。

[训练脚本](rl/scripts/train.sh) 默认设 `reward_mode=linear`。两项同时达标后，各分项按 `0.50 − 0.10 × 误差 / 达标阈值` 计分，总分为 0.8 至 1。`reward_mode=binary` 下两项同时达标后各得 0.5 分。两种模式均要求整条轨迹格式正确。用固定评测集对比位置达标率、朝向达标率和两项同时达标的成功率。

格式奖励按轨迹计算，`R_total = R_nav × float(format_ok)`。任一轮工具调用解析失败、输出多余正文、工具未知、参数非法或重复、`finish_task` 与其他调用混用，都会让整条轨迹的总分和两个分项归零。后续仍允许纠错。移动受阻、轮数用尽和长度截断本身不算格式错误。环境异常仍按失败批次处理。原始位姿和达标标记保留在 `result.json`。

trainer 要求 rollout 返回 `format_ok`。如果旧服务缺少该字段，需在新训练前重启服务。W&B 的 `train/rewards/FormatReward/mean` 是格式通过率。乘法已在 `NavigationReward` 内计算，`FormatReward` 只记录日志，权重为 0。

用 `conda activate space_rl` 进入 RL 环境。已安装 Python 3.12、PyTorch `2.11.0+cu130`、ms-swift `4.6.2`、vLLM `0.23.0` 和 DeepSpeed `0.19.7`，通过 `pip check` 和 H200 基础 CUDA 运算验证。环境位于 `/home/hw139426/workspace/miniconda3/envs/space_rl`，激活后缓存和临时文件写入 `/data4/tmp/space_rl/`。依赖版本见 [requirements-rl.txt](requirements-rl.txt)。

在 `space_rl` 环境中可用 `python -m rl.prepare_data --limit 1` 单独验证数据加载。

### SFT 测试集奖励基线

仅按位姿的 `linear` 公式（未检查历史轨迹格式），用 12 月 7 日 SFT 批次保存的最终位姿离线重算 240 条轨迹。平均总分为 **0.3126**，中位数为 **0**。First-person 平均 **0.3658**，Top-down 平均 **0.2594**。原批次上限为 50 轮，240 条轨迹均以 `finish_task` 结束，其中 7 条 First-person 轨迹在第 20 轮之后才结束。[SFT 批次结果](outputs/nav_batch_qwen3.5-9b_both_20261207_102416_130021/results.json)

| Total Reward | First-person (120) | Top-down (120) | Overall (240) |
|---|---:|---:|---:|
| 0 | 72 | 85 | 157 |
| [0.8, 0.9) | 16 | 20 | 36 |
| [0.9, 1.0] | 32 | 15 | 47 |

两项都达标的 83 条轨迹均得至少 0.8 分，平均 0.9039。零分轨迹中有 87 条只达标一项，其中 19 条只达标位置，68 条只达标朝向。

## vLLM 0.34.0 启动命令

### Qwen3.5-9B

以下示例使用本地权重、原生 262,144-token 上下文和单并发，假定推理独占一张 GPU。
vLLM 0.34.0 默认在 warmup 后按可用显存分配 KV cache。共享 GPU 时可加 `--gpu-memory-utilization 0.50` 为其他进程留显存。
测 SFT 模型时，将权重路径换成已导出的模型目录或包含完整权重的 checkpoint。
[vLLM 0.34.0 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.34.0#before-you-upgrade) · [Qwen3.5-9B 官方 recipe](https://recipes.vllm.ai/Qwen/Qwen3.5-9B)

```bash
CUDA_VISIBLE_DEVICES=2 \
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve /data4/haibo/weights/Qwen3.5-9B \
  --served-model-name qwen3.5-9b \
  --host 127.0.0.1 \
  --port 8001 \
  --tensor-parallel-size 1 \
  --max-model-len 262144 \
  --max-num-seqs 1 \
  --reasoning-parser qwen3 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image":100,"video":0}'
```

启动后，在 `main_nav.py` 或 `main_nav_batch.py` 中将
`MODEL = "qwen3.5-9b"`，并确认对应 `MODEL_GENERATION_CONFIGS[MODEL]['server_config']['base_url']`
与服务地址一致。Qwen3.5-9B 默认使用 `http://127.0.0.1:8001/v1`，其他本地模型仍使用 8000 端口。
模型通过注册字典自动选择 `VLLMBackend + QwenProtocol`。

Qwen3.5 的配置只传 `enable_thinking`；本地模板不读取 `reasoning_effort` 或
`preserve_thinking`，因此不填写这两个选项。旧 Qwen 模型仍按各自配置传递这些参数。
工具调用由框架解析原始 XML 文本，启动时不要添加 `--enable-auto-tool-choice` 或
`--tool-call-parser`，Qwen 客户端继续发送工具 schema 和 `tool_choice="none"`。

### Muse-Glimmer-30B

以下命令使用两张 H200 加载本地 BF16 权重，服务地址为 `http://127.0.0.1:8004/v1`。工具调用由 vLLM 的 `muse_glimmer` 解析器转换成标准 Chat Completions `tool_calls`，SpaceExp 的 Muse 协议将它们交给相机工具。[官方部署配方](https://recipes.vllm.ai/meta-models/Muse-Glimmer-30B?hardware=h200)

```bash
CUDA_VISIBLE_DEVICES=0,1 \
vllm serve /data4/haibo/weights/Muse-Glimmer-30B \
  --served-model-name muse-glimmer-30b \
  --host 127.0.0.1 \
  --port 8004 \
  --tensor-parallel-size 2 \
  --generation-config auto \
  --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":100,"video":0}' \
  --enable-auto-tool-choice \
  --tool-call-parser muse_glimmer \
  --reasoning-parser muse_glimmer
```

在 `main_nav.py` 或 `main_nav_batch.py` 选择 `MODEL = "muse-glimmer-30b"`。`reasoning_strength` 在各入口的模型配置中设置，可用 `low`、`medium`、`high` 和 `xhigh`。一次 `camera_actions` 可传入多项动作。导航入口的对话图片预算是 7 张，包含起点和目标图。服务端示例允许每个请求最多 100 张图片。

### Nemotron 3.5 Super VL NVFP4

以下命令在一张 H200 上加载本地 NVFP4 权重，服务地址为 `http://127.0.0.1:8006/v1`。vLLM 使用 `qwen3_coder` 返回结构化相机调用，使用 `nemotron_v3` 分离推理文本。[官方部署配方](https://recipes.vllm.ai/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)

```bash
CUDA_VISIBLE_DEVICES=1 \
vllm serve /data4/haibo/weights/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 \
  --served-model-name nemotron-3.5-super-vl \
  --host 127.0.0.1 \
  --port 8006 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --gpu-memory-utilization 0.95 \
  --max-model-len 114688 \
  --max-num-seqs 1 \
  --mamba-backend flashinfer \
  --mamba-ssm-cache-dtype float16 \
  --enable-mamba-cache-stochastic-rounding \
  --mamba-cache-philox-rounds 5 \
  --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":100,"video":0}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3
```

在 `main_nav.py` 或 `main_nav_batch.py` 选择 `MODEL = "nemotron-3.5-super-vl"`。模型配置使用官方视觉任务采样参数 `temperature=0.6` 和 `top_p=0.95`。默认开启 `enable_thinking`，可设 `medium_effort=True` 使用中等推理强度。[NVIDIA 模型卡](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4)

### Qwen3.8-Flash-Next-FP8

Uses the native 262,144-token context window without RoPE scaling overrides.

```bash
CUDA_VISIBLE_DEVICES=0,1 \
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve /data4/haibo/weights/Qwen3.8-Flash-Next-FP8 \
  --served-model-name qwen3.8-flash-next \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --engram-config '{"cpu_offload":true}' \
  --max-model-len 262144 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-flashinfer-autotune \
  --allowed-local-media-path /data4/haibo \
  --limit-mm-per-prompt '{"image":100,"video":100}'
```

### Qwen3.8-27B-FP8

Requires `transformers>=5.8.0`. Uses the native 262,144-token context window
without RoPE scaling overrides.

```bash
CUDA_VISIBLE_DEVICES=0,1 \
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve /data4/haibo/weights/Qwen3.8-27B-FP8 \
  --served-model-name qwen3.8-27b \
  --host 127.0.0.1 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len 262144 \
  --kv-cache-dtype fp8 \
  --reasoning-parser qwen3 \
  --mm-encoder-tp-mode data \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-flashinfer-autotune \
  --allowed-local-media-path /data4/haibo \
  --limit-mm-per-prompt '{"image":100,"video":100}'
```

### GLM-5.3-Flash

GLM 的启动配置基于 AgentHarness，默认端口为 8002。SpaceExp 在客户端解析原始工具调用文本。[AgentHarness/SERVING.md](../AgentHarness/SERVING.md)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve /data4/haibo/weights/GLM-5.3-Flash \
  --served-model-name glm-5.3-flash \
  --host 127.0.0.1 \
  --port 8002 \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --max-model-len 1048576 \
  --allowed-local-media-path /data4/haibo \
  --limit-mm-per-prompt '{"image":100,"video":100}' \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-flashinfer-autotune \
  --attention-backend FLASH_ATTN_MLA_SPARSE
```

### DeepSeek-V4.1-Flash

#### SpaceExp 图像导航服务

运行 `main_nav.py` 或 `main_nav_batch.py` 时使用这条 H200 TP4 命令。服务加载视觉编码器，接受起点图、目标图和第一视角观测图。当前 vLLM 0.34.0 的 DeepSeek V4.1 视觉实现支持图片输入，图像导航使用标准解码。SpaceExp 从原始 DSML 文本中解析工具调用。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
vllm serve /data4/haibo/weights/DeepSeek-V4.1-Flash-1017 \
  --served-model-name deepseek-v4.1-flash \
  --host 127.0.0.1 \
  --port 8003 \
  --tensor-parallel-size 4 \
  --tokenizer-mode deepseek_v41 \
  --engram-config '{"cpu_offload":true}' \
  --kv-cache-dtype fp8 \
  --max-model-len 1048576 \
  --max-num-seqs 16 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --disable-flashinfer-autotune \
  --mm-encoder-tp-mode data \
  --enable-expert-parallel \
  --enforce-eager \
  --allowed-local-media-path /data4/haibo \
  --limit-mm-per-prompt '{"image":100,"video":0}'
```

#### H200 纯文本服务

这条命令供纯文本客户端使用。`--language-model-only` 关闭视觉编码器。DSpark 每轮起草 5 个 token，工具调用和推理由服务端的 `deepseek_v41` 解析器处理。两条命令共用端口 8003，按用途选择一条。[H200 纯文本配方](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash?hardware=h200&features=tool_calling%2Creasoning%2Cspec_decoding%2Ctext_only)

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_ENGINE_READY_TIMEOUT_S=3600 \
VLLM_USE_RUST_FRONTEND=1 \
vllm serve /data4/haibo/weights/DeepSeek-V4.1-Flash-1017 \
  --served-model-name deepseek-v4.1-flash \
  --host 127.0.0.1 \
  --port 8003 \
  --tensor-parallel-size 4 \
  --tokenizer-mode deepseek_v41 \
  --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}' \
  --tool-call-parser deepseek_v41 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --language-model-only
```
