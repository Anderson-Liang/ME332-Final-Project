# ME332 Go2 迷宫导航与自主抓放

本项目用 ROS 2 Jazzy 和 Gazebo Harmonic 仿真四足 Go2，整合迷宫导航、机械臂抓放、楼梯通行、手势和中文语音交互。模块说明、环境基线、资源建议和复现边界见[项目总览](docs/PROJECT_OVERVIEW.md)。

## 课程展示

[课程展示讲稿](docs/课程展示讲稿.md) · [迷宫导航与抓放](video/基础任务.mp4) · [台阶越障](video/台阶越障.mp4) · [中文指令控制](video/语音控制.mp4) · [手势控制复现](docs/gesture-replay.md)

演示视频仅保留仿真和控制界面，均无音轨。平地录像展示早期可视化效果，当前版本默认叠加 [A* 墙距代价图](docs/rviz-costmap.png)，也可切换为[黑白占用栅格](docs/rviz-occupancy.png)。

本分支保留源代码、训练语料、模型、复现脚本和汇总图表。原始实验日志、桌面录屏及摄像头画面未随仓库发布。语音测试使用合成示例。原答辩中的技术问答整理为文字讲稿，配套的[语料审核表](data/speech_semantics/标准迷宫语料审核.xlsx)可单独下载。可按下方说明在本地生成新的验收记录。

## 新电脑快速开始

当前自动安装入口支持 Ubuntu 24.04 x86_64。克隆后先检查系统依赖、ROS 2、OpenCV/NumPy 等 Python 模块、性能资源和缺少的模型文件：

```bash
git clone --single-branch --branch course-showcase https://github.com/Anderson-Liang/ME332-final-project.git
cd ME332-final-project
python3 scripts/setup_environment.py --check-only
```

交互式安装会先显示配置档案和系统软件包清单。只有输入 `y` 确认后，才会使用 `sudo` 安装软件、下载锁定版本的项目依赖并编译工作区：

```bash
python3 scripts/setup_environment.py
```

选择 `core` 可准备基础 ROS 仿真，`perception` 会额外安装手势/语音 Python 依赖并下载对应模型，`rl` 会准备 RL 环境和权重，`full` 会准备全部环境和模型，包含约 2.74 GB 的 Qwen 量化权重。大文件下载会先展示来源、许可和散列校验信息，再等待确认。已有环境也可单独补齐模型，例如 `python3 scripts/setup_environment.py --models-only semantic`。项目使用的模型、数据集来源和许可说明见[项目总览](docs/PROJECT_OVERVIEW.md)、[语义模型训练数据说明](data/speech_semantics/README.md)和[环境复现与资产校验](repro/README.md)。

## 两张地图与两份 Qwen LoRA

项目先搭建了综合场景 Combined，在同一张地图里组合楼梯、迷宫和抓放任务，用于测试早期模型训练效果。后来有了标准迷宫，团队又以同一个 Qwen3.5-4B Q4_K_M 基座独立训练第二份 LoRA。当前标准迷宫语义功能使用第二份权重。

| 训练阶段 | 地图 | 数据集切分 | 对应权重 |
| --- | --- | --- | --- |
| Combined 综合场景 | [`src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf`](src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf) | [`speech_commands_combined_30000_review.tsv`](data/speech_semantics/speech_commands_combined_30000_review.tsv) 共 30,000 条，训练 26,966 条，验证 1,515 条，测试 1,519 条。切分和 SHA-256 清单在 [`qwen3_5_4b_combined_sft/`](data/speech_semantics/qwen3_5_4b_combined_sft/) | [`combined.lora.gguf`](repro/project-trained-assets/combined.lora.gguf) |
| Standard Maze 标准迷宫 | [`标准迷宫仿真/标准迷宫仿真.sdf`](标准迷宫仿真/标准迷宫仿真.sdf) | [`speech_commands_standard_maze_30000.jsonl`](data/speech_semantics/speech_commands_standard_maze_30000.jsonl) 共 30,000 条，训练 27,000 条，验证 1,500 条，测试 1,500 条。切分和 SHA-256 清单在 [`qwen3_5_4b_standard_maze_sft/`](data/speech_semantics/qwen3_5_4b_standard_maze_sft/) | [`maze.lora.gguf`](repro/project-trained-assets/maze.lora.gguf) |

两套中文语料都是按本项目地图和动作协议制作的数据，没有下载外部公开语料。训练数据、切分、地图和两份项目 LoRA 都随 Git 提交。Combined 切分可以用仓库脚本按已记录散列重新生成。Standard Maze 的原始切分已完整保存在 Git，当前生成器生成的是新版本，普通复刻应直接使用已提交文件。运行 `python3 scripts/setup_environment.py --models-only semantic` 会在你确认后下载 Qwen 基座模型和运行时，并恢复两份 LoRA。手势训练还使用公开的 [RGB-NHG 自然手势视频数据集](https://data.mendeley.com/datasets/n66hhk695h/2)，页面标注 CC BY 4.0，原始视频未放入仓库。来源、许可、数据校验和模型复现方法见[语义模型训练数据说明](data/speech_semantics/README.md)。

复刻说明里记录了一个地图版本差异。Standard Maze 训练 manifest 保存的地图散列是 `73fc4673…`，当前仓库同路径地图的散列是 `a5c1704c…`，原训练时的地图快照未出现在当前 Git 历史中。训练语料、切分和对应权重已提交，当前地图文件也已提交。Combined 地图清单中的旧文件名已对应到仓库现有文件，散列一致。

## 课程 V2 验收

本机使用 Ubuntu 24.04、ROS 2 Jazzy 和 Gazebo Harmonic。平地展示依次运行 [TA 标准迷宫](标准迷宫仿真/标准迷宫仿真.sdf)和[岔路回溯迷宫](src/me332_nav/worlds/me332_backtrack.sdf)，加分项使用[标准台阶迷宫](标准迷宫台阶仿真/标准迷宫台阶仿真.sdf)。[地图与模型检查](repro/SCENES_AND_LOCAL_MODELS.md)列出了版本和依赖。

在已配置的项目根目录打开 Bash。以下命令逐条独立运行，上一项退出后再启动下一项。迷宫任务从全景开始，运行中可随时用鼠标调整视角。实时手势展示使用独立的开阔平地。

```bash
source scripts/use_workspace.bash
python3 scripts/course_acceptance.py flat --gui
python3 scripts/course_acceptance.py stairs --gui
python3 scripts/course_acceptance.py gesture --gui
python3 scripts/course_acceptance.py console --gui
```

| 入口 | 展示内容 | 验收依据 |
| --- | --- | --- |
| flat | 两张平地地图，逐张抓放红球、激光建图、A* 探索和紫圈停靠 | 两图都核对抓放、路线和终点误差，第二图另查走入死路、掉头和返回岔口 |
| stairs | 沿已知路线空载上三级、走过顶部平台、下三级再到终点 | 核对足端接触、受力、全程越阶由 RL 控制和对侧落地 |
| gesture | 实时摄像头识别手势，驱动前进、后退、蹲下、站起 | 对照预览中的识别结果和 Gazebo 中的机器人动作，自动验收另行运行 |
| console | 原生桌面窗口输入整句，经本机 Qwen 解析后确认执行 | 用[语义窗口指南](docs/semantic-sim.md)核对选物、跨阶和释放 |

`flat --gui` 先打开标准迷宫的 Gazebo 和 RViz。第一张图通过验收且两个窗口关闭后，程序自动为第二张图重新启动仿真、机器狗和 RViz。两张图都从青色凸起圆盘出发，停在紫色凸起圆盘上。第二张图中，注意观察机器狗在岔口选中较长支路、遇到死路后掉头、返回原岔口的过程。

只演示其中一张图，可在 `flat --gui` 后加 `--map standard` 或 `--map backtrack`。无窗口的 `flat` 和全套 `all` 保留原标准迷宫验收范围。用 `flat --map both` 可无窗口连跑两图。运行后用 `python3 scripts/check_course_run.py <本次输出目录> --case flat` 复核本次选择的全部平地地图。

RViz 以 Go2 为中心，直接显示 `/map` 占用栅格。点击窗口左边缘的小箭头展开 **Displays**，取消勾选 **Wall costmap** 就能单独看黑白底图。默认叠加的洋红色表示障碍物，青色表示常规 A* 规划避开的 30 cm 墙边区域，红到蓝的渐变表示随距离降低的贴墙代价。蓝色点是 Go2 前置 L1 雷达的三维点云，绿色点是用于建图的水平投影，细线每隔 10 个角度格显示一条有效射线，橙线是当前路线。去掉 `--gui` 后，雷达、相机和导航照常运行。

平地导航从空白栅格开始，将 Go2 下巴位置的 `L1_lidar` 点云 `/scan/points` 结合 `/odom` 姿态校正，生成 `/scan` 并在线建图。抓放后，机器狗沿已观测路线退回起点，转身扫描前置雷达看不到的方向。相机负责定位红球和紫圈。规划器按标准迷宫的正交通道和 1.2 m 格距选择探索点，A* 在已观测的可通行区域内规划。墙体布局、终点坐标和路线都不从 SDF 传给导航器。Gazebo 加载完整场景，验收程序在运行后独立核对轨迹。[传感器与规划说明](src/me332_nav/README.md)

机载 RGB 相机固定在 Go2 的 `front_camera` 连杆上，水平朝前，水平视场约 120°。图像话题 `/maze/camera` 输出 1280×720、15 Hz 的画面，`/maze/camera_info` 发布对应内参。[安装位置与投影说明](src/me332_nav/README.md#go2-前置相机)

`flat` 和 `stairs` 都在最后一段用机载相机识别终点紫盘。最近 0.6 秒内有两帧识别结果与里程计距离相符，且机身距圆心不超过 50 cm 时，CHAMP 抬腿高度切到 5 cm。进入圆心 10 cm 范围或退到 65 cm 以外后，恢复 3 cm 常规步高。没有视觉确认时保持常规步高。机载相机不控制 Gazebo 窗口视角。

| 任务 | 常规步高 → 紫盘 → 恢复 | 在验收目录中搜索 `Applied runtime gait.swing_height` |
| --- | --- | --- |
| `flat` 两张平地图 | 3 → 5 → 3 cm | `flat/launch.log` 和 `backtrack/launch.log` |
| `stairs` | 3 → 5 → 3 cm | `stairs/scene/launch.log` |

要对比固定步高，可在 `ros2 launch me332_project standard_flat.launch.py gui:=true` 或 `ros2 launch me332_project standard_maze_demo.launch.py gui:=true` 后加 `goal_high_step:=false`。

`stairs`、Qwen 窗口 `console` 和自动搬运验收 `semantic` 共用 **CHAMP → RL → CHAMP** 的控制顺序。平地使用 CHAMP 对角小跑，支撑期 0.14 秒，常规抬腿高度 3 cm，前进速度上限 0.50 m/s，转向角速度上限 1.80 rad/s。经过物体旁的窄道和取放前对位时仍使用低速闭环控制。

机器人在首阶前确认四脚稳定承重，交给 RL 后用 1.2 秒仿真时间平滑过渡。上阶、顶部平台和下阶连续使用 RL。四脚越过最后一级并在对侧平地站稳后才切回 CHAMP。空载和搬运自动验收都对照控制器回读与足端接触时间，检查从首阶接触到四脚落地期间没有控制权切换。

自动验收直接提交中文文本，跳过麦克风与 ASR。机械臂按 Gazebo 物体位姿定位，接触或物理抬升验证后使用保持约束。标准场景关闭机身平衡辅助。

### 现场手势展示

`python3 scripts/course_acceptance.py gesture --gui` 使用实时摄像头 `/dev/video0`。指定其他设备可加 `--camera 2` 等选项。虚拟机接入 USB 摄像头后，可用 `ls /dev/video*` 核对编号。若设备缺失或打不开，手势窗口仍会与 Gazebo 一起启动，预览区域保持黑屏并提示摄像头不可用，不会自动播放录像。接入摄像头后重新运行即可使用模型进行实时识别。

Go2 从[手势展示平地](src/me332_nav/worlds/me332_gesture_plane.sdf)的原点开始，朝向 +X。地面为单一水平面，没有围墙、台阶、起点圆盘或其他障碍物。Gazebo 打开时对准起点，之后由你用鼠标调整视角，镜头不会自动跟随或复位。

在预览窗口按 `1` 选左手或 `2` 选右手，等预览显示「Go2 已就绪」后再做动作。按 `Q` 或 `Esc` 关闭预览和仿真。

| 持续手势 | 实时动作 | 停手后 |
|---|---|---|
| 招手 | 前进，巡航速度 0.18 米/秒 | 停止行走 |
| 挥手 | 后退，巡航速度 0.18 米/秒 | 停止行走 |
| 压手 | 逐渐下蹲，降至最低点自动停止 | 保持当前高度 |
| 抬手 | 逐渐抬升，升至站立高度自动停止 | 保持当前高度 |

行走没有固定距离。从蹲姿开始行走时，持续招手或挥手会先升到站立高度，站稳后迈步。升降沿用 CHAMP 的 4.5 厘米行程和每秒 6 厘米的速度，按仿真时间计算。

识别需要连续两次确认。保持手静止约 0.30 秒后，识别端在下次采样时停止续发。跟踪丢失、切换控制手、预测变成背景或关闭窗口会主动发出停止请求。若摄像头卡住或预览进程异常退出，控制端在 0.40 秒未收到新指令后，于下一次 50 毫秒控制周期内归零。实际停稳还需要步态收脚时间。

现场展示不计入自动验收。需要复现录像验收时运行 `python3 scripts/course_acceptance.py gesture --gui --replay`。录像验收、无窗口的 `gesture` 和全套 `all` 仍在原来的标准迷宫中使用留出右手录像，按原有 0.24 米目标检查位移、姿态及语义控制期间的手势拒绝。

### 全套自动验收

```bash
source scripts/use_workspace.bash
run="evidence/course-$(date +%Y%m%d-%H%M%S)"
python3 scripts/course_acceptance.py all --output "$run" && python3 scripts/check_course_run.py "$run"
```

全套含平地、空载台阶、手势、20 条中文解析和六次独立携物越阶。每次从起点重启，目标分别为起点三球及东侧红球、绿圆柱、蓝方块。只测一个目标可运行 `python3 scripts/course_acceptance.py semantic --target target_blue_cube --gui`。去掉 `--gui` 可无窗口运行。输出目录须为新目录。保留完整目录便可离线复核，单项复核在检查命令后加 `--case flat` 等。完整运行耗时受仿真速度影响，现场可按项展示。

下方独立调试场景保留作历史对照。

## 在 Ubuntu 编译

已安装 ROS 2 Jazzy Desktop 和 `ros-jazzy-ros-gz` 时，从工作区根目录运行下列命令。新虚拟机可先按 [ROS 2 Jazzy 安装说明](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) 配置官方软件源。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential python3-colcon-common-extensions python3-rosdep \
  libeigen3-dev ros-jazzy-gz-ros2-control ros-jazzy-imu-sensor-broadcaster \
  ros-jazzy-ros2-controllers ros-jazzy-position-controllers ros-jazzy-backward-ros
bash scripts/build_ubuntu.sh
```

脚本从固定提交下载 Go2 描述及腿部控制器，应用本项目的仿真补丁，再依 ROS 包顺序编译。机械臂的几何、质量参数、逆运动学、运动时序及仿真夹持确认代码全部在 `src/me332_arm` 中。

## 早期独立迷宫调试

普通地面移动、转向、导航和站蹲使用 CHAMP 逐足步态。下方独立楼梯和长台阶语音搬运场景在顶部平台使用 CHAMP。标准迷宫的 `stairs`、`console` 和 `semantic` 在顶部保持 RL。每次交接要求控制器互斥切换并回读确认，失败时停止运动。独立平地步态采用通过四向复测的配置 `1cc7895`，站稳后才放行速度指令。[平地步态参数与复测入口](evidence/local-reproduction/go2-controller-comparison/champ/README.md)

```bash
source scripts/use_workspace.bash
ros2 launch me332_project demo.launch.py
```

默认以无图形界面运行，适合当前虚拟机。使用 `gui:=true` 可打开 Gazebo。需要先启动场景再手动触发整条任务时，使用 `autostart:=false`，在另一终端配置同一 ROS 环境后调用 `/me332/run`。

```bash
ros2 service call /me332/run std_srvs/srv/Trigger '{}'
ros2 topic echo /me332/mission_status --qos-durability transient_local
```

任务用 Gazebo 的世界对齐里程计从起点导航到取物位，抓取红色方块并放到停靠点附近的预定地面位置。导航成功后才发送抓取请求。Gazebo 双指同时接触目标且满足夹持几何条件后，插件允许两刚体建立固定约束。抓取服务检查抬升高度，放置服务检查约束已释放且方块落地。默认演示使用 Gazebo 横滚和俯仰力矩辅助，上限 35 N·m，前进由四足步态与地面接触产生。可用 `balance_assist:=false` 调试原始步态。

标准迷宫的绿色圆柱 `target_green_cyl` 使用专用水平侧抓流程。夹爪在目标侧前方降到圆柱中心高度，再水平前伸到越过中心 6 mm 的位置闭合，并补偿底盘倾斜以保持工具轴水平。圆柱先依靠夹爪接触和摩擦抬升 140 mm，实测至少抬升 80 mm 且连续保持 2.2 秒后，才申请搬运固定约束。这个目标无需双指同时接触，但建立约束仍要求圆柱位于夹爪之间、中心离地至少 125 mm、工具轴近水平且至少一侧夹爪接触。其他目标保持原有抓取流程。

| 接口 | 用途 |
| --- | --- |
| `/cmd_vel`、`/odom` | Go2 体坐标运动命令、Gazebo 世界坐标对齐里程计 |
| `/me332/navigate`、`/me332/navigation_status` | 请求 A* 路线并观测导航结果 |
| `/me332/pick`、`/me332/place` | 抓取和放置，服务响应包含实测结果 |
| `/me332/arm_status`、`/me332/mission_status` | 机械臂动作阶段和整条任务结果 |

可在手动启动任务前开一个独立终端运行下列观察命令。记录包括实际收听到的 ROS 状态、里程计样本数和移动距离。

```bash
source scripts/use_workspace.bash
python3 scripts/observe_mission.py evidence/run.json
```

本次 Ubuntu 虚拟机两次默认路线端到端验收均为 `succeeded`。首次运行中，红块中心抬至 0.165 m，释放后落点为 (2.069, 1.105, 0.025) m。随后五航点长路线也通过了端到端验收，35.8 仿真秒到达取物位 (2.563, 2.597) m，红块释放后落点为 (2.963, 2.865, 0.025) m。使用 `record_dir:=路径` 保存 Gazebo 原生状态，运行结束后可用 `gz sim --playback 路径` 打开并点击播放。默认路线的原生回放见 演示视频（本地记录）。

## Go2 自主过台阶

标准迷宫隔离楼梯已接入项目的正式启动入口。在工程根目录运行下列命令，Go2 以 CHAMP 从地面接近楼梯，切换到 RL 上阶，在顶部平台切回 CHAMP，随后切换到 RL 下阶，最后在对侧地面切回 CHAMP 停稳。楼梯跨越默认启用 RL 后足落地补偿。

```bash
source scripts/use_workspace.bash
ros2 launch me332_project stairs.launch.py stair_course:=isolated_east
```

换成 `stair_course:=isolated_west` 可从另一侧正向走。加入 `rl_landing_fade:=0.0` 可关闭楼梯阶段的落地补偿，加入 `gui:=true` 可在 Gazebo 观看。不传 `stair_course` 时仍运行原长踏面场景，控制器选择规则相同。见[正式入口验收与复现说明](docs/rl-straight.md)。

隔离楼梯推荐使用[平滑控制与六趟对照录像](docs/rl-flow.md)。在已配置的工程根目录加载工作区后，可运行 `python3 scripts/rl/isolated.py "$(mktemp -d)" --smooth --trace --repeat 1` 双向试走。

在平台保持机头朝向并倒退下原来的三级，运行 `python3 scripts/rl/isolated.py "$(mktemp -d)" --smooth --back-down --trace --repeat 1`。详见[倒退下阶的补偿、换向位置与对照录像](docs/rl-back-down.md)。

标准迷宫的短踏面楼梯使用[隔离场景空载双向测试](docs/rl-standard.md)，内含启动命令、失败对照和原生回放。可选的 [Go2 RL Lab 安装、训练与部署](docs/go2-rl-stairs.md) 记录独立的 RL 策略实验。实验脚本可为对照测试显式运行 RL，项目展示入口仍遵循平地和普通移动使用 CHAMP、上下阶时使用 RL 的规则。下文介绍原有长踏面场景。

独立场景有上下各 3 级、每级高 0.10 m、普通踏步深 0.72 m、顶部平台深 0.85 m。第一阶前有红、绿、蓝三色方块。Go2 逐足计算摆动轨迹，使用实际关节反馈和足端接触力确认落脚，仿真里程计依次核验六次高度变化和远侧停稳。

较低踏面上的跨级重心转移默认使用计划的侧向位置。是否开始摆腿由实测侧向位置、速度、支撑足受力和小腿净空共同判定。

台阶模式默认使用 Gazebo 横滚和俯仰力矩辅助，并使用上限 18 N·m 的偏航力矩保持沿台阶的 +x 方向。机身平移和升降由腿部驱动与接触产生。`stair_heading_assist:=false` 可单独关闭台阶航向辅助，`balance_assist:=false` 可关闭所有机身力矩辅助。

试验配置可使用 `stair_lateral_damping:=true`，为 Gazebo 的世界坐标 Y 轴施加速度阻尼，系数为 110 N/(m/s)，力上限为 55 N。`stair_longitudinal_damping:=true` 可在机身到达 x ≥ 4.60 m 后，对超过 0.10 m/s 的前后速度施加阻尼，超出量的阻尼系数为 180 N/(m/s)，力上限为 70 N。两项阻尼默认关闭。Go2 的推进与升降由腿部与踏面接触产生。

```bash
source scripts/use_workspace.bash
ros2 launch me332_project stairs.launch.py record_dir:="$PWD/evidence/go2-stairs-record"
```

另一个终端可观察任务。`succeeded` 需通过六级高度和最终停稳判据。加入 `autostart:=false` 后，可在起点站稳时用 `ros2 service call /me332/traverse_steps std_srvs/srv/Trigger '{}'` 触发。

```bash
source scripts/use_workspace.bash
python3 scripts/observe_mission.py evidence/go2-stairs.json --status-topic stairs_status
```

Ubuntu 虚拟机从平地起步的连续试验目前核验了上行 3 级、下行 2 级。第 42 次试验在末级左前腿转移时停车。[第 42 次实测轨迹](evidence/stairs/stair-profile.png)

最后一级已从相邻踏面独立走到远侧地面，机身在 x = 6.106 m 停稳。

## 自然手势和语音

手势识别使用 MediaPipe，语音识别使用 SenseVoiceSmall INT8 和 Silero VAD。使用摄像头或麦克风时，设备需能在 Ubuntu 虚拟机内访问。`--video` 和 `--audio` 可处理文件。音频格式为 16 kHz 单声道 PCM16 WAV。以下示例均从项目根目录运行。

```bash
sudo apt-get install -y python3-venv libportaudio2
python3 -m venv --system-site-packages .venv-perception
.venv-perception/bin/python -m pip install -r repro/requirements-perception.txt
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task \
  -o models/pose_landmarker_lite.task
sensevoice_model=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
model_releases=https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models
curl -fL "$model_releases/$sensevoice_model.tar.bz2" -o "models/$sensevoice_model.tar.bz2"
tar -xf "models/$sensevoice_model.tar.bz2" -C models
curl -fL "$model_releases/silero_vad.onnx" -o models/silero_vad.onnx
```

感知环境依赖清单固定了 CPU 版 PyTorch、TorchVision 和兼容 ROS 2 Jazzy/colcon 的 setuptools 版本。该环境无需 CUDA。

### Osmo 手势控制 Go2

在已编译的项目根目录一键启动 Gazebo 和 Osmo 左右手选择窗口。需要本机的 `.venv-perception`、PyTorch、Pillow 和 Noto CJK 字体。启动文件会为预览进程加载 `.local/gesture-tap/deps` 中的依赖。模型与虚拟环境保存在本地，换机时需另行准备。

- `models/gesture_areslstm_right.pt` 是左右手共用的 A-ResLSTM 掌面分类权重，左手输入按镜像处理。
- `models/hand_landmarker.task` 和 `models/pose_landmarker_lite.task` 用来提取手部和身体关键点。

```bash
source scripts/use_workspace.bash
ros2 launch me332_project gesture_control.launch.py camera:=0 walk_speed_mps:=0.12
```

点击「左手控制」或「右手控制」，或按 `1`、`2` 切换。动作和停止方式见[现场手势展示](#现场手势展示)。顶部显示模型预测，底部显示持续手势和 Go2 反馈。实时摄像头通过 `/me332/gesture_hold` 持续发送动作，停手时发送 `release`。录像验收仍通过 `/me332/gesture_request` 发送单次请求。按 `Q` 或 `Esc` 可关闭联动窗口和仿真。

`camera` 对应 Osmo 的 V4L2 设备编号。`gui:=false` 可隐藏 Gazebo 窗口并保留 Osmo 预览。行走速度范围为 0.01–0.20 m/s，默认 0.12 m/s。运行中可在另一个已加载工作区的终端执行 `ros2 param set /me332_gesture_motion walk_speed_mps 0.15`，下次开始行走时生效。通过 `ros2 topic echo /me332/gesture_motion_status` 查看姿态、实际位移和失败原因。

### 单独启动手势场景和视觉节点

`gesture_demo.launch.py` 默认不启动摄像头。下例使用基础姿态识别，手势场景启动后，等待 Go2 站稳，再在第二个终端运行视觉节点。使用摄像头时保持单人正对镜头，肩、前臂和手掌应在画面内。`--results` 将识别事件和帧统计写到 JSONL。

```bash
# 终端 1
source scripts/use_workspace.bash
ros2 launch me332_project gesture_demo.launch.py
# 终端 2
source scripts/use_workspace.bash
.venv-perception/bin/python -m me332_interaction.gesture --model models/pose_landmarker_lite.task \
  --camera 0 --publish --results evidence/gesture.jsonl
```

### MobileNetV2-TAP 手势训练与推理

MobileNetV2-TAP 将 16 帧按时间顺序分为四段，各段取平均后依次拼接，识别招手 `summon`、挥手 `dismiss`、抬手 `stand`、压手 `crouch` 和背景 `background`。解压 [RGB-NHG 数据集](https://data.mendeley.com/datasets/n66hhk695h/2) 的 `Root.zip`，保留 `metadata.csv` 和原始目录。全身视频的 `p01–p16` 用于训练，`p17–p20` 用于选择权重，`p21–p26` 用于独立测试。其余九类动作归入背景。首次训练需要 ImageNet 初始化权重。[RGB-NHG 基准论文](https://doi.org/10.1109/IEEEDATA.2026.3706641) · [TorchVision MobileNetV2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html)

```bash
# 从项目根目录运行。本机已有下列目录中的 RGB-NHG 数据和 CPU 依赖。
gesture_work="$PWD/.local/gesture-tap"
export PYTHONPATH="$gesture_work/deps:$PWD/src/me332_interaction${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$gesture_work/torch"

.venv-perception/bin/python -m me332_interaction.gesture_tap_record_ui \
  --camera 0 --output "$gesture_work/osmo-samples" --participant osmo-01 \
  --session-file "$gesture_work/osmo-session-$(date +%Y%m%d-%H%M%S).json"
```

采集前请关闭占用 Osmo 的旧预览窗口。选一个动作类别，点击「开始录制」，倒计时结束后在取景框内做一次动作，再点击「停止并保存」。每段约两秒。数字 `1`–`5` 切换类别，`F9` 开始或停止录制。每位参与者使用自己的固定 ID。背景可包含站立、放下手和走过镜头，采集结束后点击「完成采集」。

采集片段保存在 `osmo-samples/<参与者>/<类别>/`。联合训练时，现场片段加入训练集，RGB-NHG 的验证和独立测试仍按参与者划分。以下 CPU 命令冻结骨干、训练分类层，并在训练中将提取的特征写入缓存。中断后用相同的数据目录、批大小和缓存路径重跑即可复用特征。

```bash
.venv-perception/bin/python -m me332_interaction.gesture_tap_train \
  --rgb-nhg "$gesture_work/rgb-nhg/Root" --camera-data "$gesture_work/osmo-samples" \
  --output models/gesture_tap_segments.pt --temporal-segments 4 \
  --device cpu --freeze-backbone --batch-size 4 --epochs 30 \
  --feature-cache "$gesture_work/feature-cache"
```

可以先准备 RGB-NHG 特征，从上面的命令去掉 `--camera-data` 和 `--output`，加上 `--prepare-features-only`。之后联合训练沿用相同的设备、批大小、分段数和缓存路径，只需为新增的现场片段提取特征。

用实时预览复测四类动作。窗口会显示最高分类分数和通过触发条件的指令，`--trace` 保存每个窗口的分数与指令。也可以用 `gesture_tap_input --clip` 测单段录像，或用 `--video` 测连续录像。联动时启动上面的 Gazebo 手势场景，并在已加载 ROS 2 工作区的终端运行 `gesture_tap_input --camera 0 --publish`，同时传入新权重。每次动作后回到中立姿势，等模型确认背景再做下一次动作。

```bash
.venv-perception/bin/python -m me332_interaction.gesture_tap_preview \
  --camera 0 --checkpoint models/gesture_tap_segments.pt \
  --trace "$gesture_work/osmo-retest-$(date +%Y%m%d-%H%M%S).jsonl"
```

### A-ResLSTM 手势预览

A-ResLSTM 用手指关键点和相对肩部的腕肘轨迹识别同样的四个指令。从同一套采集录像和 RGB-NHG 提取关键点，按原始录像留出 Osmo 测试片段。预览使用最近 20 个采样点，每秒采样最多 15 次，叠加显示手部关键点和触发的指令。单独运行预览时默认不发送指令，添加 `--publish` 可接入 ROS 2。

模型文件为 [MediaPipe Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) 和 `models/pose_landmarker_lite.task`。下载后将手部模型保存为 `models/hand_landmarker.task`。[Gesture Spotter 论文](https://shawnshenjx.github.io/files/Gesture_Spotter.pdf)

```bash
areslstm_work="$PWD/.local/gesture-areslstm"
OMP_NUM_THREADS=1 .venv-perception/bin/python -m me332_interaction.gesture_areslstm_train \
  --rgb-nhg "$gesture_work/rgb-nhg/Root" --camera-data "$gesture_work/osmo-samples" \
  --hand-model models/hand_landmarker.task --pose-model models/pose_landmarker_lite.task \
  --checkpoint models/gesture_areslstm.pt --cache "$areslstm_work/cache" \
  --report "$areslstm_work/training-report.json"

.venv-perception/bin/python -m me332_interaction.gesture_areslstm_preview \
  --camera 0 --checkpoint models/gesture_areslstm.pt \
  --trace "$areslstm_work/osmo-retest-$(date +%Y%m%d-%H%M%S).jsonl"
```

可以用 `--video <录像> --headless` 代替 `--camera 0`，在同一条识别路径回放测试录像。使用 Osmo 实时预览前先关闭占用摄像头的窗口。

右手手势版本使用独立的权重。招手时手指向上、掌心朝向自己，右手向身体挥动。挥手时手指朝下、掌心向内，右手向外挥。抬手时掌心向上，压手时掌心向下。采集背景时也录下打字、放松和右手平放在桌面上的姿势。

```bash
.venv-perception/bin/python -m me332_interaction.gesture_areslstm_right_train \
  --camera-data "$areslstm_work/right-osmo-samples" --mirror-camera "$gesture_work/osmo-samples" \
  --initialize models/gesture_areslstm.pt --cache "$areslstm_work/cache" \
  --checkpoint models/gesture_areslstm_right.pt --report "$areslstm_work/right-training-report.json"

.venv-perception/bin/python -m me332_interaction.gesture_areslstm_preview \
  --camera 0 --right-hand --checkpoint models/gesture_areslstm_right.pt
```

左手按相同的掌面朝向和相对身体的方向做镜像动作。将预览命令中的 `--right-hand` 换成 `--left-hand` 即可，继续使用 `models/gesture_areslstm_right.pt`。预览在画面上标出当前识别的手。

若只想测试实时识别，从项目根目录运行下面的命令。按 `1` 或 `2` 选择左手或右手，观察窗口底部的持续手势提示。此命令不启动仿真，也不发送 ROS 指令。

```bash
PYTHONPATH=src/me332_interaction .venv-perception/bin/python -m me332_interaction.gesture_areslstm_preview --choose-hand
```

如需分开启动 Go2 仿真和 Osmo 窗口，在两个终端使用同一个 ROS 域。

```bash
# 终端 1
source scripts/use_workspace.bash
ros2 launch me332_project gesture_demo.launch.py gui:=true

# 终端 2
source scripts/use_workspace.bash
export PYTHONPATH="$PWD/.local/gesture-tap/deps:$PWD/src/me332_interaction${PYTHONPATH:+:$PYTHONPATH}"
.venv-perception/bin/python -m me332_interaction.gesture_areslstm_preview --choose-hand --publish
```

### 实时转写与语义预览窗口

从项目根目录运行以下命令。窗口需要本机的 llama.cpp CPU 运行时和 Qwen3.5-4B Q4_K_M 权重，默认路径分别是 `.local/llama.cpp/llama-server` 和 `models/Qwen3.5-4B-Q4_K_M.gguf`。`--llama-server` 和 `--semantic-model` 可指定其他路径。 [llama.cpp CPU 运行时](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) · [Qwen3.5-4B Q4_K_M 权重](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf)

```bash
PYTHONPATH="$PWD/src/me332_interaction${PYTHONPATH:+:$PYTHONPATH}" \
  .venv-perception/bin/python scripts/speech_window.py
```

打开[本地窗口](http://127.0.0.1:8765/)，点「开始录音」并允许浏览器访问麦克风。SenseVoiceSmall INT8 在停顿后把原始转写追加到当前草稿。需要分段录音时，点「停止」保留草稿，再点「开始录音」继续追加。点「确认并解析」会自动结束当前录音、收齐尾段，并把整条草稿交给语义解析。解析结果包括目标颜色、动作顺序和放置位置。「试转写示例」也先填入草稿，等你确认。窗口在本机处理音频和文字，仅展示识别结果。

可以先说「取红块过台阶」，停顿后接着说「到对面放下」，再确认。两段会一起解析成抓取、跨越台阶、放下。「夹取蓝块过台阶放下」明确给出这三步，省略放置地点时按场景约定放到台阶对侧地面。只确认「取红块过台阶」或确认「取红块过台阶到对面，不要放下」时，预览列出前两步，结束时保持夹持。

### Qwen 与标准迷宫仿真联调

标准迷宫使用地图专用 LoRA 和独立[语义仿真窗口](http://127.0.0.1:18765/)。支持文字输入、分句转写追加、确认整句后解析，再单独确认执行。动作协议支持抓取、地标导航、放置及原地转向。原地转向需要指定左或右和 1 至 360 度的角度，执行结果以本次仿真反馈为准。

启动命令、验证方式和限制见[语义仿真说明](docs/semantic-sim.md)。此入口只连接隔离的 Gazebo 仿真。

### 独立长台阶语音交互

语音场景从三色方块中选取指令里的目标，抓起并收拢机械臂，携物通过台阶，到对侧平地后放下。成功返回并重新布防后可以接收下一条任务。可以说「请把红色的方块拿起来，走过台阶到对面，再把它放到地上」，也可以说「取红块、过台阶、到对面放下」。

```bash
# 终端 1
source scripts/use_workspace.bash
ros2 launch me332_project speech_transport.launch.py
# 终端 2
source scripts/use_workspace.bash
.venv-perception/bin/python -m me332_interaction.speech --mic --wait
# 终端 3（可在发出指令前打开）
source scripts/use_workspace.bash
python3 scripts/observe_mission.py evidence/speech-transport.json --status-topic speech_mission_status --timeout 850
```

可用随仓 WAV 验证 SenseVoice。`--dry-run` 输出原始转写和解析结果，无需启动 Gazebo。

```bash
export PYTHONPATH="$PWD/src/me332_interaction${PYTHONPATH:+:$PYTHONPATH}"
speech_audio=evidence/interactions/synthetic-windows-huihui-mandarin-red.wav
.venv-perception/bin/python -m me332_interaction.speech --audio "$speech_audio" --dry-run
```

使用麦克风时，将 `--audio "$speech_audio"` 换成 `--mic`。默认录音 8 秒，可通过 `--mic-seconds` 调整。SenseVoice 用 Silero VAD 提取语音，再将各段转写合并后解析。可用 `--model` 指定识别模型，用 `--vad-model` 指定 SenseVoice 使用的 Silero 模型。要向已启动的 ROS 2 场景发出搬运请求，先加载 `scripts/use_workspace.bash`，再运行麦克风命令并去掉 `--dry-run`。

三种颜色均通过独立抓起和收臂。红、蓝两条录音任务已使用正式入口默认台阶参数在同一仿真中依次完成抓取、跨阶、放置、返回和重新布防。真实麦克风仍需动态验收。本机的连续任务记录位于 `evidence/voice-default-continuous-1797363654568657383/trial/result.json`，该证据目录不包含在 Git 仓库中。

上述命令应在项目根目录运行，模型默认路径相对于当前目录。三个终端须使用同一个 ROS 域，并避免与其他仿真实例共用 `/clock`。`--wait` 会等待当前请求的执行终态。若省略它，命令成功退出只能说明请求已被接收。任务失败后不会自动重新布防，需检查错误并重新启动场景。

## 调试场景配置

调试迷宫为 4 × 4 网格，墙间净宽 0.82 m。课程验收使用首页的标准迷宫入口。

调整独立调试场景时，用 `world:=` 传入 SDF 的绝对路径，用 `world_name:=` 指定其 `<world name>`，用 `x:=`、`y:=`、`yaw:=` 指定出生姿态，用 `maze_config:=` 传入轴对齐通道、起终点与停靠方向配置。抓取演示选用 50 mm 方块模型 `me332_red_cube`、`me332_green_cube` 和 `me332_blue_cube`。更换场景物体后的接触包围盒与放置位置需要重新验证。网格配置方法见 [导航包文档](src/me332_nav/README.md)。

## 代码来源

- Go2 底座和腿部步态来自锁定到 `5434c5810d1a7fe223bcfd04550e9d3bfdd4b458` 的开源工程。本项目的补丁仅用于启动仿真和自制关节驱动。[锁定的 Go2 源码](https://github.com/legubiao/quadruped_ros2_control/tree/5434c5810d1a7fe223bcfd04550e9d3bfdd4b458)
- ROS 2 Jazzy 与 Gazebo Harmonic 的配对来自 Gazebo 的兼容性说明。[Gazebo 安装文档](https://gazebosim.org/docs/harmonic/ros_installation/)
- 交互节点用 MediaPipe Pose Landmarker 读取人体关键点。普通话离线转写使用 sherpa-onnx 的 SenseVoiceSmall INT8 和 Silero VAD。[MediaPipe 文档](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python) · [SenseVoice 部署文档](https://k2-fsa.github.io/sherpa/onnx/sense-voice/python-api.html)
