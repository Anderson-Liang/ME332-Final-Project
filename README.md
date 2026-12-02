# ME332 Go2 迷宫导航与自主抓放

在 VMware 的 Ubuntu 24.04、ROS 2 Jazzy 和 Gazebo Harmonic 中运行。Go2 使用开源模型和四足步态，通过足端与地面的接触运动。自研机械臂使用底座旋转、肩、肘和腕四个转动关节，以及两指平行夹爪。

仓库附带 README 引用的演示和实测样本。完整日志和原生回放保存在 Ubuntu 虚拟机的 `~/me332_ws/evidence`。

## 在 Ubuntu 编译

已安装 ROS 2 Jazzy Desktop 和 `ros-jazzy-ros-gz` 时，从工作区根目录运行下列命令。新虚拟机可先按 [ROS 2 Jazzy 安装说明](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) 配置官方软件源。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential python3-colcon-common-extensions python3-rosdep \
  libeigen3-dev ros-jazzy-gz-ros2-control ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers ros-jazzy-position-controllers ros-jazzy-backward-ros
bash scripts/build_ubuntu.sh
```

脚本从固定提交下载 Go2 描述及腿部控制器，应用本项目的仿真补丁，再依 ROS 包顺序编译。机械臂的几何、质量参数、逆运动学、运动时序及仿真夹持确认代码全部在 `src/me332_arm` 中。

## 运行和验收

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

本次 Ubuntu 虚拟机两次默认路线端到端验收均为 `succeeded`。首次运行中，红块中心抬至 0.165 m，释放后落点为 (2.069, 1.105, 0.025) m。随后五航点长路线也通过了端到端验收，35.8 仿真秒到达取物位 (2.563, 2.597) m，红块释放后落点为 (2.963, 2.865, 0.025) m。记录见 [长路线验证](evidence/base-long01.json)。使用 `record_dir:=路径` 保存 Gazebo 原生状态，运行结束后可用 `gz sim --playback 路径` 打开并点击播放。默认路线的原生回放见 [演示视频](evidence/ME332-Gazebo-demo.mp4)。

## Go2 自主过台阶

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

Ubuntu 虚拟机从平地起步的连续试验目前核验了上行 3 级、下行 2 级。第 42 次试验在末级左前腿转移时停车。[第 42 次实测轨迹](evidence/stairs/stair-profile.png) · [逐级记录](evidence/stairs/trial42.json)

最后一级已从相邻踏面独立走到远侧地面，机身在 x = 6.106 m 停稳。可以在虚拟机中用 `gz sim --playback "$PWD/evidence/stairs/late-isolated04-record"` 打开原生回放。

## 自然手势和语音

安装识别依赖和两个离线模型。使用摄像头或麦克风时，设备需能在 Ubuntu 虚拟机内访问。`--video` 和 `--audio` 可处理文件。音频格式为 16 kHz 单声道 PCM16 WAV。以下示例均从工作区根目录运行。

当前 Ubuntu 虚拟机已有 `.preflight/perception/bin/python` 和 `.preflight/interaction-assets/`，可以直接使用这两个路径。

```bash
sudo apt-get install -y python3-venv libportaudio2
python3 -m venv --system-site-packages .venv-perception
.venv-perception/bin/python -m pip install 'numpy<2' opencv-contrib-python==4.11.0.86 \
  mediapipe==0.10.32 vosk==0.3.45 sounddevice==0.5.3
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task \
  -o models/pose_landmarker_lite.task
curl -fL https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip -o models/vosk-cn.zip
python3 -m zipfile -e models/vosk-cn.zip models
```

手势场景启动后，等待 Go2 站稳。在第二个终端运行以下视觉节点，招手靠近、挥手退开、抬手站起、压手趴下。使用摄像头时保持单人正对镜头，肩、前臂和手掌应在画面内。`--results` 将识别事件和帧统计写到 JSONL。通过 `/me332/gesture_motion_status` 查看对应动作实测结果。

```bash
# 终端 1
source scripts/use_workspace.bash
ros2 launch me332_project gesture_demo.launch.py
# 终端 2
source scripts/use_workspace.bash
.venv-perception/bin/python -m me332_interaction.gesture --model models/pose_landmarker_lite.task \
  --camera 0 --publish --results evidence/gesture.jsonl
```

语音场景从三色方块中选取指令里的目标，抓起并收拢机械臂，携物通过台阶，到对侧平地后放下。每次试验从新场景启动。可以说「请把红色的方块拿起来，走过台阶到对面，再把它放到地上」。

```bash
# 终端 1
source scripts/use_workspace.bash
ros2 launch me332_project speech_transport.launch.py
# 终端 2
source scripts/use_workspace.bash
.venv-perception/bin/python -m me332_interaction.speech --model models/vosk-model-small-cn-0.22 --mic
# 终端 3（可在发出指令前打开）
source scripts/use_workspace.bash
python3 scripts/observe_mission.py evidence/speech-transport.json --status-topic speech_mission_status --timeout 850
```

用随项目提供的红色普通话合成样本复测时，可将 `--mic` 替换为 `--audio evidence/interactions/synthetic-windows-huihui-mandarin-red.wav`。

三种颜色均通过独立抓起和收臂，三段合成普通话样本均识别为对应颜色。第 19 次红块搬运核验五级，三个足端落到远侧后失稳。对侧放置项目另有一次从远侧地面起步的实测，红块落于 (6.457, 1.051, 0.025) m。连续搬运仍待完整验收。[第 19 次连续搬运](evidence/interactions/speech-red19.json) · [独立放置回执](evidence/interactions/far-place01-driver.log)

## 场景和课程验收

调试迷宫为 4 × 4 网格，墙间净宽 0.82 m。助教场景下的基础任务仍需单独验收。

迁移助教场景时，用 `world:=` 传入 SDF 的绝对路径，用 `world_name:=` 指定其 `<world name>`，用 `x:=`、`y:=`、`yaw:=` 指定出生姿态，用 `maze_config:=` 传入轴对齐通道、起终点与停靠方向配置。抓取演示选用 50 mm 方块模型 `me332_red_cube`、`me332_green_cube` 和 `me332_blue_cube`。更换场景物体后的接触包围盒与放置位置需要重新验证。网格配置方法见 [导航包文档](src/me332_nav/README.md)。

## 代码来源

- Go2 底座和腿部步态来自锁定到 `5434c5810d1a7fe223bcfd04550e9d3bfdd4b458` 的开源工程。本项目的补丁仅用于启动仿真和自制关节驱动。[锁定的 Go2 源码](https://github.com/legubiao/quadruped_ros2_control/tree/5434c5810d1a7fe223bcfd04550e9d3bfdd4b458)
- ROS 2 Jazzy 与 Gazebo Harmonic 的配对来自 Gazebo 的兼容性说明。[Gazebo 安装文档](https://gazebosim.org/docs/harmonic/ros_installation/)
- 交互节点用 MediaPipe Pose Landmarker 读取人体关键点，用 Vosk small-cn 0.22 离线转写普通话。[MediaPipe 文档](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python) · [Vosk 模型目录](https://alphacephei.com/vosk/models)
