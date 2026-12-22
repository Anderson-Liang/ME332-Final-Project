# ME332 迷宫与自主导航

## 标准平地迷宫

在工程根目录运行 `python3 scripts/course_acceptance.py flat --gui`，可同时观看 Gazebo 和 RViz。第一张标准迷宫完成后，两个窗口一起关闭，第二张[岔路回溯迷宫](worlds/me332_backtrack.sdf)会在独立的 ROS 域和 Gazebo 分区中重新启动。可加 `--map standard` 或 `--map backtrack` 单独展示一张图。RViz 视图保存在 [maze_lidar.rviz](../me332_go2/config/maze_lidar.rviz)。

| ROS 话题 | 内容 |
| --- | --- |
| `/scan/points` | Go2 原始三维点云，`sensor_msgs/PointCloud2`，坐标系 `lidar`，640×16，10 Hz |
| `/scan` | 从同一帧点云投影的水平 `LaserScan`，坐标系 `lidar_scan`，无有效观测的角度为 `NaN` |
| `/odom` | Gazebo 提供的机身位姿。以传感器曝光时刻插值，补偿机身转动和俯仰 |
| `/map` | 7.5 cm 分辨率的占用栅格。每次启动清空，未知区域禁止通行 |
| `/maze/camera` | Go2 前置 RGB 图像，1280×720，仿真频率 15 Hz |
| `/maze/camera_info` | 与图像对应的 `sensor_msgs/CameraInfo`，包含内参和投影矩阵 |
| `/maze/pickup`、`/maze/goal` | 连续多帧视觉确认的球心和紫圈圆心，采用 `odom` 坐标 |
| `/plan` | 当前走廊的 A* 路线或最后的视觉停靠路线 |
| `/maze/costmap` | RViz 的 Wall costmap 图层，按 `/map` 中的最近障碍物距离着色，有订阅者时随地图更新 |
| `/maze/rays` | 激光射线，每 10 个角度格抽样，显示从雷达原点到实际回波的连线 |

### Go2 前置激光雷达

平地演示和独立探索共用项目中 `go2_description` 的 `lidar_joint` 与 `L1_lidar`。雷达在机身前下方，相对 `trunk` 的位置为 (0.28945, 0, −0.046825) m，绕 Y 轴旋转 2.8782 rad。[启动配置](../me332_go2/me332_go2/front_lidar.py)从安装的 `xacro/gazebo.xacro` 单独加载这个传感器，避免同时启用额外的深度相机。水平角在雷达坐标系下约为 80° 至 280°，垂直角为 ±15°，量程 0.05–10 m，距离分辨率 0.01 m。以上是项目随附的 Gazebo 模型参数，未模拟实机的非重复扫描轨迹。

[投影代码](me332_nav/go2_lidar.py)先按安装角和机身横滚、俯仰把 16 层点云转到水平坐标系，再取离地 0.12–1.35 m 内各方向最近的回波。二维扫描与点云共用时间戳和物理原点，`lidar_scan` 的 X 轴沿机身水平朝向。整圈按 0.3125° 分格，仅有回波的格子参与建图。后方盲区、被遮挡区域和没有有效点的方向保留为未知。机身正下方的未知格按机器人已经占用的范围标为空闲，已有障碍记录保留。抓放后机器狗先沿已知空闲路径退回起点，再连续转身补扫。

在 RViz 中可单独开关蓝色 **Go2 L1 raw cloud** 和绿色 **Level wall scan**。运行中用 `ros2 topic echo /scan/points --once --no-arr` 核对点云帧名、宽度和高度，用 `ros2 topic echo /scan --once --no-arr` 查看投影参数。

### Go2 前置相机

仿真把 RGB 传感器直接挂在 `go2_description` 的 `front_camera` 上。`camera_joint_front` 相对 `trunk` 的位置为 (0.32715, 0, 0.04297) m，横滚、俯仰和偏航均为零。机身坐标系的 X 轴向前、Y 轴向左、Z 轴向上。Gazebo 窗口的全景视角和手势识别摄像头独立设置。

[相机参数](../me332_go2/me332_go2/front_camera.py)与 Go2 模型的前视 RGB 配置一致。水平视场为 2.094 rad（约 120°），按 16∶9 和方形像素计算，垂直视场约 88.48°。针孔模型的焦距约为 369.67 像素，主点在 (640, 360)，近远裁剪面分别为 0.1 m 和 15 m。可在仿真运行时用 `ros2 topic echo /maze/camera_info --once` 核对。这些参数描述仿真模型，实机需使用对应设备的标定数据。

折叠的夹爪可能遮住红球中部。检测器会把间距、大小和高度相符的两段轮廓合并，再校验球的投影尺寸。紫盘定位会检查近侧轮廓是否来自 2 cm 厚的下沿。在线建图使用曝光时刻的机身高度与姿态，只有 IMU 的探索模式则利用已知盘半径校正尺度。

### 读懂 RViz 代价地图

点击窗口左边缘的小箭头展开 **Displays**，可以单独开关 **Map** 和 **Wall costmap**。两层都使用 `nav_msgs/OccupancyGrid`，共享同一帧的时间戳、`odom` 坐标系、原点和分辨率。默认显示[彩色代价图](../../docs/rviz-costmap.png)。关闭代价图层后可查看[占用栅格底图](../../docs/rviz-occupancy.png)，黑色是障碍物，白色是已观测空地，灰绿色是未知区域。

| Wall costmap 颜色 | 栅格值 | 含义 |
| --- | --- | --- |
| 洋红 | 100 | 已观测到的障碍物 |
| 青色 | 99 | 距最近障碍栅格中心不足 30 cm，常规 A* 规划排除该格 |
| 红 → 紫 → 蓝 | 98 → 1 | 距离从 30 cm 增至接近 53 cm，贴墙代价线性降低 |
| 透明，露出白色底图 | 0 | 距离至少 53 cm，无额外贴墙代价 |
| 灰绿 | -1 | 未知区域，规划时不可通行 |

橙线表示当前路线。导航器从 `/map` 计算通行余量和 A* 代价，`/maze/costmap` 将其中的墙距代价归一化用于显示。调整 **Alpha** 或关闭该图层不影响导航。

规划器只知道标准迷宫的正交格距和机器人通行余量。它在已观测的开口中选择尚未到访的位置，遇到死路时可回到之前的岔口。新扫描会重新检查通路。相机看到紫圈后，导航用近处观测更新圆心，再按里程计完成最后一段停靠。抓放控制器沿用仿真的物体与接触反馈。课程文件中的真实墙体和标记供仿真与离线验收使用。

### 岔路回溯迷宫

![岔路回溯迷宫和路线示意图](../../docs/backtrack-maze.svg)

第二张图的 T 形岔口有一长一短两个开口。长支路能看到两格，短支路只能看到一格，拐弯后才通向终点。启发式评分会优先探索看得更远的支路。走到尽头后，导航器从已到访的位置中寻找仍有未探索开口的岔口，用 A* 规划返回路线。终端的 `navigation_detail` 会提示选择和折返。离线验收从实际里程计轨迹核对是否进入至少两格深的盲道、在尽头转过至少 150° 并沿原路回到岔口。

两张图共用终点步态控制。机载相机连续确认紫圈后，机身距圆心不超过 50 cm 时将步高从 3 cm 提到 5 cm，进入 10 cm 范围后恢复 3 cm。两次切换都可在各自的 `launch.log` 中查找 `Applied runtime gait.swing_height` 核对。

圆盘边缘可能使前后脚落在不同高度。接近圆盘时，若机身倾角超过约 10°，控制器会给四脚 0.45 秒落稳，再继续走。若打滑使机身进入墙边的规划余量内，只有当下一格激光栅格就能恢复 30 cm 余量，且退离墙边的路径已观测、不会更靠近墙体时，才允许向圆心平移。地图过期或通道被挡时保持停止。

### 启动时停在起点

终端的 `navigation_status` 会显示当前缺少的条件。启动阶段短暂等待属于正常现象。

| 状态 | 导航器在等待什么 |
| --- | --- |
| `waiting_for_odom` | 最新的有效里程计 |
| `waiting_for_clock` | 仿真时钟开始计时 |
| `waiting_for_upright_pose` | 机身恢复直立 |
| `waiting_for_lidar_map` | 激光扫描与里程计配准后生成的新地图 |
| `waiting_for_red_ball` | 机载相机连续确认红球 |

若持续显示 `waiting_for_lidar_map`，先确认 `/scan/points` 有数据，再检查验收目录中的 `flat/launch.log`。出现 `Too few usable Go2 returns` 表示有效方位不足 60 个，当前帧不会刷新地图。机载传感器使用 OGRE 2，Gazebo 俯视窗口仍使用 OGRE 1。

## 独立调试场景

`me332_maze.sdf` 是课程调试场景。网格为 4 × 4，单元格边长 0.90 m，墙厚 0.08 m，狭道净宽 0.82 m。列从西往东、行从南往北，索引从 0 开始。Go2 的起点是世界坐标 (0.80, 0.80, 0.00 rad)，停靠点是 (1.70, 0.80, 0.00 rad)。相邻可通区域用短线连接。

```text
row 3  o--o  o--o
       |        |
row 2  o  o--o--o
       |  |
row 1  o  o  o--o
       |  |     |
row 0  S--D--o--o
       0  1  2  3   column
```

默认场景的参考路线为 (0,0) → (1,0)，两格中心间距 0.90 m。A* 使用四邻域和曼哈顿距离，起点通过当前里程计自动确定。每一段的目标航向由两个格中心确定。控制器用 Go2 自身的前后和横向速度跟踪地面坐标中的目标点。转弯时校正偏航和侧滑。总启动文件的演示配置要求位置误差不超过 0.10 m、航向误差不超过 0.075 rad，持续 0.40 秒才报告成功。

默认订阅位置与 Gazebo 世界坐标对齐的 `/odom`，其 `header.frame_id` 为 `odom`。机器人运动通过 `/cmd_vel` 的 `geometry_msgs/msg/Twist` 消息执行。总启动文件的演示配置将前后、横向和偏航速度分别限制在 0.11 m/s、0.15 m/s 和 0.28 rad/s。

加载本项目的 Go2 和迷宫后，按下列接口启动导航。如果总启动文件已启动导航节点，从调用服务开始。

```bash
ros2 run me332_nav navigator --ros-args -p use_sim_time:=true
ros2 service call /me332/navigate std_srvs/srv/Trigger '{}'
ros2 topic echo /me332/navigation_status --qos-durability transient_local
```

服务返回 `success: true` 表示已接受路线。状态话题启动时发出 `waiting_for_odom`，ROS 时钟启动并收到有效且机体直立的里程计后变为 `idle`，任务开始后依次报告 `running` 和 `succeeded` 或 `failed`。可调用 `/me332/cancel_navigation` 停车。执行中失去里程计、超过路线时限或持续过度倾斜时，导航停车并报告 `failed`，诊断原因见 `/me332/navigation_detail`。默认机体倾角超过 25° 即暂停运动，里程计确认持续 0.25 仿真秒后中止。在 `succeeded` 后可调用机械臂的抓取服务。红、绿、蓝三只 50 mm 方块中心的初始平面位置分别是 (2.14, 0.80)、(2.19, 0.95)、(2.19, 0.65)。

## 长路线复测场景

`maze_long.json` 与 `me332_maze_long.sdf` 将停靠点放在 (2.60, 2.60, 0 rad)，到达前需经过 (1,0)、(1,1) 和 (1,2) 三格。方块也移到该停靠点附近。使用同一套墙体和启动文件，从工作区根目录生成并运行场景。

```bash
PYTHONPATH=src/me332_nav python3 -m me332_nav.worlds src/me332_nav --maze-variant long
ros2 launch me332_project demo.launch.py \
  world:="$PWD/src/me332_nav/worlds/me332_maze_long.sdf" \
  maze_config:="$PWD/src/me332_nav/config/maze_long.json" \
  gui:=false balance_assist:=true
```

长路线配置已通过规划及场景一致性检查，实际过弯与抓放需在 Gazebo 复测。

## 独立台阶场景

`me332_steps.sdf` 以 10 cm 为一级台阶高差，上下各 3 级，普通踏步深 72 cm，顶平台深 85 cm，宽 145 cm。踏面为实体碰撞箱。Go2 沿世界坐标的 +x 方向运动，通行中心线 y = 0.80 m。

| 路段 | x 范围（m） | 踏面高度（m） |
| --- | --- | --- |
| 第一级上行 | 1.80–2.52 | 0.10 |
| 第二级上行 | 2.52–3.24 | 0.20 |
| 第三级上行及平台 | 3.24–4.09 | 0.30 |
| 第一级下行 | 4.09–4.81 | 0.20 |
| 第二级下行 | 4.81–5.53 | 0.10 |
| 第三级下行与落地 | 5.53 以后 | 0.00 |

三色方块在第一阶之前，均位于通行中心线的左侧。普通场景的红、绿、蓝颜色对应世界平面坐标 (1.25, 1.43)、(1.29, 1.58)、(1.29, 1.28)。同一几何的 `me332_steps_cargo.sdf` 将方块移动至机械臂可达范围，供语音触发抓放。远侧地面从 x = 5.53 m 开始，越障终点在 x ≥ 6.08 m。

先运行配置有 Go2 台阶步态的项目场景。台阶导航默认等待有效的世界坐标里程计、`/me332/stair_gait_status` 返回 `idle`，并在起点连续站稳 2 秒。随后可调用手动服务，也可将导航节点参数 `autostart` 设为 `true`。

```bash
ros2 run me332_nav stairs_navigator --ros-args -p use_sim_time:=true
ros2 service call /me332/traverse_steps std_srvs/srv/Trigger '{}'
ros2 topic echo /me332/stairs_status --qos-durability transient_local
ros2 topic echo /me332/stairs_evidence --qos-durability transient_local --qos-depth 8
```

展示入口按动作段选择控制器。平地接近及其他平地移动使用 CHAMP。在第一级台阶前切换至 RL，上阶、顶部平台和下阶全程保持 RL，四足离开最后一级并落地后切回 CHAMP。顶部平台不停车交接控制器。控制器交接时先发送零速度，并等待当前步态回到 `idle`。对于每一级，里程计位置须进入对应的踏面内部，机身相对起点高度须处于该级名义高度的 ±0.060 m 范围，与上一层实测高度的变化方向须一致且幅度至少 0.045 m。条件须持续 0.30 仿真秒并包含至少三个读数。顶部平台的取样从 x = 3.56 m 开始，让第一级下行使用进入平台后的机身高度作为参考。通过全部六级验收后，导航发送零速度，在远侧落地高度稳定后报告 `succeeded`。证据话题保存起点、六级验收和最终落地的带时间戳位姿，用于复核。

## 台阶、平地和迷宫综合场景

起点为 `(0.80, 0.80)`，朝向世界坐标 `+x`，左侧为 `+y`。左侧台阶沿用独立场景的上、下各三级，中心线为 `y = 2.50 m`。台阶右侧沿 `y = 0.80 m` 是通往台阶远端的平地。起点右侧沿用原迷宫，顺时针旋转 90° 后平移，坐标从 `(x, y)` 变为 `(y, -x - 1.20)`。原迷宫 `(0, 0)` 格西墙打开，入口中心为 `(0.80, -1.55)`，净宽 0.82 m。

场景中的九个方块均为边长 50 mm 的动态刚体。方块中心的初始平面坐标以米计。

| 区域 | 红 | 绿 | 蓝 |
| --- | --- | --- | --- |
| 起点 | (1.25, 1.43) | (1.29, 1.58) | (1.29, 1.28) |
| 台阶远端 | (6.45, 1.29) | (6.45, 1.58) | (6.45, 1.87) |
| 迷宫内 | (3.55, -3.10) | (1.70, -3.57) | (3.70, -4.95) |

在项目根目录打开 Gazebo 场景。

```bash
source /opt/ros/jazzy/setup.bash
gz sim -r "$PWD/src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf"
```

如果 Gazebo 默认渲染后端报 EGL 驱动错误，可以使用 OGRE 软件渲染。

```bash
LIBGL_ALWAYS_SOFTWARE=1 gz sim -r --render-engine-gui ogre \
  "$PWD/src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf"
```

如需在起点加载 Go2，使用以下启动命令。

```bash
source scripts/use_workspace.bash
ros2 launch me332_go2 base.launch.py \
  world:="$PWD/src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf" \
  world_name:=me332_combined gui:=true x:=0.8 y:=0.8 yaw:=0 balance_assist:=true
```

## 迁移至 TA 场景

复制 `config/maze.json`，按 TA 场景更新以下数据。当前 A* 使用世界坐标系下与 x、y 轴对齐的规则方格和静态障碍。

| JSON 字段 | 对应场景数据 |
| --- | --- |
| `columns`、`rows` | x、y 方向的网格数 |
| `origin: [x, y]` | 网格最西南外边界的理论交点，墙中心线相交处，单位 m |
| `cell_size` | 正方形单元格边长，单位 m |
| `wall_thickness`、`wall_height` | 生成调试墙体时用的墙厚、墙高，单位 m |
| `start_cell: [列, 行]` | 文档及场景的初始单元格，实际规划起点取里程计所在格 |
| `goal_cell: [列, 行]`、`goal_yaw` | 抓取停靠单元格及世界航向，弧度，逆时针为正 |
| `passages` | 所有无墙相隔的四邻域格对，每项形如 `[[列1, 行1], [列2, 行2]]` |
| `cubes` | 生成调试场景的可抓物体，每项形如 `["red", x, y]`，单位 m |

格中心为 `origin + (索引 + 0.5) × cell_size`。确认狭道、转弯处的净宽足以让 Go2 和安装的机械臂通过，再核对停靠位置和航向能否把目标置于机械臂工作范围。规划器只读取格与通道关系。官方世界文件由 Gazebo 单独加载。

```bash
ros2 run me332_nav navigator --ros-args -p use_sim_time:=true -p maze_config:=/absolute/path/ta_maze.json
```

从工作区根目录生成场景并运行脱离 ROS 的检查。

```bash
PYTHONPATH=src/me332_nav python3 -m me332_nav.worlds src/me332_nav
PYTHONPATH=src/me332_nav python3 -m unittest discover -s src/me332_nav/test -v
```

## 平地标准迷宫：无图激光探索与视觉圆心停车

从工作区根目录运行 `scripts/run_lidar_maze.bash <新证据目录>`。该入口使用与平地演示相同的 Go2 雷达，默认不显示窗口。无显示会话时使用 EGL 离屏渲染。探索时限为 320 秒仿真时间，脚本另设 1500 秒实际运行时限以适应软件渲染，可用 `MAZE_WALL_TIMEOUT` 调整实际运行时限。项目默认启动和现有楼梯任务不变。

- 控制器从全未知栅格开始，只订阅 Go2 雷达点云 `/scan/points`、前视相机 `/maze/camera` 与 IMU（校正雷达和相机姿态）。位姿由激光扫描匹配估计，使用相同的估计做在线建图、前沿选择及已知通行区域内的 A*。仅沿有效回波清除前方空闲格，未观测方向不参与扫描匹配。没有加载先验地图，起始坐标系只在首次扫描初始化为零。
- 独立探索的 `/odom` 由扫描匹配节点发布。每帧有效点云对应的第一条里程计消息沿用点云时间戳，携带该帧的 IMU 姿态。其余三条消息保持同一估计，供 CHAMP 以 40 Hz 读取。下一帧未到时不会把旧位姿写到新的采样时刻。
- 起步若雷达确认有一段可直行的通道，先沿通道走约一米。之后将可达前沿按八邻域聚类，过滤零散未知格。每个区域取若干观察点，沿 72 个方向模拟最远 1.8 m 的视线，墙后的未知格不计入信息增益。Dijkstra 估算到达代价，掉头、靠墙和重复走过的路段增加代价，仍允许沿唯一通路返回。
- A* 只在已知空闲区规划。行进中复核剩余路径、对角线两侧和前视点，地图更新导致路线失效时先停，再尝试修复到原观察点的路线。稳定平行墙可见时向走廊中线修正。连续 7 秒没有缩短至少 10 cm 的剩余路程时重选观察点。
- 探索和视觉接近共用近障刹停，首次触发会保留水平投影帧 `guard-*.npz`。机身原地转向时，侧墙会扫入前置雷达的刹车范围。此时先制动，确认净空足够后只允许沿规划方向原地转动。前方持续受阻时重新规划。定位更新失败或超时会停止运动和里程计心跳，连续 5 秒没有恢复则报告 `localization_lost`。
- 前视相机按图像时间戳匹配激光位姿与 IMU 横滚、俯仰角，合并被夹爪遮挡的紫色圆弧，利用已知 40 cm 半径拟合圆心。多帧一致的新结果可替换偏差较大的旧目标。直达路线受阻会尝试 A* 绕行。中距离临时遮挡需保持朝向和距离进展，最后离开视野前需有近距离确认。
- 独立探索的常规步高为 4 cm。视觉连续确认后，雷达定位估计距圆心 50 cm 内时将步高提高到 5 cm，帮助后脚跨过盘沿，进入 10 cm 范围后恢复 4 cm。接近时保持测得的入盘方向，机身晃动过大时与平地演示共用 0.45 秒落脚等待。圆盘离开相机视野后，按最近确认的圆心和扫描匹配位姿调整最后几步。
- `trace.jsonl` 记录选点、重规划、近障和视觉拟合。估计位置进入圆心 6.5 cm 范围时制动，稳定停留至少 1.5 秒、误差保持在 6.5 cm 内且估计平移速度低于 4 cm/s 后才报告 `goal_center_stopped`。此状态只反映内部估计。
- `/sim_truth/odom` 与 Gazebo 状态记录仅可用于外部验收/回放，搜索节点不订阅。仿真采用固定扫描安装位和相机内外参，不等同于真机验收。

在项目根目录运行测试，或对已经结束的一次仿真做独立验收。下方两条 Python 命令可分别运行。

```bash
source scripts/use_workspace.bash
out="$PWD/evidence/lidar-maze-$(date +%Y%m%d-%H%M%S)"
scripts/run_lidar_maze.bash "$out"
# 仿真结束后运行
python3 -m pytest -q src/me332_nav/test scripts/test_audit_lidar_maze.py
python3 scripts/audit_lidar_maze.py "$out" --tolerance 0.065
```

验收程序只读 `result.json` 和 Gazebo Harmonic 的 `replay/state.tlog`，从回放提取机身和标记位置。默认要求节点已报告停车、末帧距圆心不超过 6.5 cm，且稳定观测段相对末帧最大位移不超过 3 cm。若 Gazebo 在结果写入前最多 0.70 秒停止录制位姿，程序会报告回放间隔，并把稳定观测要求缩短至 0.60 秒。可用 `--tolerance` 指定以米为单位的圆心容差。输出 JSON 中 `route_m` 为每约 0.5 秒采样一次的平面轨迹长度。进程退出码 0 表示通过，1 表示未通过，2 表示记录不完整或无法读取。
