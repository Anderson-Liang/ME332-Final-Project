# ME332 迷宫与自主导航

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

台阶导航持续给 Go2 步态发送正向请求。对于每一级，里程计位置须进入对应的踏面内部，机身相对起点高度须处于该级名义高度的 ±0.060 m 范围，与上一层实测高度的变化方向须一致且幅度至少 0.045 m。条件须持续 0.30 仿真秒并包含至少三个读数。顶部平台的取样从 x = 3.56 m 开始，让第一级下行使用进入平台后的机身高度作为参考。通过全部六级验收后，导航发送零速度并等步态回到 `idle`，在远侧落地高度稳定后报告 `succeeded`。证据话题保存起点、六级验收和最终落地的带时间戳位姿，用于复核。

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
