# Go2 RL Lab 台阶实验

**当前验收请看[隔离楼梯平滑控制](rl-flow.md)和[航向基线](rl-standard.md)。** 本页的训练和回归采用 72 cm 踏面与 85 cm 平台的旧任务。旧场景运行参数会启用助稳，不用于新楼梯验收。

本页记录的是独立 RL 策略训练、分析和对照实验，适用于 ROS 2 Jazzy 与 Gazebo Harmonic。项目展示入口的选择规则是：前后左右移动、转向、导航、楼梯平台行走及其他非上下台阶动作使用 CHAMP；上阶和下阶时才切换到 RL，回到平台或地面后使用 CHAMP。下文的 `scripts/rl` 独立实验运行器可为策略研究显式启动 RL，其整段试验配置不代表项目展示入口的控制选择。

## 本机与依赖

2026-12-13 这次测试使用原生 Ubuntu 24.04.4，`systemd-detect-virt` 返回 none。i9-12900H，20 个逻辑处理器，内存 15 GiB，根分区初始余量约 8.9 GiB。ROS 2 Jazzy，Gazebo Sim 8.15.0，Python 3.12.3。宿主机 `nvidia-smi` 识别 RTX 3070 Ti Laptop 8192 MiB，驱动 595.112.07，显示支持 CUDA 13.2，复查时空闲 7827 MiB。CUDA Driver API 初始化成功且枚举到 1 块 GPU。沙箱看不到设备节点。未找到 nvcc、Docker、系统 Python 的 torch、Isaac Sim、Isaac Lab、Newton 或 Warp。没有把驱动支持版本当成已安装的 CUDA 工具链。

上游整套训练依赖 Isaac Lab 3.0、Isaac Sim 6.2 和 GPU，原训练配置为 16384 个环境，每环境 24 步，Newton MJWarp。考虑磁盘余量及安装规模，本次未安装全套 Isaac 环境，也没有测试 8 GiB 能带多少并行环境。实际走 CPU ONNX 推理和 CPU MuJoCo 策略搜索。Gazebo 采用无界面模式，未测 GUI 性能。

已有工程先按主 README 配齐 ROS、Gazebo、ros2_control 与机械臂。首次安装还需 git、curl、python3-venv、python3-numpy、python3-yaml 及 ros-jazzy-forward-command-controller。本机使用已有的 `.preflight` 依赖回退和 symlink install。更新本机已有工作区可运行

```bash
bash scripts/rl/prepare.sh
bash scripts/fetch_go2.sh
source scripts/use_workspace.bash
colcon build --base-paths src --symlink-install --executor sequential \
  --packages-select gz_quadruped_hardware me332_go2 me332_nav me332_project
source scripts/use_workspace.bash
```

全新 checkout 用主 README 的 `bash scripts/build_ubuntu.sh` 完成首次全量编译，再运行 `bash scripts/rl/prepare.sh`。务必重编译底层硬件插件，否则旧二进制不会执行转速限矩。插件仅对带 RL 参数的 12 个关节启用该曲线。Python 独立环境在 `.local/rl/env`，复用系统 ROS 库，固定 numpy 1.26.4、onnxruntime 1.32.0、mujoco 3.5.0。主工程无需激活虚拟环境。可用环境变量 `ME332_RL_ROOT` 指向整套本地依赖目录。

## 模型与接口

* [上游版本 6c95d9f](https://github.com/wty-yy/go2_rl_lab/tree/6c95d9feef4814c25eb6536e61bb38e1d1d718d4) 的 [部署参数](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/deploy/deploy_mujoco/config.yaml) 与 [推理循环](https://github.com/wty-yy/go2_rl_lab/blob/6c95d9feef4814c25eb6536e61bb38e1d1d718d4/deploy/deploy_mujoco/deploy_go2.py) 决定关节顺序、默认角度、缩放和 PD。官方 Go2 模型质量参数保留，未改工程底盘质量。
* [go2-mixed-moe-cts，mixed1.3.2resume 第 82500 轮](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_lab/2026-10-13_15-35-09_mixed1.3.2resume_82.5k_0.6929)。下载脚本校验源码提交、配置及文件 SHA-256。训练检查点的哈希与导出配置一致，TorchScript 与上游 Git LFS 指针一致。训练 YAML 的楼梯宽度参数 step_width 为 0.31 m，平台 3 m，上下行高度范围 0.05–0.257 m，所以还需在项目踏面和平台尺寸上验证。
* 关节状态、IMU 和里程计分别来自 `/joint_states`、`/imu_sensor_broadcaster/imu` 和 `/odom`。以关节时间戳调度，目标 50 Hz，底层 500 Hz。机身系前、左、上为正，IMU 的 xyzw 转为 wxyz 后逆旋转世界向下单位向量。速度指令来自 `/cmd_vel`。单帧顺序为角速度 ×0.25、投影重力、指令 ×[0.5,1,1]、关节相对角、关节速度 ×0.05、上次策略动作。各组分别保留从旧到新的 10 帧，启动补零。ONNX 输入 obs 为 [1,450]，内含归一化，输出 actions 为 [1,12]。
* 每腿依次为 hip、thigh、calf。策略顺序 FL、FR、RL、RR，控制器顺序从 YAML 读取，本项目为 FR、FL、RR、RL。左髋 +0.1，右髋 −0.1，前大腿 0.8，后大腿 1.0，小腿 −1.5 rad。输出限于 ±100，目标角为默认角加 0.25 倍动作。启用修正层时，上一动作反馈为修正后的策略输出。低通在电机目标侧执行。行走 PD 为 25 和 0.5，按转矩方向限幅 20.2 或 23.4 N·m，13.5 到 30 rad/s 线性降到零。Gazebo 和 MuJoCo 的转子惯量、关节摩擦、接触和通信延迟仍有差异。
* 零速度或 0.30 仿真秒无新指令时，0.6 秒内从实测关节平滑过渡到站姿，保持增益 130 和 5。站稳由连续 0.35 秒位姿窗口确认。行走期间传感器过期、关节间隔达到 120 ms、时钟倒退、异常姿态、非有限数或推理异常会锁定停车，保持最后有效姿态并报告 blocked，需重新启动该仿真。未对真实硬件验证。起步等待传感器同步，启动阶段不接收提前发来的移动指令。

## 推理核对与速度反馈

导出一致性测试（本地记录）用 512 帧固定随机输入对照 TorchScript 和 ONNX，各特征组的十帧历史完全一致。最大动作绝对误差 0.000152588，超过最初的原始动作阈值 0.0001。按部署的 0.25 倍缩放为 0.00003815 rad，低于随后采用的电机目标误差 0.00005 rad。该测试中 CPU 推理 P50 / P99 为 2.48 / 4.37 ms。实际 Gazebo 运行以控制周期日志为准。

最终版本从最近 8 个里程计位置估算机身前向速度。仅在正向指令下，超过目标 0.035 m/s 的部分乘以 1.4 从指令扣除，下限 −0.12 m/s。没有施加机身制动力。原始 ONNX 基线测试早于该功能，当前关闭修正层只会去掉修正系数。标准迷宫短踏面试验还可通过基础启动文件的 `rl_rate_z:=imu_delta` 选择 Z 轴角速度差分，默认 `gyro`。

## 运行

```bash
source scripts/use_workspace.bash
rl_args=(stair_controller:=rl crossing_speed:=0.20 rl_alpha:=0.65 \
  rl_head:="$PWD/src/me332_go2/config/rl_residual.json")
# 正式展示入口在平地使用 CHAMP，仅过阶阶段使用 RL
ros2 launch me332_project stairs.launch.py "${rl_args[@]}"
# 语音搬运展示入口同样仅在过阶阶段使用 RL
ros2 launch me332_project speech_transport.launch.py "${rl_args[@]}"
```

一次只启动一套场景。可传 `gui:=true`。用 `rl_head:=none` 选择冻结的原始模型，`rl_alpha:=1.0` 关闭低通。这两项是未传参时的默认值。0.65 表示 65% 新目标和 35% 上次下发目标。默认导航速度为 0.12，复测显式指定 0.20 m/s。正式入口在楼梯上行和下行时使用 RL，普通移动仍使用 CHAMP。台阶模式保留项目原有的横滚、俯仰和航向力矩辅助，横纵阻尼均关闭。过阶靠足地接触，无机身平移或升降外力。原六级证据、通道、航向、时间和停车判据不变。RL 在第六次验收后继续行至 x ≥ 6.24 m 才制动，给收腿回移留余量，停稳仍需 x ≥ 6.08 m。

## 训练与复测

```bash
source scripts/use_workspace.bash
# 可选，需 CPU 版 PyTorch。本机复用已有 2.15.0+cpu
PYTHONPATH="$PWD/.local/gesture-tap/deps:$PYTHONPATH" .local/rl/env/bin/python scripts/rl/check_export.py
.local/rl/env/bin/python scripts/rl/course.py
out="$(mktemp -d "$PWD/.local/rl/repeat.XXXXXX")"
OPENBLAS_NUM_THREADS=1 .local/rl/env/bin/python scripts/rl/train.py "$out/train" \
  --seed 332 --population 12 --generations 6 --workers 3
# 下列脚本要求输出子目录尚不存在。确保 ROS_DOMAIN_ID 未被其他运行中的 ROS 节点占用。
export ROS_DOMAIN_ID=179
args=(stair_controller:=rl crossing_speed:=0.20 rl_alpha:=0.65 rl_head:="$out/train/best.json")
python3 scripts/rl/trial.py --flat --repeat 3 "$out/flat" "${args[@]}"
python3 scripts/rl/trial.py --repeat 3 "$out/stairs" "${args[@]}"
python3 scripts/rl/trial.py --cargo --repeat 3 "$out/cargo" "${args[@]}"
python3 scripts/rl/trial.py --repeat 2 "$out/classic"
python3 scripts/rl/trial.py --cargo --repeat 2 "$out/classic_load"
python3 scripts/rl/metrics.py "$out"/{flat,stairs,cargo,classic,classic_load} > "$out/results.csv"
```

原版复测将 args 中的 rl_head 改成 none。平地使用综合场景的直通道，指令为 0.20 m/s，里程计满 2 m 发零速并等 idle。过阶复用 me332_steps 和 me332_steps_cargo。携物由测试节点直接发布 transport / red 语义请求，经过原有抓取、收拢、检查夹持和净空、过阶、放置服务。没有测试麦克风或识别器。仿真时钟、实际耗时、姿态和红块观测保存在各次 run.json，失败细节在 launch.log。运行器只结束自己创建的进程组。结束时日志里的 SIGINT 和退出码 −2 不作为任务结论。

## 训练范围

完整训练记录在本机 `evidence/rl/train/`。固定上游 ONNX，使用交叉熵法优化六个左右对称的动作修正系数，输入包含机身纵向重力分量和关节速度，输出每关节最多修正 0.08 rad。原始大模型与优化器参数未改动。奖励计入逐级数和完成情况，并惩罚速度误差、倾斜、角速度、横向偏差、停顿和倒退。每代 12 组候选各跑两趟，前三代仅空载，后三代各一趟空载和带载。随机化起点、摩擦、关节阻尼和转子惯量。使用 900、901 验证，选中第 6 代，2000 至 2004 独立测试。训练和验证使用同一份上游碰撞模型，去掉仅用于渲染的 LFS 网格。直接从 SDF 提取地面和五个实体踏台，涵盖三级上、平台、三级下、远端平地。

MuJoCo 中按 arm.xacro 和收拢运动学放置各连杆等效惯性箱，总质量 0.481 kg，带载另在夹持点刚性附加 0.032 kg。没有模拟手臂摆动和夹持脱落，也没有 Gazebo 的助稳力矩、后加的目标低通和站姿制动。MuJoCo 用六级证据和零速度后的低速落地判定筛选，最终验收以 Gazebo 为准。留出集原版和修正版均为空载 5/5、等效带载 5/5，空载平均模拟时长由 34.30 降至 31.02 s，带载由 34.08 降至 30.95 s。平均倾斜减小，横滚和俯仰合成角速度略增。修正层不能单独解决 Gazebo 中的速度突增。

若需继续从上游神经网络参数训练，需在有足够空间的 NVIDIA 环境按固定提交 README 安装 Isaac Sim 6.2、Isaac Lab 3.0、项目及对应 RSL-RL，补齐 Git LFS 资产。可从项目根记录 `ckpt="$PWD/.local/rl/model_82500.pt"`，进入 `.local/rl/go2_rl_lab` 后用 `./go2_rl_lab.sh --train --task go2-mixed-moe-cts --resume --checkpoint "$ckpt" --num_envs 64` 做小规模恢复检查。此命令仍是上游混合地形，未在本机执行。要做全网络专项训练还需将上述 SDF 碰撞几何、机械臂惯量和夹物条件移植到 Isaac 任务，重新导出并核对接口和哈希。不能将已有的 JSON 修正系数作为训练器的 .pt 检查点。

## 原长踏面场景回归记录

[41 次逐趟记录](rl-long-course.csv)保留了开发过程中的失败、启动异常及超时。不同阶段的起步等待、滤波、制动余量和速度反馈有调整，不能把所有差异归因于训练。平地单独复测与原长楼梯均不计入标准迷宫空载通过次数。

|阶段|平地|空载全程|红块搬运全程|主要观察|
|---|---:|---:|---:|---|
|原逐腿 classic|未测|0/2|0/2|空载到第 4、5 级，转移与落脚失败。携物均到第 5 级，后腿站立或净空检查失败|
|冻结模型 base|2/2|2/2|0/2|带载在第 4、3 级后丢失下阶证据|
|只加修正系数 tuned|2/2|0/2|1/2|空载到第 5、1 级。两次带载期间制动余量有调整|
|低通调试 smooth|2/3|2/3|1/3|含启动阻塞，另有一次带载第 3 级后失败|
|单独低通 filtered|未测|1/2|1/2|一半试验未完成|
|速度反馈前 level_final 与 stairs_final|3/3|0/3|未测|调整起步等待后平地通过，楼梯仍漏过末级判据|
|修正系数、低通、速度反馈 feedback|未单测|3/3|2/3|在同一控制器下完成起点平地、上下阶与远端停车。红块第 2 趟未停稳|

最终空载三次行走段分别为 26.010、23.596、24.004 仿真秒和 26.354、23.700、24.095 实际秒，平均速度分别为 0.2065、0.2255、0.2229 m/s。逐腿空载两次在失败前平均约 0.030、0.026 m/s，无法比较成功完赛用时。红块第 1、3 趟完成抓取、运输和放置，完整任务分别耗时 44.846、45.288 仿真秒。第 2 趟有六级记录但回移至 X=5.9942 m，低于 6.08 m，96 实际秒超时，不计成功。长场景 CSV 的停顿和后退覆盖起步至停稳或失败，含制动回移，口径不同于短场景的楼梯区间。

本机保留 训练参数（本地记录）、196 条 rollout 记录（本地记录）、每代系数和最终检查点（本地记录）。工程的 [rl_residual.json](../src/me332_go2/config/rl_residual.json) 与选出的检查点一致。标准迷宫的短踏面没有运行训练，也没有按该场景验证夹持物或逐腿控制器。
