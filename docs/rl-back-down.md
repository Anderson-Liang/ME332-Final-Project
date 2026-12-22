# Go2 在平台换向并倒退下三级

本页的 `scripts/rl/isolated.py` 命令用于独立策略实验。正式展示入口在地面接近、普通移动和平台行走时使用 CHAMP，仅在上下阶时使用 RL。

2026-12-13，带自研机械臂、夹爪空载。只使用[标准迷宫的隔离楼梯](../标准迷宫仿真/楼梯隔离测试.sdf)。每趟新建仿真，从地面正向上三级，保持机头朝向，倒退下原来的三级，在出发侧平地停稳。朝东、朝西各 3 趟，最终设置 **6/6** 完成。另做的正向过梯是从一端上、从另一端下，结果单列。

左右对照视频（本地记录） · [倒退逐次数据](rl-back-down.csv) · [正向回归](rl-back-forward.csv) · 原始记录（本地记录）

视频左侧是原设置，右侧是最终设置，依次播放东 1 和西 1。用 Gazebo 的原始连杆位姿记录重绘，按仿真时间正常速度播放，图中负数为倒退。两侧起步对齐到一个视频帧内。画面结束代表对应录像结束。下图按机身位置对齐，使用后退速度的正值。

![同一段台阶的速度对比](rl-back-down.png)

## 复现

按[安装说明](go2-rl-stairs.md)准备工作区、策略和只读碰撞记录插件。在项目根目录运行以下命令。每次创建新目录，保留原记录。

```bash
source scripts/use_workspace.bash
out="$(mktemp -d "$PWD/.local/rl/back.XXXXXX")"
python3 scripts/rl/isolated.py "$out/back_margin" --smooth --back-down --trace --repeat 3 --domain 216
gz sim --playback "$out/back_margin/east1/replay"
```

单趟用 `--direction east --repeat 1` 或 `--direction west --repeat 1`。去掉 `--back-down` 后按原路线向前通过整座楼梯。运行以下命令可关闭倒退补偿、恢复原换向点，在同一版代码上对照。四元数修正仍保留，原版数据保存在 `evidence/rl/back_base`。

```bash
python3 scripts/rl/isolated.py "$out/back_base" --smooth --back-down --trace --repeat 2 \
  --reverse-descent 0 --turn-at .675 --domain 210
python3 scripts/rl/back_report.py "$out/comparison" "$out/back_base" "$out/back_margin"
```

手动通过 `me332_go2 base.launch.py` 使用已配置的 RL 台阶控制器时，需显式传入 `rl_reverse_descent:=0.10`。通用启动默认值是 0，隔离测试的 `--smooth --back-down` 会自动启用。该组合还使用 `rl_alpha:=0.65 rl_rate_z:=imu_delta rl_descent:=0.08 rl_ascent_trim:=0.025` 和原有 `rl_residual.json`。换向位置由试验脚本控制，手动驾驶不会自动换向。完整启动参数在每趟的 `run.json` 中。

## 迟滞与修正

- 原设置在换向后约 0.068 秒就达到最前位置。持续掉速发生在后腿低、机头抬起时。倒退请求为 −0.20 m/s，原策略输入保持 −0.20 m/s，实测区段均速只有 0.117 m/s。
- 首次试加补偿后，朝东输入能到 −0.30 m/s，朝西仍只有 −0.20 m/s。里程计四元数按 wxyz 构造，旧速度投影却按 xyzw 拆分。已统一成 wxyz 并测试 0°、90°、180° 下的进退符号。修正也影响正向调速。
- [控制代码](../src/me332_go2/me332_go2/rl_policy.py)用最近 8 帧里程计计算沿机身前轴的水平速度。只有已在倒退、指令为负且重力前向分量低于 −0.12 时才渐增补偿，达到 −0.25 时倾角权重饱和。速度接近目标时淡出，超过目标 0.02 m/s 时补偿为零。最大增量取 0.10 m/s 和请求幅值一半中的较小者，保留 0.60 m/s 指令限幅。未将正向残差权重用于倒退，未重训或放宽停车、失联、跌倒保护。
- 初版换向点为 0.675 m。东 1 在平台上换向时，右前小腿接触平台 0.378 秒，按运动学估计前足最远到 0.984 m，超出平台远端 0.95 m。当时补偿尚未启动。[试验脚本](../scripts/rl/isolated.py)将允许换向的位置提前到 0.620 m，仍要求最后方足达到 0.36 m、最前方足小于 0.95 m、机身高于 0.58 m。实际换向点 0.620–0.669 m，最远足位置 0.920 m。六趟没有小腿或其他非足部碰撞记录。
- 记录顺序为原设置 `back_base`、试加补偿 `back_pilot`、修正速度投影 `back_final`、提前换向 `back_margin`。最后一组是当前推荐值。所有组都保留在逐次表中。没有使用外力助稳、传送、地形改动或真实接触反馈来驱动策略。

## 实测结果

|指标|原设置 4 趟|仅修正投影并补偿 6 趟|最终设置 6 趟|
|---|---:|---:|---:|
|完整往返停稳|4/4|6/6|6/6|
|从发出倒退指令到停稳，秒|11.38|9.05|8.73|
|同一段后退均速，m/s|0.117|0.188|0.188|
|同一段低速累计，秒/趟|3.83|0.008|0.05|
|含落地过渡的低速累计，秒/趟|3.93|0.095|0.105|
|全程仿真时间，秒|19.08|16.71|16.31|
|全程实际运行时间，秒|19.11|17.30|18.06|
|发出停车指令后的平均后移，厘米|4.14|3.69|3.71|
|最大全程俯仰绝对值，度|22.52|23.71|24.95|
|小腿碰台次数，按趟计|0|1|0|

同一区段取机身从底阶边缘内侧 0.52 m 倒退到外侧 0.25 m。速度用 200 ms 居中位移差计算，按 10 ms 插值累计低于 0.12 m/s 的时间。扩展区间从倒退指令后 0.30 秒一直到制动前 0.10 秒，避免把换向过零和主动停车计为迟滞。仿真及实际时间都从地面起步到停稳确认，排除启动与回收。部分独立仿真并行运行，实际时间受主机负载影响。

|机头方向与趟次|全程仿真秒|实际秒|换向至停稳秒|扩展区间低速秒|最大横滚 / 俯仰 / 偏航误差，度|
|---|---:|---:|---:|---:|---|
|东 1|16.184|19.514|8.670|0.14|4.82 / 22.70 / 2.14|
|东 2|16.898|17.783|8.908|0.00|5.53 / 22.30 / 1.97|
|东 3|16.116|18.346|8.874|0.17|5.48 / 21.21 / 1.94|
|西 1|16.252|16.588|8.534|0.16|4.74 / 23.70 / 1.69|
|西 2|16.014|18.289|8.772|0.15|6.01 / 21.20 / 1.79|
|西 3|16.422|17.834|8.636|0.01|5.29 / 24.95 / 1.96|

每趟均核对实际碰撞顺序、四足换向前都曾接触平台、起终点各半秒四足地面支撑比例至少 98%、安全门与回放数据库。50 Hz 推理，最大间隔 22 ms。最后六趟最大横偏 3.39 cm。倒退后达到最前位置仍需 0.068–0.102 秒，移动段最低速度 0.075 m/s，末级到平地仍有瞬时减速。原始整程 0.2 秒分箱中，东 3、西 2 各有一个跨换向的反向或低速窗口，西 3 上行有一个轻微回退窗口。倒退区段未出现停止或走反。正向直通过梯回归 6/6 到远端停稳，平均仿真 16.00 秒，仍有小腿接触。没有验证载物、真机或其他楼梯。

## 审核与重建

每趟保存 `path.csv`、`actor.csv`、`contacts.csv`、`aligned.csv`、`post_stop.json`、`launch.log` 与 `replay/state.tlog`。停稳且附加记录结束后脚本发送 SIGINT 回收独立进程组，日志末尾可见 KeyboardInterrupt。对照表和视频可按以下步骤重建。

```bash
source scripts/use_workspace.bash
out="$(mktemp -d "$PWD/.local/rl/video.XXXXXX")"
python3 scripts/rl/back_report.py "$out/report" evidence/rl/{back_base,back_margin,back_final,back_pilot}
python3 scripts/rl/flow_report.py "$out/forward" evidence/rl/back_forward
export MUJOCO_GL=egl LP_NUM_THREADS=4
.local/rl/env/bin/python scripts/rl/replay_video.py "$out/back-base.mp4" evidence/rl/back_base/{east1,west1}
.local/rl/env/bin/python scripts/rl/replay_video.py "$out/back-margin.mp4" evidence/rl/back_margin/{east1,west1}
ln -s "$PWD/evidence/rl/back_base" "$out/back_base"
python3 scripts/rl/flow_video.py "$out/back-comparison.mp4" evidence/rl/back_margin "$out/back-margin.mp4" --back-down --baseline "$out"
```
