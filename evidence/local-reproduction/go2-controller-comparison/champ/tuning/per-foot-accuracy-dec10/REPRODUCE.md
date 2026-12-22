# 原逐足版独立复测

以下命令仅适用于保留完整实验归档的开发环境，依赖本地证据提交 `f1f118f`、保留的原始对照记录及运行环境。从 ROS 2 工程仓库根目录运行。锁定配置 A 在四动作独立验收前提交于 `1cc7895`，直接使用原逐足控制库 `e8891b2e`。每趟启动独立 Gazebo，按原站稳门槛启动，原速度、方向、指令时长和两秒停止窗均沿用基线。需要本机已保存的原版 ROS 覆盖层和 Gazebo 依赖。

```bash
d=evidence/local-reproduction/go2-controller-comparison/champ/tuning/per-foot-accuracy-dec10
work="$(mktemp -d)"
bash "$d/replay_locked.bash" "$work/trials" 202
python3 -B "$d/score_batch.py" "$work/trials" "$work/scored" \
  --phase validation --code 1cc7895 --gait "$d/profiles/swing018.yaml" \
  --tracking "$d/locked-a/tracking.yaml" --change forward_scale=0.91 \
  --change reverse_scale=1.025 --change turn_left_scale=0.955 --change turn_right_scale=0.922
```

本分支保留了[步态配置](profiles/swing018.yaml)和[跟踪参数](locked-a/tracking.yaml)。新目录应与已有验收输出分开，避免把先前完成的趟次算进新批次。筛选期间各方向可单独标定，最终四向数据都取自同一冻结配置。沿用原版的 Gazebo 模型里程计反馈；横向误差和直行终点偏航单列。停步净滑移和最大滑移是水平面上的距离。
