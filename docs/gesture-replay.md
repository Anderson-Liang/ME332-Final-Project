# 统一仿真中的手势录像回放

在项目根目录加载工作区后，可使用之前录制的右手视频，按招手、挥手、压手、抬手的顺序运行识别和动作联动。

```bash
source scripts/use_workspace.bash
ros2 launch me332_project unified_control.launch.py \
  ros_domain_id:=77 gz_partition:=me332_gesture_demo_77 \
  gesture_replay_dir:="$PWD/.local/gesture-areslstm/right-osmo-samples" \
  port:=28123 output:="$PWD/outputs/gesture_replay"
```

启动参数中的 ROS 域、Gazebo 分区和窗口端口需要与其他正在运行的仿真区分开。统一入口默认会选择本机未使用的 ROS 域并生成独立分区，启动日志会打印这两个值。命令中的域、分区和窗口端口为手动指定示例，请根据现场占用情况调整。`model_port` 指向语义模型服务，手势录像回放不依赖该服务。此命令会等待统一仿真就绪，然后依次读取各手势目录中按文件名排序的第一段 MP4。每段经模型识别并发布指令，收到动作成功反馈后才继续。日志中的 `GESTURE_REPLAY ... state=succeeded` 表示对应动作收到成功反馈。录像、模型和感知虚拟环境需要事先存在。

不传 `gesture_replay_dir` 时，入口保持原来的行为。现场相机仍使用 `enable_osmo:=true`，不能与录像回放同时启用。录像测试不能替代现场相机测试。
