# 自然语音搬运综合入口

此入口执行一个或两个连续的独立台阶场景语音搬运。SenseVoice 离线识别 WAV 或麦克风录音，规则解析器提取单一颜色以及抓取、过台阶、对侧放置意图，ROS 任务节点控制 Gazebo 中的机械臂和底盘。两条任务在同一个 Gazebo 实例内串行完成。该场景使用 `me332_steps_cargo.sdf`，不调用 Qwen 或标准迷宫地图。

## 启动

在项目根目录执行，并使用尚不存在的路径作为输出目录。

```bash
source scripts/use_workspace.bash
.venv-perception/bin/python scripts/speech_acceptance.py \
  --audio evidence/interactions/synthetic-windows-huihui-mandarin-red.wav \
  --output outputs/speech_trial_01
```

连续任务示例要求第二段录音指定不同颜色。第一条任务返回并重新确认待机后才发送第二条。

```bash
.venv-perception/bin/python scripts/speech_acceptance.py \
  --audio evidence/interactions/synthetic-windows-huihui-mandarin-red.wav \
  --second-audio .local/speech-comparison/aishell3-batch/aishell3-blue-33.wav \
  --output outputs/speech_continuous_01
```

示例 WAV 是合成普通话，适合检查链路，不能代表真实麦克风验收。WAV 格式须为 16 kHz、单声道、16 位 PCM。使用麦克风时，将 `--audio ...` 替换为 `--mic --mic-seconds 8`，录音最长 30 秒。可增加 `--gui` 打开 Gazebo 窗口。启动程序需要 ROS 2 和 Gazebo 进程间通信权限，并需先安装项目模型及依赖。

验收脚本默认显式传入 `rl_alpha=0.65`、`crossing_speed=0.20`，加载 `src/me332_go2/config/rl_residual.json`。`speech_transport.launch.py` 的默认参数采用相同数值，并从已安装的 `me332_go2` 包中查找该配置。参数仍可显式覆盖。正式入口使用默认台阶参数完成了红、蓝录音连续搬运，本机证据位于 `evidence/voice-default-continuous-1797363654568657383/`，不包含在 Git 仓库中。使用 `scripts/speech_default_recheck.py` 可复验默认入口，记录源码快照和控制器状态回读。

地面接近、平地移动、顶部平台行走及放置后的回程均使用 CHAMP。每次越阶按 CHAMP 接近、RL 上阶、CHAMP 顶部平台、RL 下阶、CHAMP 落地的顺序完成四次控制器切换。切换前核对实际足端支撑、位置、姿态和速度，切换时互斥停用与激活控制器，并回读确认所有权。RL 仅用于上阶和下阶。安全检查或切换失败时停止运动并报告失败，实际控制器状态以对应日志和回读结果为准。

长台阶默认启用姿态平衡和航向辅助，侧向和纵向阻尼默认关闭。可以通过重复 `--launch-arg 参数:=值` 调整 ROS 启动参数。入口随机选择 ROS 域，并创建独立 Gazebo partition。随机域可能与其他程序碰撞，可通过 `--domain` 指定未使用的域。

## 结果与判断

每次输出目录包含音频副本、`result.json`、`launch.log` 和 ROS 日志。连续任务的汇总文件含两条记录，每条分别保存音频 SHA-256、转写文本、解析请求、不同的请求编号、状态事件、放置结果及回程确认。放置后机器人通过 CHAMP 绕过楼梯回到取物位置。任务节点检查导航重新进入 `idle`、控制器独占、空夹爪、机械臂收纳位和反馈新鲜度后才确认成功及接受下一条请求。

验收脚本只接受与当前 `request_id` 对应的终态。第一条成功后，还需收到 `state=idle` 且 `previous_request_id` 与第一条请求一致的详细回执，才会发送第二条。普通状态话题上的 `idle` 和其他请求的详细回执均不能确认本次恢复。第一条失败时第二条记录为 `not_run`，不会继续派发。仅接收请求或进入执行状态不算成功。

无终态时记录 `timeout`，启动失败、异常和中断也分别记录。如果任务成功但缺少对应的回程待机回执，记录 `recovery_timeout`。进程退出码只有所有请求完成且最后回程状态确认后才为零。默认每项任务超时时间是 600 秒，可用 `--timeout` 修改。中断或结束后入口关闭自己启动的仿真进程组。

任务成功要求越阶导航成功、放置服务成功以及上述回程和重新待机检查全部通过。详细的控制与机械臂日志位于 `launch.log`。如需判断物块的最终位置或生成视频，还需要额外记录相应的观测数据。

## 范围

这一入口不替代标准迷宫的语音与 Qwen 入口，也没有验证标准迷宫场景的抓取或完整语音任务。真实麦克风需在有可用输入设备的环境另行验证。楼梯阶段的 RL 仿真运行可能有成功率差异，每次以对应的结果文件和日志为准。
