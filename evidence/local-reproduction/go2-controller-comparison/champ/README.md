# Go2 CHAMP 平地步态

项目平地入口默认加载 `1cc7895` 的选定配置。摆腿高度 18 mm，支撑时间 0.27 秒，四向前馈按前进、后退、左转、右转分别为 0.91、1.025、0.955、0.922。跟踪器使用 Gazebo 模型里程计 `/odom`。项目使用[步态与跟踪参数](../../../../src/me332_go2/config/champ/)，控制库的 SHA-256 前缀为 `e8891b2e`。

正常运行迷宫导航用 `ros2 launch me332_project demo.launch.py`，手势行走用 `ros2 launch me332_project gesture_demo.launch.py`。平地入口在暂停状态激活控制器，再观察机身站稳后放行速度指令。两个项目演示保留各自的场景设置和姿态平衡辅助。四向精度按原平地场景、关闭平衡辅助进行验收。新工作区首次按仓库 README 的安装流程编译，其中 `bash scripts/prepare_champ.bash` 恢复固定版本的控制器和足力插件。

从项目根目录运行。程序先核验站稳，再依次测试前进、后退、左转和右转。

```bash
source scripts/use_workspace.bash
champ="$PWD/evidence/local-reproduction/go2-controller-comparison/champ"
source "$champ/install/local_setup.bash"
export ROS_DOMAIN_ID=206 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_IP=127.0.0.1 GZ_PARTITION="me332_project_per_foot_$$"
out="$(mktemp -d /tmp/me332-champ-per-foot.XXXXXX)"
python3 -Bu "$champ/run_probe.py" --output "$out" forward reverse left right
```

默认探针与项目运行入口读取同一组参数。对照原逐足版时，给 `run_probe.py` 加 `--controller-variant per-foot`。显式实验沿用 `--controller-variant environment`。

[原配置与选定版逐趟对比](tuning/per-foot-accuracy-dec10/validation-a-comparison.md) · 四向验收录像（本地记录） · [项目接入验证](tuning/per-foot-accuracy-dec10/project-adoption/RESULTS.md) · [冻结配置复现说明](tuning/per-foot-accuracy-dec10/REPRODUCE.md)

课程展示分支保留了项目使用的配置、补丁与复现脚本。旧对照实验的原始数据和录像仅在本地归档。
