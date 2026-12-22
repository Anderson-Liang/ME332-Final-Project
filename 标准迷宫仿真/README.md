# 标准迷宫地图

课程 TA 最终给定的平地迷宫。文件为 [标准迷宫仿真.sdf](标准迷宫仿真.sdf)，Gazebo 世界名为 `standard_maze_flat`。6 × 6 网格从 (0, 0) 通向 (−6, −6)。起点有红、绿、蓝三球，三处 0.32 m 窄缝在规划时封闭。

在已经编译的项目根目录运行整机导航与抓放验收。只看本图时使用以下命令。

```bash
python3 scripts/course_acceptance.py flat --gui --map standard
```

省略 `--map standard` 后，第一张图通过验收且 Gazebo 和 RViz 退出后会接着启动[岔路回溯迷宫](../src/me332_nav/worlds/me332_backtrack.sdf)。第二张图沿用本图的起终点圆盘和三个球，重新从空白地图探索。无窗口运行两图使用 `python3 scripts/course_acceptance.py flat --map both`。

本目录中的 `./启动仿真.sh` 仅打开地图。加分任务使用[标准台阶迷宫](../标准迷宫台阶仿真/README.md)。`楼梯隔离测试.sdf` 和 `地图预览.png` 仅供历史调试参考。
