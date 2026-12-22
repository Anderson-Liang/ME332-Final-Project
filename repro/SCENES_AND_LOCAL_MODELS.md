# 场景来源与项目训练模型补充

本文件补充 `repro/README.md` 中的环境与资产清单。场景文件核对日期为 2026 年 12 月 17 日。

## 课程验收使用的两张地图

按项目组确认，TA 最终给定的是标准迷宫。标准台阶迷宫是项目组在该迷宫上增加越障测试的版本。

| 课程用途 | 文件和 Gazebo 世界名 | SHA-256 |
| --- | --- | --- |
| 基础导航、抓放 | [标准迷宫](../标准迷宫仿真/标准迷宫仿真.sdf) · `standard_maze_flat` | `a5c1704c27794d403e04c17195dbaa6fb73e4b1a196317b37097083e0ac9686e` |
| 台阶、自然手势、语义搬运 | [标准台阶迷宫](../标准迷宫台阶仿真/标准迷宫台阶仿真.sdf) · `standard_maze` | `f91b45d673baf362baba1beacb9da3580c4f945fc611483c4f9e842f54a22221` |

两图的地面、墙体、起终点平面坐标和起点三色球位置一致。台阶版将起点标志改为顶面离地 1 毫米的纯视觉标志，给起点三球增加接触传感器，并在东侧增加红球、绿圆柱、蓝方块及双向三级台阶。终点圆盘保留碰撞体。

台阶版与 [导航包内的副本](../src/me332_nav/worlds/me332_standard_stairs.sdf) 逐字节一致。`scripts/course_acceptance.py` 启动前会校验安装后的副本、两图的墙体、窄缝、物体尺寸及踏面与控制器坐标。

Qwen 的早期 Combined 训练还使用综合场景 [自制楼梯迷宫混合地图](../src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf)，Gazebo 世界名为 `me332_combined`。该场景在标准迷宫建成前把楼梯、迷宫和搬运目标合并，用于测试早期训练效果。对应的数据和模型见 [`data/speech_semantics/README.md`](../data/speech_semantics/README.md)。

## 保留的历史世界文件

`repro/scene-sources/` 保存了早期下载的两份世界文件，供比较不同仿真格式时使用。课程验收入口使用上表的两个 SDF。

| 文件 | 格式 | SHA-256 |
| --- | --- | --- |
| `scene-sources/me332_final_project_ign.world` | SDF 1.8，Ignition/Gazebo，世界名 `default` | `a414b8d8df3aef7577fc32057ee3de758e5e7364cde429e45da16889d56acd0d` |
| `scene-sources/me332_final_project_classic.world` | SDF 1.7，Gazebo Classic，世界名 `default` | `349747daac9fe32be8df6d706a47d0a9cc23e9d0d8694c07faf67842e7a841e8` |

## 项目训练产物

项目训练的手势权重和两份语义 LoRA 已从被忽略的 `models/` 复制到 `repro/project-trained-assets/`。该目录没有被当前 `.gitignore` 忽略，三个权重都随仓库提交。

| 文件 | 用途 | SHA-256 |
| --- | --- | --- |
| `project-trained-assets/gesture_areslstm_right.pt` | 左右手共用的手势识别权重 | `5a7b2f4e6a2e3d66de02bc31836be92a5e02e3983ab703b2594da42f70ba47c9` |
| `project-trained-assets/maze.lora.gguf` | 标准迷宫语义 LoRA 适配器 | `5f0c7e5e4d35b9390618d89cf701eec9a6b5fb5f960f7648992640dc4be8c9f3` |
| `project-trained-assets/combined.lora.gguf` | 早期 Combined 综合场景语义 LoRA 适配器 | `df59641cfca9c3cd1b12cd95c15c70078d0e84ecd2f945d5989b7bdb55b6f222` |

换机时先保留本目录，再在项目根目录执行以下命令。脚本核验来源与目标文件的 SHA-256，已存在同版本文件时跳过，遇到不同内容则停止并保留目标。

```bash
python3 repro/restore_project_models.py
python3 repro/check_assets.py --feature gesture
python3 repro/check_assets.py --feature semantic
```

这些检查还需要 MediaPipe、Qwen 基础模型及 llama.cpp 等资产，下载地址、固定版本和其他重建说明见 `repro/README.md` 与 `repro/assets.json`。项目训练权重副本用于恢复推理。Qwen 两套数据与切分文件也已提交，完整 GPU 微调器和训练时环境仍需单独准备。

## 当前边界

ROS 与 apt 依赖没有软件源快照，尚未在干净系统完成全量重建。上述三份项目训练权重已由 Git 跟踪。其余本机模型、手势留出片段和运行时的换机准备见 [环境复现说明](README.md)。
