# ME332 Go2 仿真、导航与自主操作项目

## 项目简介

本项目面向 ME332 课程的机器人系统综合实践，基于 ROS 2 Jazzy 和 Gazebo Harmonic，在仿真中搭建 Unitree Go2 四足机器人及自研机械臂。项目把机器人描述、步态控制、迷宫导航、抓取放置、视觉手势和中文语音指令整合到同一个 ROS 2 工作区，便于从单项调试逐步复现到课程演示。

当前验证平台为 Ubuntu 24.04 x86_64。仿真环境使用 ROS 2 Jazzy、Gazebo Sim 8（Harmonic）和 Python 3.12。系统 Python 侧还需要 OpenCV、NumPy、SciPy、PyYAML 等 ROS 包依赖，手势和语音功能使用独立的固定版本 Python 依赖。项目主要面向 Gazebo 仿真，没有把控制命令连接到真实 Go2 机器人。

## 可以复现的功能

| 场景 | 功能 | 主要技术 |
| --- | --- | --- |
| 标准迷宫、折返迷宫 | Go2 自主探索、A* 网格导航、机械臂抓放，折返迷宫另查死路掉头和返回岔口 | ROS 2、CHAMP 步态、Gazebo、项目自研导航与夹爪插件 |
| 台阶迷宫 | 首阶前与对侧落地后交接控制器，上阶、顶部平台和下阶连续使用 RL，检查足端接触与承重 | CHAMP 与强化学习策略协同控制、Gazebo Harmonic |
| 手势交互 | 摄像头识别招手、挥手、抬手和压手并发起运动请求 | MediaPipe Hand Landmarker、Pose Landmarker Lite、项目 A-ResLSTM、ROS 2 |
| 中文语音与语义交互 | 语音转写、自然语言解析、任务预览和仿真搬运 | SenseVoiceSmall INT8、Silero VAD、Qwen3.5-4B Q4_K_M、项目迷宫 LoRA、llama.cpp、ROS 2 |
| 验收与回放 | 单项和组合验收，保留任务状态、机器人轨迹及仿真记录 | Python 验收脚本、JSON/JSONL、Gazebo 原生记录 |

平地、楼梯和语义任务可用自动验收脚本运行。实时手势需要摄像头，语音采集需要麦克风。文件处理和离线回放入口不要求实时设备。完整入口及参数见仓库首页 [`README.md`](../README.md)。

## 软件结构

| 路径 | 内容 |
| --- | --- |
| `src/me332_project` | 项目启动入口、任务编排和课程验收所需的 ROS 2 launch 文件 |
| `src/me332_go2` | Go2 仿真模型接入、步态控制、控制器交接和运动接口 |
| `src/me332_arm` | 机械臂、夹爪模型、运动控制及仿真接触确认 |
| `src/me332_nav` | 迷宫、地图和导航逻辑 |
| `src/me332_interfaces` | 自定义 ROS 2 消息、服务和动作接口 |
| `src/me332_interaction` | 手势、语音及自然语言交互节点 |
| `scripts/` | 编译、环境检查、任务验收、资产校验与实验工具 |
| `repro/` | 环境版本、依赖锁定文件、资产清单、场景源文件和模型恢复工具 |
| `docs/` | 各功能的使用说明、实验记录与复现步骤 |
| `标准迷宫仿真/`、`标准迷宫台阶仿真/` | 课程验收用迷宫和台阶场景 |

## 下载后准备环境

建议使用全新或干净的 Ubuntu 24.04 x86_64 环境。克隆项目后先检查操作系统、ROS 2、系统依赖、Python 环境、可选模型资产、CPU 核数、内存与磁盘空间：

```bash
git clone --single-branch --branch course-showcase https://github.com/Anderson-Liang/ME332-final-project.git
cd ME332-final-project
python3 scripts/setup_environment.py --check-only
```

交互式准备环境会展示可安装配置并要求确认。只有输入 `y` 后才会使用 `sudo` 安装系统软件、下载固定版本的上游 ROS 代码并编译项目：

```bash
python3 scripts/setup_environment.py
```

配置档案包括 `core`、`perception`、`rl` 和 `full`。`core` 会准备系统侧的 OpenCV、NumPy、SciPy、PyYAML 和 ROS 构建依赖。`perception` 会校验感知/语音锁定文件中的 Python 包及版本，`rl` 会准备并校验 RL 环境。完整安装可执行 `python3 scripts/setup_environment.py --profile full`，安装计划仍需在屏幕提示后确认。自动化场景可用 `--profile core --yes` 明确授权安装，`--dry-run` 仅展示计划。

安装好基础仿真环境后，可从项目目录运行平地或楼梯场景：

```bash
source scripts/use_workspace.bash
python3 scripts/course_acceptance.py flat --gui
python3 scripts/course_acceptance.py stairs --gui
```

手势、语音、语义大模型和 RL 实验分别依赖额外模型或外部资产。环境脚本会列出清单中缺少的模型。选择相应配置并在安装前确认后，脚本会自动下载并校验该配置所需模型，也可按功能单独下载。已有但不匹配散列的文件会保留，脚本会停止并提示。准备完后可通过 `python3 repro/check_assets.py` 校验文件大小和 SHA-256。

为需要的功能准备模型时，可单独运行模型下载选项。命令会列出上游名称、下载来源和散列校验方式，确认后才会下载。`full` 档案会下载所有模型，包含约 2.74 GB 的 Qwen 量化权重。

```bash
python3 scripts/setup_environment.py --models-only semantic
python3 scripts/setup_environment.py --models-only voice
python3 scripts/setup_environment.py --models-only gesture
python3 scripts/setup_environment.py --models-only rl
python3 scripts/setup_environment.py --models-only all
```

## 性能和设备建议

下面是项目运行建议，不是所有硬件上的性能保证。环境脚本会读取本机配置并提示不足项，硬件建议不会阻止依赖安装。

| 项目 | 建议 |
| --- | --- |
| 操作系统和 CPU 架构 | Ubuntu 24.04、x86_64；其他平台尚未验证 |
| CPU | 至少 8 个逻辑核心，仿真和编译体验更好 |
| 内存 | 至少 16 GiB；同时运行本地语义大模型建议 32 GiB |
| 磁盘 | 项目构建及模型准备前预留至少 50 GiB 空间 |
| GPU | 基础仿真和当前 CPU 推理路径无需独立 NVIDIA GPU；GUI 性能受图形驱动和虚拟机加速影响 |
| 摄像头和麦克风 | 仅实时手势或语音输入时需要，并且需能从 Ubuntu 系统访问 |

## 代码和模型资产

仓库通过 [`repro/environment.json`](../repro/environment.json) 记录参考环境和上游代码提交，通过 [`repro/requirements-perception.txt`](../repro/requirements-perception.txt) 与 [`repro/requirements-rl.txt`](../repro/requirements-rl.txt) 锁定 Python 依赖，通过 [`repro/assets.json`](../repro/assets.json) 记录本机忽略资产的路径、大小、SHA-256 和来源。项目训练的手势权重与迷宫 LoRA 备份在 `repro/project-trained-assets/`，可由 `python3 repro/restore_project_models.py` 恢复。

### 模型、许可证和数据来源

| 功能 | 实际使用的模型 | 许可与来源 |
| --- | --- | --- |
| 中文语义理解 | Qwen3.5-4B Q4_K_M 基座，标准迷宫当前使用项目 `maze.lora.gguf`，早期 Combined 实验保留独立 `combined.lora.gguf` | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 与对应量化仓库模型卡标注 Apache-2.0。两个 LoRA 都是项目训练产物，数据和地图对应关系见 [`data/speech_semantics/README.md`](../data/speech_semantics/README.md) |
| 中文语音识别 | FunAudioLLM SenseVoiceSmall INT8，经 sherpa-onnx ONNX 发布包运行 | 权重指向 FunASR Model Open Source License Agreement。请同时阅读 [FunASR 模型许可](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE)，它与仓库代码的 MIT 许可不同 |
| 语音端点检测 | Silero VAD ONNX | [Silero VAD](https://github.com/snakers4/silero-vad) 使用 MIT 许可 |
| 手势关键点 | MediaPipe Hand Landmarker 与 Pose Landmarker Lite | 来自 [Google MediaPipe 模型发布地址](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)。模型资产的使用条款应以官方模型文档为准 |
| 项目手势分类 | 项目训练的 A-ResLSTM 右手权重，左右手共用 | 训练资料使用公开的 [RGB-NHG](https://data.mendeley.com/datasets/n66hhk695h/2)，页面标注 CC BY 4.0，也曾用团队 Osmo 摄像头片段训练。仅提交模型权重，没有提交含人脸的原始录像 |
| 台阶强化学习 | `policy.onnx` Go2 控制策略 | 来自 [wty-yy/go2_rl_gym_data](https://huggingface.co/wty-yy/go2_rl_gym_data)，固定到资产清单记录的仓库版本。模型库元数据标注 MIT |
| 本地推理服务 | llama.cpp CPU 版 `llama-server` | 固定为 b12977 官方 Linux x86_64 发行包，项目会按归档和文件 SHA-256 校验，许可为 MIT |

Qwen 的两套中文语料都按各自地图和动作协议制作，不是外部公开语料。项目先在 Combined 综合场景上测试和评估早期训练效果，之后又为标准迷宫独立训练第二份 LoRA。目前标准迷宫使用第二份权重。Combined 的 30,000 条指令拆为训练 26,966、验证 1,515、测试 1,519 条。标准迷宫的 30,000 条指令拆为训练 27,000、验证和测试各 1,500 条。数据、切分、地图、两份 LoRA 和校验清单均已提交到 Git。Combined 清单里的“待审核”表示人工审核状态，自动检查已通过且训练和评估已经完成。具体文件和复现命令见 [`data/speech_semantics/README.md`](../data/speech_semantics/README.md)。

项目训练的小型 LoRA、语料和地图随普通 Git 提交。约 2.74 GB 的 Qwen 基座权重超过 GitHub 普通 Git 单文件 100 MB 上限，因此不放进普通提交。环境向导会在确认后从固定的 Hugging Face 修订下载并校验该权重。SenseVoice、Silero VAD、MediaPipe 和 llama.cpp 等上游模型或运行时也按带散列的资产清单下载。虚拟环境、编译产物和含人脸的原始录像不提交。更详细的准备方式和复现边界见 [`repro/README.md`](../repro/README.md)。

## 当前复现边界

- 目前的构建入口针对 Ubuntu 24.04 和 ROS 2 Jazzy。apt 和 rosdep 依赖当前软件源解析，未使用冻结的软件源快照。
- 克隆后需要联网获取 ROS apt 源、锁定版本的上游代码、系统包和 Python 包。安装器逐项提示系统包，安装前等待确认。
- Qwen 基座模型和第三方模型需联网下载。模型下载器固定来源并检查大小和 SHA-256。项目训练的手势模型及两份 Qwen LoRA 随仓库保存，可由环境向导恢复。
- Qwen 基础模型、部分上游语音模型和本机运行时有外部来源或机器兼容要求。模型链接可失效，访问可能需要网络或 Hugging Face 许可确认。
- 两套 Qwen 训练数据、切分、提示词、生成脚本和 LoRA 权重均在仓库中。全量重新训练仍需安装与记录匹配的 GPU 微调工具链，当前环境向导只准备推理和运行环境。
- 自动验收可复核仿真结果；摄像头/麦克风权限、实时识别质量、Gazebo 图形加速和长时间仿真性能会随宿主机与虚拟机环境变化。

## 开源发布前检查

仓库目前没有根目录 `LICENSE` 文件。各 ROS 包清单标注 Apache-2.0，但发布者仍需确认项目整体采用的许可证，并核查第三方代码、模型、语音/动作数据集及训练数据的再分发条款。真实人脸和手势录制视频不属于复现源码，应留在本机；当前工作区 `.local/gesture-tap/` 的原始录制已被 `.gitignore` 排除。提交或推送前请检查暂存区文件列表，特别是媒体文件、数据集、日志和机器相关二进制。
