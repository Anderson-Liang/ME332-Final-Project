# 环境复现与资产校验

本目录记录项目当前验证过的工具链、Python 依赖和需从上游下载的运行资产。Qwen 基座、第三方模型、虚拟环境和本机二进制不直接放入普通 Git。项目训练的数据集、地图和三份小型推理权重副本已经提交，清单用于校验下载与恢复后的文件。

## 已记录的基线

当前参考环境为 Ubuntu 24.04.4 LTS x86_64、Python 3.12.3、ROS 2 Jazzy 和 Gazebo Sim 8.15.0。关键上游源码使用固定提交。具体版本和提交见 [`environment.json`](environment.json)。

| 用途 | 版本来源 |
| --- | --- |
| ROS/Gazebo 项目构建 | `scripts/build_ubuntu.sh`、rosdep 与 `scripts/prepare_champ.bash` |
| Go2 ROS 2 控制源码 | `scripts/fetch_go2.sh` 固定提交并应用仓库补丁 |
| Go2 RL 上游模型和 CPU 环境 | `scripts/rl/prepare.sh` 固定提交、模型 SHA-256 与 Python 包版本 |
| 感知及语音 Python 包 | [`requirements-perception.txt`](requirements-perception.txt)，包含当前安装依赖闭包的精确版本 |
| RL 推理及仿真 Python 包 | [`requirements-rl.txt`](requirements-rl.txt)，包含当前安装依赖闭包的精确版本 |
| 被 Git 忽略的模型和本地运行时 | [`assets.json`](assets.json) |

## 全新工作区准备

推荐新用户先运行项目环境检查与安装向导。它会检查 Ubuntu 版本、ROS 和系统依赖，实际导入系统 Python 的 OpenCV、NumPy、SciPy、PyYAML，并核对感知/RL 虚拟环境中锁定的 Python 包及版本，还会查看硬件资源和资产清单。安装前会展示将执行的步骤并等待确认：

```bash
python3 scripts/setup_environment.py --check-only
python3 scripts/setup_environment.py
```

配置档案 `core`、`perception`、`rl` 和 `full` 分别准备基础仿真、感知语音、强化学习或全部 Python 环境。`core` 会补齐 `python3-opencv`、`python3-numpy`、`python3-scipy`、`python3-yaml` 等系统包。选择 `perception`、`rl` 或 `full` 并确认安装后，向导会自动获取该功能所需的模型及推理运行文件。实时摄像头和麦克风录制不会下载或上传。手工配置方式仍见下文。也可以只补模型：

```bash
python3 scripts/setup_environment.py --models-only semantic
python3 scripts/setup_environment.py --models-only voice
python3 scripts/setup_environment.py --models-only gesture
python3 scripts/setup_environment.py --models-only rl
python3 scripts/setup_environment.py --models-only all
```

Qwen3.5-4B Q4_K_M 约 2.74 GB。模型管理器从 HTTPS 固定来源获取文件，核对完整大小和 SHA-256 后才放入目标目录；大文件支持按 Range 断点续传。已存在的正确版本会跳过，与清单不符的本机文件会保留并中止。模型名称、训练数据集、许可证、外部下载来源和数据划分见[项目总览](../docs/PROJECT_OVERVIEW.md)、[语义训练数据说明](../data/speech_semantics/README.md)和 [`assets.json`](assets.json)。

先安装 Ubuntu 24.04 对应的 ROS 2 Jazzy 和 Gazebo Harmonic，再从项目根目录运行：

```bash
bash scripts/build_ubuntu.sh
bash scripts/rl/prepare.sh   # 只有要运行 RL 场景时需要
```

`build_ubuntu.sh` 会运行 rosdep 并通过现有脚本取回固定提交的 Go2 与 CHAMP 源码。首次准备感知环境可运行：

```bash
sudo apt-get install -y python3-venv libportaudio2
python3 -m venv --system-site-packages .venv-perception
.venv-perception/bin/python -m pip install -r repro/requirements-perception.txt
```

手势预览还会用到 `.local/gesture-tap/deps` 中的 PyTorch CPU 依赖。已记录的本机版本见 `environment.json`，但原始 wheel/索引来源尚未归档，不能仅凭版本号保证另一台机器能取得相同构建。

## 被忽略资产的校验

Qwen 基座和机器相关运行环境通常不纳入 Git。项目训练的手势分类权重及 Combined、Standard Maze 两份 LoRA 副本保存在 `repro/project-trained-assets/`。运行恢复脚本会将副本校验后放回 `models/`，不会覆盖内容不同的已有文件。场景来源和恢复方法见 [`SCENES_AND_LOCAL_MODELS.md`](SCENES_AND_LOCAL_MODELS.md)。完整本机运行资产的备份与换机恢复步骤见 [`PORTABLE_BACKUP.md`](PORTABLE_BACKUP.md)。恢复后可从项目根目录检查：

```bash
python3 repro/check_assets.py
```

按用途单独检查可以使用 `--feature voice`、`--feature gesture`、`--feature semantic`、`--feature rl` 或 `--feature rl-training`。例如，纯语音检查为：

```bash
python3 repro/check_assets.py --feature voice
```

检查器逐个核对文件大小和 SHA-256。RL 上游权重也已由 `scripts/rl/prepare.sh` 校验。公共下载地址和已知来源记在 `assets.json`。

SenseVoice、Silero VAD、MediaPipe、Qwen 基座和 llama.cpp 的下载地址与散列记录在 [`assets.json`](assets.json)，由环境向导按功能自动准备。Standard Maze LoRA 是当前语义功能使用的适配器。Combined LoRA 是之前综合场景实验的适配器。A-ResLSTM 和两份 LoRA 都是项目训练产物。RL 导出模型和上游检查点可由 `scripts/rl/prepare.sh` 从固定来源取回。

## 尚未完全复现的部分

- apt/ROS 软件包由当前软件源和 rosdep 数据库解析，仓库没有保存 apt snapshot 或完整 Debian 包缓存。因此全新系统的底层二进制环境仍可能随软件源更新。
- Python 文件固定了当前依赖闭包的版本，尚未记录每个 PyPI wheel 的哈希。系统 apt 提供的 Python 包还依赖 Ubuntu 24.04 软件源版本。
- Qwen 模型和 MediaPipe 姿态模型使用固定修订或版本地址，并按 SHA-256 校验。上游若移除文件，需从外部资产备份恢复。
- 两套 Qwen 数据集、划分、生成脚本和项目训练的 LoRA 权重都已提交。完整 GPU 微调器和训练时环境并未随推理安装器一同归档，重新训练仍需另行准备与原训练记录匹配的工具链。
- llama.cpp 使用固定的 b12977 官方 Ubuntu x86_64 发行包，清单锁定归档和运行时共享库的 SHA-256。不同 CPU 的可用性仍需单独验证。
- 本次只验证了清单中的本机文件和脚本语法，没有在干净 Ubuntu 安装上完成一次全量重建。
