# 运行资产备份与换机恢复

本指南适用于已有完整运行资产的 Ubuntu 24.04 x86_64 机器。它保存当前被 Git 忽略的推理模型、llama.cpp 目录和手势 PyTorch 依赖，并保留 RL 权重。文件清单为 `repro/runtime-backup-files.txt`。压缩前数据约 4 GB，实际空间取决于压缩率。Python 虚拟环境、ROS、Gazebo 和 CHAMP 不在压缩包中，仍按 `repro/README.md` 安装或构建。

## 备份

先将项目源码和完整 `repro/` 单独提交或归档。以下资产包不含源码、场景文件和训练数据，也不会自动上传。将 `backup_dir` 设置为有足够空间的备份目录，执行以下命令。脚本检查清单中的模型哈希，已有同名归档时退出，避免覆盖。

```bash
backup_dir="$HOME/me332-backup"
mkdir -p "$backup_dir"
backup_dir="$(cd "$backup_dir" && pwd)"
archive="$backup_dir/me332-runtime-assets.tar.gz"
test ! -e "$archive" || { echo "归档已存在，请更换名称" >&2; exit 1; }
python3 repro/check_assets.py || exit 1
tar -czf "$archive" -T repro/runtime-backup-files.txt || exit 1
(cd "$backup_dir" && sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256")
```

同时保存归档和 `.sha256` 文件。清单校验覆盖 `assets.json` 所列文件，手势依赖目录和 llama.cpp 其余文件通过归档整体散列保护。归档散列证明传输后的内容与备份时一致，不能证明所含文件本身来自上游。

## 恢复

在新机器上先取得项目源码和完整 `repro/`。把资产归档及其 `.sha256` 文件复制到同一目录，在该目录核验后切换到项目根目录解压。下面的路径需要按实际情况替换。`--keep-old-files` 避免覆盖已有文件，若目标已有同名文件，tar 可能完成部分解压并返回非零，此时需检查冲突，保留已有数据。

```bash
cd "$HOME/me332-backup"
sha256sum -c me332-runtime-assets.tar.gz.sha256 || exit 1
cd /path/to/me332_final_project
tar -xkzf "$HOME/me332-backup/me332-runtime-assets.tar.gz" || exit 1
python3 repro/check_assets.py
```

之后按 `repro/README.md` 安装 ROS、Gazebo 和 Python 环境并构建。`.local/gesture-tap/deps` 与 `.local/llama.cpp` 来自 Ubuntu 24.04 x86_64，应检查目标 CPU 和系统库兼容性。若这些目录已存在，先检查其内容，不要直接覆盖。需要恢复项目训练权重时，可以单独使用 `python3 repro/restore_project_models.py`，该脚本会校验散列并保护不同内容的目标文件。

本资产包和步骤尚未在全新系统完成端到端测试。场景来源核对和课程方版本确认状态见 `repro/SCENES_AND_LOCAL_MODELS.md`。
