# 中文语音指令数据与 Qwen 迷宫 LoRA

## 当前语义模型

标准台阶迷宫的本地语义推理使用 Qwen3.5-4B 的 Q4_K_M GGUF 量化版，并加载项目训练的 `maze.lora.gguf` 适配器。

- 基座模型为 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)，许可证为 Apache-2.0。
- 用于推理的 GGUF 量化版为 [Unsloth Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)，固定仓库修订版本并核验 SHA-256。量化版模型卡也标注 Apache-2.0。
- 迷宫 LoRA 是本项目训练产物，当前推理文件备份在 [`repro/project-trained-assets/maze.lora.gguf`](../../repro/project-trained-assets/maze.lora.gguf)。许可证和模型使用条件应同时参考基座模型和适配器来源。
- llama.cpp 用于 CPU 本地推理，使用 [b12977 官方 Ubuntu x86_64 发行包](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)，采用 MIT 许可证。环境脚本会下载后按发行包 SHA-256 和文件清单校验。

完整下载位置、大小、修订号和散列见 [`repro/assets.json`](../../repro/assets.json)。准备语义模型和 CPU 运行时可在完成基础依赖后运行：

```bash
python3 scripts/setup_environment.py --models-only semantic
```

此命令会显示模型来源、许可与磁盘占用，等待输入 `y` 后才开始下载。Qwen 文件约 2.74 GB，请确认网络与磁盘空间。`--dry-run` 只展示清单，不会创建文件。

## 两张地图对应的两次 Qwen 微调

标准迷宫出现之前，团队先搭建综合场景 Combined，把楼梯、迷宫和搬运物体放在同一个世界里，用它测试和评估当时的语义模型训练效果。后来项目加入标准迷宫，团队又从同一个 Qwen3.5-4B Q4_K_M 基座独立训练了第二份 LoRA。当前标准迷宫语义功能加载第二份权重。两份适配器彼此独立，Combined 权重保留用于复核早期实验。

| 阶段 | 地图 | 数据与切分 | LoRA 权重 |
| --- | --- | --- | --- |
| Combined 综合场景 | [`自制楼梯迷宫混合地图.sdf`](../../src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf)，world 名为 `me332_combined` | [`speech_commands_combined_30000_review.tsv`](speech_commands_combined_30000_review.tsv) 30,000 条，拆为训练 26,966、验证 1,515、测试 1,519。聊天格式文件位于 [`qwen3_5_4b_combined_sft/`](qwen3_5_4b_combined_sft/)，清单记录各文件 SHA-256 | [`combined.lora.gguf`](../../repro/project-trained-assets/combined.lora.gguf)，恢复到 `models/qwen3_5_4b_combined_lora/rtx3070ti_epoch1/combined.lora.gguf` |
| Standard Maze 标准迷宫 | [`标准迷宫仿真.sdf`](../../标准迷宫仿真/标准迷宫仿真.sdf) | [`speech_commands_standard_maze_30000.jsonl`](speech_commands_standard_maze_30000.jsonl) 30,000 条，另有纯文本副本。拆为训练 27,000、验证 1,500、测试 1,500，聊天格式文件位于 [`qwen3_5_4b_standard_maze_sft/`](qwen3_5_4b_standard_maze_sft/) | [`maze.lora.gguf`](../../repro/project-trained-assets/maze.lora.gguf)，恢复到 `models/qwen3_5_4b_standard_maze_lora/20261214_epoch1/maze.lora.gguf` |

两套中文指令与标签都是围绕本项目地图、物体和动作协议制作的项目数据，不是下载的公开语料，也不包含录音或个人影像。Combined 清单的 `status: 待审核` 是人工审核标记。自动检查已验证 30,000 行、文本唯一性、历史文本重叠和地图动作标签，训练与评估也已完成。训练及测试输入的散列记录在各自的 manifest 和实验记录中。

Standard Maze 数据由 [`scripts/prepare_standard_maze_sft.py`](../../scripts/prepare_standard_maze_sft.py) 生成，随机种子为 `20261213`。Combined 切分由 [`scripts/prepare_combined_speech_sft.py`](../../scripts/prepare_combined_speech_sft.py) 生成，默认随机种子为 `42`。Combined 生成器可按已提交的 TSV 和 manifest 复现当前切分的文件散列。Standard Maze 原训练数据、切分和文件散列已提交，当前生成脚本与原训练时的版本存在差异，再运行会生成新的数据并覆盖文件，不会复现训练记录里的原始散列。普通复刻请直接使用仓库中已提交的数据和 LoRA，无需重新训练。

```bash
python3 scripts/prepare_combined_speech_sft.py
# 仅在需要按当前脚本生成一套新的标准迷宫语料时运行，现有文件会被覆盖
python3 scripts/prepare_standard_maze_sft.py
```

Combined 原始清单记录的地图路径曾使用 `src/me332_nav/worlds/me332_combined.sdf` 旧名称。当前仓库中的综合场景文件名是 [`自制楼梯迷宫混合地图.sdf`](../../src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf)，其 SHA-256 与 Combined 清单里的地图散列一致。标准迷宫数据 manifest 记录的地图散列为 `73fc4673…`，但当前 Git 跟踪的 [`标准迷宫仿真.sdf`](../../标准迷宫仿真/标准迷宫仿真.sdf) 散列为 `a5c1704c…`。训练时的那份标准迷宫地图快照不在当前 Git 历史中。原始数据、训练切分和权重仍完整保留，当前 SDF 可用于克隆后的仿真。

数据集、生成脚本、切分清单和两份 6 MB 左右的 LoRA 适配器均已纳入 Git。可用环境向导自动下载固定版本的 Qwen 基座模型并恢复两个适配器，也可手动恢复：

```bash
python3 scripts/setup_environment.py --models-only semantic
python3 repro/check_assets.py --feature semantic
# 或者只恢复已提交的项目训练权重，不下载 Qwen 基座模型
python3 repro/restore_project_models.py
```

完整训练记录中的 GPU、微调器和命令行配置来自训练时的本机环境。上面的步骤可复现数据准备和模型推理资源，不会自动重跑微调。划分以句式组为单位，但仍可能共享词汇、路线子句和语义计划，不能视为不同用户或真实口语场景上的独立泛化测试。

## 其他中文指令数据

可下载[标准迷宫语料审核表](标准迷宫语料审核.xlsx)查看中文口令和标注。该表只含文本数据。

早期 10,000 条语料的基准测试文件仅保留了散列和条数，清单中的路径按项目根目录表示。如需重新执行相同的排重检查，请先核对基准文件散列，并将文件放在清单对应的 `benchmarks/` 目录，或通过 `--benchmark` 逐个指定。缺少这些文件时，重新切分的结果可能有差异。

- `speech_commands_10000_review.tsv` 和 `speech_commands_1000_review.tsv` 是项目审核/复核用的指令数据，生成脚本与散列记录随仓库保存。
- `speech_commands_combined_30000_review.tsv` 与对应清单、聊天格式切分和 Combined LoRA 都已在 Git 中。该语料属于早期综合场景实验，不是当前标准迷宫 LoRA 的 27,000 条训练集。
- `qwen3_5_4b_sft/`、`qwen3_5_4b_combined_sft/` 和 `qwen3_5_4b_standard_maze_sft/` 各自保留 `manifest.json`，其中记录来源、分组、条数和文件散列。重新生成文件前应先核对对应 manifest 和生成脚本。

这些中文命令语句是项目定义的仿真控制文本，尚未通过完整的人工语言多样性审校，也不能代表真实 ASR 输出分布。使用时请将其定位为项目实验数据，并在报告中注明由项目脚本合成。

## 手势训练使用的公开数据集

Qwen 语义模型没有使用外部公开语料。手势模型训练文档会使用公开的 [RGB-NHG 自然手势视频数据集](https://data.mendeley.com/datasets/n66hhk695h/2)，数据集页面标注 Creative Commons Attribution 4.0 International（CC BY 4.0）。下载或再分发该数据时应遵守署名及许可要求。RGB-NHG 原始视频没有纳入本仓库。

项目手势模型还包含团队采集的 Osmo 摄像头训练片段。含有人脸或身份信息的原始录像只在本机 `.local/` 下，不提交到 Git。复现实验如果使用这些私有录像，需自行准备并保管，不应在公开仓库或公开 issue 中上传。
