# Qwen 与标准迷宫仿真联调

本入口只连接隔离的 Gazebo 仿真。使用台阶版标准迷宫、六个目标物体与六段通路，模型为 Qwen3.5-4B Q4_K_M 加本地图专用 LoRA。每条完整任务以起点和空夹爪为初始状态。

## 课程展示入口

```bash
source scripts/use_workspace.bash
python3 scripts/course_acceptance.py console --gui
```

等待终端显示“场景已就绪”，程序会打开原生桌面控制窗，不需要浏览器。窗口依次显示麦克风识别出的中文、Qwen 动作步骤和 Gazebo 中 Go2 的实时状态。端口自动选择，也可追加 `--port 18765`。本机默认尝试 CUDA，因显存不足无法启动时会自动切换到 CPU。追加 `--backend cpu` 可强制使用 CPU。按 Ctrl+C 或关闭控制窗退出本次服务。

1. 点击“开始录音”，说“把起点的红球带过楼梯，放到另一侧”，识别文字会显示在窗口文本框中。
2. 校对文字后点击“用 Qwen 解析动作”，核对抓取起点红球、经通道到楼梯东侧、跨阶到西侧、放下四步。
3. 点击“确认并在 Gazebo 执行”，观察 Go2 和夹持物的状态更新。动作完成后点击“复位仿真”，等待机器人回到起点并站稳。
4. 再试“请把楼梯东边的蓝色方块搬到台阶另一边，放到地上”。“把红球拿走”应询问来源，“向前一米”和同时取两件物体的要求应被拦截。改写文字后必须重新解析。

语音由本地 SenseVoiceSmall INT8 与 Silero VAD 识别，Qwen 使用本地图专用 LoRA。窗口可以选择系统默认或指定麦克风，并把设备原生采样率转换为识别服务需要的 16 kHz 单声道 PCM16。接入麦克风后点“刷新设备”即可重新枚举。窗口只在用户确认后提交一次性计划令牌，解析结果不会自动驱动机器人。单次输入只处理一个目标，跨阶任务在西侧落地释放即结束。单独测试文本语义可运行 `python3 scripts/course_acceptance.py language`。

## 平地步态与越阶交接

Qwen 负责解析动作计划。窗口 `console`、自动搬运验收 `semantic` 和空载展示 `stairs` 共用标准迷宫的步态配置。平地通道使用 CHAMP 对角小跑，支撑期 0.14 秒，常规抬腿高度 3 cm，前进和转向的指令上限分别为 0.50 m/s 和 1.80 rad/s。经过物体旁的窄道时保留低速行走。抓取与放置前按位置和朝向反馈微调，站稳后操作机械臂。

机器人在首阶前站稳后交给 RL，用 1.2 秒仿真时间完成姿态过渡。RL 连续控制上阶、顶部平台和下阶。越阶规划器最高请求 0.88 m/s，RL 节点将前进指令限制在 0.60 m/s 以内，实际速度以里程计为准。四脚越过末级并在对侧平地站稳后，CHAMP 才恢复控制。每次交接都要回读控制器状态，确认只有一套控制器在驱动腿部，失败时停车。

可运行一次携物验收，再离线复核同一批记录。

```bash
run="evidence/semantic-$(date +%Y%m%d-%H%M%S)"
python3 scripts/course_acceptance.py semantic --target start_red_ball --output "$run" &&
  python3 scripts/check_course_run.py "$run" --case start_red_ball
```

验收把 `start_red_ball/observer.json` 中的控制器回读和切换事件与 `start_red_ball/contacts.csv` 中的足端接触时间对齐。从首阶接触到四脚落地须始终由 RL 控制，期间出现 `transition` 或切回 CHAMP 都会判为失败。验收还会检查各级承重、持续夹持、越阶净空和落地释放。

## 分终端手动启动

在项目根目录运行。先检查两个端口是否已被本轮服务占用，已运行时直接访问窗口，避免重复启动。

```bash
ss -ltnp '( sport = :18765 or sport = :18766 )'
```

第一个终端启动 Qwen。以下命令使用 CPU，适合显存不足时手动启动；标准展示入口会先尝试 CUDA，加载失败时自动回退 CPU。保留基座 GGUF 与独立适配器。

```bash
mkdir -p outputs/semantic_sim_20261214
.local/llama.cpp/llama-server \
  --offline -m models/Qwen3.5-4B-Q4_K_M.gguf \
  --lora models/qwen3_5_4b_standard_maze_lora/20261214_epoch1/maze.lora.gguf \
  --host 127.0.0.1 --port 18766 --alias standard-maze-qwen --no-webui \
  --device none -ngl 0 --fit off -t 4 --jinja --reasoning off --parallel 1 -c 2048 \
  >>outputs/semantic_sim_20261214/qwen.log 2>&1
```

第二个终端从项目启动入口启动联调服务。它管理本轮 Gazebo、机械臂和窗口进程。

```bash
source scripts/use_workspace.bash
ros2 launch me332_project semantic_sim.launch.py workspace_root:="$PWD" gui:=true
```

启动原生桌面控制窗。

```bash
.venv-perception/bin/python scripts/semantic_desktop.py --port 18765
```

## 测试

可在不启动 Gazebo 的情况下运行语义计划和仿真窗口回归测试。

```bash
source scripts/use_workspace.bash
python3 -m unittest discover -s scripts -p 'test_semantic_sim*.py' -v
.venv-perception/bin/python -m pytest -q \
  src/me332_interaction/test/test_semantic.py \
  scripts/test_semantic_sim.py scripts/test_semantic_desktop.py
```

1. 等待场景就绪、步态 idle、夹爪 empty。
2. 点击“开始录音”，说出完整指令，再点击“停止并完成识别”并校对文字。
3. 按“用 Qwen 解析动作”，核对目标和每一步。此时机器人不会动作。
4. 按“确认并在 Gazebo 执行”，观察仿真状态和任务进度。
5. 测试另一条独立任务前点击“复位仿真”，等待回到起点后重新解析指令。

“停止并暂停仿真”会发送零速度、取消机械臂轨迹并暂停物理仿真。暂停后需要复位。导航、姿态或夹持反馈异常会中断任务。未要求放下时不会自动添加放置动作。

可先测试“沿起点通道走到楼梯东侧”。起点红球与楼梯东侧红球同时存在，“把红球拿走”应请求澄清来源。

## 独立原地转向指令

语义动作协议支持左转或右转 1 至 360 度，角度相对于执行时的朝向。可以输入“向左旋转90度”或“原地右转45度”，解析后须核对方向和角度，再确认执行。方向或角度缺失时要求补充信息。程序会对照原文校验转向动作，拒绝与原文不一致的结果。

原地转向由 CHAMP 执行。每次转向和过阶的完成情况应以该次仿真状态和日志为准。

运行时语义解析、地图校验和动作编译位于 `me332_interaction` 包。执行令牌绑定场景代次，停止、复位和执行后都会使旧令牌失效。

## 2026 年 12 月 14 日的证据与限制

下列记录对应当日代码和试验，不能代替当前版本的动态验收。

日志和模型结果保存在 `outputs/semantic_sim_20261214/`。`navigation_result.json` 记录首次完整导航，`stop_result.json` 记录首次暂停观察。`events.jsonl` 与 `predictions.jsonl` 追加保存执行与解析记录。

首次导航已实际到达楼梯东侧并站稳，停止与复位已实测。“夹起起点处红色小球”正确解析为起点红球抓取，执行到闭合夹爪时因关节轨迹超时失败，记录在 `events.jsonl` 与 `arm.log`。抓取、放置、绕行和携物过阶仍需逐项验证。地图路线只经过几何检查，不能替代机器人碰撞和动态执行验证。独立文本留出集成绩不能替代录音或仿真搬运测试。

工作区 `colcon test` 未全通过。`gz_quadruped_hardware` 的 cpplint、lint_cmake、uncrustify 与 `unitree_guide_controller` 的 flake8、lint_cmake、uncrustify 失败。原工作区 `colcon test` 曾报告 `me332_interaction`、`me332_nav`、`me332_project` 的测试入口未收集到测试并以代码 5 退出。明细保存在 `workspace-test-results.txt`，本轮未修改这些无关测试或样式文件。

本轮语音、窗口、计划与机械臂相关测试在项目虚拟环境中为 39 项通过，见 `focused-tests.log`。额外的系统 Python 全交互测试尝试因缺少 torch，五个手势测试模块无法导入，见 `interaction-tests.log`。该环境未用于最终运行窗口。

SenseVoice 音频 HTTP 接口已用随仓合成普通话录音实测，得到“请把红色的方块拿起来，走过台阶到对面，再把它放到地上。”，见 `asr_result.json`。该录音仅用于验证转写，没有提交执行，真实麦克风录音仍需用户测试。

## 回归检查

```bash
source scripts/use_workspace.bash
python3 -m unittest discover -s scripts -p 'test_semantic_sim*.py' -v
python3 -m unittest discover -s src/me332_arm/test -v
```
