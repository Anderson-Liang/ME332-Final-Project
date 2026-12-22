#!/usr/bin/env python3
"""Run the confirmed-plan semantic window against an isolated standard-maze Gazebo."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Lock, Thread
from time import monotonic, sleep

from me332_interaction import standard_maze as maze
from me332_interaction.maze_semantics import check_start, parse_command
from me332_interaction.speech import DEFAULT_SENSEVOICE_MODEL, DEFAULT_VAD_MODEL, SAMPLE_RATE
from me332_interaction.speech_http import SpeechHandler, SpeechServer
from me332_interaction.speech_sensevoice import SenseVoiceSession
from me332_project.standard_maze_demo import (
    standard_base_command, stop_simulation, write_champ_speed_profile)


STAIR_WORLD = Path('标准迷宫台阶仿真/标准迷宫台阶仿真.sdf')


@contextmanager
def shutdown_signals():
    """The terminal and ros2 launch can both forward Ctrl-C during teardown."""
    requested = False

    def request(_signum, _frame):
        nonlocal requested
        requested = True

    previous = {sig: signal.signal(sig, request) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield lambda: requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def shutdown_scene(robot, simulation, arm):
    """Always reap both private sessions even if Gazebo cannot acknowledge the pause."""
    try:
        robot.stop(report=False)
    except (RuntimeError, KeyboardInterrupt) as error:
        print(f'Closing simulation without pause acknowledgement: {error}', file=sys.stderr)
    finally:
        try:
            simulation.close()
        finally:
            if arm is not None:
                stop_simulation(arm)


def scene_ready(robot):
    """Only advertise a reset scene that can accept a new task at the start."""
    now = monotonic()
    if now - robot.observation_at >= 2:
        return False
    try:
        check_start(robot.pose, robot.held, robot.gait, now - robot.pose_at)
    except ValueError:
        return False
    return True


def _load_ros_environment(workspace_root):
    """Load the project environment before a direct semantic simulation run."""
    workspace = Path(workspace_root).expanduser().resolve()
    scripts = workspace / "scripts"
    sys.path.insert(0, str(scripts))
    from ros_environment import load_workspace_environment
    load_workspace_environment(workspace)


class Simulation:
    def __init__(self, root, output, gui):
        self.root, self.output, self.gui = root, output, gui
        self.process = None
        self.generation = 0
        self._lock = Lock()
        self._closed = False

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('仿真正在退出，取消复位')
            self._launch()

    def _launch(self):
        from ament_index_python.packages import get_package_share_directory

        # Reserve one generation for the log, profile and traces together.
        while True:
            self.generation += 1
            try:
                log = (self.output / f'simulation_{self.generation}.log').open('x')
                break
            except FileExistsError:
                continue
        with log:
            self._start_world(log, get_package_share_directory('me332_go2'))

    def _start_world(self, log, go2_share):
        # Acceptance reads the first world's CSVs at the trace root. On reset
        # isolate both writers: RLGait creates actor.csv exclusively and Gazebo
        # truncates contacts.csv before the gait node even starts.
        env = os.environ.copy()
        if self.generation > 1 and env.get('ME332_RL_TRACE_DIR'):
            traces = Path(env['ME332_RL_TRACE_DIR']) / f'simulation_{self.generation}'
            traces.mkdir()
            env['ME332_RL_TRACE_DIR'] = str(traces)
        profile = write_champ_speed_profile(
            go2_share, self.output / f'champ-speed-profile-{self.generation}')
        command = standard_base_command(
            self.root, self.root / STAIR_WORLD,
            go2_share, profile, gui=str(self.gui).lower())
        self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True, cwd=self.root, env=env)

    def stop(self):
        with self._lock:
            if self.process is not None:
                stop_simulation(self.process)
                self.process = None

    def close(self):
        with self._lock:
            self._closed = True
        self.stop()


class SemanticHandler(SpeechHandler):
    def do_GET(self):
        from urllib.parse import urlsplit
        if urlsplit(self.path).path == '/state':
            self.send_json(200, self.server.robot.status())
        else:
            super().do_GET()

    def do_POST(self):
        from urllib.parse import urlsplit
        origin = self.headers.get('Origin')
        port = self.server.server_port
        if origin not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}'):
            self.send_json(403, {'error': '请从本地窗口发起操作'})
            return
        path = urlsplit(self.path).path
        if path not in ('/execute', '/cancel', '/reset'):
            super().do_POST()
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 <= length <= 8192:
                raise ValueError('请求长度无效')
            data = json.loads(self.rfile.read(length)) if length else {}
            if not isinstance(data, dict):
                raise ValueError('请求格式无效')
            if path == '/cancel':
                with self.server.plan_lock:
                    self.server.plans.clear()
                self.server.robot.stop()
            elif path == '/reset':
                with self.server.robot.lock:
                    if self.server.robot.busy:
                        raise ValueError('请先停止任务，等待执行线程退出后复位')
                    self.server.robot.busy = True
                    self.server.robot.generation += 1
                with self.server.plan_lock:
                    self.server.plans.clear()
                try:
                    self.server.robot.trigger_control_stop()
                except RuntimeError:
                    with self.server.robot.lock:
                        self.server.robot.busy = False
                    raise
                Thread(target=self.server.reset_sim, daemon=True).start()
            else:
                token = data.get('token')
                if not isinstance(token, str) or len(token) != 32:
                    raise ValueError('请重新确认并解析指令')
                with self.server.plan_lock:
                    plan = self.server.plans.pop(token, None)
                if plan is None:
                    raise ValueError('请重新确认并解析，再执行该结果')
                label, generation = plan
                self.server.robot.execute(label, generation=generation)
            self.send_json(200, {'ok': True})
        except (ValueError, RuntimeError, TypeError) as error:
            self.send_json(400, {'error': str(error)})


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-root', type=Path, required=True)
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--model-port', type=int, default=18766)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--shared-controls', action='store_true')
    options = parser.parse_args(args)
    root = options.workspace_root.expanduser().resolve()
    _load_ros_environment(root)
    from ament_index_python.packages import get_package_share_directory
    from rclpy.executors import MultiThreadedExecutor
    from me332_project.semantic_robot import make_robot

    world = root / STAIR_WORLD
    if not world.is_file():
        parser.error(f'找不到标准台阶迷宫文件 {world}')
    domain = os.environ.get('ROS_DOMAIN_ID', '')
    if not domain.isdecimal() or not 0 <= int(domain) <= 232 or not os.environ.get('GZ_PARTITION', '').strip():
        parser.error('请设置有效的 ROS_DOMAIN_ID（0 到 232）和非空 GZ_PARTITION')
    if not 1 <= options.port <= 65535 or not 1 <= options.model_port <= 65535:
        parser.error('端口必须在1到65535之间')
    maze.check_scene(world)
    output = (options.output or root / 'outputs/semantic_sim_20261214').expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'ros').mkdir(parents=True, exist_ok=True)
    web = Path(get_package_share_directory('me332_project')) / 'web'
    assets = {
        '/': (web / 'index.html', 'text/html; charset=utf-8'),
        '/pcm-worklet.js': (web / 'pcm-worklet.js', 'text/javascript; charset=utf-8'),
    }

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    robot = make_robot(output, control_arbiter=options.shared_controls, hybrid_control=True)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(robot)
    Thread(target=executor.spin, daemon=True).start()
    simulation = Simulation(root, output, options.gui)
    recognizer = partial(SenseVoiceSession, root / DEFAULT_SENSEVOICE_MODEL,
                         root / DEFAULT_VAD_MODEL, SAMPLE_RATE)
    server = SpeechServer(options.port, recognizer,
                          lambda text: parse_command(text, options.model_port),
                          static_files=assets, handler=SemanticHandler)
    server.robot = robot
    server.plans, server.plan_lock = {}, Lock()

    def reset():
        robot.set_state(phase='resetting', message='正在重启并复位仿真', step=0, total=0, rotation=None)
        claimed = False
        completed = False
        try:
            simulation.stop()
            robot.acquire_control(reset=True)
            claimed = robot.use_control_arbiter
            robot.pose, robot.held, robot.gait = None, 'unknown', 'waiting'
            robot.pose_at = robot.observation_at = 0.
            robot.reset_scene_feedback()
            robot.cancel.clear()
            simulation.start()
            deadline = monotonic() + 90
            while monotonic() < deadline:
                if robot.cancel.is_set():
                    raise RuntimeError('复位期间收到紧急停止')
                process = simulation.process
                if process is None or process.poll() is not None:
                    raise RuntimeError('仿真启动失败，请查看 simulation 日志')
                if scene_ready(robot):
                    robot.release_control()
                    claimed = False
                    # Clear the reset lease before advertising an idle scene.
                    # Consumers use the idle state as their readiness edge and
                    # may submit an action immediately. Publishing it first
                    # leaves ``busy`` true for a short race window, causing a
                    # valid first action to be rejected as "上一任务尚未结束".
                    with robot.lock:
                        robot.busy = False
                    robot.set_state(phase='idle', message='场景就绪，可从起点测试', step=0, total=0)
                    completed = True
                    return
                sleep(.3)
            raise RuntimeError('等待仿真站稳超时')
        except (RuntimeError, OSError) as error:
            robot.set_state(phase='failed', message=str(error))
        finally:
            if not completed:
                try:
                    robot.trigger_control_stop()
                except RuntimeError:
                    pass
                robot.control_owned = False
            with robot.lock:
                robot.busy = False

    server.semantic_parser = lambda text: parse_and_confirm(server, robot, text, options.model_port, output)
    server.reset_sim = reset
    arm_log = (output / 'arm.log').open('a')
    arm = None
    with shutdown_signals() as requested:
        try:
            arm = subprocess.Popen(['ros2', 'launch', 'me332_arm', 'arm.launch.py'],
                                   stdout=arm_log, stderr=subprocess.STDOUT,
                                   start_new_session=True, cwd=root)
            robot.busy = True
            Thread(target=reset, daemon=True).start()
            print(f'http://127.0.0.1:{options.port}/', flush=True)
            server.timeout = .25
            while not requested():
                server.handle_request()
        finally:
            try:
                shutdown_scene(robot, simulation, arm)
            finally:
                arm_log.close()
                server.server_close()
                executor.shutdown()
                robot.destroy_node()
                rclpy.try_shutdown()


def parse_and_confirm(server, robot, text, port, output):
    from secrets import token_hex

    # Inference can outlive a reset or another request. Invalidate the
    # previous confirmation immediately and never hold locks during decode.
    token = token_hex(16)
    with robot.lock, server.plan_lock:
        generation = robot.generation
        server.latest_parse = token
        server.plans.clear()
    label = parse_command(text, port)
    result = dict(token=token, label=label, executable=label['intent'] in ('navigate', 'transport'))
    with robot.lock, server.plan_lock:
        if generation != robot.generation or server.latest_parse != token:
            raise ValueError('场景或指令已改变，请重新解析')
        if result['executable']:
            server.plans[token] = (label, generation)
    with (output / 'predictions.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(text=text, **result), ensure_ascii=False) + '\n')
    return result


if __name__ == '__main__':
    main()
