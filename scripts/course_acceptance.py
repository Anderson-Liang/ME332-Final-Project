#!/usr/bin/env python3
"""Run the ME332 standard-world demonstrations with independent ROS observations."""
import argparse
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Event, Thread
import time
import traceback

from ros_environment import find_workspace_root, load_workspace_environment

ROOT = find_workspace_root()
_initial_library_path = os.environ.get('LD_LIBRARY_PATH')
load_workspace_environment(ROOT)
if __name__ == '__main__' and os.environ.get('LD_LIBRARY_PATH') != _initial_library_path:
    # The dynamic loader reads its search path at process startup. Keep the
    # workspace's Python ROS messages and their native type support together.
    os.execv(sys.executable, [sys.executable, *sys.argv])

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import SingleThreadedExecutor
from std_msgs.msg import String
from gesture_acceptance import stop_process, verified_prediction, verify_action
from maze_language import DELIVERIES, language_checks, loopback_port, model_service, request_json
from me332_interaction.gesture_replay import GESTURES
from me332_project.standard_maze_demo import local_ros_domains
from observe_mission import Recorder
from speech_default_recheck import check_readbacks
from standard_evidence import (BACKTRACK, FLAT, FLAT_WORLDS, STAIRS, loaded_steps, stair_contacts,
                               untouched_objects, verify_backtrack, verify_cargo, verify_pick,
                               verify_plan, verify_route, verify_worlds)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


class Observation(Recorder):
    def __init__(self, case):
        super().__init__('mission_status' if case in FLAT_WORLDS else 'stairs_status')
        self.objects = []
        self.create_subscription(String, '/me332/arm/observations', self.arm, 10)

    def observe(self, topic, message):
        if not topic.startswith('champ/'):
            super().observe(topic, message)

    def arm(self, message):
        parts = message.data.split()
        stamp = self.end_sim_time
        if stamp is None or (self.objects and stamp-self.objects[-1][0] < .049
                             and parts[0] == self.objects[-1][1]):
            return
        poses = {parts[i]: list(map(float, parts[i+1:i+4])) for i in range(1, len(parts), 8)}
        self.objects.append([stamp, parts[0], poses])


@contextmanager
def observe(case, output):
    if case == 'gesture':
        yield None
        return
    rclpy.init(args=[], domain_id=int(os.environ['ROS_DOMAIN_ID']))
    try:
        node = Observation(case)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        done = Event()

        def spin():
            while not done.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=.1)

        thread = Thread(target=spin, daemon=True)
        thread.start()
        try:
            yield node
        finally:
            done.set()
            thread.join()
            executor.shutdown()
            node.destroy_node()
            report = node.report()
            if case not in FLAT_WORLDS:
                # These demos report their outcome via HTTP or a pilot result file.
                report.pop('outcome')
            save(output/'observer.json', report)
            save(output/'observations.json', node.objects)
    finally:
        rclpy.try_shutdown()


def launch_command(case, output, gui, port=None, model_port=None):
    visible = f'gui:={str(gui).lower()}'
    launch = ['ros2', 'launch', 'me332_project']
    if case in FLAT_WORLDS:
        # The runner starts its own session and signals the launch process.
        # Let launch forward SIGINT to RViz, Gazebo and the other children.
        return launch + ['standard_flat.launch.py', f'world:={FLAT_WORLDS[case]}', visible, '--noninteractive']
    shared = [visible, f'workspace_root:={ROOT}', f'output:={output/"scene"}']
    if case == 'stairs':
        return launch + ['standard_maze_demo.launch.py', 'record:=false', *shared]
    if case == 'gesture':
        report = ROOT/'.local/gesture-areslstm/right-training-report.json'
        return [str(ROOT/'.venv-perception/bin/python'), 'scripts/gesture_acceptance.py',
                '--heldout-report', str(report), '--output', str(output/'scene'),
                '--ros-domain-id', os.environ['ROS_DOMAIN_ID'], '--record-joints',
                *(['--gui'] if gui else [])]
    return launch + ['semantic_sim.launch.py', *shared, f'port:={port}', f'model_port:={model_port}',
                     f'ros_domain_id:={os.environ["ROS_DOMAIN_ID"]}',
                     f'gz_partition:={os.environ["GZ_PARTITION"]}']


def stop_flat_server(process):
    """Let the Gazebo server exit first so its launcher closes the GUI and ROS nodes."""
    domain = os.environ.get('ROS_DOMAIN_ID')
    if not domain or os.environ.get('GZ_PARTITION') != f'me332_course_{os.getpid()}_{domain}':
        return
    try:
        subprocess.run(['gz', 'service', '-s', '/server_control', '--reqtype', 'gz.msgs.ServerControl',
                        '--reptype', 'gz.msgs.Boolean', '--timeout', '2000', '--req', 'stop: true'],
                       timeout=4., check=True, capture_output=True)
        process.wait(timeout=8.)
    except (OSError, subprocess.SubprocessError):
        # A failed startup or unavailable server still gets the normal interrupt.
        return


@contextmanager
def launch(command, output):
    save(output/'command.json', command)
    with (output/'launch.log').open('x') as log:
        process = subprocess.Popen(command, cwd=ROOT, start_new_session=True,
                                   stdout=log, stderr=subprocess.STDOUT)
    try:
        yield process
    finally:
        if process.poll() is None:
            request_stop = stop_flat_server if 'standard_flat.launch.py' in command else None
            cleanup = stop_process(process, request_stop=request_stop)
            remaining = cleanup['remaining_groups']
            save(output/'cleanup.json', dict(groups=cleanup['groups'], remaining=remaining))
            if remaining:
                raise RuntimeError(f'Launched process groups remain: {remaining}')


def confirm_delivery(http, text, target, output):
    plan = http('/semantic', {'text': text})
    result = dict(text=text, plan=plan)
    save(output/'request.json', result)
    result['steps'] = verify_plan(plan, target)
    print(text, plan['label'], flush=True)
    if http('/execute', {'token': plan['token']}).get('ok') is not True:
        raise RuntimeError('Simulator did not acknowledge the verified plan')
    return result


def check_final(state):
    if not (state['phase'] == 'completed' and state['busy'] is False
            and state['held'] == 'empty' and state['gait'] == 'idle'
            and state['step'] == state['total'] == 4
            and not state['object_motion_events'] and not state['contact_events']):
        raise ValueError(f'Delivery incomplete or disturbed other objects: {state}')


def wait_for_scene(process, predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and process.poll() is None:
        value = predicate()
        if value:
            return value
        time.sleep(.25)
    raise RuntimeError('Lost simulator or timed out, see launch.log')


def ready_state(process, http, node=None):
    def ready():
        try:
            state = http('/state', timeout=3.)
        except ConnectionRefusedError:
            return False
        if state['phase'] == 'failed':
            raise RuntimeError(state['message'])
        return (state['phase'] == 'idle' and not state['busy'] and state['held'] == 'empty'
                and (node is None or node.objects) and state)

    return wait_for_scene(process, ready, 120.)


def deliver(node, process, port, text, target, output):
    http = partial(request_json, port)
    initial = ready_state(process, http, node)
    request = confirm_delivery(http, text, target, output)
    with (output/'state.jsonl').open('x') as states:
        def receipt():
            state = http('/state', timeout=5.)
            states.write(json.dumps(state, ensure_ascii=False)+'\n')
            states.flush()
            if not state['busy'] and state['phase'] in ('completed', 'failed', 'stopped'):
                return state

        final = wait_for_scene(process, receipt, 1500.)
    save(output/'result.json', dict(**request, initial=initial, final=final))
    check_final(final)
    return dict(text=text, label=request['plan']['label'])


def gesture_result(output):
    data = json.loads((output/'scene/result.json').read_text())
    owner = data['semantic_ownership']
    if not (data['input'] == 'heldout_right_video' and data['outcome'] == 'succeeded'
            and [a['gesture'] for a in data['actions']] == list(GESTURES)
            and owner['claimed'] and owner['rejected_gesture']['state'] == 'failed'
            and abs(owner['z_before']-owner['z_after']) <= .015
            and not data['cleanup']['remaining_groups']):
        raise ValueError('Incomplete recognition or arbitration trial')
    for action in data['actions']:
        name = action['gesture']
        prediction = verified_prediction(output/'scene/predictions'/f'{name}.jsonl', name)
        if action['state'] != 'succeeded' or prediction != action['recognition']:
            raise ValueError(f'Gesture response and observation disagree for {name}')
        verify_action(action, data['posture_contract']['standing_reference_z_m'])
    return {a['gesture']: dict(score=a['recognition']['score'], displacement_m=a['displacement_m'],
                               z_m=a['pose_after']['z']) for a in data['actions']}


def verify_stair_control(readbacks, events, contact_s):
    """Require continuous RL from first tread contact through four-foot landing."""
    errors = check_readbacks(readbacks, crossings=1, continuous_rl=True)
    if errors:
        raise ValueError(errors)
    changes = (row for prev, row in zip(readbacks, readbacks[1:]) if prev['mode'] != row['mode'])
    climb, resume = (row.get('stamp_s') for row in changes)
    start, landing = contact_s[0], contact_s[-1]
    if (climb is None or resume is None or not math.isfinite(climb) or not math.isfinite(resume)
            or not 0 <= climb <= start < landing <= resume):
        raise ValueError(f'RL ownership {climb}–{resume} s does not cover contacts {start}–{landing} s')
    for event in events:
        if event['topic'] == 'hybrid/controller_mode' and event['data'] == 'transition':
            stamp = event.get('stamp_s')
            if stamp is not None and start <= stamp < landing:
                raise ValueError(f'Controller transition on the stairs at {stamp} s')


def metrics(case, output):
    """Use exactly the same saved measurements in live and offline verification."""
    if case == 'gesture':
        return gesture_result(output)
    report = json.loads((output/'observer.json').read_text())
    trace = report['trajectory']
    objects = json.loads((output/'observations.json').read_text())
    result = dict(sim_s=report['sim_s'], odom_samples=report['odom_samples'])
    if case in FLAT_WORLDS or case == 'stairs':
        route = [s['xyz_m'] for s in trace] + [report['odom_end_xyz_m']]
        result.update(verify_route(route, FLAT_WORLDS.get(case, FLAT)))
    if case in FLAT_WORLDS:
        if report['outcome'] != 'succeeded':
            raise ValueError('Flat mission did not reach its terminal state')
        if case == 'backtrack':
            result['backtrack'] = verify_backtrack(trace)
            result['solution_cells'] = result['cells_visited']
            result['cells_visited'] = result['backtrack']['unique_cells']
        pick = verify_pick(objects)
        return {**result, **pick, **untouched_objects(objects, pick['target'], flat=True)}
    if case == 'stairs':
        pilot = json.loads((output/'scene/result.json').read_text())
        if pilot['outcome'] != 'reached_goal' or pilot.get('cleanup_errors'):
            raise ValueError(pilot['outcome'])
    contacts = stair_contacts((output/'scene' if case == 'stairs' else output)/'contacts.csv')
    verify_stair_control(report['controller_readbacks'], report['events'], contacts['contact_s'])
    result.update(contacts=contacts, supports=loaded_steps(trace),
                  modes=[s['mode'] for s in report['controller_readbacks']])
    if case in DELIVERIES:
        start, landing = contacts['contact_s'][0], contacts['contact_s'][-1]
        result.update(verify_cargo(objects, case, start, landing))
        result.update(untouched_objects(objects, case))
    return result


def configure_scene(output, domain):
    os.environ.update(ROS_DOMAIN_ID=str(domain), GZ_PARTITION=f'me332_course_{os.getpid()}_{domain}',
                      ROS_LOG_DIR=str(output/'ros'), ME332_RL_TRACE_DIR=str(output),
                      ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', GZ_IP='127.0.0.1')


def live_gesture(output, options, domain):
    """Run the standalone open plane without a maze or semantic server."""
    device = Path(f'/dev/video{options.camera}')
    if not device.is_char_device():
        print(f'未找到实时摄像头 {device}，仍将打开手势预览和 Gazebo；'
              '摄像头区域将保持黑屏，接入摄像头后可再次运行。', flush=True)
    configure_scene(output, domain)
    command = ['ros2', 'launch', 'me332_project', 'gesture_demo.launch.py',
               'gui:=true', 'enable_osmo:=true', f'camera:={options.camera}',
               'walk_speed_mps:=0.18', 'balance_assist:=false', f'workspace_root:={ROOT}']
    print(f'正在打开实时摄像头 {device} 和 Gazebo 开阔平地。若设备不可用，预览将保持黑屏。'
          '按 1 选左手，按 2 选右手。等预览显示 Go2 已就绪后持续做手势，停手即停止。'
          '按 Q 或 Esc 退出。', flush=True)
    with launch(command, output) as process:
        try:
            code = process.wait()
            if code == 0 and 'Live camera preview failed' in (output/'launch.log').read_text(
                    encoding='utf-8', errors='replace'):
                code = 1
        except KeyboardInterrupt:
            return 0
        if code:
            print(f'实时手势联动失败，请检查 {device} 和 {output/"launch.log"}。', flush=True)
        return code


def console(output, options, model_port, domain):
    """Open the native voice console; plans still require an explicit execution click."""
    configure_scene(output, domain)
    port = options.port or loopback_port()
    if port == model_port:
        raise ValueError('Choose different ports for the console and model')
    command = launch_command('semantic', output, options.gui, port, model_port)
    with launch(command, output) as process:
        try:
            ready_state(process, partial(request_json, port))
            desktop = ROOT/'scripts/semantic_desktop.py'
            python = ROOT/'.venv-perception/bin/python'
            if not desktop.is_file() or not python.is_file():
                raise RuntimeError(f'找不到桌面语音窗口或感知环境：{desktop}，{python}')
            print('场景已就绪，正在打开 Go2 中文语音语义窗口。', flush=True)
            print('说出指令后核对识别文字和 Qwen 动作，再点击确认执行。关闭窗口或按 Ctrl+C 退出。',
                  flush=True)
            result = subprocess.run([str(python), str(desktop), '--port', str(port)],
                                    cwd=ROOT, check=False)
            if result.returncode:
                print(f'桌面语音窗口退出，状态码 {result.returncode}。', flush=True)
            return result.returncode
        except KeyboardInterrupt:
            print('正在关闭本次仿真。', flush=True)
            return 0


def run_scene(case, output, options, model_port, domain):
    configure_scene(output, domain)
    port = loopback_port()
    command = launch_command(case, output, options.gui, port, model_port)
    details = dict(domain=domain)
    with observe(case, output) as node:
        with launch(command, output) as process:
            if case in DELIVERIES:
                details.update(deliver(node, process, port, options.text or DELIVERIES[case],
                                       case, output))
            elif case in FLAT_WORLDS:
                if wait_for_scene(process, lambda: node.outcome, 1500.) != 'succeeded':
                    raise RuntimeError('Flat navigation or manipulation failed')
            else:
                if process.wait(timeout=1500.) != 0:
                    raise RuntimeError(f'{case} failed, see launch.log')
    return dict(**details, **metrics(case, output))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['all', 'flat', 'stairs', 'gesture', 'language', 'semantic', 'console'])
    parser.add_argument('--output', type=Path, help='New directory for this run')
    parser.add_argument('--gui', action='store_true', help='Show Gazebo and, for flat, live lidar in RViz')
    parser.add_argument('--map', dest='flat_map', choices=['standard', 'backtrack', 'both'],
                        help='Flat maze selection (default: both with --gui, standard without --gui)')
    # Older demo commands requested the now-default manual overview explicitly.
    parser.add_argument('--overview', action='store_true', help=argparse.SUPPRESS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--camera', type=int, help='V4L2 index for gesture --gui (default: 0)')
    source.add_argument('--replay', action='store_true',
                        help='Run the recorded gesture acceptance trial in GUI mode')
    parser.add_argument('--target', choices=DELIVERIES, help='Expected object for one semantic trial')
    parser.add_argument('--text', help='Custom Chinese delivery request for --target')
    parser.add_argument('--backend', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--model-port', type=int, help='Reuse a local standard-maze-qwen service')
    parser.add_argument('--port', type=int, help='Local console port (default: choose an unused port)')
    args = parser.parse_args(argv)
    if args.flat_map and args.case != 'flat':
        parser.error('--map is only available for flat')
    if args.case == 'gesture' and args.gui and not args.replay:
        if args.camera is None:
            args.camera = 0
        if args.camera < 0:
            parser.error('--camera must be a nonnegative device index')
    elif args.camera is not None or (args.replay and args.case != 'gesture'):
        parser.error('--camera requires gesture --gui and --replay requires gesture')
    if args.port is not None and (args.case != 'console' or not 1 <= args.port <= 65535
                                  or args.port == args.model_port):
        parser.error('--port requires console mode and a distinct port from 1 to 65535')
    if args.target and args.case != 'semantic':
        parser.error('--target is for a single semantic trial')
    if args.text is not None and (not args.target or not args.text.strip()):
        parser.error('--text requires nonempty text and an explicit --target')
    if args.model_port is not None and not 1 <= args.model_port <= 65535:
        parser.error('invalid --model-port')
    return args


def cases(args):
    if args.case == 'flat':
        selection = args.flat_map or ('both' if args.gui else 'standard')
        return {'standard': ['flat'], 'backtrack': ['backtrack'], 'both': ['flat', 'backtrack']}[selection]
    if args.case == 'all':
        return ['flat', 'stairs', 'gesture', 'language', *DELIVERIES]
    if args.case == 'semantic':
        return [args.target or 'start_red_ball']
    return [args.case]


def main(argv=None):
    args = parse_args(argv)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = (args.output or ROOT/'evidence'/f'course-{timestamp}').expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(f'Evidence: {output}', flush=True)
    domains = sorted(set(range(10, 101))-local_ros_domains())
    secrets.SystemRandom().shuffle(domains)
    if args.camera is not None:
        return live_gesture(output, args, domains.pop())
    installed = Path(get_package_share_directory('me332_nav'))/'worlds/me332_standard_stairs.sdf'
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, capture_output=True)
    selected = cases(args)
    worlds = [FLAT, STAIRS]
    if 'backtrack' in selected:
        worlds.append(BACKTRACK)
    report = dict(head=head.stdout.strip(), started_utc=timestamp, asr='skipped', results={},
                  worlds={str(w.relative_to(ROOT)): sha256(w.read_bytes()).hexdigest() for w in worlds})
    if args.case == 'flat':
        report['flat_maps'] = selected
    if args.case not in ('flat', 'all'):
        report['geometry'] = verify_worlds(FLAT, STAIRS, installed)
    if args.case == 'console':
        with model_service(output, args.backend, args.model_port) as model_port:
            return console(output, args, model_port, domains.pop())
    port = None
    with ExitStack() as stack:
        for index, case in enumerate(selected, 1):
            directory = output/case
            directory.mkdir()
            if args.case == 'flat':
                title = '标准迷宫' if case == 'flat' else '岔路回溯迷宫'
                print(f'平地演示 {index}/{len(selected)}  {title}', flush=True)
            else:
                print(f'Running {case}', flush=True)
            start = time.monotonic()
            try:
                if (case == 'language' or case in DELIVERIES) and port is None:
                    port = stack.enter_context(model_service(output, args.backend, args.model_port))
                if case == 'language':
                    result = language_checks(port, directory/'cases.jsonl')
                else:
                    result = run_scene(case, directory, args, port, domains.pop())
                result['outcome'] = 'passed'
            except Exception as error:
                (directory/'failure.log').write_text(traceback.format_exc())
                result = dict(outcome='failed', error=str(error))
            result['wall_s'] = round(time.monotonic()-start, 2)
            # Geometry belongs to independent scoring, never to the live planner.
            if 'geometry' not in report:
                report['geometry'] = verify_worlds(FLAT, STAIRS, installed)
            report['results'][case] = result
            save(output/'summary.json', report)
            if 'backtrack' in result:
                turn = result['backtrack']
                print(f"实测支路深度 {turn['branch_m']:.1f} m，尽头掉头 {turn['turn_deg']:.1f}°，"
                      f"已返回原岔口，终点误差 {100*result['goal_error_m']:.1f} cm", flush=True)
            print(case, result['outcome'], result.get('error', ''), flush=True)
            if args.case == 'flat' and result['outcome'] != 'passed':
                break
    return int(any(r['outcome'] != 'passed' for r in report['results'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
