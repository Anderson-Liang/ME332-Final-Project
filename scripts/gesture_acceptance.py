#!/usr/bin/env python3
"""Verify four physical gestures and live control arbitration in unified Gazebo."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import secrets
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

import rclpy
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from me332_interaction.gesture_replay import GESTURES, heldout_clips
from me332_project.standard_maze_demo import local_ros_domains
STATUS_QOS = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)


class GestureObserver(Node):
    def __init__(self):
        super().__init__('me332_gesture_acceptance')
        self.request = self.create_publisher(String, '/me332/gesture_request', 10)
        self.velocity = self.create_publisher(Twist, '/me332/control/gesture_cmd_vel', 10)
        self.create_subscription(String, '/me332/gesture_motion_status', self.on_status, STATUS_QOS)
        self.create_subscription(String, '/me332/control_owner', self.on_owner, STATUS_QOS)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.semantic_claim = self.create_client(Trigger, '/me332/control/semantic/claim')
        self.semantic_release = self.create_client(Trigger, '/me332/control/semantic/release')
        self.controllers = self.create_client(ListControllers, '/controller_manager/list_controllers')
        self.status = None
        self.events = []
        self.owner = 'unknown'
        self.pose = None
        self.poses = []
        self.joint_samples = []

    def on_joints(self, message):
        stamp = message.header.stamp
        sim_s = stamp.sec + stamp.nanosec*1e-9
        if self.joint_samples and sim_s - self.joint_samples[-1]['sim_s'] < .024:
            return
        if len(message.name) != len(message.position) or not all(map(math.isfinite, message.position)):
            return
        self.joint_samples.append(dict(sim_s=sim_s, positions=dict(zip(message.name, message.position))))

    def on_status(self, message):
        try:
            value = json.loads(message.data)
        except ValueError:
            return
        self.status = value
        self.events.append(dict(wall_s=time.monotonic(), **value))

    def on_owner(self, message):
        self.owner = message.data

    def on_odom(self, message):
        pose = message.pose.pose
        p, q = pose.position, pose.orientation
        roll = math.atan2(2*(q.w*q.x+q.y*q.z), 1-2*(q.x*q.x+q.y*q.y))
        pitch = math.asin(max(-1., min(1., 2*(q.w*q.y-q.z*q.x))))
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        value = dict(x=p.x, y=p.y, z=p.z, roll=roll, pitch=pitch, yaw=yaw,
                     wall_s=time.monotonic(), sim_s=message.header.stamp.sec+
                     message.header.stamp.nanosec*1e-9)
        self.pose = value
        self.poses.append(value)


def spin_until(executor, predicate, timeout, description):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        executor.spin_once(timeout_sec=.05)
        if predicate():
            return
    raise TimeoutError(f'Timed out waiting for {description}')


def request_gesture(observer, executor, name, timeout=45., replay=None):
    checks = [dict(stage='before', **controller_snapshot(observer, executor))]
    before = dict(observer.pose)
    start = len(observer.events)
    if replay is None:
        observer.request.publish(String(data=name))
    next_check = time.monotonic()+.5

    def completed():
        nonlocal next_check
        if replay is not None and replay.poll() not in (None, 0):
            raise RuntimeError(f'Video recognition failed during {name}, see replay.log')
        if time.monotonic() >= next_check:
            checks.append(dict(stage='during', **controller_snapshot(observer, executor)))
            next_check = time.monotonic()+.5
        return any(event.get('gesture') == name and event.get('state') in ('succeeded', 'failed')
                   for event in observer.events[start:])

    spin_until(executor, completed, timeout, f'{name} terminal status')
    event = next(event for event in reversed(observer.events[start:])
                 if event.get('gesture') == name and event.get('state') in ('succeeded', 'failed'))
    if event['state'] != 'succeeded':
        raise RuntimeError(f'{name} failed: {event.get("detail", "")}')
    spin_until(executor, lambda: observer.owner == 'none', 5., 'gesture control release')
    checks.append(dict(stage='after', **controller_snapshot(observer, executor)))
    return dict(event, pose_before=before, pose_after=dict(observer.pose), controller_checks=checks)


def verify_action(action, standing_z):
    name = action['gesture']
    if name in ('stand', 'crouch'):
        verify_posture(name, standing_z, action['pose_after'])
        return
    distance = action.get('displacement_m')
    sign = {'summon': 1, 'dismiss': -1}[name]
    if (type(distance) not in (float, int) or not math.isfinite(distance)
            or sign * distance < .20):
        raise RuntimeError(f'Invalid {name} signed displacement: {distance}')


def verified_prediction(trace, gesture):
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    sent = [row for row in rows if row.get('command')]
    if len(sent) != 1 or not (
            sent[0]['command'] == sent[0]['prediction'] == gesture
            and sent[0]['gesture_hand'] == 'right' and sent[0]['fresh_hand_motion']
            and sent[0]['tracking_valid'] and sent[0]['go2_ready']
            and sent[0]['ros_delivery'] == 'acknowledged'):
        raise RuntimeError(f'Expected one acknowledged right-hand recognition for {gesture}')
    return sent[0]


def controller_snapshot(observer, executor, timeout=5.):
    client = observer.controllers
    if not client.wait_for_service(timeout_sec=timeout):
        raise RuntimeError(f'Service is unavailable: {client.srv_name}')
    future = client.call_async(ListControllers.Request())
    spin_until(executor, future.done, timeout, 'actual controller state readback')
    response = future.result()
    if response is None:
        raise RuntimeError('Controller manager returned no state')
    states = {item.name: item.state for item in response.controller}
    if states.get('joint_group_effort_controller') != 'active' or any(
            states.get(name) == 'active' for name in ('stair_leg_controller', 'rl_kp', 'rl_kd')):
        raise RuntimeError(f'Gesture does not have exclusive CHAMP control: {states}')
    return dict(wall_s=time.monotonic(), states=states)


def verify_posture(name, standing_z, pose):
    z = pose['z']
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in (standing_z, z)):
        raise RuntimeError(f'{name} has invalid measured posture height')
    target = standing_z-(.010 if name == 'crouch' else .006)
    reached = z <= target if name == 'crouch' else z >= target
    if not reached:
        raise RuntimeError(f'{name} relative height was not reached, measured {z:.4f} m, '
                           f'standing reference {standing_z:.4f} m, target {target:.4f} m')


def call_service(executor, client, timeout=5.):
    if not client.wait_for_service(timeout_sec=timeout):
        raise RuntimeError(f'Service is unavailable: {client.srv_name}')
    future = client.call_async(Trigger.Request())
    spin_until(executor, future.done, timeout, client.srv_name)
    return future.result()


def wait_http_idle(url, timeout):
    deadline = time.monotonic()+timeout
    last = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                last = json.loads(response.read())
            if (last.get('phase') == 'idle' and last.get('busy') is False
                    and last.get('pose') and last.get('gait') == 'idle'):
                return last
        except (OSError, ValueError):
            pass
        time.sleep(.25)
    raise TimeoutError(f'Unified semantic simulator did not become idle, latest state={last}')


def descendant_groups(pid):
    rows = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,pgid='], text=True)
    records = [tuple(map(int, line.split())) for line in rows.splitlines()]
    descendants = {pid}
    while True:
        found = {child for child, parent, _ in records if parent in descendants}
        if found <= descendants:
            break
        descendants |= found
    return {group for child, _, group in records
            if child in descendants and group != os.getpgrp()}


def stop_process(process, *, request_stop=None):
    if process is None:
        return dict(groups=[], remaining_groups=[])
    groups = descendant_groups(process.pid) | {process.pid}
    groups.discard(os.getpgrp())
    captured = sorted(groups)
    # Capture the simulator's separate groups before a graceful stop can
    # reparent them. Let launch forward any necessary interrupt only once.
    if process.poll() is None:
        if request_stop is not None:
            request_stop(process)
        try:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                process.wait(timeout=25.)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        for group in tuple(groups):
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                groups.discard(group)
    for sig, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 7), (signal.SIGKILL, 2)):
        for group in tuple(groups):
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                groups.discard(group)
        if not groups:
            break
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        time.sleep(min(1., timeout))
        for group in tuple(groups):
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                groups.discard(group)
    return dict(groups=captured, remaining_groups=sorted(groups))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=180.)
    parser.add_argument('--gui', action='store_true', help='Show the Gazebo window during replay')
    parser.add_argument('--ros-domain-id', type=int, default=None)
    parser.add_argument('--heldout-report', type=Path,
                        help='Recognize four right-hand recordings instead of injecting action names')
    parser.add_argument('--record-joints', action='store_true',
                        help='Save measured joint angles with simulation timestamps for offline replay')
    options = parser.parse_args(argv)
    clips = heldout_clips(options.heldout_report) if options.heldout_report else {}
    if options.timeout <= 0:
        parser.error('timeout must be positive')
    if options.ros_domain_id is not None and not 0 <= options.ros_domain_id <= 232:
        parser.error('ros-domain-id must be between 0 and 232')
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/'ros').mkdir()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    model_port = 19765 + os.getpid() % 1000
    env = dict(os.environ)
    available = sorted(set(range(10, 101)) - local_ros_domains())
    if options.ros_domain_id is None and not available:
        parser.error('no unused local ROS domain was found')
    domain = options.ros_domain_id if options.ros_domain_id is not None else secrets.choice(available)
    env.update(ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
               GZ_IP='127.0.0.1', GZ_PARTITION=f'me332_gesture_{uuid.uuid4().hex}',
               ROS_LOG_DIR=str(output/'ros'))
    command = ['ros2', 'launch', 'me332_project', 'unified_control.launch.py',
               f'gui:={str(options.gui).lower()}', 'enable_osmo:=false', f'port:={port}',
               f'model_port:={model_port}', f'output:={output/"semantic"}',
               f'walk_distance_m:={0.50 if options.gui else 0.24}',
               f'walk_speed_mps:={0.18 if options.gui else 0.12}',
               f'ros_domain_id:={domain}', f'gz_partition:={env["GZ_PARTITION"]}']
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(), command=command,
                  ros_domain_id=str(domain), gz_partition=env['GZ_PARTITION'], actions=[], outcome='running')
    (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    process = replay = None
    node = None
    executor = None
    try:
        with (output/'launch.log').open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
        rclpy.init(args=[], domain_id=domain)
        node = GestureObserver()
        if options.record_joints:
            node.create_subscription(JointState, '/joint_states', node.on_joints, qos_profile_sensor_data)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        sim_state = wait_http_idle(f'http://127.0.0.1:{port}/state', options.timeout)
        spin_until(executor, lambda: node.pose is not None and node.status is not None
                   and node.status.get('state') == 'idle' and node.owner == 'none',
                   30., 'gesture controller readiness')
        result['sim_initial_state'] = sim_state
        standing_z = node.pose['z']
        result['posture_contract'] = dict(standing_reference_z_m=standing_z,
                                        stand_min_z_m=standing_z-.006,
                                        crouch_max_z_m=standing_z-.010)

        result['input'] = 'heldout_right_video' if clips else 'direct_ros_requests'
        if clips:
            result['replay_command'] = [
                str(ROOT/'.venv-perception/bin/python'), '-m', 'me332_interaction.gesture_replay',
                '--heldout-report', str(options.heldout_report.resolve()), '--port', str(port),
                '--timeout', str(options.timeout), '--trace-dir', str(output/'predictions'),
                *(['--preview'] if options.gui else [])]
            paths = (str(ROOT/'.local/gesture-tap/deps'), str(ROOT/'src/me332_interaction'),
                     env.get('PYTHONPATH', ''))
            replay_env = dict(env, PYTHONPATH=os.pathsep.join(paths), OMP_NUM_THREADS='1',
                              OPENBLAS_NUM_THREADS='1')
            with (output/'replay.log').open('w') as log:
                replay = subprocess.Popen(result['replay_command'], cwd=ROOT, env=replay_env,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for name in GESTURES if clips else ('stand', 'crouch', 'stand', 'summon', 'dismiss'):
            action = request_gesture(node, executor, name, timeout=options.timeout, replay=replay)
            result['actions'].append(action)
            verify_action(action, standing_z)
        if clips:
            if replay.wait(timeout=options.timeout) != 0:
                raise RuntimeError('Video replay did not finish successfully, see replay.log')
            for action in result['actions']:
                name = action['gesture']
                action['video'] = str(clips[name])
                action['recognition'] = verified_prediction(output/'predictions'/f'{name}.jsonl', name)

        # Hold semantic ownership and ensure a gesture cannot change the posture.
        claimed = call_service(executor, node.semantic_claim)
        if not claimed.success:
            raise RuntimeError(f'Semantic ownership was not granted while idle: {claimed.message}')
        before = node.pose['z']
        result['semantic_ownership'] = dict(claimed=True, rejected_gesture=None)
        start = len(node.events)
        node.request.publish(String(data='crouch'))
        spin_until(executor, lambda: any(
            event.get('gesture') == 'crouch' and event.get('state') == 'failed'
            for event in node.events[start:]), 8., 'gesture rejection while semantic owns base')
        rejected = next(event for event in reversed(node.events[start:])
                        if event.get('gesture') == 'crouch' and event.get('state') == 'failed')
        spin_until(executor, lambda: node.owner == 'semantic', 3., 'semantic owner retention')
        after = node.pose['z']
        if abs(after-before) > .015:
            raise RuntimeError(f'Rejected gesture altered body height: {before:.3f} to {after:.3f} m')
        result['semantic_ownership'].update(rejected_gesture=rejected, z_before=before, z_after=after)
        released = call_service(executor, node.semantic_release)
        if not released.success:
            raise RuntimeError(f'Semantic release failed: {released.message}')
        spin_until(executor, lambda: node.owner == 'none', 3., 'semantic release')

        result['pose_samples'] = node.poses
        result['events'] = node.events
        if options.record_joints:
            if not node.joint_samples:
                raise RuntimeError('No joint positions received for replay')
            (output/'joints.jsonl').write_text(''.join(
                json.dumps(row, allow_nan=False)+'\n' for row in node.joint_samples))
            result['joint_samples'] = len(node.joint_samples)
        result['outcome'] = 'succeeded'
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        if node is not None:
            result['pose_samples'] = node.poses
            result['events'] = node.events
        result['outcome'] = 'failed'
    finally:
        if executor is not None:
            executor.remove_node(node)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.try_shutdown()
        if replay is not None and replay.poll() is None:
            result['replay_cleanup'] = stop_process(replay)
        result['cleanup'] = stop_process(process)
        if result['cleanup'] and result['cleanup']['remaining_groups']:
            result['outcome'] = 'failed'
            result['cleanup_error'] = 'Launched process groups remain after cleanup'
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        (output/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                                       allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('events', 'pose_samples')},
                     ensure_ascii=False, indent=2, allow_nan=False), flush=True)
    return 0 if result['outcome'] == 'succeeded' else 1


if __name__ == '__main__':
    raise SystemExit(main())
