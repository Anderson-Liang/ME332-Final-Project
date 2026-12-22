#!/usr/bin/env python3
"""Record a Gazebo pick/place task with measured controller and object feedback."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Thread
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

import rclpy
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger


class Probe(Node):
    def __init__(self, output):
        super().__init__('grasp_task_probe')
        self.events = (output / 'events.jsonl').open('w')
        self.latest = {}
        self.create_subscription(String, '/me332/arm/observations',
                                 lambda msg: self.record('objects', msg.data), 10)
        self.create_subscription(String, '/me332/arm_status',
                                 lambda msg: self.record('arm_status', msg.data), 10)
        self.create_subscription(JointState, '/joint_states', self.joints, qos_profile_sensor_data)
        for name in ('arm_controller', 'gripper_controller'):
            self.create_subscription(JointTrajectoryControllerState,
                                     f'/{name}/controller_state',
                                     lambda msg, name=name: self.controller(name, msg),
                                     qos_profile_sensor_data)
        self.service_clients = {name: self.create_client(Trigger, '/me332/' + name)
                        for name in ('arm_ready', 'pick', 'place')}
        self.parameters = AsyncParameterClient(self, '/me332_arm')

    def record(self, kind, data):
        self.latest[kind] = data
        self.events.write(json.dumps(dict(wall=time.time(), kind=kind, data=data)) + '\n')
        self.events.flush()

    def joints(self, msg):
        self.record('joints', dict(names=list(msg.name), positions=list(msg.position),
                                   velocities=list(msg.velocity)))

    def controller(self, name, msg):
        self.record(name, dict(joints=list(msg.joint_names),
                               positions=list(msg.feedback.positions),
                               velocities=list(msg.feedback.velocities),
                               error=list(msg.error.positions)))

    @staticmethod
    def wait(future, timeout):
        deadline = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > deadline:
                raise TimeoutError('ROS response timed out')
            time.sleep(.05)
        return future.result()

    def call(self, name, timeout=60):
        if not self.service_clients[name].wait_for_service(timeout_sec=5):
            raise RuntimeError(f'{name} service unavailable')
        result = self.wait(self.service_clients[name].call_async(Trigger.Request()), timeout)
        self.record(name, dict(success=result.success, message=result.message))
        return dict(success=result.success, message=result.message)


def build_base_launch_command(args):
    """Start the stationary pick/place verification with the flat CHAMP gait."""
    return [
        'ros2', 'launch', 'me332_go2', 'base.launch.py',
        f'world:={args.world.resolve()}', f'world_name:={args.world_name}',
        f'x:={args.x}', f'y:={args.y}', f'yaw:={args.yaw}',
        'stairs_mode:=false', 'balance_assist:=false',
    ]


def run(args):
    root = ROOT
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(ROS_DOMAIN_ID=str(args.domain), GZ_PARTITION=f'me332_grasp_{os.getpid()}',
                      GZ_IP='127.0.0.1', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      ROS_LOG_DIR=str(output / 'ros'))
    rclpy.init(args=[])
    probe = Probe(output)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(probe)
    thread = Thread(target=executor.spin, daemon=True)
    thread.start()
    commands = [
        build_base_launch_command(args),
        ['ros2', 'launch', 'me332_arm', 'arm.launch.py'],
    ]
    processes = []
    report = dict(model=args.model, commands=commands, outcome='failed')
    started = time.monotonic()
    try:
        for index, command in enumerate(commands):
            with (output / f'launch-{index}.log').open('w') as log:
                processes.append(subprocess.Popen(command, cwd=root, stdout=log,
                                                   stderr=subprocess.STDOUT,
                                                   start_new_session=True))
        deadline = time.monotonic() + 70
        while time.monotonic() < deadline:
            if any(process.poll() is not None for process in processes):
                raise RuntimeError('Launch exited before readiness')
            if probe.service_clients['arm_ready'].service_is_ready():
                result = probe.call('arm_ready')
                if result['success']:
                    break
            time.sleep(.5)
        else:
            raise RuntimeError('Arm readiness timeout')
        if not probe.parameters.wait_for_services(timeout_sec=5):
            raise RuntimeError('Arm parameter service unavailable')
        result = probe.wait(probe.parameters.set_parameters([
            Parameter('target_model', value=args.model),
            Parameter('target_color', value=args.color),
            Parameter('target_half_height', value=args.half_height),
        ]), 5)
        if not all(item.successful for item in result.results):
            raise RuntimeError('Target parameter rejected')
        time.sleep(2)
        report['before'] = dict(probe.latest)
        report['pick'] = probe.call('pick')
        if report['pick']['success']:
            report['lifted'] = dict(probe.latest)
            report['place'] = probe.call('place')
            if report['place']['success']:
                report['outcome'] = 'succeeded'
        time.sleep(1)
        report['after'] = dict(probe.latest)
    except Exception as error:
        report['error'] = str(error)
    finally:
        report['wall_seconds'] = time.monotonic() - started
        (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
        executor.shutdown()
        thread.join(timeout=5)
        probe.events.close()
        probe.destroy_node()
        rclpy.shutdown()
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ('before', 'lifted', 'after', 'commands')}, indent=2))
    return 0 if report['outcome'] == 'succeeded' else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--world', type=Path, default=Path('src/me332_nav/worlds/me332_standard_stairs.sdf'))
    parser.add_argument('--world-name', default='standard_maze')
    parser.add_argument('--model', default='start_red_ball')
    parser.add_argument('--color', default='red')
    parser.add_argument('--half-height', type=float, default=.045)
    parser.add_argument('--x', type=float, default=.37)
    parser.add_argument('--y', type=float, default=.28)
    parser.add_argument('--yaw', type=float, default=0.)
    parser.add_argument('--domain', type=int, default=231)
    raise SystemExit(run(parser.parse_args()))
