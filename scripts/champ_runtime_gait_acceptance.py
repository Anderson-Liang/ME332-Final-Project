#!/usr/bin/env python3
"""Verify CHAMP runtime swing-height application without starting Gazebo.

Run after sourcing scripts/use_workspace.bash. An isolated ROS domain carries
only this controller, a test clock, velocity input, and trajectory observation.
"""

import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from geometry_msgs.msg import Twist
from rosgraph_msgs.msg import Clock
from trajectory_msgs.msg import JointTrajectory
import xacro
import yaml


PROJECT = Path(__file__).resolve().parents[1]


def controller_parameters(champ):
    robot = xacro.process_file(str(PROJECT / 'src/me332_go2/urdf/robot.xacro'),
                               mappings={'GAZEBO': 'true'}).toxml()
    gait = yaml.safe_load((champ / 'upstream/unitree_go2_sim/config/gait/gait.yaml').read_text())
    gait = gait['/**']['ros__parameters']['gait']
    gait.update(swing_height=0.04, stance_depth=0.005, stance_duration=0.27)
    params = {
        'gazebo': True, 'publish_joint_states': False, 'publish_joint_control': True,
        'publish_foot_contacts': False, 'use_sim_time': True, 'urdf': robot,
        'joint_controller_topic': '/runtime_gait/trajectory', 'gait': gait,
    }
    for leg, prefix in (('left_front', 'FL'), ('right_front', 'FR'),
                        ('left_hind', 'RL'), ('right_hind', 'RR')):
        params[f'joints_map.{leg}'] = [f'{prefix}_{part}' for part in
            ('hip_joint', 'thigh_joint', 'calf_joint', 'foot_fixed')]
        params[f'links_map.{leg}'] = [f'{prefix}_{part}' for part in ('hip', 'thigh', 'calf', 'foot')]
    return params


def verify(executable, champ, output, domain_id):
    output.mkdir(parents=True, exist_ok=True)
    rclpy.init(domain_id=domain_id)
    observer = Node('champ_runtime_gait_acceptance')
    samples = []
    trajectory_subscription = observer.create_subscription(
        JointTrajectory, '/runtime_gait/trajectory', samples.append, 100)
    clock = observer.create_publisher(Clock, '/clock', 10)
    velocity = observer.create_publisher(Twist, '/cmd_vel/smooth', 10)
    client = AsyncParameterClient(observer, '/quadruped_controller_node')
    environment = os.environ.copy()
    environment['ROS_DOMAIN_ID'] = str(domain_id)
    lib = executable.parents[1]
    messages = champ / 'install/champ_msgs'
    environment['LD_LIBRARY_PATH'] = ':'.join((str(lib), str(messages / 'lib'),
                                                environment.get('LD_LIBRARY_PATH', '')))
    process = None
    sim_time = 10.0
    report = {'domain_id': domain_id, 'executable': str(executable), 'phases': []}

    def spin_until(future):
        rclpy.spin_until_future_complete(observer, future, timeout_sec=5.0)
        if not future.done():
            raise AssertionError('CHAMP parameter service timed out')
        return future.result()

    def set_height(value, accepted=True):
        result = spin_until(client.set_parameters([Parameter('gait.swing_height', value=value)]))
        assert result.results[0].successful is accepted, result.results[0].reason
        readback = spin_until(client.get_parameters(['gait.swing_height'])).values[0].double_value
        if accepted:
            assert math.isclose(readback, value, abs_tol=1e-9), readback
        return readback

    try:
        with tempfile.TemporaryDirectory(prefix='me332-champ-params-') as temporary:
            configuration = Path(temporary) / 'controller.yaml'
            configuration.write_text(yaml.safe_dump({'/**': {'ros__parameters': controller_parameters(champ)}}))
            with (output / 'controller.log').open('w') as log:
                process = subprocess.Popen([str(executable), '--ros-args', '--params-file', str(configuration)],
                    env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                assert client.wait_for_services(timeout_sec=10.0), 'CHAMP parameter services unavailable'
                # Give DDS the chance to match all three topic endpoints.
                deadline = time.monotonic() + 5.0
                while (clock.get_subscription_count() < 1 or velocity.get_subscription_count() < 1
                       or observer.count_publishers('/runtime_gait/trajectory') < 1):
                    assert time.monotonic() < deadline, 'CHAMP topic discovery timed out'
                    rclpy.spin_once(observer, timeout_sec=0.02)
                for height in (0.04, 0.018, 0.04):
                    set_height(height)
                    samples.clear()
                    for step in range(350):
                        sim_time += 0.01
                        stamp = Clock()
                        stamp.clock.sec = int(sim_time)
                        stamp.clock.nanosec = round((sim_time - int(sim_time)) * 1e9)
                        command = Twist()
                        command.linear.x = 0.12
                        velocity.publish(command)
                        clock.publish(stamp)
                        rclpy.spin_once(observer, timeout_sec=0.002)
                        time.sleep(0.002)
                        if step == 99:
                            samples.clear()
                    assert len(samples) >= 100, f'Only {len(samples)} trajectories received'
                    calf = [msg.points[0].positions[2] for msg in samples]
                    assert all(math.isfinite(value) for value in calf)
                    phase = {'swing_height': height, 'samples': len(calf),
                             'calf_range_rad': max(calf) - min(calf)}
                    report['phases'].append(phase)
                    print(json.dumps(phase), flush=True)
                high, low, restored = [phase['calf_range_rad'] for phase in report['phases']]
                assert low < high * 0.75, f'Runtime height did not lower actual swing trajectory {high=}, {low=}'
                assert math.isclose(restored, high, rel_tol=0.10), f'Original trajectory not restored {restored=}, {high=}'
                for invalid in (-0.01, float('nan'), float('inf'), 1e100, 1, 'invalid'):
                    assert math.isclose(set_height(invalid, accepted=False), 0.04, abs_tol=1e-9)
                report['invalid_values_rejected'] = True
                report['passed'] = True
    finally:
        (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        observer.destroy_node()
        rclpy.shutdown()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--champ-root', type=Path, default=PROJECT / 'evidence/local-reproduction/go2-controller-comparison/champ')
    parser.add_argument('--executable', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--domain-id', type=int, default=232)
    args = parser.parse_args()
    executable = args.executable or args.champ_root / 'tuning/reverse-stop-per-foot/runtime/champ_base/lib/champ_base/quadruped_controller_node'
    print(json.dumps(verify(executable.resolve(), args.champ_root.resolve(), args.output, args.domain_id), indent=2))


if __name__ == '__main__':
    main()
