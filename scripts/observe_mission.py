#!/usr/bin/env python3
"""Observe ROS messages during the Gazebo mission and write JSON evidence."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

import rclpy
from control_msgs.msg import DynamicJointState
from controller_manager_msgs.srv import ListControllers
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String


STAIR_MISSIONS = ('stairs_status', 'speech_mission_status')


class Recorder(Node):
    def __init__(self, status_topic='mission_status'):
        super().__init__('me332_acceptance_observer')
        self.status_topic = status_topic
        self.started = time.monotonic()
        self.events = []
        self.initial = None
        self.final = None
        self.distance = 0.0
        self.samples = 0
        self.outcome = None
        self.start_sim_time = None
        self.end_sim_time = None
        self.trace = []
        self.leg_positions = None
        self.foot_loads = None
        self.joint_stamp = self.load_stamp = None
        self.controller_readbacks = []
        self.controllers = self.create_client(ListControllers, "/controller_manager/list_controllers")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        topics = [(status_topic, latched), ('arm_status', QoSProfile(depth=10))]
        if status_topic in STAIR_MISSIONS:
            if status_topic != 'stairs_status':
                topics.append(('stairs_status', latched))
                topics.append(('speech_request', QoSProfile(depth=10)))
            topics.append(('stairs_evidence', QoSProfile(
                depth=8, durability=DurabilityPolicy.TRANSIENT_LOCAL)))
            topics.append(('stair_gait_status', latched))
            topics.append(('hybrid/controller_mode', latched))
            topics.append(('champ/handoff_status', QoSProfile(depth=20)))
            topics.append(('champ/handoff_request', QoSProfile(depth=20)))
            self.create_subscription(JointState, '/joint_states', self.joints, qos_profile_sensor_data)
            self.create_subscription(DynamicJointState, '/dynamic_joint_states',
                                     self.loads, qos_profile_sensor_data)
        else:
            topics.append(('navigation_status', latched))
            topics.append(('navigation_detail', latched))
        for topic, qos in topics:
            self.create_subscription(String, f'/me332/{topic}',
                                     lambda msg, name=topic: self.observe(name, msg), qos)
        self.create_subscription(Odometry, '/odom', self.odometry, qos_profile_sensor_data)

    def observe(self, topic, message):
        self.events.append({'wall_s': round(time.monotonic() - self.started, 3),
                            'stamp_s': self.end_sim_time, 'topic': topic, 'data': message.data})
        if topic == 'hybrid/controller_mode' and message.data in ('champ', 'rl'):
            snapshot = dict(mode=message.data, wall_s=time.monotonic() - self.started,
                            stamp_s=self.end_sim_time)
            self.controller_readbacks.append(snapshot)
            future = self.controllers.call_async(ListControllers.Request())
            def record(future):
                try:
                    snapshot['states'] = {item.name: item.state for item in future.result().controller}
                except Exception as error:
                    snapshot['error'] = str(error)
            future.add_done_callback(record)
        if topic != 'stair_gait_status' or message.data.startswith('blocked:'):
            print(f'{topic}: {message.data}', flush=True)
        if topic == self.status_topic and message.data in ('failed', 'succeeded'):
            self.outcome = message.data

    def joints(self, message):
        self.joint_stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1.e-9
        self.leg_positions = {
            name: position for name, position in zip(message.name, message.position)
            if name.startswith(('FR_', 'FL_', 'RR_', 'RL_')) and math.isfinite(position)
        }

    def loads(self, message):
        if 'foot_force' not in message.joint_names:
            return
        self.load_stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1.e-9
        sensor = message.interface_values[message.joint_names.index('foot_force')]
        self.foot_loads = {name: value for name, value in zip(sensor.interface_names, sensor.values)
                           if math.isfinite(value)}

    def odometry(self, message):
        position = message.pose.pose.position
        point = [position.x, position.y, position.z]
        rotation = message.pose.pose.orientation
        x, y, z, w = rotation.x, rotation.y, rotation.z, rotation.w
        if not all(map(math.isfinite, [*point, x, y, z, w])):
            return
        if self.final is not None:
            self.distance += math.dist(self.final[:2], point[:2])
        else:
            self.initial = point
        self.final = point
        self.samples += 1
        stamp = message.header.stamp
        sim_time = stamp.sec + stamp.nanosec * 1e-9
        if self.start_sim_time is None:
            self.start_sim_time = sim_time
        self.end_sim_time = sim_time
        elapsed = sim_time - self.start_sim_time
        interval = .05 if self.status_topic in STAIR_MISSIONS else .2
        # The 50 ms filter keeps only every other 34 ms odometry frame.
        # A short tread can then lose its entire 100 ms support window.
        crossing = (self.status_topic == 'stairs_status' and self.controller_readbacks
                    and self.controller_readbacks[-1]['mode'] == 'rl')
        if (not self.trace or elapsed - self.trace[-1]['sim_s'] >= interval
                or (crossing and sim_time > self.trace[-1]['stamp_s'])):
            roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
            pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            sample = {'sim_s': round(elapsed, 4), 'stamp_s': sim_time, 'xyz_m': point,
                      'quaternion_xyzw': [x, y, z, w], 'rpy_rad': [roll, pitch, yaw]}
            if self.status_topic in STAIR_MISSIONS:
                sample.update(leg_joint_positions_rad=self.leg_positions, foot_loads_n=self.foot_loads,
                              joint_stamp_s=self.joint_stamp, load_stamp_s=self.load_stamp)
            self.trace.append(sample)

    def report(self):
        duration = (None if self.start_sim_time is None
                    else round(self.end_sim_time - self.start_sim_time, 4))
        return {'outcome': self.outcome or 'timeout', 'events': self.events,
                'wall_s': round(time.monotonic() - self.started, 3),
                'sim_s': duration, 'trajectory': self.trace,
                'controller_readbacks': self.controller_readbacks,
                'odom_samples': self.samples, 'odom_start_xyz_m': self.initial,
                'odom_end_xyz_m': self.final, 'odom_distance_xy_m': round(self.distance, 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--timeout', type=float, default=550.0)
    parser.add_argument('--status-topic', choices=('mission_status', *STAIR_MISSIONS),
                        default='mission_status')
    arguments = parser.parse_args()
    rclpy.init()
    observer = Recorder(arguments.status_topic)
    deadline = time.monotonic() + arguments.timeout
    try:
        while observer.outcome is None and time.monotonic() < deadline:
            rclpy.spin_once(observer, timeout_sec=0.2)
        if observer.outcome is not None:
            drain_until = time.monotonic() + 0.5
            while time.monotonic() < drain_until:
                rclpy.spin_once(observer, timeout_sec=0.1)
    finally:
        report = observer.report()
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        observer.destroy_node()
        rclpy.try_shutdown()
    return 0 if report['outcome'] == 'succeeded' else 1


if __name__ == '__main__':
    raise SystemExit(main())
