"""Hold measured joints and blend the CHAMP reference after ownership readback."""
import json
import math
from time import monotonic

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from me332_go2.champ_handoff import JointHandoff
from me332_go2.stairs import JOINTS


class ChampJointHandoff(Node):
    def __init__(self):
        super().__init__('me332_champ_joint_handoff')
        self.blend = JointHandoff(self.declare_parameter('handoff_duration', 1.).value)
        self.measured = self.raw = None
        self.last_output = None
        self.phase = 'passthrough'
        self.closed = set()
        self.output = self.create_publisher(
            JointTrajectory, '/joint_group_effort_controller/joint_trajectory', 10)
        self.status = self.create_publisher(String, '/me332/champ/handoff_status', 10)
        self.create_subscription(JointState, '/joint_states', self.on_joints, qos_profile_sensor_data)
        self.create_subscription(JointTrajectory, '/me332/champ/raw_joint_trajectory', self.on_raw, 10)
        self.create_subscription(String, '/me332/champ/handoff_request', self.on_request, 10)
        self.create_timer(1./60., self.tick)

    def seconds(self):
        return self.get_clock().now().nanoseconds*1.e-9

    @staticmethod
    def ordered(names, values):
        if len(names) != len(values) or len(set(names)) != len(names):
            raise ValueError('invalid joint names')
        mapping = dict(zip(names, values))
        return JointHandoff.positions(mapping[name] for name in JOINTS)

    def on_joints(self, message):
        try:
            stamp = message.header.stamp
            self.measured = (stamp.sec+stamp.nanosec*1.e-9, monotonic(),
                             self.ordered(message.name, message.position))
        except (ValueError, KeyError, TypeError):
            self.measured = None

    def on_raw(self, message):
        try:
            if len(message.points) != 1:
                raise ValueError('expected one CHAMP trajectory point')
            self.raw = (self.seconds(), monotonic(),
                        self.ordered(message.joint_names, message.points[0].positions))
        except (ValueError, KeyError, TypeError):
            self.raw = None

    def fresh(self, sample):
        return (sample is not None and math.isfinite(sample[0])
                and -.025 <= self.seconds()-sample[0] <= .15
                and monotonic()-sample[1] <= 2.5)

    def report(self, phase=None, reason=''):
        self.status.publish(String(data=json.dumps(dict(
            token=self.blend.token, phase=phase or self.phase, reason=reason))))

    def on_request(self, message):
        try:
            request = json.loads(message.data)
            token, action = request['token'], request['action']
            if not isinstance(token, str) or not token or len(token) > 128:
                return
            if action == 'hold':
                if token in self.closed:
                    return
                if token != self.blend.token:
                    if not self.fresh(self.measured) or not self.fresh(self.raw):
                        return
                    if self.blend.token is not None:
                        self.closed.add(self.blend.token)
                    self.blend.hold(token, self.measured[2])
                    self.phase = 'holding'
            elif token != self.blend.token:
                return
            elif action == 'release' and self.phase in ('prepared', 'ramping', 'settled'):
                try:
                    self.blend.release(token, self.seconds())
                except ValueError as error:
                    self.fail(str(error))
                    return
                if self.phase == 'prepared':
                    self.phase = 'ramping'
            elif action == 'abort':
                self.blend.abort(token, self.measured[2] if self.fresh(self.measured)
                                 else self.blend.pose)
                self.closed.add(token)
                self.phase = 'aborted'
        except (KeyError, TypeError, ValueError):
            return

    def fail(self, reason):
        pose = self.last_output if self.last_output is not None else self.blend.pose
        if pose is not None:
            self.blend.abort(self.blend.token, pose)
        self.phase = 'error'
        self.report(reason=reason)

    def tick(self):
        if not self.fresh(self.raw) or not self.fresh(self.measured):
            if self.phase in ('holding', 'prepared', 'ramping', 'settled'):
                self.fail('lost fresh CHAMP or measured joints during handoff')
            else:
                self.report(self.phase if self.phase == 'error' else 'waiting',
                            'waiting for fresh CHAMP and measured joints')
            return
        try:
            positions = self.blend.sample(self.seconds(), self.raw[2])
        except ValueError as error:
            self.fail(str(error))
            return
        point = JointTrajectoryPoint(positions=list(positions))
        point.time_from_start.nanosec = 16666667
        self.output.publish(JointTrajectory(joint_names=list(JOINTS), points=[point]))
        self.last_output = positions
        if self.phase == 'holding':
            self.phase = 'prepared'
        elif self.phase == 'ramping' and self.blend.ready:
            self.phase = 'settled'
        self.report()


def main(args=None):
    rclpy.init(args=args)
    node = ChampJointHandoff()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
