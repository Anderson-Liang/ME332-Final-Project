import json
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool


class GestureMotion(Node):
    distances = {'summon': 0.24, 'dismiss': -0.24}

    def __init__(self):
        super().__init__('me332_gesture_motion')
        self.velocity = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status = self.create_publisher(String, '/me332/gesture_motion_status', QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, '/me332/gesture_request', self.request, 10)
        self.create_subscription(Odometry, '/odom', self.odometry, qos_profile_sensor_data)
        self.posture = self.create_client(SetBool, '/me332/base_stand')
        self.pose = None
        self.goal = None
        self.pending = None
        self.phase = 'idle'
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.report('idle')

    def odometry(self, message):
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q.x*q.x + q.y*q.y))))
        yaw = math.atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0 * (q.y*q.y + q.z*q.z))
        stamp = message.header.stamp
        if all(map(math.isfinite, (p.x, p.y, p.z, yaw, tilt))):
            self.pose = (p.x, p.y, p.z, yaw, tilt, stamp.sec + stamp.nanosec * 1e-9, time.monotonic())

    def report(self, state, detail='', distance=None):
        self.phase = state
        data = json.dumps({'state': state, 'gesture': self.goal, 'detail': detail,
                           'body_z_m': self.pose[2] if self.pose else None,
                           'displacement_m': distance}, sort_keys=True)
        self.status.publish(String(data=data))
        self.get_logger().info(f'GESTURE_MOTION {data}')

    def request(self, message):
        if message.data not in ('summon', 'dismiss', 'stand', 'crouch') or self.goal is not None:
            return
        self.goal = message.data
        self.deadline = time.monotonic() + 45
        self.settled_since = None
        if not self.fresh_pose() or not self.posture.service_is_ready():
            self.finish('failed', 'Wait for Gazebo odometry and the base posture controller')
            return
        self.pending = self.posture.call_async(SetBool.Request(data=self.goal != 'crouch'))
        self.report('requesting_posture')

    def fresh_pose(self):
        return self.pose is not None and time.monotonic() - self.pose[-1] < 3.0

    def finish(self, state, detail, distance=None):
        self.velocity.publish(Twist())
        self.report(state, detail, distance)
        self.goal = None
        self.pending = None

    def tick(self):
        if self.goal is None:
            return
        if time.monotonic() > self.deadline or not self.fresh_pose() or self.pose[4] > 0.45:
            self.finish('failed', 'Motion deadline, stale odometry, or excessive base tilt')
            return
        if self.phase == 'requesting_posture':
            if not self.pending.done():
                return
            try:
                result = self.pending.result()
            except Exception as error:
                self.finish('failed', str(error))
                return
            if result.success:
                self.report('verifying_posture')
            else:
                self.finish('failed', result.message)
            return
        x, y, z, yaw, _, t, _ = self.pose
        if self.phase == 'verifying_posture':
            reached = z <= 0.245 if self.goal == 'crouch' else z >= 0.29
            if not reached:
                self.settled_since = None
                return
            if self.settled_since is None:
                self.settled_since = t
            if t - self.settled_since < 0.4:
                return
            if self.goal in self.distances:
                self.origin = (x, y, yaw)
                self.report('walking')
            else:
                self.finish('succeeded', 'Measured target height held for 0.4 simulated seconds')
            return
        x0, y0, yaw0 = self.origin
        progress = (x - x0)*math.cos(yaw0) + (y - y0)*math.sin(yaw0)
        direction = math.copysign(1.0, self.distances[self.goal])
        if direction * progress >= abs(self.distances[self.goal]):
            self.finish('succeeded', 'Measured signed walking displacement', progress)
            return
        command = Twist()
        command.linear.x = direction * 0.085
        error = math.remainder(yaw0 - yaw, math.tau)
        command.angular.z = max(-0.22, min(0.22, 1.6 * error))
        self.velocity.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = GestureMotion()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
