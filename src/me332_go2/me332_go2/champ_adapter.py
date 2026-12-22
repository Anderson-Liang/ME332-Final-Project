"""Project velocity, posture service and TF interfaces for the flat-ground CHAMP gait."""

import math
import time

from geometry_msgs.msg import Pose, TransformStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import TransformBroadcaster


def strafe(origin, pose, speed):
    """Maintain a lateral line in the frame at the start of the step."""
    x, y, yaw = origin
    along = (pose[0]-x)*math.cos(yaw) + (pose[1]-y)*math.sin(yaw)
    error = math.remainder(yaw-pose[2], math.tau)
    vx = .21*abs(speed) - 1.8*along - speed*math.sin(error)
    return max(-.09, min(.09, vx)), max(-.3, min(.3, 2.4*error))


class ChampAdapter(Node):
    # CHAMP interprets body_pose.z as an offset from its nominal standing height.
    crouch_offset_m = -0.045
    posture_rate_mps = 0.06

    def __init__(self):
        super().__init__("me332_champ_adapter")
        self.stand_requested = True
        self.walk_ready = False
        self.still_since = None
        self.last_odom_s = None
        self.side = None
        self.height_offset = 0.0
        self.height_velocity = 0.0
        self.height_command_at = -math.inf
        self.tf = TransformBroadcaster(self)
        self.velocity = self.create_publisher(Twist, "/champ/cmd_vel_ready", 10)
        self.body_pose = self.create_publisher(Pose, "/body_pose", 1)
        self.height_limit = self.create_publisher(String, "/me332/champ/height_limit", QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.last_limit = None
        self.create_subscription(Twist, "/cmd_vel", self.on_twist, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_service(SetBool, "/me332/base_stand", self.on_stand)

    def fresh_odom(self):
        now = self.get_clock().now().nanoseconds * 1e-9
        # /clock and /odom arrive independently. Allow one odometry period of skew.
        return self.last_odom_s is not None and -0.025 <= now - self.last_odom_s <= 0.25

    def on_twist(self, message):
        if not self.fresh_odom() or not math.isfinite(message.linear.z):
            message = Twist()
        # Live gestures use a bounded vertical velocity. None suspends the
        # one-shot posture target so a zero Twist freezes a partial crouch.
        if message.linear.z:
            self.stand_requested = None
        if self.stand_requested is None:
            rate = self.posture_rate_mps
            self.height_velocity = max(-rate, min(rate, message.linear.z))
            if message.linear.x and not self.height_velocity:
                self.height_velocity = rate
            self.height_command_at = time.monotonic()
            if self.height_velocity < 0:
                self.walk_ready = False
                self.still_since = None
        if message.linear.z or not self.walk_ready:
            message = Twist()
        if message.linear.y and not message.linear.x and not message.angular.z:
            if (not self.side or self.side[0]*message.linear.y <= 0
                    or self.last_odom_s-self.side[1] > .25):
                self.origin = self.pose
            self.side = message.linear.y, self.last_odom_s
            message.linear.x, message.angular.z = strafe(self.origin, self.pose, message.linear.y)
        else:
            self.side = None
        self.velocity.publish(message)

    def on_stand(self, request, response):
        if not self.fresh_odom():
            response.message = "Waiting for current Gazebo odometry."
            return response
        if self.stand_requested != request.data:
            self.stand_requested = request.data
            self.walk_ready = False
            self.still_since = None
            self.velocity.publish(Twist())
        response.success = True
        response.message = "Stand selected." if request.data else "Crouch selected."
        return response

    def on_odom(self, odom):
        pose = odom.pose.pose
        transform = TransformStamped()
        transform.header = odom.header
        transform.child_frame_id = odom.child_frame_id
        transform.transform.translation.x = pose.position.x
        transform.transform.translation.y = pose.position.y
        transform.transform.translation.z = pose.position.z
        transform.transform.rotation = pose.orientation
        self.tf.sendTransform(transform)

        stamp = odom.header.stamp
        now = stamp.sec + stamp.nanosec * 1e-9
        elapsed = 0.0 if self.last_odom_s is None else now - self.last_odom_s
        if elapsed < 0.0 or elapsed > 0.25:
            self.walk_ready = False
            self.still_since = None
            self.velocity.publish(Twist())
        q = pose.orientation
        self.pose = (pose.position.x, pose.position.y,
                     math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))
        if elapsed < 0 or elapsed > .25:
            self.side = None
        self.last_odom_s = now
        if self.stand_requested is None:
            velocity = self.height_velocity if time.monotonic() - self.height_command_at < .30 else 0.0
        else:
            velocity = self.posture_rate_mps if self.stand_requested else -self.posture_rate_mps
        step = velocity * max(0.0, min(elapsed, 0.1))
        target = max(self.crouch_offset_m, min(0.0, self.height_offset + step))
        if self.height_offset != target:
            self.height_offset = target
            command = Pose()
            command.orientation.w = 1.0
            command.position.z = self.height_offset
            self.body_pose.publish(command)

        limit = "stand" if target == 0.0 else "crouch" if target == self.crouch_offset_m else "partial"
        if limit != self.last_limit:
            self.height_limit.publish(String(data=limit))
            self.last_limit = limit

        if self.walk_ready or self.stand_requested is False:
            return
        speed = odom.twist.twist
        q = pose.orientation
        upright = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        settled = (
            self.height_offset == 0.0 and 0.228 <= pose.position.z <= 0.28
            and upright >= math.cos(math.radians(5.0))
            and math.hypot(speed.linear.x, speed.linear.y) <= 0.02
            and abs(speed.angular.z) <= 0.08
        )
        if not settled or elapsed > 0.1:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = now
        elif now - self.still_since >= 1.0:
            self.walk_ready = True


def main(args=None):
    rclpy.init(args=args)
    node = ChampAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
