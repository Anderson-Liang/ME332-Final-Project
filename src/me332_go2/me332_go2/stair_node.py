import math

from control_msgs.msg import DynamicJointState
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from tf2_ros import TransformBroadcaster

from me332_go2.recovery import MeasuredCrawl as Crawl
from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, Terrain, feet_from_joints


class StairNode(Node):
    def __init__(self):
        super().__init__("me332_stair_gait")
        edges = self.declare_parameter("stair_edges", [1.8, 2.52, 3.24, 4.09, 4.81, 5.53]).value
        heights = self.declare_parameter("stair_heights", [.1, .2, .3, .2, .1, .0]).value
        late_lateral_feedback = self.declare_parameter("late_lateral_feedback", True).value
        self.gait = Crawl(
            Terrain(edges, heights), self.declare_parameter("lane_y", .8).value,
            self.declare_parameter("stride", .155).value,
            late_lateral_feedback=late_lateral_feedback,
        )
        self.get_logger().info(f"late_lateral_feedback={late_lateral_feedback}")
        self.require_contact = self.declare_parameter("require_contact", True).value
        self.command = self.create_publisher(Float64MultiArray, "/stair_leg_controller/commands", 5)
        self.status = self.create_publisher(
            String, "/me332/stair_gait_status", QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.tf = TransformBroadcaster(self)
        self.odom = None
        self.joints = None
        self.loads = None
        self.command_time = -100.0
        self.yaw_trim = 0.0
        self.last_state = ""
        self.logged_touchdown = None
        self.start_time = None
        self.create_subscription(Twist, "/cmd_vel", self.on_command, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        self.create_subscription(DynamicJointState, "/dynamic_joint_states", self.on_loads,
                                 qos_profile_sensor_data)
        self.create_timer(0.025, self.update)
        self.publish_status("waiting")

    def seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_command(self, message):
        self.command_time = self.seconds() if message.linear.x > 0.01 else -100.0
        trim = message.angular.z
        self.yaw_trim = trim if math.isfinite(trim) else 0.0

    def on_odom(self, odometry):
        measured = odometry.pose.pose
        position = measured.position
        q = measured.orientation
        orientation = Quaternion(q.x, q.y, q.z, q.w)
        twist = odometry.twist.twist
        linear = twist.linear
        angular = twist.angular
        velocity = orientation.rotate(Point(linear.x, linear.y, linear.z))
        yaw_rate = orientation.rotate(Point(angular.x, angular.y, angular.z)).z
        if not all(math.isfinite(value) for value in
                   (position.x, position.y, position.z, q.x, q.y, q.z, q.w,
                    velocity.x, velocity.y, velocity.z, yaw_rate)):
            return
        stamp = odometry.header.stamp
        sample_time = stamp.sec + stamp.nanosec * 1e-9
        self.odom = (sample_time, Point(position.x, position.y, position.z),
                     orientation, yaw_rate, velocity)
        transform = TransformStamped(header=odometry.header, child_frame_id=odometry.child_frame_id)
        transform.transform.translation.x = position.x
        transform.transform.translation.y = position.y
        transform.transform.translation.z = position.z
        transform.transform.rotation = measured.orientation
        self.tf.sendTransform(transform)

    def on_joints(self, state):
        positions = dict(zip(state.name, state.position))
        if all(joint in positions for joint in JOINTS):
            self.joints = (self.seconds(), tuple(positions[joint] for joint in JOINTS))

    def on_loads(self, state):
        try:
            sensor = state.interface_values[state.joint_names.index("foot_force")]
            values = dict(zip(sensor.interface_names, sensor.values))
            self.loads = (self.seconds(), tuple(values[f"{leg}_foot_force"] for leg in LEGS))
        except (ValueError, KeyError):
            return

    def publish_status(self, state):
        if state != self.last_state:
            self.status.publish(String(data=state))
            if state.startswith("shift:"):
                target = self.gait.target
                body = self.gait.shift_to
                start = self.gait.shift_from
                self.get_logger().info(
                    f"{state} target=({target.x:.3f}, {target.y:.3f}, {target.z:.3f}) m "
                    f"body_goal=({body.x:.3f}, {body.y:.3f}, {body.z:.3f}) m "
                    f"shift_from=({start.x:.3f}, {start.y:.3f}, {start.z:.3f}) m "
                    f"transfer={self.gait.transfer_duration:.2f} s"
                )
            elif (state.startswith(("measured_", "blocked:measured_"))
                  and self.joints is not None and self.odom is not None and self.loads is not None):
                from me332_go2.measured_plan import leg_clear, support_margin
                _, body, q, yaw_rate, velocity = self.odom
                feet = tuple(body + q.rotate(f) for f in feet_from_joints(self.joints[1]))
                on_treads = [self.gait._on_anchor(f, a) for f, a in zip(feet, self.gait.anchors)]
                clear = [leg_clear(self.gait, i, f, body, q) for i, f in enumerate(feet)]
                self.get_logger().info(
                    f"{state} body={body} on_treads={on_treads} calf_clear={clear} "
                    f"margin={support_margin(body, feet):.3f} velocity={velocity} "
                    f"yaw_rate={yaw_rate:.3f} loads={tuple(round(n, 1) for n in self.loads[1])}"
                )
            elif state.startswith("blocked:reach:"):
                self.get_logger().error(f"{state} no touchdown within body clearance and leg reach")
            self.last_state = state

    def log_touchdown(self, label, touchdown, commands, feedback):
        def xyz(value):
            return f"({value.x:.3f},{value.y:.3f},{value.z:.3f})"

        def leg_angles(values):
            start = 3 * touchdown.leg
            return "(" + ",".join(f"{value:.3f}" for value in values[start:start+3]) + ")"

        error = touchdown.error
        force = "unavailable" if touchdown.force is None else f"{touchdown.force:.2f} N"
        message = (
            f"{label}:{LEGS[touchdown.leg]} measured_foot={xyz(touchdown.foot)} m "
            f"goal_foot={xyz(touchdown.goal)} m xy_error={math.hypot(error.x, error.y):.3f} m "
            f"z_error={abs(error.z):.3f} m force={force} measured_body={xyz(touchdown.body)} m "
            f"goal_body={xyz(touchdown.body_goal)} m command_q={leg_angles(commands)} rad "
            f"measured_q={leg_angles(feedback)} rad"
        )
        if label == "blocked:touchdown":
            self.get_logger().error(message)
        else:
            self.get_logger().info(message)

    def update(self):
        now = self.seconds()
        if self.odom is None or self.joints is None or max(now - self.odom[0], now - self.joints[0]) > .25:
            self.publish_status("waiting:odometry_or_joints")
            return
        if self.start_time is None:
            self.start_time = now
        if now - self.start_time < 0.60:
            return
        if self.require_contact and (self.loads is None or now - self.loads[0] > .25):
            self.publish_status("waiting:foot_forces")
            return
        _, body, quaternion, yaw_rate, velocity = self.odom
        measured = tuple(body + quaternion.rotate(foot) for foot in feet_from_joints(self.joints[1]))
        loads = self.loads[1] if self.require_contact else None
        advance = now - self.command_time < .40
        rebalancing = self.gait.rebalance_leg
        retarget_at = self.gait.retarget_at
        angles = self.gait.update(now, body, measured, advance, loads, quaternion, yaw_rate,
                                  self.yaw_trim if advance else 0.0, velocity)
        self.command.publish(Float64MultiArray(data=list(angles)))
        if self.gait.rebalance_leg is not None and rebalancing != self.gait.rebalance_leg:
            leg = self.gait.rebalance_leg
            self.get_logger().info(f"rebalance_support:{LEGS[leg]} force={loads[leg]:.2f} N after full probe, "
                                   "tracking stored anchor from measured trunk pose")
        if self.gait.retarget_at is not None and retarget_at != self.gait.retarget_at:
            target = self.gait.shift_to
            self.get_logger().info(f"retarget_mixed_shift:{LEGS[self.gait.leg]} "
                                   f"body_goal=({target.x:.3f},{target.y:.3f},{target.z:.3f}) m")
        if self.gait.last_touchdown is not self.logged_touchdown:
            self.logged_touchdown = self.gait.last_touchdown
            self.log_touchdown("last_touchdown", self.logged_touchdown, angles, self.joints[1])
        if self.gait.status.startswith("blocked:touchdown:") and self.gait.status != self.last_state:
            self.log_touchdown("blocked:touchdown", self.gait.touchdown_attempt, angles, self.joints[1])
        if self.gait.status.startswith(("blocked:transfer:", "blocked:settling:")) and self.gait.status != self.last_state:
            desired = self.gait.body
            offset = self.gait.rebalance_offset
            self.get_logger().error(
                f"{self.gait.status} body=({body.x:.3f},{body.y:.3f},{body.z:.3f}) m "
                f"goal=({desired.x:.3f},{desired.y:.3f},{desired.z:.3f}) m "
                f"velocity=({velocity.x:.3f},{velocity.y:.3f},{velocity.z:.3f}) m/s "
                f"yaw={quaternion.yaw():.3f} rad yaw_rate={yaw_rate:.3f} rad/s "
                f"forces={loads} probe_m={tuple(round(p, 3) for p in self.gait.support_preload)} "
                f"rebalance_xy=({offset.x:.3f},{offset.y:.3f}) m "
                f"shift_progress={self.gait.shift_progress:.2f} s "
                f"hind_drop_lip={self.gait.hind_drop_lip} forward_lead={self.gait.forward_lead:.3f} m"
            )
        self.publish_status(self.gait.status)


def main():
    rclpy.init()
    node = StairNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
