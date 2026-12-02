"""Drive the stair gait and record ordered odometry evidence for each riser."""

from dataclasses import asdict
import json
import math
from statistics import median
import time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger

from me332_nav.stairs import FINISH_X, FIRST_EDGE_X, HeadingRecovery, LANE_Y, StairSample, StairWitness


class StairsNavigator(Node):
    def __init__(self):
        super().__init__("me332_stairs_navigator")
        self.declare_parameter("autostart", False)
        self.declare_parameter("crossing_speed", 0.12)
        self.declare_parameter("startup_settle_time", 2.0)
        self.declare_parameter("startup_timeout", 180.0)
        self.declare_parameter("traverse_timeout", 300.0)
        self.declare_parameter("odom_timeout", 5.0)
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("require_gait_ready", True)

        self.state = ""
        self.gait_status = "waiting"
        self.startup_deadline = time.monotonic() + self.value("startup_timeout")
        self.pose = None
        self.received_at = 0.0
        self.baseline = []
        self.witness = None
        self.heading_recovery = HeadingRecovery()
        self.start_time = 0.0
        self.landing_since = None
        self.velocity = self.create_publisher(Twist, "/cmd_vel", 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, "/me332/stairs_status", latched)
        self.evidence = self.create_publisher(
            String, "/me332/stairs_evidence",
            QoSProfile(depth=8, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(
            Odometry, "/odom", self.receive_odometry, qos_profile_sensor_data
        )
        self.create_subscription(
            String, "/me332/stair_gait_status", self.receive_gait_status, latched
        )
        self.create_service(Trigger, "/me332/traverse_steps", self.request_start)
        self.create_service(Trigger, "/me332/cancel_steps", self.request_cancel)
        self.create_timer(0.05, self.control, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.report("waiting_for_odom")

    def value(self, parameter):
        return self.get_parameter(parameter).value

    def report(self, state, detail=""):
        if state == self.state:
            return
        self.state = state
        self.status.publish(String(data=state))
        message = f"STAIRS {state}" + (f" | {detail}" if detail else "")
        if state == "failed":
            self.get_logger().error(message)
        else:
            self.get_logger().info(message)

    def publish_evidence(self, record):
        record["gait_status"] = self.gait_status
        data = json.dumps(record, sort_keys=True)
        self.evidence.publish(String(data=data))
        self.get_logger().info(f"STAIR_EVIDENCE {data}")

    def receive_gait_status(self, message):
        self.gait_status = message.data

    def receive_odometry(self, message):
        if message.header.frame_id != self.value("odom_frame"):
            return
        position = message.pose.pose.position
        rotation = message.pose.pose.orientation
        quaternion = (rotation.x, rotation.y, rotation.z, rotation.w)
        if not all(math.isfinite(value) for value in (position.x, position.y, position.z, *quaternion)):
            return
        norm = math.hypot(*quaternion)
        if norm < 1e-6:
            return
        x, y, z, w = (value / norm for value in quaternion)
        heading = math.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))
        stamp = message.header.stamp
        seconds = stamp.sec + stamp.nanosec * 1e-9
        self.pose = StairSample(seconds, position.x, position.y, position.z, heading)
        self.received_at = time.monotonic()

    def fresh_pose(self):
        return (
            self.pose is not None and self.pose.sim_time > 0
            and self.get_clock().now().nanoseconds > 0
            and time.monotonic() - self.received_at < self.value("odom_timeout")
        )

    def ready_pose(self):
        pose = self.pose
        return (
            0.35 <= pose.x <= FIRST_EDGE_X - 0.32 and abs(pose.y - LANE_Y) < 0.13
            and 0.20 <= pose.z <= 0.54 and abs(pose.yaw) < 0.18
        )

    def prepare(self):
        if not self.fresh_pose():
            self.baseline.clear()
            self.report("waiting_for_odom")
            return
        if self.value("require_gait_ready") and self.gait_status != "idle":
            self.baseline.clear()
            self.report("waiting_for_gait", self.gait_status)
            return
        if not self.ready_pose():
            self.baseline.clear()
            self.report("settling", "Expected a standing pose in the approach lane before the first step")
            return
        pose = self.pose
        if self.baseline:
            first = self.baseline[0]
            if (
                pose.sim_time < first.sim_time
                or math.hypot(pose.x - first.x, pose.y - first.y) > 0.045
                or abs(pose.z - first.z) > 0.045
            ):
                self.baseline.clear()
        if not self.baseline or self.baseline[-1].sim_time < pose.sim_time:
            self.baseline.append(pose)
        stable_time = pose.sim_time - self.baseline[0].sim_time
        if stable_time < self.value("startup_settle_time") or len(self.baseline) < 3:
            self.report("settling")
            return
        self.report("idle")
        if self.value("autostart"):
            self.begin()
        else:
            # Retain a recent settled interval without allowing standby storage to grow.
            while len(self.baseline) > 3 and self.baseline[1].sim_time <= (
                pose.sim_time - self.value("startup_settle_time")
            ):
                self.baseline.pop(0)

    def begin(self):
        z = median(sample.z for sample in self.baseline)
        self.witness = StairWitness(z)
        self.start_time = self.pose.sim_time
        self.publish_evidence({"surface": "baseline", "initial_ground_z": z, "pose": asdict(self.pose)})
        self.report("approaching")

    def request_start(self, _request, response):
        if self.state != "idle" or not self.fresh_pose() or not self.ready_pose():
            response.message = f"Stair runner is not ready ({self.state})"
            return response
        self.begin()
        response.success = True
        response.message = "Accepted stair traverse; monitor /me332/stairs_status"
        return response

    def request_cancel(self, _request, response):
        if self.witness is None or self.state in ("succeeded", "failed"):
            response.message = "No stair traverse is active"
            return response
        self.finish("failed", "Stair traverse cancelled by request")
        response.success = True
        response.message = "Stair motion request stopped"
        return response

    def finish(self, state, detail):
        self.velocity.publish(Twist())
        self.report(state, detail)

    def settle_at_finish(self, pose):
        self.velocity.publish(Twist())
        idle = not self.value("require_gait_ready") or self.gait_status == "idle"
        if not idle or pose.x < FINISH_X or abs(pose.z - self.witness.ground_z) > 0.060:
            self.landing_since = None
            return
        if self.landing_since is None:
            self.landing_since = pose.sim_time
        elif pose.sim_time - self.landing_since >= 0.40:
            self.publish_evidence({"surface": "landing", "pose": asdict(pose)})
            self.finish("succeeded", f"Six measured changes verified at x={pose.x:.3f} m")

    def control(self):
        if self.state in ("succeeded", "failed"):
            return
        if self.witness is None:
            if self.value("autostart") and time.monotonic() > self.startup_deadline:
                self.finish("failed", "Timed out waiting for standing gait and settled odometry")
                return
            self.prepare()
            return
        if not self.fresh_pose():
            self.finish("failed", "Lost fresh odometry during stair traverse")
            return
        if self.gait_status.startswith("blocked:"):
            self.finish("failed", f"Stair gait {self.gait_status}")
            return
        pose = self.pose
        if pose.sim_time - self.start_time > self.value("traverse_timeout"):
            self.finish("failed", f"Stair traversal timed out during {self.state}")
            return
        if abs(pose.y - LANE_Y) > 0.46:
            self.finish("failed", f"Robot left the stair lane at y={pose.y:.3f} m")
            return
        gait_idle = not self.value("require_gait_ready") or self.gait_status == "idle"
        heading = self.heading_recovery.update(pose.sim_time, pose.yaw, gait_idle)
        if heading == 'failed':
            self.finish("failed", f"Stair heading could not be maintained at yaw={pose.yaw:.3f} rad")
            return
        if heading == 'hold':
            self.report("holding_heading", f"Yaw {pose.yaw:.3f} rad, waiting for grounded recovery")
            self.velocity.publish(Twist())
            return
        if self.witness.done:
            self.settle_at_finish(pose)
            return
        if pose.x >= FIRST_EDGE_X - 0.20:
            self.report(self.witness.next_surface.name)
        try:
            record = self.witness.observe(pose)
        except ValueError as error:
            self.finish("failed", str(error))
            return
        if record is not None:
            self.publish_evidence(asdict(record))
            if self.witness.done:
                self.report("settling_after_descent")
                self.settle_at_finish(pose)
                return
            self.report(self.witness.next_surface.name)

        command = Twist()
        command.linear.x = max(0.04, min(0.20, self.value("crossing_speed")))
        command.linear.y = max(-0.08, min(0.08, 1.1 * (LANE_Y - pose.y)))
        command.angular.z = max(-0.22, min(0.22, -1.5 * pose.yaw))
        self.velocity.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = StairsNavigator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok() and node.witness is not None:
            node.velocity.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
