"""ROS 2 feedback navigation from measured Go2 odometry."""

import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger

from me332_nav.controller import Pose, TiltGuard, WaypointFollower
from me332_nav.maze import load_maze


class Navigator(Node):
    def __init__(self):
        super().__init__("me332_navigator")
        default_config = Path(get_package_share_directory("me332_nav")) / "config" / "maze.json"
        self.declare_parameter("maze_config", str(default_config))
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("max_linear_speed", 0.20)
        self.declare_parameter("max_lateral_speed", 0.15)
        self.declare_parameter("max_angular_speed", 0.45)
        self.declare_parameter("dock_tolerance", 0.035)
        self.declare_parameter("route_timeout", 120.0)
        self.declare_parameter("odom_timeout", 5.0)
        self.declare_parameter("settle_time", 0.40)
        self.declare_parameter("max_body_tilt_deg", 25.0)
        self.declare_parameter("tilt_hold_seconds", 0.25)
        self.tilt_guard = TiltGuard(
            math.radians(self.value("max_body_tilt_deg")), self.value("tilt_hold_seconds")
        )
        self.declare_parameter("online_maze", False)
        self.declare_parameter("goal_high_step", False)
        self.goal_gait = None
        self.online = None
        if self.value("online_maze"):
            from me332_nav.online_maze import OnlineMaze

            self.online = OnlineMaze(self, speed=self.value("max_linear_speed"),
                                     turn=self.value("max_angular_speed"), notify=self.report_progress)
            self.create_service(Trigger, "/me332/finish_maze", self.on_finish_maze)
            if self.value("goal_high_step"):
                from me332_nav.goal_gait import GoalGait

                self.goal_gait = GoalGait.attach(self, active=self.on_goal_approach)
        else:
            self.maze = load_maze(self.value("maze_config"))
        self.latest_pose = None
        self.body_tilt = None
        self.odom_sim_time = None
        self.odom_received_at = 0.0
        self.follower = None
        self.started_at = None
        self.settle_started_at = None
        self.state = "waiting_for_odom"
        self.command = self.create_publisher(Twist, self.value("cmd_vel_topic"), 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, "/me332/navigation_status", latched)
        self.detail = self.create_publisher(String, "/me332/navigation_detail", latched)
        self.create_subscription(
            Odometry, self.value("odom_topic"), self.on_odometry, qos_profile_sensor_data
        )
        self.create_service(Trigger, "/me332/navigate", self.on_start)
        self.create_service(Trigger, "/me332/cancel_navigation", self.on_cancel)
        self.create_timer(0.10, self.control, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.set_status(self.state)

    def value(self, name):
        return self.get_parameter(name).value

    def set_status(self, state):
        self.state = state
        self.status.publish(String(data=state))

    def report_progress(self, message):
        self.detail.publish(String(data=message))
        self.get_logger().info(message)

    def on_odometry(self, message):
        if message.header.frame_id != self.value("odom_frame"):
            return
        position = message.pose.pose.position
        rotation = message.pose.pose.orientation
        quaternion = (rotation.x, rotation.y, rotation.z, rotation.w)
        if not all(math.isfinite(value) for value in (position.x, position.y, *quaternion)):
            return
        norm = math.hypot(*quaternion)
        if norm < 1e-6:
            return
        x, y, z, w = (value / norm for value in quaternion)
        yaw = math.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))
        self.latest_pose = Pose(position.x, position.y, yaw)
        self.body_tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x*x + y*y))))
        stamp = message.header.stamp
        self.odom_sim_time = stamp.sec + 1e-9 * stamp.nanosec
        self.odom_received_at = time.monotonic()

    def odometry_available(self):
        return (
            self.latest_pose is not None
            and time.monotonic() - self.odom_received_at <= self.value("odom_timeout")
        )

    def readiness_status(self):
        if not self.odometry_available():
            return "waiting_for_odom"
        if self.get_clock().now().nanoseconds <= 0:
            return "waiting_for_clock"
        if self.body_tilt > self.tilt_guard.limit:
            return "waiting_for_upright_pose"
        if self.online is not None:
            if not self.online.ready(self.odom_sim_time):
                return "waiting_for_lidar_map"
            if self.online.pickup is None:
                return "waiting_for_red_ball"
        return "idle"

    def on_finish_maze(self, request, response):
        return self.on_start(request, response, finish_maze=True)

    def on_goal_approach(self):
        return self.online is not None and self.follower is self.online and self.online.docking

    def update_goal_gait(self):
        distance = None
        if self.on_goal_approach() and self.odometry_available():
            distance = math.dist((self.latest_pose.x, self.latest_pose.y), self.online.goal)
        before = self.goal_gait.applied
        self.goal_gait.update(distance, self.odom_sim_time)
        height = self.goal_gait.applied
        if height is not None and height != before:
            self.report_progress(f'CHAMP 已确认抬腿高度 {height * 100:g} cm')

    def on_start(self, _request, response, finish_maze=False):
        if self.follower is not None:
            response.message = "Navigation is already running"
            return response
        readiness = self.readiness_status()
        if readiness != "idle":
            response.message = readiness
            return response
        pose = self.latest_pose
        try:
            self.destination = "maze goal" if finish_maze else "pickup dock"
            if self.online and finish_maze:
                if self.online.openings is None:
                    raise ValueError("Pickup must precede exploration")
                self.follower = self.online
                points = "online lidar exploration"
            else:
                if self.online:
                    from me332_nav.online_maze import clear_segment

                    dock, heading = self.online.pickup
                    if not clear_segment(self.online.grid, (pose.x, pose.y), dock):
                        raise ValueError("No clear lidar path to the observed pickup")
                    self.online.begin(pose)
                    self.online.publish([(pose.x, pose.y), dock])
                    points = [dock]
                else:
                    start = self.maze.cell_at(pose.x, pose.y)
                    route = self.maze.plan(start, self.maze.goal_cell)
                    points = [self.maze.center(cell) for cell in route]
                    heading = self.maze.goal_yaw
                self.follower = WaypointFollower(
                    points, heading,
                    max_linear=self.value("max_linear_speed"),
                    max_angular=self.value("max_angular_speed"),
                    dock_tolerance=self.value("dock_tolerance"),
                    max_lateral=self.value("max_lateral_speed"),
                )
        except ValueError as error:
            response.message = str(error)
            return response
        self.started_at = self.get_clock().now()
        self.settle_started_at = None
        self.tilt_guard.raised_at = None
        self.set_status("running")
        response.success = True
        response.message = f"Accepted {self.destination} route {points}"
        self.get_logger().info(response.message)
        return response

    def on_cancel(self, _request, response):
        if self.follower is not None:
            self.finish("failed", "Navigation cancelled by request")
            response.success = True
            response.message = "Navigation stopped"
        else:
            response.message = "No route is running"
        return response

    def finish(self, state, detail):
        self.command.publish(Twist())
        self.follower = None
        if self.goal_gait:
            self.update_goal_gait()
        self.settle_started_at = None
        self.detail.publish(String(data=detail))
        self.set_status(state)
        if state == "succeeded":
            self.get_logger().info(detail)
        else:
            self.get_logger().error(detail)

    def control(self):
        if self.goal_gait:
            self.update_goal_gait()
        if self.follower is None:
            if self.state == "idle" or self.state.startswith("waiting_for_"):
                readiness = self.readiness_status()
                if readiness != self.state:
                    self.set_status(readiness)
            return
        if not self.odometry_available():
            self.finish("failed", "Fresh odometry was lost during navigation")
            return
        now = self.get_clock().now()
        elapsed = (now - self.started_at).nanoseconds * 1e-9
        if elapsed < 0.0 or elapsed > self.value("route_timeout"):
            self.finish("failed", "Navigation clock reset or route timed out")
            return

        stop, sustained = self.tilt_guard.check(self.body_tilt, self.odom_sim_time)
        if stop:
            self.settle_started_at = None
            if sustained:
                self.finish(
                    "failed",
                    f"Body tilt {math.degrees(self.body_tilt):.1f}° remained above "
                    f"{math.degrees(self.tilt_guard.limit):.1f}° for "
                    f"{self.odom_sim_time - self.tilt_guard.raised_at:.2f} s of odometry",
                )
            else:
                self.command.publish(Twist())
            return

        if self.follower is self.online:
            try:
                command = self.online.step(self.latest_pose, self.odom_sim_time, tilt=self.body_tilt)
            except RuntimeError as error:
                self.finish("failed", str(error))
                return
        else:
            previous_index = self.follower.index
            command = self.follower.step(self.latest_pose)
        velocity = Twist()
        velocity.linear.x = command.linear
        velocity.linear.y = command.lateral
        velocity.angular.z = command.angular
        self.command.publish(velocity)
        if self.follower is not self.online and self.follower.index != previous_index:
            pose = self.latest_pose
            self.get_logger().info(
                f"Reached waypoint {previous_index + 1}/{len(self.follower.waypoints)} at "
                f"({pose.x:.3f}, {pose.y:.3f}), yaw {pose.yaw:.3f} rad"
            )
        if not command.done:
            self.settle_started_at = None
            return
        if self.settle_started_at is None:
            self.settle_started_at = now
            return
        if (now - self.settle_started_at).nanoseconds * 1e-9 >= self.value("settle_time"):
            pose = self.latest_pose
            self.finish(
                "succeeded", f"Reached {self.destination} at ({pose.x:.3f}, {pose.y:.3f}), "
                f"yaw {pose.yaw:.3f} rad after {elapsed:.1f} seconds"
            )


def main(args=None):
    rclpy.init(args=args)
    node = Navigator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node.follower is not None and rclpy.ok():
            node.command.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()
