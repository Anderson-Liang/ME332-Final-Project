"""Drive the stair gait and record ordered measured evidence for each riser."""

from dataclasses import asdict, replace
import json
import math
from statistics import median
import time

from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
from geometry_msgs.msg import Twist
from controller_manager_msgs.srv import ListControllers, SwitchController
from nav_msgs.msg import Odometry
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger

from me332_go2.stairs import Point, Quaternion
from me332_nav.cargo_safety import CargoSafety
from me332_nav.hybrid_control import VerifiedHybridSwitch, controller_sets
from me332_nav.joint_handoff_client import JointHandoffClient
from me332_nav.stairs import STAIR_COURSES, HeadingRecovery, StairSample, StairWitness
from me332_nav.stair_crossing import StairCrossing


def course_for_stair_evidence(name, require_foot_contact):
    course = STAIR_COURSES[name]
    if require_foot_contact and not course.foot_contact_evidence:
        return replace(course, foot_contact_evidence=True)
    return course


class StairsNavigator(Node):
    def __init__(self):
        super().__init__("me332_stairs_navigator")
        self.declare_parameter("autostart", False)
        self.declare_parameter("crossing_speed", 0.12)
        self.course_name = self.declare_parameter("stair_course", "long").value
        contact_evidence = self.declare_parameter("foot_contact_evidence", False).value
        self.course = course_for_stair_evidence(self.course_name, contact_evidence)
        self.handoff_pose = None
        self.rl = self.declare_parameter("rl_gait", False).value
        self.controller_mode = "champ"
        self.mode_pub = self.create_publisher(
            String, "/me332/hybrid/controller_mode",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.switch_client = self.create_client(
            SwitchController, "/controller_manager/switch_controller")
        self.list_client = self.create_client(
            ListControllers, "/controller_manager/list_controllers")
        self.mode_target = None
        self.declare_parameter("startup_settle_time", 2.0)
        self.declare_parameter("startup_timeout", 180.0)
        self.declare_parameter("traverse_timeout", 300.0)
        self.declare_parameter("finish_recovery_speed", 0.14)
        self.declare_parameter("finish_recovery_timeout", 8.0)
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
        self.initial_cargo_settle_until = 0.0
        self.heading_recovery = HeadingRecovery()
        self.start_time = 0.0
        self.landing_since = None
        self.finish_recovery_started = None
        self.finish_recovery_authorized = False
        self.velocity = self.create_publisher(Twist, "/cmd_vel", 10)
        self.crossing = None
        self.crossing_expected_cargo = None
        self.cargo_safety = CargoSafety(self.stair_terrain_height)
        self.handoff_pose = None
        self.switcher = VerifiedHybridSwitch(
            self.switch_client, self.list_client,
            zero=lambda: self.velocity.publish(Twist()),
            mode=lambda value: self.mode_pub.publish(String(data=value)),
            guard=self.validate_pending_handoff,
            handoff=JointHandoffClient(self),
        )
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
        self.create_subscription(JointState, "/joint_states", self.receive_joints,
                                 qos_profile_sensor_data)
        self.create_subscription(DynamicJointState, "/dynamic_joint_states", self.receive_loads,
                                 qos_profile_sensor_data)
        self.create_subscription(String, "/me332/arm/observations",
                                 self.receive_arm_observations, 10)
        self.create_subscription(
            JointTrajectoryControllerState, "/arm_controller/controller_state",
            lambda message: self.cargo_safety.receive_controller("arm_controller", message), 10)
        self.create_subscription(
            JointTrajectoryControllerState, "/gripper_controller/controller_state",
            lambda message: self.cargo_safety.receive_controller("gripper_controller", message), 10)
        self.create_service(Trigger, "/me332/traverse_steps", self.request_start)
        self.create_service(Trigger, "/me332/cancel_steps", self.request_cancel)
        self.create_service(Trigger, "/me332/rearm_steps", self.request_rearm)
        self.create_timer(0.05, self.control, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.report("waiting_for_odom")

    def receive_arm_observations(self, message):
        """Deliver observations to the current monitor, including after rearm."""
        self.cargo_safety.receive_observations(message)

    def stair_terrain_height(self, x, y):
        if abs(y - self.course.lane) > self.course.lane_limit + .20:
            return 0.0
        progress = self.course.direction * (x - self.course.origin[0])
        heights = [surface.height for surface in self.course.surfaces
                   if surface.left <= progress <= surface.right]
        return max(heights, default=0.0)

    def receive_joints(self, message):
        if self.crossing is not None:
            self.crossing.receive_joints(message)

    def receive_loads(self, message):
        if self.crossing is not None:
            self.crossing.receive_loads(message)

    def validate_pending_handoff(self):
        self.guard_cargo()
        if self.crossing is None or self.handoff_pose is None:
            raise RuntimeError("Measured stair crossing state is unavailable during controller switch")
        seconds, body, orientation, speed, angular = self.handoff_pose
        if abs(seconds - self.pose.sim_time) > .001:
            raise RuntimeError("Odometry changed during controller switch")
        return self.crossing.validate_handoff(
            self.switcher.target, seconds, body, orientation, speed, angular,
            self.gait_status == "idle")

    def guard_cargo(self, *, allow_initial_settling=False):
        expected = self.crossing_expected_cargo
        if expected is None:
            if self.cargo_safety.observed_at is None or time.monotonic() - self.cargo_safety.observed_at > 2.:
                raise RuntimeError("Arm observation is missing or stale during stair traversal")
            if self.cargo_safety.held != "empty":
                expected = self.cargo_safety.held
                self.crossing_expected_cargo = expected
        if expected is not None:
            problem = self.cargo_safety.problem(expected, half_height=.045)
            if problem:
                if (allow_initial_settling and time.monotonic() <= self.initial_cargo_settle_until
                        and ('is still moving' in problem or 'not in its stowed transport pose' in problem)):
                    return problem
                raise RuntimeError(f"Cargo safety check failed: {problem}")
            return None

    def request_controller(self, target):
        """Begin a strict controller handoff, completed by the timer callback."""
        if not self.rl:
            self.finish("failed", "RL stair controller is required for step ascent and descent")
            return False
        if target == self.controller_mode:
            return True
        if self.mode_target is not None:
            return False
        if self.crossing is None or self.crossing.pending != target:
            self.finish("failed", f"Controller switch to {target} has no measured crossing authorization")
            return False
        self.mode_target = target
        self.switcher.start(target)
        self.report("switching_to_" + target)
        return True

    def poll_controller_switch(self):
        """Advance the asynchronous switch and verify exclusive ownership."""
        target = self.mode_target
        if target is None:
            return
        try:
            if self.switcher.poll():
                self.controller_mode = target
                if self.crossing is not None and self.crossing.pending == target:
                    self.crossing.switched(target)
                self.mode_target = None
                self.report("crossing_" + (self.crossing.traversal.phase if self.crossing else target))
        except Exception as error:
            # Keep the target until finish has recorded it. A failed handoff
            # may already have changed the controller manager's ownership.
            try:
                self.finish("failed", str(error))
            finally:
                self.mode_target = None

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
        if self.course_name != "long":
            record["stair_course"] = self.course_name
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
        self.pose = self.course.project(StairSample(seconds, position.x, position.y, position.z, heading))
        linear = message.twist.twist.linear
        angular = message.twist.twist.angular
        self.handoff_pose = (seconds, Point(position.x, position.y, position.z), Quaternion(x, y, z, w),
                             math.hypot(linear.x, linear.y, linear.z),
                             math.hypot(angular.x, angular.y, angular.z))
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
            self.course.ready_min <= pose.x <= self.course.first_edge - 0.32
            and abs(pose.y - self.course.lane) < 0.13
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
            if not self.rl:
                self.finish("failed", "RL stair controller is required for step ascent and descent")
            else:
                self.begin()
        else:
            # Retain a recent settled interval without allowing standby storage to grow.
            while len(self.baseline) > 3 and self.baseline[1].sim_time <= (
                pose.sim_time - self.value("startup_settle_time")
            ):
                self.baseline.pop(0)

    def begin(self):
        z = median(sample.z for sample in self.baseline)
        self.witness = StairWitness(z, course=self.course)
        self.crossing = StairCrossing(self.course, speed=self.value("crossing_speed"))
        self.crossing_expected_cargo = None
        self.initial_cargo_settle_until = time.monotonic() + 8.0
        self.start_time = self.pose.sim_time
        self.landing_since = None
        self.finish_recovery_started = None
        self.finish_recovery_authorized = False
        self.publish_evidence({"surface": "baseline", "initial_ground_z": z, "pose": asdict(self.pose)})
        self.report("approaching")

    def request_start(self, _request, response):
        if self.state != "idle" or not self.fresh_pose() or not self.ready_pose() or not self.rl:
            response.message = f"Stair runner is not ready ({self.state})"
            if not self.rl:
                response.message = "RL stair controller is required for step ascent and descent"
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

    def request_rearm(self, _request, response):
        """Clear one completed run only after a measured return to the start lane."""
        if (self.state != 'succeeded' or self.controller_mode != 'champ'
                or not self.fresh_pose() or not self.ready_pose()
                or (self.value('require_gait_ready') and self.gait_status != 'idle')):
            response.message = 'Stair runner cannot rearm before a settled CHAMP return to the pickup lane'
            return response
        self.baseline.clear()
        self.witness = None
        self.crossing = None
        self.crossing_expected_cargo = None
        self.cargo_safety = CargoSafety(self.stair_terrain_height)
        self.handoff_pose = None
        self.heading_recovery = HeadingRecovery()
        self.start_time = 0.0
        self.landing_since = None
        self.finish_recovery_started = None
        self.finish_recovery_authorized = False
        self.report('settling', 'New run requires a fresh standing baseline at the pickup lane')
        response.success = True
        response.message = 'Stair state cleared; waiting for a fresh settled baseline'
        return response

    def finish(self, state, detail):
        self.velocity.publish(Twist())
        if state == "succeeded" and self.crossing is not None and not self.crossing.traversal.complete:
            state = "failed"
            detail = "Stair crossing did not complete all four verified controller transitions"
        if state != "succeeded":
            phase_mode, location = 'unknown', 'unknown'
            if self.crossing is not None and not self.crossing.traversal.stopped:
                report = self.crossing.fail(detail)
                detail = report['reason']
                phase_mode, location = report['controller'], report['location']
            target = getattr(self, 'mode_target', None) or 'none'
            detail = (f"{detail} | confirmed_phase_mode={phase_mode} | switch_target={target}"
                      f" | actual_controller_state=unknown | location={location}")
            snapshot = getattr(getattr(self, 'switcher', None),
                               'last_failure_snapshot', None)
            if snapshot is not None:
                detail += (" | last_confirmed_controller_readback="
                           f"{json.dumps(snapshot, sort_keys=True)}")
        self.report(state, detail)

    def recover_to_finish(self, pose):
        """Continue on measured far-side ground after verified CHAMP takeover."""
        # The mux runs independently. A zero preceding every valid forward
        # command can be sampled as a brake and restart the CHAMP gait.
        # finish() publishes a stop on failure. Stop explicitly while waiting.
        if self.finish_recovery_started is None:
            self.finish_recovery_started = pose.sim_time
        if pose.sim_time-self.finish_recovery_started >= self.value('finish_recovery_timeout'):
            self.finish('failed', 'Timed out approaching the landing finish on CHAMP')
            return
        desired, other = controller_sets('champ')
        if (self.crossing is None or not self.crossing.traversal.complete
                or self.mode_target is not None or self.controller_mode != 'champ'
                or self.switcher.current != 'champ' or not desired <= self.switcher.active
                or other & self.switcher.active):
            self.finish('failed', 'Flat landing recovery requires confirmed exclusive CHAMP ownership')
            return
        if self.handoff_pose is None or abs(self.handoff_pose[0]-pose.sim_time) > .001:
            self.velocity.publish(Twist())
            return
        seconds, body, orientation, speed, angular = self.handoff_pose
        support = self.crossing.measured_support(seconds, body, orientation)
        if support is None:
            self.velocity.publish(Twist())
            return
        feet, loads = support
        # A gait step can briefly unload individual feet. Do not command
        # motion without any measured support or with an unsafe body tilt.
        if max(loads) < 3. or 1.-2.*(orientation.x**2 + orientation.y**2) < .98:
            self.velocity.publish(Twist())
            return
        guard = self.crossing.guards['landing']
        if not self.finish_recovery_authorized:
            ready = guard.update(seconds, body, orientation, speed, angular,
                                 not self.value('require_gait_ready') or self.gait_status == 'idle')
            if guard.failure:
                self.finish('failed', guard.failure)
                return
            if not ready:
                self.velocity.publish(Twist())
                return
            self.finish_recovery_authorized = True
        edge = self.course.surfaces[5].left
        lane_y = self.course.origin[1] + self.course.direction*self.course.lane
        if any(self.course.direction*(foot.x-self.course.origin[0])-edge < .05
               or abs(foot.y-lane_y) > guard.half_width-.05
               or foot.z < guard.surface_z-.01 for foot in feet):
            self.finish('failed', 'Foot left the safe flat landing during CHAMP recovery')
            return
        self.report('approaching_finish', 'CHAMP continuing on the measured flat landing')
        self.drive(pose, speed=self.value('finish_recovery_speed'))

    def settle_at_finish(self, pose):
        idle = not self.value("require_gait_ready") or self.gait_status == "idle"
        if pose.x < self.course.finish:
            self.landing_since = None
            self.recover_to_finish(pose)
            return
        self.report("settling_after_descent")
        self.velocity.publish(Twist())
        if not idle or abs(pose.z - self.witness.ground_z) > 0.060:
            self.landing_since = None
            return
        if self.landing_since is None:
            self.landing_since = pose.sim_time
        elif pose.sim_time - self.landing_since >= 0.40:
            self.publish_evidence({"surface": "landing", "pose": asdict(pose)})
            self.finish("succeeded", f"Six measured changes verified at x={pose.x:.3f} m")

    def observe_stair_evidence(self, pose):
        support = None
        if self.course.foot_contact_evidence and self.handoff_pose is not None:
            seconds, body, orientation, _, _ = self.handoff_pose
            if abs(seconds-pose.sim_time) <= .001:
                support = self.crossing.measured_support(seconds, body, orientation)
        return self.witness.observe(pose, foot_support=support)

    def approach_flat_finish(self, pose):
        """Use CHAMP on the far-side floor while completing the last height witness."""
        # control() has already recorded this odometry sample.
        if self.witness.done:
            self.settle_at_finish(pose)
            return
        if pose.x < self.course.finish:
            self.recover_to_finish(pose)
        else:
            self.velocity.publish(Twist())
            self.report("approaching_finish", "CHAMP waiting for the final landing witness")

    def control(self):
        if self.state in ("succeeded", "failed"):
            return
        if self.mode_target is not None:
            self.poll_controller_switch()
            return
        if self.witness is None:
            if self.rl and self.gait_status.startswith("blocked:"):
                self.finish("failed", f"RL startup {self.gait_status}")
                return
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
        if abs(pose.y - self.course.lane) > self.course.lane_limit:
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
        if self.crossing is None:
            self.finish("failed", "Shared stair crossing state is unavailable")
            return
        try:
            cargo_problem = self.guard_cargo(allow_initial_settling=True)
            if cargo_problem:
                self.velocity.publish(Twist())
                self.report('waiting_for_cargo_settle', cargo_problem)
                return
        except RuntimeError as error:
            self.finish("failed", str(error))
            return

        # Preserve ordered measured evidence while the shared crossing state
        # machine owns movement and controller transitions.
        try:
            record = self.observe_stair_evidence(pose)
        except ValueError as error:
            self.finish("failed", str(error))
            return
        if record is not None:
            self.publish_evidence(asdict(record))
        if self.crossing.traversal.complete:
            self.approach_flat_finish(pose)
            return
        if self.handoff_pose is None:
            self.velocity.publish(Twist())
            self.report("waiting_for_measured_feet")
            return
        seconds, body, orientation, speed, angular = self.handoff_pose
        try:
            decision = self.crossing.update(
                seconds, body, orientation, speed, angular,
                not self.value("require_gait_ready") or self.gait_status == "idle")
        except (RuntimeError, ValueError) as error:
            self.finish("failed", str(error))
            return
        if decision.switch:
            self.velocity.publish(Twist())
            self.request_controller(decision.switch)
            return
        command = Twist()
        command.linear.x = decision.linear
        command.linear.y = decision.lateral
        command.angular.z = decision.angular
        self.velocity.publish(command)
        self.report("crossing_" + decision.phase, decision.reason)

    def approach_stop(self, pose):
        # Retain a safe terminal path if a course's final witness is ever
        # completed before the final controller handoff.
        self.settle_at_finish(pose)

    def drive(self, pose, speed=None):
        command = Twist()
        requested_speed = self.value("crossing_speed") if speed is None else speed
        command.linear.x = max(0.04, min(0.20, requested_speed))
        command.linear.y = max(-0.08, min(0.08, 1.1 * (self.course.lane - pose.y)))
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
