from dataclasses import dataclass
import json
import re
from math import hypot, isfinite, pi
from threading import Event, Lock
from time import monotonic, sleep

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

from me332_arm.kinematics import (
    Pose, mount_x, mount_z, solve, stow, target_from_world, tool_offset, work_yaw_limit,
)
from me332_arm.diagnostics import grasp_failure_diagnostics

ARM_JOINTS = ("arm_yaw_joint", "arm_shoulder_joint", "arm_elbow_joint", "arm_wrist_joint")
GRIPPER_JOINTS = ("gripper_left_joint", "gripper_right_joint")
CONTROLLER_JOINTS = {"arm_controller": ARM_JOINTS, "gripper_controller": GRIPPER_JOINTS}
OPEN = 0.026
CLOSED = 0.0
# At the offset dock the 90 mm square can present its full diagonal.
# A 136 mm clear gap fits the corners. Close past the faces and require
# the same bilateral contact confirmation as for a ball.
BOX_OPEN = .047
BOX_CLOSED = .018
CUBES = {color: f"me332_{color}_cube" for color in ("red", "green", "blue")}


def target_model(color, override):
    if color not in CUBES or (override and not re.fullmatch(r'[A-Za-z0-9_]+', override)):
        raise ValueError('Invalid target color or model name')
    return override or CUBES[color]


def free_cargo_target(poses, cargo_name, deposit_x, deposit_y, spacing=0.16):
    """Select an arm-reachable floor target not occupied by a deposited cube."""
    base = poses['arm_base']
    for offset in (0.0, -0.50, 0.50, -0.72, 0.72):
        x, y, _ = base.transform((deposit_x, deposit_y + offset, 0.0))
        occupied = any(
            name != cargo_name and position[2] <= 0.08
            and hypot(position[0] - x, position[1] - y) < spacing
            for name, pose in poses.items()
            if name.startswith('me332_') and name.endswith('_cube')
            for position in (pose.position,)
        )
        if not occupied:
            return x, y
    raise RuntimeError('No unoccupied floor target is reachable for the cargo')


@dataclass(frozen=True)
class Observation:
    time: float
    held: str
    poses: dict[str, Pose]


class ArmNode(Node):
    def __init__(self):
        super().__init__("me332_arm")
        self.declare_parameter("target_color", "red")
        self.declare_parameter("target_model", "")
        self.declare_parameter("target_half_height", 0.025)
        self.declare_parameter("deposit_x", 0.39)
        self.declare_parameter("deposit_y", 0.25)
        self._callbacks = ReentrantCallbackGroup()
        self._motion_lock = Lock()
        self._observation = None
        self._controller_feedback = {}
        self._controller_state = {}
        self._arm = ActionClient(
            self, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory",
            callback_group=self._callbacks,
        )
        self._gripper = ActionClient(
            self, FollowJointTrajectory, "/gripper_controller/follow_joint_trajectory",
            callback_group=self._callbacks,
        )
        self._status_pub = self.create_publisher(String, "/me332/arm_status", 10)
        self._command_pub = self.create_publisher(String, "/me332/arm/grasp_command", 10)
        self.create_subscription(
            String, "/me332/arm/observations", self._receive, 5, callback_group=self._callbacks
        )
        state_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        for name in CONTROLLER_JOINTS:
            self.create_subscription(
                JointTrajectoryControllerState, f"/{name}/controller_state",
                lambda msg, name=name: self._receive_controller_state(name, msg),
                state_qos, callback_group=self._callbacks,
            )
        self.create_service(Trigger, "/me332/arm_ready", self._ready_service, callback_group=self._callbacks)
        self.create_service(
            Trigger, "/me332/pick", self._pick_service, callback_group=self._callbacks
        )
        self.create_service(
            Trigger, "/me332/place", self._place_service, callback_group=self._callbacks
        )
        self.create_service(Trigger, "/me332/carry_stow", self._carry_service,
                            callback_group=self._callbacks)
        for color in CUBES:
            self.create_service(
                Trigger, f"/me332/pick_{color}",
                lambda request, response, color=color: self._pick_service(request, response, color),
                callback_group=self._callbacks,
            )
        self._status("waiting for Gazebo observations and trajectory controllers")

    def _receive(self, msg):
        parts = msg.data.split()
        if not parts or (len(parts) - 1) % 8:
            return
        poses = {}
        for i in range(1, len(parts), 8):
            name = parts[i]
            try:
                numbers = tuple(map(float, parts[i + 1:i + 8]))
            except ValueError:
                return
            if not all(map(isfinite, numbers)):
                return
            poses[name] = Pose(numbers[:3], numbers[3:])
        self._observation = Observation(monotonic(), parts[0], poses)

    def _receive_controller_state(self, name, msg):
        joints = CONTROLLER_JOINTS[name]
        positions = msg.feedback.positions
        if (
            tuple(msg.joint_names) == joints
            and len(positions) == len(joints)
            and all(map(isfinite, positions))
        ):
            self._controller_feedback[name] = monotonic()
            self._controller_state[name] = {
                "joint_names": tuple(msg.joint_names),
                "reference": tuple(msg.reference.positions),
                "feedback": tuple(positions),
                "error": tuple(msg.error.positions),
            }

    def _observe(self):
        state = self._observation
        if state is None or monotonic() - state.time > 3.0:
            raise RuntimeError("Gazebo arm observations are missing or stale")
        if not {"arm_base", "palm"} <= state.poses.keys():
            raise RuntimeError("Gazebo arm base or palm pose is missing")
        return state

    def _ready(self):
        state = self._observe()
        if not self._arm.server_is_ready() or not self._gripper.server_is_ready():
            raise RuntimeError("Arm or gripper trajectory action is unavailable")
        # The action server can appear while its controller is still inactive.
        # JointTrajectoryController publishes state from its active update loop.
        now = monotonic()
        for name in CONTROLLER_JOINTS:
            if now - self._controller_feedback.get(name, float("-inf")) > 2.0:
                raise RuntimeError(f"Waiting for active feedback from {name}")
        return state

    def _cube_position(self, state, name):
        if name not in state.poses:
            raise RuntimeError(f"{name} is absent from the current Gazebo world")
        return state.poses[name].position

    def _status(self, text):
        self._status_pub.publish(String(data=text))
        self.get_logger().info(text)

    def _ready_service(self, _request, response):
        try:
            self._ready()
            response.success = True
            response.message = "Gazebo feedback and both active trajectory controllers are ready"
        except RuntimeError as error:
            response.message = str(error)
        return response

    def _pick_service(self, _request, response, color=None):
        if color is None:
            color = self.get_parameter("target_color").value
        return self._execute_service(response, self._pick, color)

    def _place_service(self, _request, response):
        return self._execute_service(response, self._place)

    def _carry_service(self, _request, response):
        return self._execute_service(response, self._carry)

    def _execute_service(self, response, task, *args):
        if not self._motion_lock.acquire(blocking=False):
            response.message = "Another arm motion is in progress"
            return response
        try:
            response.message = task(*args)
            response.success = True
        except (RuntimeError, ValueError) as error:
            response.message = str(error)
            self.get_logger().warning(response.message)
            self._status(f"failed: {response.message}")
        finally:
            self._motion_lock.release()
        return response

    @staticmethod
    def _wait_future(future, timeout, description):
        finished = Event()
        future.add_done_callback(lambda _: finished.set())
        if not finished.wait(timeout):
            raise RuntimeError(f"Timed out waiting for {description}")
        return future.result()

    def _trajectory(self, client, joints, positions, seconds):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(joints)
        for index, joints_goal in enumerate(positions, 1):
            t_ns = round(index * seconds * 1e9 / len(positions))
            point = JointTrajectoryPoint(
                positions=list(joints_goal),
                time_from_start=Duration(sec=t_ns // 10**9, nanosec=t_ns % 10**9),
            )
            goal.trajectory.points.append(point)
        label = "arm" if client is self._arm else "gripper"
        handle = self._wait_future(client.send_goal_async(goal), 5.0, f"{label} goal acknowledgement")
        if not handle.accepted:
            raise RuntimeError(f"{label.capitalize()} trajectory rejected")
        try:
            result = self._wait_future(handle.get_result_async(), 30.0, f"{label} trajectory")
        except RuntimeError:
            handle.cancel_goal_async()
            raise
        if (
            result.status != GoalStatus.STATUS_SUCCEEDED
            or result.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL
        ):
            raise RuntimeError(
                f"{label.capitalize()} trajectory failed (status {result.status}, "
                f"error {result.result.error_code}) {result.result.error_string}"
            )

    def _grip(self, gap):
        self._trajectory(self._gripper, GRIPPER_JOINTS, [(gap, gap)], 0.65)

    def _turn_folded(self, start, end):
        """Turn only the turret. Ease in/out below the 2.4 rad/s yaw limit."""
        points = []
        for i in range(1, 13):
            t = i / 12
            yaw = start + (end - start) * t**2 * (3 - 2*t)
            points.append((yaw, *stow[1:]))
        self._trajectory(self._arm, ARM_JOINTS, points, 2.4 * abs(end - start) / pi)

    def _arm_yaw(self):
        joints = self._joint_state_snapshot("arm_controller")["feedback"]
        if len(joints) != len(ARM_JOINTS):
            raise RuntimeError("Missing arm joint feedback before yaw rotation")
        return joints[0]

    def _face_front(self, state):
        # A flat pick goes directly to place, without an intervening walk.
        yaw = self._arm_yaw()
        if abs(yaw) <= work_yaw_limit:
            return state
        self._turn_folded(yaw, 0.)
        current = self._observe()
        if current.held != state.held:
            raise RuntimeError("Gripper state changed while unfolding the arm")
        return current

    def _stow(self):
        if self._arm_yaw() > work_yaw_limit:
            # Repeated carry requests should not swing the load forward.
            self._trajectory(self._arm, ARM_JOINTS, [stow], 1.8)
            return
        # Finish lifting clear of the head before sweeping over the back.
        self._trajectory(self._arm, ARM_JOINTS, [(0., *stow[1:])], 1.8)
        self._turn_folded(0., stow[0])

    def _tip(self, state):
        return state.poses["palm"].transform((tool_offset, 0.0, 0.0))

    def _joint_state_snapshot(self, name):
        state = self._controller_state.get(name)
        if state is None:
            return {"joint_names": (), "reference": (), "feedback": (), "error": ()}
        return state

    def _cartesian(self, point, seconds, steps=1, *, horizontal=False):
        state = self._observe()
        base = state.poses["arm_base"]
        start = self._tip(state)
        goals = []
        for index in range(1, steps + 1):
            position = tuple(a + (b - a) * index / steps for a, b in zip(start, point))
            local, pitch = target_from_world(base, position, horizontal=horizontal)
            goals.append(solve(local, pitch))
        self._trajectory(self._arm, ARM_JOINTS, goals, seconds)

    def _confirm_constraint(self, command, expected, seconds=5.0):
        deadline = monotonic() + seconds
        observed = None
        while rclpy.ok() and monotonic() < deadline:
            state = self._observe()
            if state.held == expected:
                return state
            if state.time != observed:
                self._command_pub.publish(String(data=command))
                observed = state.time
            sleep(0.05)
        raise RuntimeError(f"Gazebo did not confirm grasp command {command}")

    def _pick(self, color):
        if color not in CUBES:
            raise ValueError(f"Unknown target color {color!r}")
        name = target_model(color, self.get_parameter("target_model").value)
        state = self._ready()
        if state.held != "empty":
            raise RuntimeError(f"Gripper already holds {state.held}")
        if name not in state.poses:
            raise RuntimeError(f"{name} is absent from the current Gazebo world")
        state = self._face_front(state)
        cube = self._cube_position(state, name)
        if name == "target_green_cyl":
            return self._pick_cylinder(name, state, cube)
        opened, closed = ((BOX_OPEN, BOX_CLOSED) if name == 'target_blue_cube'
                          else (OPEN, CLOSED))
        pick_command = tuple(cube)
        self._status(f"approaching {name}")
        self._grip(opened)
        self._cartesian((cube[0], cube[1], cube[2] + 0.13), 1.8)

        # Measure after the approach so the descent starts at the actual target.
        cube = self._cube_position(self._observe(), name)
        pick_command = tuple(cube)
        self._status(f"descending above {name}")
        self._cartesian(cube, 1.4, steps=3)
        self._status(f"closing jaws on {name}")
        self._grip(closed)
        try:
            self._confirm_constraint(f"hold:{name}", name)
        except RuntimeError as error:
            state = self._observe()
            cube = self._cube_position(state, name)
            error_from_tip = tuple(round(a - b, 3) for a, b in zip(cube, self._tip(state)))
            diagnostics = grasp_failure_diagnostics(
                cube, state.poses["palm"], pick_command,
                self._joint_state_snapshot("arm_controller"),
            )
            self.get_logger().warning(
                "grasp_failure_diagnostics " + json.dumps(diagnostics, separators=(",", ":"))
            )
            self._grip(opened)
            self._cartesian((cube[0], cube[1], cube[2] + 0.13), 1.4, steps=3)
            raise RuntimeError(
                f"No bilateral pad contact with {name}; measured cube-to-tool offset "
                f"{error_from_tip} m"
            ) from error

        self._status(f"lifting {name}")
        self._cartesian((cube[0], cube[1], cube[2] + 0.14), 1.65, steps=3)
        state = self._observe()
        height = self._cube_position(state, name)[2]
        if state.held != name or height - cube[2] < 0.08:
            raise RuntimeError(f"Lift failed to raise {name} by 0.08 m (measured z={height:.3f} m)")
        message = f"Holding {name} at {height:.3f} m above world origin"
        self._status(message)
        return message

    def _pick_cylinder(self, name, state, cylinder):
        """Physically side-grasp and lift before enabling the carry constraint."""
        mount = state.poses["arm_base"].transform((mount_x, 0.0, mount_z))
        dx, dy = cylinder[0] - mount[0], cylinder[1] - mount[1]
        distance = hypot(dx, dy)
        if distance < 0.10:
            raise RuntimeError("Cylinder is too close to the arm mount for a side approach")

        def point(offset, height):
            return (cylinder[0] + dx * offset / distance,
                    cylinder[1] + dy * offset / distance, height)

        approach_height = cylinder[2] + 0.125
        self._status(f"approaching {name} horizontally")
        self._grip(0.030)
        self._cartesian(point(-0.11, approach_height), 1.8, horizontal=True)
        self._cartesian(point(-0.10, cylinder[2]), 1.3, steps=6, horizontal=True)
        command = point(0.006, cylinder[2])
        self._status(f"inserting jaws 6 mm beyond {name} center")
        self._cartesian(command, 1.45, steps=8, horizontal=True)
        self._grip(0.018)
        try:
            self._status(f"physically lifting {name}")
            self._cartesian(point(0.006, cylinder[2] + 0.14), 2.1,
                            steps=10, horizontal=True)
            # No fixed joint exists during this lift or retention check.
            end = self.get_clock().now().nanoseconds + 2.2e9
            deadline = monotonic() + 30.0
            while True:
                state = self._observe()
                position = self._cube_position(state, name)
                relative = state.poses["palm"].inverse_transform(position)
                if position[2] - cylinder[2] < 0.08 or not (
                    0.072 < relative[0] < 0.124
                    and abs(relative[1]) < 0.024 and abs(relative[2]) < 0.034
                ):
                    raise RuntimeError(f"Physical lift failed to retain {name} between the jaws")
                if self.get_clock().now().nanoseconds >= end:
                    break
                if monotonic() > deadline:
                    raise RuntimeError("Timed out observing cylinder lift retention")
                sleep(0.05)
            # Preserve the cargo state expected by carry/place. The plugin also
            # requires an elevated object, a horizontal tool and pad contact.
            state = self._confirm_constraint(f"hold:{name}", name)
        except RuntimeError:
            state = self._observe()
            diagnostics = grasp_failure_diagnostics(
                self._cube_position(state, name), state.poses["palm"], command,
                self._joint_state_snapshot("arm_controller"),
            )
            self.get_logger().warning(
                "grasp_failure_diagnostics " + json.dumps(diagnostics, separators=(",", ":"))
            )
            self._grip(0.030)
            self._cartesian(point(-0.10, approach_height), 1.4,
                            steps=6, horizontal=True)
            raise
        height = self._cube_position(state, name)[2]
        message = f"Holding {name} at {height:.3f} m above world origin"
        self._status(message)
        return message

    def _place(self):
        state = self._ready()
        name = state.held
        if name == "empty" or name not in state.poses:
            raise RuntimeError("Gripper has no observed cube to place")
        state = self._face_front(state)
        base = state.poses["arm_base"]
        x, y = free_cargo_target(
            state.poses, name, self.get_parameter("deposit_x").value,
            self.get_parameter("deposit_y").value,
        )
        cube_offset = state.poses["palm"].inverse_transform(state.poses[name].position)
        half_height = self.get_parameter("target_half_height").value
        z_release = half_height + 0.019 + max(0.0, cube_offset[0] - tool_offset)
        self._status(f"carrying {name} to deposit point")
        self._cartesian((x, y, 0.17), 1.8)
        self._cartesian((x, y, z_release), 1.5, steps=3)
        self._status(f"releasing {name}")
        self._grip(BOX_OPEN if name == 'target_blue_cube' else OPEN)
        flat_ball = name == "start_red_ball" and self.get_parameter("deposit_y").value < 0
        if flat_ball:
            # Let jaw motion and body oscillations settle before detaching the sphere.
            self._grip(OPEN)
        released = self._confirm_constraint("release", "empty")
        self._cartesian((x, y, 0.17), 1.4, steps=3)
        if name == 'target_blue_cube':
            self._grip(OPEN)
        self._stow()
        state = self._observe()
        # A flat ball can roll during retraction. Check its release pose
        # while still checking the empty gripper after stowing.
        position = self._cube_position(released if flat_ball else state, name)
        low, high = (-.005, .035) if flat_ball else (-.016, .016)
        if state.held != "empty" or not low <= position[2] - half_height <= high or (
            hypot(position[0] - x, position[1] - y) > 0.075
        ):
            raise RuntimeError(
                f"Deposit missed the floor target: measured {tuple(round(v, 3) for v in position)}"
            )
        message = f"Deposited {name} at ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}) m"
        self._status(message)
        return message

    def _carry(self):
        name = self._ready().held
        if name == "empty":
            raise RuntimeError("Gripper has no cube for transport")
        self._stow()
        state = self._observe()
        point = self._cube_position(state, name)
        body_relative_z = state.poses["arm_base"].inverse_transform(point)[2]
        if state.held != name or body_relative_z < .14:
            raise RuntimeError(f"Transport pose could not retain {name} at trunk height")
        message = f"Stowed {name} for transport, world z={point[2]:.3f} m"
        self._status(message)
        return message


def main():
    rclpy.init()
    node = ArmNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
