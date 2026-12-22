#!/usr/bin/env python3
"""Run relative-turn acceptance trials in an isolated semantic Gazebo scene."""

import argparse
import hashlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib import error as urlerror, request as urlrequest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from ros_environment import load_workspace_environment

TRIALS = (("left", 90.0), ("right", 45.0), ("right", 270.0))


def yaw_from_quaternion(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def tilt_from_quaternion(q):
    roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z),
                      1.0 - 2.0 * (q.x * q.x + q.y * q.y))
    sin_pitch = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
    pitch = math.asin(sin_pitch)
    return math.hypot(roll, pitch)


class RotationAcceptance:
    def __init__(self, output, launch_timeout, action_timeout, state_url=None):
        import rclpy
        from action_msgs.msg import GoalStatus
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter_client import AsyncParameterClient
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from std_msgs.msg import String
        from nav_msgs.msg import Odometry
        from me332_interfaces.action import Rotate
        from controller_manager_msgs.srv import ListControllers

        self.rclpy = rclpy
        self.success_status = GoalStatus.STATUS_SUCCEEDED
        rclpy.init(args=[])
        self.node = Node("me332_rotation_acceptance")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.action = ActionClient(self.node, Rotate, "/me332/rotate")
        self.champ_params = AsyncParameterClient(self.node, "/quadruped_controller_node")
        self.list_type = ListControllers
        self.controllers = self.node.create_client(ListControllers, "/controller_manager/list_controllers")
        self.pose = None
        self.pose_samples = []
        self.gait = "waiting"
        # The hybrid base publishes the selected adapter as a latched topic.
        # Rotation must run with CHAMP even when the RL stair adapter is loaded
        # in the same scene.  Keep this observation in the evidence and gate
        # every trial on the read-back mode.
        self.hybrid_mode = "unknown"
        self.hybrid_mode_events = []
        self.arm_seen = False
        self.arm_held = "unknown"
        self.node.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(String, "/me332/stair_gait_status",
                                      lambda message: setattr(self, "gait", message.data), latched)
        self.node.create_subscription(
            String, "/me332/hybrid/controller_mode", self.on_hybrid_mode, latched)
        self.node.create_subscription(String, "/me332/arm/observations", self.on_arm, 10)
        self.output = Path(output)
        self.launch_timeout = launch_timeout
        self.action_timeout = action_timeout
        self.state_url = state_url
        self.evidence = {"created_utc": datetime.now(timezone.utc).isoformat(),
                         "ros_domain_id": os.environ["ROS_DOMAIN_ID"],
                         "gz_partition": os.environ["GZ_PARTITION"],
                         "trials": [], "outcome": "running",
                         "position_tolerance_m": .05, "safety_drift_limit_m": .20,
                         "rotation_swing_height_m": .03, "flat_swing_height_m": .04,
                         **source_manifest()}

    def swing_height(self):
        future = self.champ_params.get_parameters(["gait.swing_height"])
        self.executor.spin_until_future_complete(future, timeout_sec=5.)
        if not future.done() or future.result() is None or len(future.result().values) != 1:
            raise TimeoutError("CHAMP swing height read-back timed out")
        value = future.result().values[0]
        if value.type != 3 or not math.isfinite(value.double_value):
            raise RuntimeError("CHAMP swing height read-back was invalid")
        return value.double_value

    def controller_snapshot(self):
        future = self.controllers.call_async(self.list_type.Request())
        self.executor.spin_until_future_complete(future, timeout_sec=5.0)
        if not future.done() or future.result() is None:
            raise TimeoutError("Controller state read-back timed out")
        states = {item.name: item.state for item in future.result().controller}
        if states.get("joint_group_effort_controller") != "active" or any(
                states.get(name) == "active" for name in ("stair_leg_controller", "rl_kp", "rl_kd")):
            raise RuntimeError(f"Rotation does not have exclusive CHAMP control: {states}")
        return states

    def on_odom(self, message):
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(value) for value in values):
            return
        sample = {"x": p.x, "y": p.y, "z": p.z, "yaw": yaw_from_quaternion(q),
                  "tilt_rad": tilt_from_quaternion(q), "wall_time": time.monotonic()}
        self.pose = sample
        self.pose_samples.append(sample)

    def on_arm(self, message):
        self.arm_seen = True
        words = message.data.split()
        if words:
            self.arm_held = words[0]

    def on_hybrid_mode(self, message):
        mode = message.data.strip().lower()
        if mode in ("champ", "rl"):
            self.hybrid_mode = mode
            self.hybrid_mode_events.append({"mode": mode, "wall_time": time.monotonic()})

    def spin_until(self, predicate, timeout, label):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            self.executor.spin_once(timeout_sec=0.1)
        raise TimeoutError(f"Timed out waiting for {label}")

    def reset_is_complete(self):
        """Check the semantic window's readiness edge, including its lease."""
        try:
            with urlrequest.urlopen(self.state_url, timeout=1.0) as response:
                state = json.load(response)
            return state.get("phase") == "idle" and state.get("busy") is False
        except (OSError, urlerror.URLError, ValueError, TypeError):
            return False

    def save(self):
        self.evidence["hybrid_mode_events"] = list(self.hybrid_mode_events)
        (self.output / "odometry.jsonl").write_text(
            "".join(json.dumps(sample) + "\n" for sample in self.pose_samples), encoding="utf-8")
        target = self.output / "result.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.evidence, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        temporary.replace(target)

    def run(self):
        self.spin_until(lambda: self.action.wait_for_server(timeout_sec=0.0),
                        self.launch_timeout, "the /me332/rotate action server")
        self.spin_until(self.reset_is_complete, self.launch_timeout,
                        "the reset lease to be released")
        self.spin_until(lambda: self.pose is not None and self.gait == "idle"
                        and time.monotonic() - self.pose["wall_time"] < 0.5
                        and self.arm_seen and self.arm_held == "empty",
                        self.launch_timeout, "a standing robot with fresh arm feedback")
        for direction, degrees in TRIALS:
            trial = {"direction": direction, "target_degrees": degrees,
                     "start": dict(self.pose), "start_sample_index": len(self.pose_samples) - 1,
                     "started_utc": datetime.now(timezone.utc).isoformat()}
            self.evidence["trials"].append(trial)
            self.save()
            from me332_interfaces.action import Rotate
            goal = Rotate.Goal(direction=direction, degrees=degrees)

            def feedback(message):
                trial["feedback"].append({"actual_degrees": message.feedback.actual_degrees,
                                           "remaining_degrees": message.feedback.remaining_degrees})

            trial["feedback"] = []
            trial["swing_height_before_m"] = self.swing_height()
            goal_future = self.action.send_goal_async(goal, feedback_callback=feedback)
            self.executor.spin_until_future_complete(goal_future, timeout_sec=self.launch_timeout)
            if not goal_future.done():
                raise TimeoutError(f"No goal response for {direction} {degrees:g} degrees")
            handle = goal_future.result()
            trial["accepted"] = bool(handle.accepted)
            if not handle.accepted:
                trial["outcome"] = "rejected"
                self.save()
                raise RuntimeError(f"Rotation goal rejected for {direction} {degrees:g} degrees")
            # Goal acceptance reserves the base and publishes the controller
            # read-back.  Do not accept a rotation trial while RL owns it.
            self.spin_until(lambda: self.hybrid_mode == "champ", 5.0,
                            "CHAMP controller mode for rotation")
            self.spin_until(lambda: bool(trial["feedback"]), 10., "rotation profile selection")
            trial["swing_height_during_m"] = self.swing_height()
            trial["controller_mode_at_start"] = self.hybrid_mode
            trial["controller_states_at_start"] = self.controller_snapshot()
            result_future = handle.get_result_async()
            self.executor.spin_until_future_complete(result_future, timeout_sec=self.action_timeout)
            if not result_future.done():
                try:
                    cancel_future = handle.cancel_goal_async()
                    self.executor.spin_until_future_complete(cancel_future, timeout_sec=5.0)
                finally:
                    trial["outcome"] = "timeout"
                    self.save()
                raise TimeoutError(f"Rotation timed out for {direction} {degrees:g} degrees")
            response = result_future.result()
            self.spin_until(lambda: self.pose is not None
                            and time.monotonic() - self.pose["wall_time"] < 0.5,
                            5.0, "a fresh final odometry sample")
            end = dict(self.pose) if self.pose is not None else None
            sign = 1.0 if direction == "left" else -1.0
            actual = float(response.result.actual_degrees)
            expected = sign * degrees
            drift = (math.hypot(end["x"] - trial["start"]["x"],
                                end["y"] - trial["start"]["y"]) if end else math.inf)
            angle_error = abs(actual - expected)
            samples = self.pose_samples[trial["start_sample_index"]:]
            odom_turn = 0.0
            for first, second in zip(samples, samples[1:]):
                delta = second["yaw"] - first["yaw"]
                odom_turn += math.atan2(math.sin(delta), math.cos(delta))
            odom_degrees = math.degrees(odom_turn)
            odom_error = abs(odom_degrees - expected)
            trial.update({"status_code": response.status,
                          "success": bool(response.result.success),
                          "message": response.result.message,
                          "actual_degrees": actual,
                          "odometry_degrees": odom_degrees,
                          "angle_error_degrees": angle_error,
                          "odometry_angle_error_degrees": odom_error,
                          "end": end,
                          "position_drift_m": drift,
                          "max_position_drift_m": max((math.hypot(sample["x"] - trial["start"]["x"],
                                                                          sample["y"] - trial["start"]["y"])
                                                       for sample in samples), default=math.inf),
                          "controller_mode_at_end": self.hybrid_mode,
                          "swing_height_after_m": self.swing_height(),
                          "controller_states_at_end": self.controller_snapshot(),
                          "max_tilt_rad": max((sample["tilt_rad"] for sample in self.pose_samples
                                                if trial["start"]["wall_time"] <= sample["wall_time"]
                                                <= (end["wall_time"] if end else time.monotonic())),
                                               default=math.inf),
                          "finished_utc": datetime.now(timezone.utc).isoformat()})
            # RelativeRotation uses the smaller of 3 degrees and 20% of the target.
            tolerance = min(3.0, degrees * 0.2)
            trial["passed"] = (response.status == self.success_status
                               and response.result.success and angle_error <= tolerance
                               and odom_error <= tolerance
                               and drift <= self.evidence["position_tolerance_m"]
                               and trial["max_position_drift_m"] <= self.evidence["safety_drift_limit_m"]
                               and end is not None and end["z"] >= 0.18
                               and trial["max_tilt_rad"] <= 0.65
                               and trial["controller_mode_at_start"] == "champ"
                               and trial["controller_mode_at_end"] == "champ"
                               and math.isclose(trial["swing_height_before_m"],
                                                self.evidence["flat_swing_height_m"], abs_tol=1.e-9)
                               and math.isclose(trial["swing_height_during_m"],
                                                self.evidence["rotation_swing_height_m"], abs_tol=1.e-9)
                               and math.isclose(trial["swing_height_after_m"],
                                                trial["swing_height_before_m"], abs_tol=1.e-9))
            trial["outcome"] = "passed" if trial["passed"] else "failed"
            self.save()
            if not trial["passed"]:
                raise RuntimeError(f"Rotation acceptance failed: {direction} {degrees:g} degrees, "
                                   f"actual {actual:.2f}, drift {drift:.3f} m")
            # Allow the gait to settle and refresh feedback before the next goal.
            self.spin_until(lambda: self.gait == "idle" and self.pose is not None
                            and time.monotonic() - self.pose["wall_time"] < 0.5
                            and self.arm_held == "empty",
                            self.launch_timeout, "the next settled idle pose")
        self.evidence["outcome"] = "succeeded"
        self.save()
        return self.evidence

    def close(self):
        self.action.destroy()
        self.node.destroy_client(self.controllers)
        self.executor.remove_node(self.node)
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def source_manifest():
    files = [ROOT / "scripts/rotation_acceptance.py",
             *(path for path in sorted((ROOT / "src").rglob("*"))
               if path.is_file() and path.suffix in (".py", ".yaml", ".cpp", ".hpp", ".patch", ".xacro", ".xml")),
             ROOT / "标准迷宫台阶仿真/标准迷宫台阶仿真.sdf"]
    runtime = (ROOT / "evidence/local-reproduction/go2-controller-comparison/champ/"
               "tuning/reverse-stop-per-foot/runtime/champ_base/lib")
    runtime_files = [path for path in sorted(runtime.rglob("*")) if path.is_file()]
    patch = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
    return {
        "dirty_patch_sha256": hashlib.sha256(patch).hexdigest(),
        "champ_runtime_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                 for path in runtime_files},
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "worktree_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).splitlines(),
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in files},
    }


def descendant_groups(pid):
    """Capture nested launch sessions before their parent has exited."""
    rows = subprocess.check_output(["ps", "-eo", "pid=,ppid=,pgid="], text=True)
    records = [tuple(map(int, line.split())) for line in rows.splitlines()]
    descendants = {pid}
    while True:
        found = {child for child, parent, _ in records if parent in descendants}
        if found <= descendants:
            break
        descendants |= found
    return {group for child, _, group in records if child in descendants and group != os.getpgrp()}


def stop_process(process):
    if process is None:
        return
    groups = descendant_groups(process.pid) | {process.pid}
    for signum, seconds in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 2)):
        for group in tuple(groups):
            try:
                os.killpg(group, signum)
            except ProcessLookupError:
                groups.discard(group)
        if not groups:
            return
        try:
            process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            continue
        time.sleep(min(1., seconds))
        for group in tuple(groups):
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                groups.discard(group)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launch-timeout", type=float, default=180.0)
    parser.add_argument("--action-timeout", type=float, default=240.0)
    options = parser.parse_args(argv)
    if options.launch_timeout <= 0 or options.action_timeout <= 0:
        parser.error("timeouts must be positive")
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "source.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=ROOT))
    try:
        load_workspace_environment(ROOT)
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"Cannot load the project ROS environment: {error}")
        return 1
    ros_log = output / "ros"
    ros_log.mkdir()
    environment = dict(os.environ)
    domain = str(20 + os.getpid() % 170)
    partition = f"me332_rotation_{os.getpid()}_{time.time_ns()}"
    port, model_port = 18765 + os.getpid() % 1000, 19765 + os.getpid() % 1000
    environment.update({"ROS_DOMAIN_ID": domain, "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
                        "GZ_IP": "127.0.0.1", "GZ_PARTITION": partition,
                        "ROS_LOG_DIR": str(ros_log)})
    # The test client and launched simulator must use the same explicitly isolated domain.
    os.environ.update(environment)
    command = ["ros2", "launch", "me332_project", "semantic_sim.launch.py",
               "gui:=false", f"output:={output / 'semantic'}",
               f"port:={port}", f"model_port:={model_port}",
               f"ros_domain_id:={domain}", f"gz_partition:={partition}"]
    (output / "launch_command.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    launch_log = (output / "launch.log").open("w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=launch_log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    launch_log.close()
    harness = None
    try:
        harness = RotationAcceptance(output, options.launch_timeout, options.action_timeout,
                                     state_url=f"http://127.0.0.1:{port}/state")
        harness.evidence["launch_command"] = command
        harness.save()
        result = harness.run()
        print(json.dumps({"outcome": result["outcome"], "trials": [
            {"direction": t["direction"], "degrees": t["target_degrees"],
             "actual": t.get("actual_degrees"), "drift_m": t.get("position_drift_m"),
             "passed": t.get("passed")} for t in result["trials"]]}, ensure_ascii=False))
        return 0
    except Exception as error:
        if harness is not None:
            harness.evidence["outcome"] = "failed"
            harness.evidence["error"] = f"{type(error).__name__}: {error}"
            harness.save()
        print(f"Rotation acceptance failed: {type(error).__name__}: {error}")
        return 1
    finally:
        if harness is not None:
            harness.close()
        stop_process(process)


if __name__ == "__main__":
    raise SystemExit(main())
