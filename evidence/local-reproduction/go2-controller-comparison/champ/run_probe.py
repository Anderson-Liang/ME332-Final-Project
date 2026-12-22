import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from geometry_msgs.msg import Twist
from controller_manager_msgs.srv import ListControllers, SwitchController
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory
import rclpy
from rclpy.qos import qos_profile_sensor_data

HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent / "go2-gait-2026-12-06" / "baseline"
baseline_spec = importlib.util.spec_from_file_location("baseline_probe", BASE / "probe.py")
baseline = importlib.util.module_from_spec(baseline_spec)
sys.dont_write_bytecode = True
baseline_spec.loader.exec_module(baseline)
CASES = ("forward", "reverse", "left", "right")
ODOM_COLUMNS = ["sim_s", "world_x_m", "world_y_m", "z_m", "roll_rad", "pitch_rad", "yaw_rad", "speed_mps", "yaw_rate_radps"]
CONTROLLERS = ["joint_state_broadcaster", "joint_group_effort_controller", "arm_controller", "gripper_controller"]


def standing_limits(spawn_z):
    return {
        "duration_s": 1.0, "max_sample_gap_s": 0.10,
        "max_planar_speed_mps": 0.02, "max_yaw_rate_radps": 0.08, "max_tilt_deg": 5.0,
        "min_height_m": spawn_z - 0.03, "max_height_m": spawn_z + 0.01,
        "max_xy_drift_m": 0.025, "max_abs_yaw_deg": 2.0,
        "max_window_xy_motion_m": 0.006, "max_window_height_span_m": 0.006, "max_window_yaw_deg": 0.5,
    }


def standing_window(samples, spawn, limits):
    cutoff = samples[-1][0] - limits["duration_s"]
    start = next((index for index in range(len(samples) - 1, -1, -1) if samples[index][0] <= cutoff + 1e-9), None)
    if start is None:
        return None
    window = samples[start:]
    if any(not 0.0 < after[0] - before[0] <= limits["max_sample_gap_s"] for before, after in zip(window, window[1:])):
        return None
    _, x0, y0, _, _, _, yaw0, *_ = window[0]
    spawn_x, spawn_y, _, spawn_yaw = spawn
    for sample in window:
        _, x, y, z, roll, pitch, yaw, speed, yaw_rate = sample
        if (not all(math.isfinite(value) for value in sample)
                or not limits["min_height_m"] <= z <= limits["max_height_m"]
                or math.degrees(max(abs(roll), abs(pitch))) > limits["max_tilt_deg"]
                or speed > limits["max_planar_speed_mps"] or abs(yaw_rate) > limits["max_yaw_rate_radps"]
                or math.hypot(x - spawn_x, y - spawn_y) > limits["max_xy_drift_m"]
                or abs(math.degrees(math.remainder(yaw - spawn_yaw, math.tau))) > limits["max_abs_yaw_deg"]
                or math.hypot(x - x0, y - y0) > limits["max_window_xy_motion_m"]
                or abs(math.degrees(math.remainder(yaw - yaw0, math.tau))) > limits["max_window_yaw_deg"]):
            return None
    heights = [sample[3] for sample in window]
    if max(heights) - min(heights) > limits["max_window_height_span_m"]:
        return None
    return window[0][0]


def joint_state(message):
    stamp = message.header.stamp
    return [stamp.sec + 1e-9 * stamp.nanosec, list(message.name), list(message.position), list(message.velocity)]


def world_control(env, trial_dir, request):
    response = subprocess.run([
        "gz", "service", "-s", "/world/me332_gait_probe/control",
        "--reqtype", "gz.msgs.WorldControl", "--reptype", "gz.msgs.Boolean",
        "--timeout", "5000", "--req", request,
    ], env=env, capture_output=True, text=True, timeout=7)
    with (trial_dir / "startup-control.log").open("a") as log:
        log.write(f"{request}\n{response.stdout}{response.stderr}")
    if response.returncode or "data: true" not in response.stdout:
        raise RuntimeError(f"Gazebo did not accept {request}. See startup-control.log")


def activate_while_paused(node, env, trial_dir, clock_samples):
    switch = node.create_client(SwitchController, "/controller_manager/switch_controller")
    listing = node.create_client(ListControllers, "/controller_manager/list_controllers")
    try:
        if not switch.wait_for_service(timeout_sec=2.0) or not listing.wait_for_service(timeout_sec=2.0):
            raise RuntimeError("Controller manager services unavailable during paused startup")
        request = SwitchController.Request(activate_controllers=CONTROLLERS, strictness=SwitchController.Request.STRICT,
                                           activate_asap=True)
        request.timeout.sec = 8
        result = switch.call_async(request)
        # The controller manager needs advancing simulation ticks to commit the switch.
        for _ in range(8):
            rclpy.spin_until_future_complete(node, result, timeout_sec=0.20)
            if result.done():
                break
            world_control(env, trial_dir, "pause: true multi_step: 4")
        rclpy.spin_until_future_complete(node, result, timeout_sec=0.5)
        if not result.done() or not result.result().ok:
            raise RuntimeError("Controller group did not activate during bounded paused steps")
        status = listing.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(node, status, timeout_sec=2.0)
        active = {controller.name: controller for controller in status.result().controller if controller.state == "active"} if status.done() else {}
        leg = active.get("joint_group_effort_controller")
        if not set(CONTROLLERS).issubset(active) or leg is None or len(leg.claimed_interfaces) != 12:
            raise RuntimeError("CHAMP controller group does not own the 12 leg effort interfaces")
        if not clock_samples:
            raise RuntimeError("No Gazebo clock received while activating controllers")
        return clock_samples[-1]
    finally:
        node.destroy_client(switch)
        node.destroy_client(listing)


def measure(case, trial_dir, paused_start, gait_profile, straight_profile, stable_start,
            controller_variant="environment", foot_support_observer=None, straight_tracker_script=None,
            sensor_odometry_script=None):
    vx, wz, duration = baseline.CASES[case]
    result = {
        "trial": case, "linear_x": vx, "angular_z": wz, "command_duration_s": duration,
        "zero_command_duration_s": 2.0, "world": "ME332 baseline flat.sdf",
        "plant": "ME332 Go2 + arm/gripper, no balance assist",
        "paused_start": paused_start, "stable_start": stable_start,
        "controller_variant": controller_variant,
    }
    samples = []
    joints = []
    commands = []
    controller_commands = []
    trajectories = []
    trial_dir.mkdir(parents=True)
    node = rclpy.create_node(f"champ_probe_{case}")
    node.create_subscription(Odometry, "/odom", lambda msg: samples.append(baseline.odom_values(msg)), qos_profile_sensor_data)
    node.create_subscription(JointState, "/joint_states", lambda msg: joints.append(joint_state(msg)), qos_profile_sensor_data)
    clock_samples = []
    if stable_start:
        node.create_subscription(Clock, "/clock", lambda msg: clock_samples.append(
            msg.clock.sec + msg.clock.nanosec * 1e-9), qos_profile_sensor_data)

    def capture_trajectory(msg):
        if msg.points and samples:
            trajectories.append([samples[-1][0], list(msg.joint_names), list(msg.points[0].positions)])

    node.create_subscription(JointTrajectory, "/joint_group_effort_controller/joint_trajectory", capture_trajectory, 10)
    if straight_profile is not None or controller_variant != "environment":
        def capture_controller_command(message):
            if samples:
                controller_commands.append([samples[-1][0], message.linear.x, message.linear.y, message.angular.z])

        node.create_subscription(Twist, "/champ/cmd_vel_corrected", capture_controller_command, 10)
    publisher = node.create_publisher(Twist, "/cmd_vel", 10)
    env = dict(os.environ, GZ_PARTITION=f"{os.environ['GZ_PARTITION']}_{case}", ROS_LOG_DIR=str(trial_dir / "ros"))
    log_path = trial_dir / "launch.log"
    launch_command = [
        "ros2", "launch", str(HERE / "champ_test.launch.py"), f"record_path:={trial_dir / 'gazebo'}",
        f"paused_start:={str(paused_start).lower()}",
        f"stable_start:={str(stable_start).lower()}",
        f"controller_variant:={controller_variant}",
    ]
    if gait_profile is not None:
        launch_command.append(f"gait_profile:={gait_profile}")
        result["gait_profile"] = str(gait_profile)
    if straight_profile is not None:
        launch_command.append(f"straight_profile:={straight_profile}")
        result["straight_profile"] = str(straight_profile)
    if foot_support_observer is not None:
        launch_command.append(f"foot_support_observer:={foot_support_observer}")
        result["foot_support_observer"] = str(foot_support_observer)
    if straight_tracker_script is not None:
        launch_command.append(f"straight_tracker_script:={straight_tracker_script}")
        result["straight_tracker_script"] = str(straight_tracker_script)
    if sensor_odometry_script is not None:
        launch_command.append(f"sensor_odometry_script:={sensor_odometry_script}")
        result["sensor_odometry_script"] = str(sensor_odometry_script)
        result["tracking_feedback_topic"] = "/champ/feedback/odometry"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            launch_command,
            start_new_session=True, stdout=log, stderr=subprocess.STDOUT, env=env,
        )
        try:
            ready = t0 = first_zero = None
            last_publish = -1
            deadline = time.monotonic() + 65
            started = not paused_start
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.03)
                if process.poll() is not None:
                    raise RuntimeError(f"launch exited {process.returncode}")
                if not started:
                    launch_log = log_path.read_text()
                    if stable_start and re.search(r"\[spawner-\d+\]: process has finished cleanly", launch_log):
                        result["spawn_pose"] = json.loads((trial_dir / "spawn.json").read_text())["pose"]
                        result["standing_limits"] = standing_limits(result["spawn_pose"][2])
                        result["controller_activation_sim_s"] = activate_while_paused(node, env, trial_dir, clock_samples)
                        world_control(env, trial_dir, "pause: false")
                        started = True
                    elif not stable_start and "Activating controllers: [ joint_state_broadcaster joint_group_effort_controller" in launch_log:
                        world_control(env, trial_dir, "pause: false")
                        started = True
                    continue
                if not samples or not joints or not trajectories or publisher.get_subscription_count() != 1:
                    continue
                now, _, _, height, roll, pitch, *_ = samples[-1]
                if ready is None:
                    ready = now
                if now - last_publish >= .045:
                    if t0 is None and now - ready >= 4.0:
                        if stable_start:
                            held_since = standing_window(samples, result["spawn_pose"], result["standing_limits"])
                            if held_since is not None:
                                result.update(standing_window_start_sim_s=held_since, standing_window_end_sim_s=now)
                                t0 = now
                        elif .15 < height < .42 and abs(roll) < .4 and abs(pitch) < .4:
                            t0 = now
                        if t0 is not None:
                            result["startup_odom"] = samples[-1]
                        elif now - ready > 8.0:
                            raise RuntimeError(f"unable to stand at spawn before command at {now:.3f}s; z={height:.3f}, roll={roll:.3f}, pitch={pitch:.3f}")
                    message = Twist()
                    if t0 is not None and now - t0 < duration:
                        message.linear.x = vx
                        message.angular.z = wz
                    elif t0 is not None and first_zero is None:
                        first_zero = now
                    publisher.publish(message)
                    commands.append([now, message.linear.x, message.angular.z])
                    last_publish = now
                if first_zero is not None and now - first_zero >= 2.0:
                    result.update(baseline.summarize(samples, t0, first_zero))
                    active = [sample for sample in samples if t0 <= sample[0] <= first_zero]
                    start, end, stop = active[0], active[-1], samples[-1]
                    result["command_end_sim_s"] = first_zero
                    result["finish_sim_s"] = stop[0]
                    result["stop_interval_drift_m"] = math.hypot(stop[1] - end[1], stop[2] - end[2])
                    result["stop_interval_yaw_deg"] = math.degrees(math.remainder(stop[6] - end[6], math.tau))
                    result["active_body_x_m"] = math.cos(start[6]) * (end[1] - start[1]) + math.sin(start[6]) * (end[2] - start[2])
                    result["active_body_y_m"] = -math.sin(start[6]) * (end[1] - start[1]) + math.cos(start[6]) * (end[2] - start[2])
                    result["status"] = "completed"
                    break
            else:
                raise RuntimeError(f"deadline with {len(samples)} odom, {len(joints)} joint, {len(trajectories)} control samples")
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            result["status"] = "failed"
            result["error"] = str(exc)
            result["last_odom"] = samples[-1] if samples else None
        finally:
            publisher.publish(Twist())
            if controller_variant == "project" and result.get("status") == "completed":
                # The Gazebo recorder writes state on its own cadence. Leave its
                # final tick time to arrive after the scored samples are frozen.
                time.sleep(0.25)
            baseline.stop_launch(process)
            node.destroy_node()
    if controller_variant in ("project", "per-foot"):
        for key, filename in (("gait_profile", "gait.yaml"), ("straight_profile", "straight-tracking.yaml")):
            applied_profile = trial_dir / filename
            if applied_profile.is_file():
                result[key] = str(applied_profile)
    (trial_dir / "probe.json").write_text(json.dumps({
        "summary": result, "odom_columns": ODOM_COLUMNS, "odom": samples,
        "joint_state_columns": ["sim_s", "name", "position", "velocity"], "joint_state": joints,
        "command_columns": ["sim_s", "linear_x_mps", "angular_z_radps"], "commands": commands,
        "controller_command_columns": ["latest_odom_sim_s", "linear_x_mps", "linear_y_mps", "angular_z_radps"],
        "controller_commands": controller_commands,
        "trajectory_columns": ["latest_odom_sim_s", "name", "position"], "trajectories": trajectories,
    }) + "\n")
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gait-profile", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--straight-profile", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--controller-variant", choices=("project", "per-foot", "environment"),
                        help="Default stable run uses the validated project gait. "
                             "Use per-foot for the original performance baseline.")
    parser.add_argument("--foot-support-observer", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--straight-tracker-script", type=lambda value: Path(value).resolve(strict=True))
    parser.add_argument("--sensor-odometry-script", type=lambda value: Path(value).resolve(strict=True))
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--running-start", action="store_true")
    startup.add_argument("--legacy-startup", action="store_true")
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()
    stable_start = not (args.legacy_startup or args.running_start)
    custom_profiles = args.gait_profile is not None or args.straight_profile is not None
    variant = args.controller_variant
    if variant is None:
        variant = "environment" if custom_profiles or not stable_start else "project"
    elif variant != "environment" and custom_profiles:
        parser.error("Custom profiles require --controller-variant environment")
    if args.straight_tracker_script is not None and variant == "environment" and args.straight_profile is None:
        parser.error("--straight-tracker-script requires a straight tracking profile")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    try:
        results = [measure(case, output / case, not args.running_start, args.gait_profile, args.straight_profile,
                           stable_start, variant, args.foot_support_observer, args.straight_tracker_script,
                           args.sensor_odometry_script)
                   for case in args.cases]
        (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
