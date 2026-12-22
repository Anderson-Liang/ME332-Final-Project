import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time
import xml.etree.ElementTree as ET

from control_input_msgs.msg import Inputs
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.qos import qos_profile_sensor_data


PROBE = Path(__file__).parent
CASES = {
    "forward": (0.18, 0.0, 1.0 / 0.18),
    "reverse": (-0.18, 0.0, 1.0 / 0.18),
    "left": (0.0, 0.30, math.pi / 2 / 0.30),
    "right": (0.0, -0.30, math.pi / 2 / 0.30),
    "left_slow": (0.0, 0.18, 3.0),
    "right_slow": (0.0, -0.18, 3.0),
}


def create_world():
    tree = ET.parse("src/me332_nav/worlds/me332_maze.sdf")
    world = tree.getroot().find("world")
    world.set("name", "me332_gait_probe")
    for model in world.findall("model"):
        if model.get("name") != "maze_floor":
            world.remove(model)
    floor = world.find("model")
    floor.find("pose").text = "0 0 -0.05 0 0 0"
    for size in floor.findall(".//size"):
        size.text = "12 12 0.1"
    path = PROBE / "flat.sdf"
    tree.write(path)
    return path


def odom_values(message):
    pose = message.pose.pose
    q = pose.orientation
    s = 2 * (q.w * q.y - q.z * q.x)
    roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
    pitch = math.asin(max(-1.0, min(1.0, s)))
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    pos = pose.position
    v = message.twist.twist.linear
    w = message.twist.twist.angular
    sec = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
    return sec, pos.x, pos.y, pos.z, roll, pitch, yaw, math.hypot(v.x, v.y), w.z


def summarize(samples, t0, end_time):
    motion = [sample for sample in samples if sample[0] >= t0]
    start = motion[0]
    end = next(sample for sample in motion if sample[0] >= end_time)
    stop = motion[-1]
    dx, dy = stop[1] - start[1], stop[2] - start[2]
    c, s = math.cos(start[6]), math.sin(start[6])
    active = [sample for sample in motion if sample[0] <= end[0]]
    yaw = sum(math.remainder(b[6] - a[6], math.tau) for a, b in zip(motion, motion[1:]))
    return {
        "samples": len(motion),
        "body_x_m": round(c * dx + s * dy, 3),
        "body_y_m": round(-s * dx + c * dy, 3),
        "xy_drift_m": round(math.hypot(dx, dy), 3),
        "yaw_deg": round(math.degrees(yaw), 1),
        "peak_abs_roll_deg": round(math.degrees(max(abs(sample[4]) for sample in motion)), 1),
        "peak_abs_pitch_deg": round(math.degrees(max(abs(sample[5]) for sample in motion)), 1),
        "min_z_m": round(min(sample[3] for sample in motion), 3),
        "peak_speed_mps": round(max(sample[7] for sample in active), 3),
        "stop_speed_mps": round(stop[7], 3),
        "stop_yaw_rate_radps": round(stop[8], 3),
        "start_sim_s": round(t0, 3),
    }


def stop_launch(proc):
    for sig, wait in ((signal.SIGINT, 12), (signal.SIGTERM, 4), (signal.SIGKILL, 4)):
        if proc.poll() is not None:
            return
        os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run_trial(case, assist, world):
    vx, wz, duration = CASES[case]
    name = f"{assist}_{case}"
    result = {"trial": name, "linear_x": vx, "angular_z": wz, "command_duration_s": round(duration, 3)}
    samples = []
    axes = []
    node = rclpy.create_node(f"gait_probe_{case}")
    node.create_subscription(Odometry, "/odom", lambda msg: samples.append(odom_values(msg)), qos_profile_sensor_data)
    node.create_subscription(Inputs, "/control_input",
                             lambda msg: axes.append((samples[-1][0] if samples else None,
                                                      msg.command, msg.lx, msg.ly, msg.rx)), 10)
    publisher = node.create_publisher(Twist, "/cmd_vel", 10)
    log = PROBE / (name + ".log")
    env = dict(os.environ, GZ_PARTITION=f"{os.environ['GZ_PARTITION']}_{case}")
    with log.open("w") as out:
        proc = subprocess.Popen([
            "ros2", "launch", "me332_go2", "base.launch.py", f"world:={world}",
            "world_name:=me332_gait_probe", "x:=0", "y:=0", "gui:=false", f"balance_assist:={assist}",
        ], start_new_session=True, stdout=out, stderr=subprocess.STDOUT, env=env)
        try:
            ready = None
            t0 = None
            last_publish = -1
            deadline = time.monotonic() + 95
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.08)
                if proc.poll() is not None:
                    raise RuntimeError(f"launch exited {proc.returncode}")
                if not samples or not axes or publisher.get_subscription_count() != 1:
                    continue
                now, _, _, height, roll, pitch, *_ = samples[-1]
                if ready is None:
                    ready = now
                if t0 is None:
                    if now - ready < 4:
                        continue
                    if not (.24 < height < .42 and abs(roll) < .4 and abs(pitch) < .4):
                        if now - ready > 6:
                            raise RuntimeError(f"unstable startup at {now:.3f}: {height=:.3f}, {roll=:.3f}, {pitch=:.3f}")
                        continue
                    t0 = now
                if now - last_publish >= .045:
                    command = Twist()
                    if now - t0 < duration:
                        command.linear.x = vx
                        command.angular.z = wz
                    publisher.publish(command)
                    last_publish = now
                if now - t0 >= duration + 2.0:
                    result.update(summarize(samples, t0, t0 + duration))
                    control = [a for a in axes if a[0] is not None and t0 + .2 < a[0] < t0 + duration]
                    result["guide_axes_lx_ly_rx"] = [round(a, 3) for a in control[len(control) // 2][2:]] if control else None
                    break
            else:
                raise RuntimeError(f"deadline reached with {len(samples)} odom and {len(axes)} control samples")
        except RuntimeError as exc:
            result["error"] = str(exc)
            if samples:
                result["last_odom"] = samples[-1]
        finally:
            publisher.publish(Twist())
            stop_launch(proc)
            node.destroy_node()
    (PROBE / (name + ".json")).write_text(json.dumps({"summary": result, "odom": samples, "guide": axes}) + "\n")
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assist", choices=["true", "false"])
    parser.add_argument("cases", nargs="+", choices=list(CASES))
    args = parser.parse_args()
    world = create_world()
    rclpy.init()
    try:
        for case in args.cases:
            run_trial(case, args.assist, world)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
