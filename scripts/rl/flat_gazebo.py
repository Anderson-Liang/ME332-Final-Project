"""Walk the empty-arm Go2 on level ground and record Gazebo state and control traces.

From me332_final_project:
    source scripts/use_workspace.bash
    python3 scripts/rl/flat_gazebo.py evidence/rl/flat_gazebo_v1/new_run

The reference speed is 0.40 m/s. Cruise sends 0.436 m/s to /cmd_vel.
Use --scale 1 --head src/me332_go2/config/rl_residual.json for the old baseline.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from isolated import HASH, WORLD, Trace, observe, stop_simulation


HEADER = ('sim', 'wall', 'x', 'y', 'z', 'progress', 'lateral', 'roll', 'pitch',
          'yaw_error', 'command_vx', 'command_vy', 'command_wz', 'reference_vx')
HEAD = Path('src/me332_go2/config/rl_flat_v1.json').resolve()
DISTANCE = 4.


def drive(node, proc, args, rows):
    velocity = node.create_publisher(Twist, '/cmd_vel', 1)
    ready = start = brake = idle = None
    last = -1.
    try:
        while proc.poll() is None and time.monotonic() - node.started < 65:
            rclpy.spin_once(node, timeout_sec=.08)
            status = node.events[-1]['data'] if node.events else 'waiting'
            if status.startswith('blocked:'):
                return status
            if not node.times or not node.leg_positions or node.times[-1][0] <= last:
                continue
            # Only the orientation and pose from observe are needed on this y=0 lane.
            sample = observe(node, 1, 0.)
            t, wall, x, y, z = sample[:5]
            last = t
            roll, pitch, yaw = sample[7:10]
            if start is None:
                if t > 16.:
                    return 'not_ready'
                if status != 'idle' or abs(z - .335) > .06:
                    ready = None
                    continue
                if ready is None:
                    ready = t
                if t - ready < 2.:
                    continue
                start, origin = t, x
            s = x - origin
            cmd = Twist()
            if abs(y) > .25 or abs(yaw) > .5 or max(abs(roll), abs(pitch)) > .6 or z < .18:
                return 'left_lane_or_fall'
            if t - start > 32:
                return 'timeout'
            remaining = DISTANCE + args.stop_offset - s
            if brake is None and remaining <= 0.:
                # Prefer a four-foot stance before the joint hold. Allow at most 5 cm.
                loads = node.foot_loads or {}
                if (len(loads) == 4 and min(loads.values()) > 9.) or remaining <= -.05:
                    brake = t
            reference = 0.
            if brake is None:
                elapsed = t - start
                ramp = min(1., elapsed / .8, max(0., remaining) / .22)
                reference = .14 + ramp * (args.speed - .14)
                # Blend in after launch and out before the original braking ramp.
                blend = max(0., min(1., (elapsed - .8) / .2, (remaining - .22) / .12))
                cmd.linear.x = float(reference * (1. + blend * (args.scale - 1.)))
                cmd.linear.y = float(np.clip(-1.4 * y, -.08, .08))
                cmd.angular.z = float(np.clip(-2. * yaw, -.22, .22))
            velocity.publish(cmd)
            rows.append([t, wall, x, y, z, s, y, roll, pitch, yaw,
                         cmd.linear.x, cmd.linear.y, cmd.angular.z, reference])
            if brake is not None:
                if status != 'idle' or abs(z - .335) > .06:
                    idle = None
                elif idle is None:
                    idle = t
                elif t - idle >= 1.8:
                    return 'settled'
                if t - brake > 5.:
                    return 'not_settled'
        return 'launch_exit' if proc.poll() is not None else 'wall_timeout'
    finally:
        velocity.publish(Twist())


def metrics(rows, outcome, args, out):
    result = dict(outcome=outcome, passed=False, speed=args.speed, alpha=args.alpha,
                  scale=args.scale, cruise_command_mps=args.speed * args.scale,
                  stop_offset=args.stop_offset, world_sha256=HASH, head=str(args.head),
                  head_sha256=hashlib.sha256(args.head.read_bytes()).hexdigest())
    if outcome != 'settled':
        return result
    t, _, _, y, z, s, _, roll, pitch, yaw, cmd, _, _, _ = np.array(rows).T
    k = np.flatnonzero(cmd == 0.)[0]
    steady = np.flatnonzero((t >= t[0] + 2.) & (s < DISTANCE - .35))
    a, b = steady[0], steady[-1]
    speed = (s[b] - s[a]) / (t[b] - t[a])
    # Match trace_report.py's half-second four-foot support windows, in integer ms.
    with (out / 'contacts.csv').open() as file:
        contacts = list(csv.reader(file))[1:]
    stamps = np.array([int(row[0]) // 1_000_000 for row in contacts])
    ground = np.array([row[1:5] == ['link'] * 4 for row in contacts])
    first, last = round(t[0] * 1000), round(t[-1] * 1000)
    start = ground[(first - 500 <= stamps) & (stamps < first)]
    stop = ground[(last - 500 <= stamps) & (stamps < last)]
    other = sum(bool(row[5]) for ms, row in zip(stamps, contacts) if first <= ms < last)
    drift = np.ptp(s[t >= t[-1] - .5])
    cruise_v = (s[steady] - np.interp(t[steady] - .2, t, s)) / .2
    supported = len(start) == len(stop) == 500 and min(start.mean(), stop.mean()) >= .98
    result.update(sim_s=t[-1] - t[0], drive_s=t[k] - t[0], end_m=s[-1], max_dy=abs(y).max(),
                  cruise_mps=speed, cruise_sim_s=[t[a], t[b]], min_z=z.min(),
                  roll_deg=np.degrees(abs(roll).max()), pitch_deg=np.degrees(abs(pitch).max()),
                  yaw_deg=np.degrees(abs(yaw).max()), rollback_m=s[k:].max() - s[-1],
                  halt_drift_m=drift, nonfoot_samples=other, min_cruise_mps_200ms=cruise_v.min(),
                  start_support_samples=int(start.sum()), stop_support_samples=int(stop.sum()),
                  passed=bool(abs(s[-1] - DISTANCE) < .1 and abs(y).max() < .1
                              and abs(speed - args.speed) < .05 and cruise_v.min() > 0.
                              and supported and not other and drift < .005))
    return result


def run(args, index):
    out = (args.out / f'east{index}').resolve()
    out.mkdir(parents=True)
    # This scene's only obstacle is at y=-3.6 and x<0. The lane is on ground_plane.
    if hashlib.sha256(WORLD.read_bytes()).hexdigest() != HASH:
        raise RuntimeError('Unexpected test scene')
    os.environ.update(GZ_PARTITION=f'flat_{os.getpid()}_{index}', GZ_IP='127.0.0.1',
                      ROS_DOMAIN_ID=str(args.domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      ROS_LOG_DIR=str(out / 'ros'), ME332_RL_TRACE_DIR=str(out))
    cmd = ['ros2', 'launch', 'me332_go2', 'base.launch.py', f'world:={WORLD}',
           'world_name:=standard_maze_stairs_only', 'x:=0.0', 'y:=0.0', 'yaw:=0.0',
           'gui:=false', 'stairs_mode:=true', 'stair_controller:=rl',
           'balance_assist:=false', 'stair_heading_assist:=false',
           'stair_lateral_damping:=false', 'stair_longitudinal_damping:=false',
           f'rl_alpha:={args.alpha}', f'rl_head:={args.head}', 'rl_rate_z:=imu_delta',
           f'record_dir:={out / "replay"}']
    rows = []
    rclpy.init(args=[])
    node = Trace(False)
    try:
        with (out / 'launch.log').open('w') as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                outcome = drive(node, proc, args, rows)
                report = node.report()
                report.update(cmd=cmd, poses=node.times, outcome=outcome)
                (out / 'run.json').write_text(json.dumps(report, allow_nan=False))
                with (out / 'path.csv').open('w') as file:
                    writer = csv.writer(file)
                    writer.writerow(HEADER)
                    writer.writerows(rows)
            finally:
                stop_simulation(proc)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    result = metrics(rows, outcome, args, out)
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(out, result, flush=True)
    return result['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--repeat', type=int, choices=range(1, 7), default=3)
    parser.add_argument('--domain', type=int, default=225)
    parser.add_argument('--speed', type=float, default=.4, help='Target cruise speed in m/s')
    parser.add_argument('--scale', type=float, default=1.09,
                        help='Cruise feedforward multiplier for /cmd_vel. Use 1 for direct commands.')
    parser.add_argument('--alpha', type=float, default=.65)
    parser.add_argument('--head', type=Path, default=HEAD,
                        help='Residual weights only. Gazebo retains its own controller and braking.')
    parser.add_argument('--stop-offset', type=float, default=.025)
    options = parser.parse_args()
    options.head = options.head.expanduser().resolve()
    if not options.head.is_file():
        parser.error(f'No residual file at {options.head}')
    if not .8 <= options.scale <= 1.2:
        parser.error('Scale must be in [0.8, 1.2]')
    if not (.2 <= options.speed <= .5 and 0. < options.alpha <= 1. and abs(options.stop_offset) < .15):
        parser.error('Invalid speed, alpha or stop offset')
    results = [run(options, i + 1) for i in range(options.repeat)]
    raise SystemExit(0 if all(results) else 1)
