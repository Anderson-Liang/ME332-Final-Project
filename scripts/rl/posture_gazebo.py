"""Exercise the RL base_stand service in an isolated flat Gazebo world."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

import numpy as np
import rclpy
from std_srvs.srv import SetBool

from isolated import HASH, WORLD, stop_simulation
from trial import Trace


FOOT_KEYS = ('FR_foot_force', 'FL_foot_force', 'RR_foot_force', 'RL_foot_force')


class PostureTrace(Trace):
    def __init__(self):
        super().__init__(False)
        self.posture_samples = []
        self.gait_status = 'waiting'

    def observe(self, topic, message):
        super().observe(topic, message)
        if topic == 'stair_gait_status':
            self.gait_status = message.data

    def odometry(self, message):
        super().odometry(message)
        if self.end_sim_time is None:
            return
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        roll = math.atan2(2*(q.w*q.x + q.y*q.z), 1 - 2*(q.x*q.x + q.y*q.y))
        pitch = math.asin(np.clip(2*(q.w*q.y - q.z*q.x), -1., 1.))
        loads = dict(self.foot_loads or {})
        self.posture_samples.append(dict(
            sim_s=self.end_sim_time, wall_s=time.monotonic()-self.started,
            x=p.x, y=p.y, z=p.z, roll=roll, pitch=pitch,
            q=[q.x, q.y, q.z, q.w], status=self.gait_status, loads=loads,
        ))


def spin_until(node, predicate, deadline):
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if predicate():
            return True
    return False


def call_posture(node, client, standing, timeout):
    request = SetBool.Request()
    request.data = standing
    future = client.call_async(request)
    done = spin_until(node, future.done, time.monotonic()+timeout)
    if not done:
        raise TimeoutError('Timed out waiting for /me332/base_stand response')
    response = future.result()
    record = dict(requested='standing' if standing else 'crouching',
                  accepted=bool(response.success), message=response.message,
                  response_wall_s=time.monotonic()-node.started)
    if not response.success:
        raise RuntimeError(f"Posture request rejected: {response.message}")
    return record


def wait_for_measured_posture(node, standing, timeout):
    since = None
    previous = None
    max_run = 0.
    target = (lambda z: z >= .29) if standing else (lambda z: z <= .245)
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=.05)
        if not node.posture_samples:
            continue
        row = node.posture_samples[-1]
        if node.gait_status.startswith('blocked:'):
            raise RuntimeError(f"RL gait entered {node.gait_status}")
        loads = row['loads']
        support = all(name in loads and loads[name] >= 5. for name in FOOT_KEYS)
        attitude = abs(row['roll']) < .20 and abs(row['pitch']) < .20
        stable = False
        if previous is not None:
            delta = np.linalg.norm(np.array([row[k]-previous[k] for k in ('x', 'y', 'z')]))
            quat_dot = abs(float(np.dot(row['q'], previous['q'])))
            stable = delta <= .005 and quat_dot >= .99995
        valid = target(row['z']) and support and attitude and stable
        if valid:
            if since is None:
                since = row['sim_s']
            max_run = max(max_run, row['sim_s']-since)
            if row['sim_s']-since >= .4 and row['status'] == 'idle':
                details = dict(
                    verified=True, sim_s=row['sim_s'], z_m=row['z'],
                    roll_rad=row['roll'], pitch_rad=row['pitch'],
                    foot_loads_n=loads, gait_status=row['status'],
                    stable_sim_s=row['sim_s']-since,
                    min_foot_load_n=min(loads[k] for k in FOOT_KEYS),
                )
                return details
        else:
            since = None
        previous = row
    last = node.samples[-1] if node.samples else None
    raise TimeoutError(json.dumps(dict(
        requested='standing' if standing else 'crouching', last=last,
        stable_sim_s=max_run, sample_count=len(node.posture_samples),
    ), allow_nan=False))


def run(out, domain, timeout):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not WORLD.is_file() or __import__('hashlib').sha256(WORLD.read_bytes()).hexdigest() != HASH:
        raise RuntimeError(f'Unexpected isolated stairs-only world: {WORLD}')
    os.environ.update(
        GZ_PARTITION=f'me332_posture_{os.getpid()}', GZ_IP='127.0.0.1',
        ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
        ROS_LOG_DIR=str(out/'ros'), ME332_RL_TRACE_DIR=str(out),
    )
    command = [
        'ros2', 'launch', 'me332_go2', 'base.launch.py', f'world:={WORLD}',
        'world_name:=standard_maze_stairs_only', 'x:=0.0', 'y:=0.0', 'yaw:=0.0',
        'gui:=false', 'stairs_mode:=true', 'stair_controller:=rl',
        'balance_assist:=false', 'stair_heading_assist:=false',
        'stair_lateral_damping:=false', 'stair_longitudinal_damping:=false',
        'rl_head:=none', f'record_dir:={out/"replay"}',
    ]
    rclpy.init(args=[])
    node = PostureTrace()
    client = node.create_client(SetBool, '/me332/base_stand')
    result = dict(passed=False, domain=domain, command=command, world=str(WORLD), world_sha256=HASH,
                  thresholds=dict(standing_min_m=.29, crouching_max_m=.245,
                                  support_min_n=5., stable_sim_s=.4, max_abs_tilt_rad=.20))
    proc = None
    try:
        with (out/'launch.log').open('w') as log:
            proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            if not spin_until(node, lambda: client.service_is_ready(), time.monotonic()+30.):
                raise TimeoutError('RL /me332/base_stand service did not become available')
            ready = spin_until(node, lambda: bool(node.posture_samples) and node.gait_status == 'idle',
                               time.monotonic()+timeout)
            if not ready:
                raise TimeoutError(f'RL gait did not reach idle. Latest status={node.gait_status}')
            if node.foot_loads is None:
                raise RuntimeError('No /dynamic_joint_states foot-force data received')
            result['foot_force_keys'] = sorted(node.foot_loads)
            result['initial'] = wait_for_measured_posture(node, True, timeout)
            result['crouch_request'] = call_posture(node, client, False, 5.)
            result['crouched'] = wait_for_measured_posture(node, False, timeout)
            result['stand_request'] = call_posture(node, client, True, 5.)
            result['standing'] = wait_for_measured_posture(node, True, timeout)
            result['passed'] = True
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        result['traceback'] = traceback.format_exc()
    finally:
        result['events'] = node.events
        result['samples'] = node.posture_samples
        (out/'run.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        with (out/'path.csv').open('w', newline='') as file:
            fields = ['sim_s', 'wall_s', 'x', 'y', 'z', 'roll', 'pitch', 'status',
                      *FOOT_KEYS]
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            for row in node.posture_samples:
                writer.writerow({**{k: row[k] for k in fields if k in row},
                                 **{key: row['loads'].get(key, '') for key in FOOT_KEYS}})
        node.destroy_node()
        rclpy.try_shutdown()
        if proc is not None:
            stop_simulation(proc)
    print(json.dumps({k: v for k, v in result.items() if k not in ('samples', 'events')},
                     indent=2, allow_nan=False), flush=True)
    return result['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--domain', type=int, default=232)
    parser.add_argument('--timeout', type=float, default=45.)
    args = parser.parse_args()
    raise SystemExit(0 if run(args.out, args.domain, args.timeout) else 1)
