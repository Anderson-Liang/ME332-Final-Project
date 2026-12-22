"""Run an isolated, headless Gazebo trial from the project root after sourcing use_workspace.bash."""
import argparse
import math
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

import rclpy
from std_msgs.msg import String
from geometry_msgs.msg import Twist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observe_mission import Recorder


class Trace(Recorder):
    def __init__(self, cargo):
        super().__init__('speech_mission_status' if cargo else 'stairs_status')
        self.request = self.create_publisher(String, '/me332/speech_request', 1) if cargo else None
        self.times = []
        self.cargo = []
        if cargo:
            self.create_subscription(String, '/me332/arm/observations', self.arm, 2)

    def arm(self, msg):
        words = msg.data.split()
        if 'me332_red_cube' in words[1:] and self.end_sim_time is not None:
            i = words.index('me332_red_cube', 1)
            self.cargo.append([self.end_sim_time, words[0], *map(float, words[i+1:i+4])])

    def odometry(self, msg):
        super().odometry(msg)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.times.append([self.end_sim_time, round(time.monotonic() - self.started, 5),
                           p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def observe(self, topic, msg):
        super().observe(topic, msg)
        self.events[-1]['stamp'] = self.end_sim_time


def run(args, out):
    out.mkdir(parents=True)
    domain = int(os.environ.get('ROS_DOMAIN_ID', 161))
    os.environ.update(GZ_PARTITION=f'me332_trial_{os.getpid()}_{out.name}', GZ_IP='127.0.0.1',
                      ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      ROS_LOG_DIR=str(out.resolve() / 'ros'))
    rclpy.init(args=[])
    node = Trace(args.cargo)
    cmd = ['ros2', 'launch', 'me332_project',
           'speech_transport.launch.py' if args.cargo else 'stairs.launch.py', *args.launch]
    if args.flat:
        world = Path('src/me332_nav/worlds/自制楼梯迷宫混合地图.sdf').resolve()
        cmd = ['ros2', 'launch', 'me332_go2', 'base.launch.py', 'stairs_mode:=true',
               'world_name:=me332_combined', f'world:={world}', 'balance_assist:=true',
               'stair_heading_assist:=true', *args.launch]
        velocity = node.create_publisher(Twist, '/cmd_vel', 1)
        ready_time = drive_start = stop_time = None
        next_cmd = 0.
    with (out / 'launch.log').open('w') as log:
        proc = subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            while time.monotonic() - node.started < args.timeout and proc.poll() is None:
                rclpy.spin_once(node, timeout_sec=0.1)
                if node.request is not None and node.request.get_subscription_count() >= 2:
                    node.request.publish(String(data='{"kind":"transport","color":"red"}'))
                    node.request = None
                if node.events and node.events[-1]['data'].startswith('blocked:'):
                    if not any(e['data']=='approaching' for e in node.events):
                        node.outcome = 'startup_blocked'
                if args.flat and node.times and node.events:
                    now, _, x, y, z = node.times[-1][:5]
                    status = node.events[-1]['data']
                    if status.startswith('blocked:') or abs(y-.8) > .30:
                        node.outcome = 'failed'
                    if status != 'idle':
                        ready_time = None
                    elif ready_time is None:
                        ready_time = now
                    if drive_start is None and ready_time is not None and now-ready_time >= 2:
                        drive_start = x
                        node.events.append(dict(topic='flat', data='approaching', stamp=now))
                    if drive_start is not None and now >= next_cmd:
                        twist = Twist()
                        if x-drive_start < 2 and stop_time is None:
                            twist.linear.x = .2
                            i,j,k,w = node.times[-1][5:]
                            yaw = math.atan2(2*(w*k+i*j), 1-2*(j*j+k*k))
                            twist.linear.y = max(-.08, min(.08, 1.1*(.8-y)))
                            twist.angular.z = max(-.22, min(.22, -1.5*yaw))
                        elif stop_time is None:
                            stop_time = now
                        elif now-stop_time > 1 and status == 'idle' and z > .2:
                            node.outcome = 'succeeded'
                        velocity.publish(twist)
                        next_cmd = now+.05
                if node.outcome:
                    break
        finally:
            report = node.report()
            report.update(cmd=cmd, poses=node.times, cube=node.cargo)
            (out / 'run.json').write_text(json.dumps(report, allow_nan=False))
            node.destroy_node()
            rclpy.try_shutdown()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=10)
    print(out, report['outcome'], report['sim_s'], report['wall_s'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flat', action='store_true')
    parser.add_argument('--cargo', action='store_true')
    parser.add_argument('--timeout', type=float, default=440)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('directory', type=Path)
    parser.add_argument('launch', nargs='*')
    options = parser.parse_args()
    for trial in range(options.repeat):
        run(options, options.directory / str(trial + 1))
