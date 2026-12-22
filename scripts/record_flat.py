#!/usr/bin/env python3
"""Record the actual flat GUI acceptance on a private Xvfb display.

Run via xvfb-run -a -s '-screen 0 1100x850x24' python3 scripts/record_flat.py OUT.
OUT must be new. Wall seconds start when ffmpeg is spawned. Twist has no
timestamp, so commands.csv uses the latest received odometry time.
"""
import argparse
from contextlib import contextmanager
import csv
import math
import os
from pathlib import Path
import signal
import subprocess
from time import monotonic

import course_acceptance as course  # Loads the project's ROS environment.
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray, String


@contextmanager
def capture(out):
    ff = course.ROOT/'.preflight/root/usr/bin/ffmpeg'
    cmd = [str(ff) if ff.is_file() else 'ffmpeg', '-nostdin', '-loglevel', 'warning',
           '-f', 'x11grab', '-framerate', '20', '-i', os.environ['DISPLAY'],
           '-c:v', 'libx264', '-preset', 'veryfast', '-threads', '2', '-crf', '20',
           '-pix_fmt', 'yuv420p', str(out/'screen.mp4')]
    with (out/'video.log').open('x') as log:
        start = monotonic()
        video = subprocess.Popen(cmd, stderr=log)
        try:
            yield start
        finally:
            early_exit = video.poll() is not None
            video.send_signal(signal.SIGINT)
            try:
                code = video.wait(timeout=15)
            except subprocess.TimeoutExpired:
                video.kill()
                video.wait()
                raise
            if early_exit or code not in (0, 255) or not (out/'screen.mp4').stat().st_size:
                raise RuntimeError(f'Incomplete recording. See {out/"video.log"}')


def listen(node, start, data, support, commands):
    phase = 'idle'
    stamp = None
    data.writerow('wall t phase x y z yaw roll pitch'.split())
    commands.writerow('wall t phase vx vy wz'.split())

    def status(msg):
        nonlocal phase
        phase = msg.data

    def odom(msg):
        nonlocal stamp
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y**2 + q.z**2))
        roll = math.atan2(2*(q.w*q.x + q.y*q.z), 1 - 2*(q.x**2 + q.y**2))
        pitch = math.asin(max(-1., min(1., 2*(q.w*q.y - q.x*q.z))))
        data.writerow([monotonic()-start, stamp, phase, p.x, p.y, p.z, yaw, roll, pitch])

    def command(msg):
        commands.writerow([monotonic()-start, stamp, phase, msg.linear.x, msg.linear.y, msg.angular.z])

    node.create_subscription(String, '/me332/mission_status', status, 10)
    node.create_subscription(Odometry, '/odom', odom, qos_profile_sensor_data)
    node.create_subscription(Twist, '/cmd_vel', command, qos_profile_sensor_data)
    node.create_subscription(Float64MultiArray, '/champ_experiment/foot_support',
                             lambda msg: support.writerow(msg.data), qos_profile_sensor_data)


def main(out):
    if not os.getenv('XAUTHORITY', '').startswith('/tmp/xvfb-run.') or not os.getenv('DISPLAY'):
        raise RuntimeError('Use a private xvfb-run display')
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'head').write_bytes(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=course.ROOT))
    observe = course.observe

    @contextmanager
    def recorded(case, directory):
        # Attach before Gazebo launches. Keep files open until the ROS executor stops.
        with (out/'data.csv').open('x', buffering=1) as data, \
             (out/'support.csv').open('x') as support, \
             (out/'commands.csv').open('x', buffering=1) as commands, \
             observe(case, directory) as node:
            listen(node, start, csv.writer(data), csv.writer(support), csv.writer(commands))
            yield node

    with capture(out) as start:
        course.observe = recorded
        try:
            return course.main(['flat', '--gui', '--output', str(out/'course')])
        finally:
            course.observe = observe


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    raise SystemExit(main(parser.parse_args().out))
