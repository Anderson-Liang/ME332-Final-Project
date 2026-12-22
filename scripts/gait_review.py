"""Record isolated Gazebo gait trials. Run via xvfb-run in a private display."""
import csv
import json
import math
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
from xml.etree import ElementTree as ET

from course_acceptance import ROOT, FLAT, launch, local_ros_domains
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray, String
import rclpy
from rclpy.qos import qos_profile_sensor_data

ACTIONS = [('forward', .20, 0., 0.), ('reverse', -.20, 0., 0.),
           ('left', 0., .15, 0.), ('right', 0., -.15, 0.),
           ('turn_left', 0., 0., .44), ('turn_right', 0., 0., -.44)]


def write_ready_command(writer, wall, stamp, phase, message):
    writer.writerow([wall, stamp, phase, message.linear.x, message.linear.y, message.angular.z])


def command_recorder(writer, recording_start, wall_time, sim_time, phase):
    return lambda message: write_ready_command(
        writer, wall_time()-recording_start(), sim_time(), phase(), message)


def main(name, mode):
    if not os.getenv('XAUTHORITY', '').startswith('/tmp/xvfb-run.'):
        raise RuntimeError('Use a private xvfb-run display')
    out = ROOT/'evidence/gait-review'/name
    out.mkdir(parents=True, exist_ok=False)
    (out/'head').write_bytes(subprocess.check_output(['git','rev-parse','HEAD']))
    owned_paths = [
        'scripts/gait_review.py', 'scripts/test_gait_review.py',
        'src/me332_go2/config/champ/tracking.yaml',
        'evidence/local-reproduction/go2-controller-comparison/champ/tuning/straight_tracker.py',
        'evidence/local-reproduction/go2-controller-comparison/champ/tuning/test_straight_tracker.py',
        'evidence/gait-review/dec17-strafe-fix-six-2/REVIEW.md',
    ]
    (out/'changes.patch').write_bytes(subprocess.check_output(['git','diff','HEAD','--',*owned_paths]))
    world = FLAT
    args = ['ros2','launch','me332_project','standard_flat.launch.py','gui:=true']
    if mode == 'six':
        tree = ET.parse(FLAT)
        scene = tree.find('world')
        for model in scene.findall('model'):
            if model.get('name') != 'ground_plane':
                scene.remove(model)
        world = out/'plane.sdf'
        tree.write(world)
        args = ['ros2','launch','me332_go2','base.launch.py','gui:=true','world_name:=standard_maze_flat','x:=0','y:=0','yaw:=0','balance_assist:=false']
    args.append('world:='+str(world))
    domain = max(set(range(30, 100))-local_ros_domains())
    partition = f'me332_gait_{os.getpid()}_{secrets.token_hex(4)}'
    os.environ.update(ROS_DOMAIN_ID=str(domain), GZ_PARTITION=partition, GZ_IP='127.0.0.1',
                      ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', ROS_LOG_DIR=str(out/'ros'))
    (out/'environment.json').write_text(json.dumps({
        'ros_domain_id': domain, 'dds_domain_port_base': 7400 + 250 * domain,
        'gz_partition': partition, 'gz_ip': '127.0.0.1',
        'application_tcp_ports': [], 'output': str(out)}, indent=2)+'\n')
    rclpy.init(args=[])
    n = rclpy.create_node('gait_review')
    pub = n.create_publisher(Twist,'/cmd_vel',10)
    now = time.monotonic
    start = now()
    stage = 'idle'
    pose = None
    n.review_stage = stage
    recording_start = [start]
    status = ''
    with (out/'data.csv').open('w', buffering=1) as f, (out/'support.csv').open('w') as sf, \
            (out/'commands.csv').open('w', buffering=1) as cf, \
            (out/'corrected.csv').open('w', buffering=1) as xf:
        rows = csv.writer(f)
        rows.writerow('wall t phase x y z yaw roll pitch'.split())
        support = csv.writer(sf)
        commands = csv.writer(cf)
        corrected = csv.writer(xf)
        commands.writerow('wall t phase vx vy wz'.split())
        corrected.writerow('wall t phase vx vy wz'.split())
        def odom(msg):
            nonlocal pose
            stamp = msg.header.stamp
            p,q = msg.pose.pose.position,msg.pose.pose.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y**2+q.z**2))
            roll = math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x**2+q.y**2))
            pitch = math.asin(2*(q.w*q.y-q.x*q.z))
            pose = (stamp.sec+stamp.nanosec*1e-9,p.x,p.y,p.z,yaw,roll,pitch)
            rows.writerow([now()-start,pose[0],stage,*pose[1:]])
        def mission(msg):
            nonlocal status
            status = msg.data
        ready_command = command_recorder(
            commands, lambda: recording_start[0], now,
            lambda: pose[0] if pose else '', lambda: n.review_stage)
        corrected_command = command_recorder(
            corrected, lambda: recording_start[0], now,
            lambda: pose[0] if pose else '', lambda: n.review_stage)
        n.create_subscription(Odometry,'/odom',odom,qos_profile_sensor_data)
        n.create_subscription(Float64MultiArray,'/champ_experiment/foot_support',
                              lambda m:support.writerow(m.data),qos_profile_sensor_data)
        n.create_subscription(String,'/me332/mission_status',mission,10)
        n.create_subscription(Twist,'/champ/cmd_vel_ready',ready_command,qos_profile_sensor_data)
        n.create_subscription(Twist,'/champ/cmd_vel_corrected',corrected_command,qos_profile_sensor_data)
        with launch(args,out) as proc:
            def spin():
                if proc.poll() is not None or now()-start>1000:
                    raise RuntimeError('Launch ended or timed out')
                rclpy.spin_once(n,timeout_sec=.1)
            while not pose or pose[0]<.5:
                spin()
            ff = ROOT/'.preflight/root/usr/bin/ffmpeg'
            start = now()
            recording_start[0] = start
            with (out/'video.log').open('w') as log:
                video = subprocess.Popen([str(ff),'-nostdin','-loglevel','warning','-f','x11grab',
                    '-framerate','20','-video_size','1100x850','-i',os.environ['DISPLAY'],
                    '-c:v','libx264','-preset','veryfast','-threads','2','-crf','20',
                    '-pix_fmt','yuv420p',str(out/'screen.mp4')],stderr=log)
                try:
                    if mode=='six':
                        for label,x,y,w in [('ready',0.,0.,0.),*ACTIONS]:
                            for stage,length in [(label,4.),('rest',1.6)]:
                                n.review_stage = stage
                                print(stage,pose,flush=True)
                                cmd=Twist()
                                if stage!='rest':
                                    cmd.linear.x,cmd.linear.y,cmd.angular.z=x,y,w
                                end=pose[0]+length
                                sent=-1
                                while pose[0]<end:
                                    spin()
                                    if pose[0]!=sent:
                                        pub.publish(cmd)
                                        sent=pose[0]
                    else:
                        while status not in ('failed','succeeded'):
                            spin()
                            stage=status
                            n.review_stage = stage
                        print(status,pose)
                        end=pose[0]+1.
                        while pose[0]<end:
                            spin()
                        if status!='succeeded':
                            raise RuntimeError('Mission failed')
                finally:
                    video.send_signal(signal.SIGINT)
                    if video.wait(timeout=15) not in (0,255):
                        raise RuntimeError('Recording failed')
    n.destroy_node()
    rclpy.try_shutdown()


if __name__=='__main__':
    main(*sys.argv[1:])
