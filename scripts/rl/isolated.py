"""Bounded forward and reverse empty-load tests on the supplied isolated standard staircase."""
import argparse
import csv
import hashlib
import json
import math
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

import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from me332_go2.stairs import JOINTS, Point, Quaternion, feet_from_joints
from trial import Trace

WORLD = Path('标准迷宫仿真/楼梯隔离测试.sdf').resolve()
HASH = '4bfbeb7ed28e8fdab495ee6a0be4b4788fa313d4dd28e15958623402dadb2e31'
Y = -3.6
LEFT, RIGHT = -2.885, -1.585
LENGTH = RIGHT-LEFT
HEADER = ('sim','wall','x','y','z','progress','lateral','roll','pitch','yaw_error',
          'feet_min_s','feet_max_s','feet_max_dy','feet_max_z','command_vx')


def observe(node, direction, edge):
    t,wall,x,y,z,i,j,k,w = node.times[-1]
    q = Quaternion(i,j,k,w)
    yaw = q.yaw() - (0. if direction==1 else math.pi)
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    roll = math.atan2(2*(w*i+j*k),1-2*(i*i+j*j))
    pitch = math.asin(np.clip(2*(w*j-k*i),-1,1))
    body = Point(x,y,z)
    feet = [body+q.rotate(f) for f in feet_from_joints([node.leg_positions[n] for n in JOINTS])]
    along = [direction*(f.x-edge) for f in feet]
    return [t,wall,x,y,z,direction*(x-edge), direction*(y-Y),roll,pitch,yaw,
            min(along),max(along),max(abs(f.y-Y) for f in feet),max(f.z for f in feet)]


def should_back_down(s, rear, front, height, turn_at=.675):
    return s >= turn_at and rear >= .36 and front < .95 and height > .58


def traverse(node, proc, direction, edge, speed, yaw_limit, rows, back_down=False, turn_at=.675):
    velocity = node.create_publisher(Twist, '/cmd_vel', 1)
    status = 'waiting'
    ready = start = brake = idle = None
    last = -1
    peak = False
    turn = None
    try:
        while time.monotonic()-node.started < 78 and proc.poll() is None:
            rclpy.spin_once(node,timeout_sec=.08)
            if node.events:
                status = node.events[-1]['data']
            if status.startswith('blocked:'):
                return status
            if not node.times or not node.leg_positions or node.times[-1][0] <= last:
                continue
            row = observe(node,direction,edge)
            last = t = row[0]
            s, lateral, roll, pitch, yaw, fmin, fmax, reach, fz = row[5:]
            twist = Twist()
            if start is None:
                if status!='idle' or fmax >= 0 or abs(row[4]-.335) > .06:
                    ready = None
                if status=='idle' and fmax<0 and abs(row[4]-.335)<.06:
                    if ready is None:
                        ready = t
                    if t-ready >= 2.0:
                        start = t
                        node.events.append(dict(topic='isolated', data='approaching',stamp=t))
                        print('ground start',row,flush=True)
                if t > 16. and start is None:
                    return 'not_ready'
            if start is not None:
                if abs(roll)>.7 or abs(pitch)>.7 or row[4]<.15:
                    rows.append(row+[0.])
                    return 'fall_or_tilt'
                if abs(lateral)>.34 or abs(yaw)>.65 or (fmax>=0 and fmin<=LENGTH and reach>.50):
                    rows.append(row+[0.])
                    return 'left_corridor'
                peak |= bool(.35 <= s <= .95 and row[4] >= .51)
                if t-start>35:
                    return 'traverse_timeout'
                if back_down and turn is None:
                    if should_back_down(s, fmin, fmax, row[4], turn_at):
                        turn = t
                    elif s > .74:
                        return 'missed_crest'
                backing = turn is not None
                if brake is None and (s <= -.60 if backing else s >= LENGTH+.60):
                    brake=t
                if brake is None:
                    twist.linear.x = -speed if backing else speed
                    twist.linear.y=float(np.clip(-1.1*lateral,-.08,.08))
                    twist.angular.z=float(np.clip(-1.5*yaw,-yaw_limit,yaw_limit))
                    check = t-turn > 2.5 and s > -.30 if backing else t-start > 3. and s < LENGTH+.30
                    if check:
                        old = next((r for r in reversed(rows) if r[0]<=t-2.5),None)
                        if old and (old[5]-s if backing else s-old[5]) < .05:
                            rows.append(row+[0.])
                            return 'stuck_2.5s'
                else:
                    if status=='idle' and (fmax<0 if backing else fmin>LENGTH) and fz < .055 and abs(row[4]-.335)<.06:
                        if idle is None:
                            idle = t
                        if t-idle >= .5:
                            rows.append(row+[0.])
                            return 'landed' if peak else 'no_crest'
                    else:
                        idle=None
                    if t-brake>4:
                        return 'not_settled'
                rows.append(row+[twist.linear.x])
                velocity.publish(twist)
        return 'launch_exit' if proc.poll() is not None else 'wall_timeout'
    finally:
        velocity.publish(Twist())


def metrics(rows, reason):
    if len(rows)<2:
        return dict(outcome=reason)
    a = np.array(rows)
    t,wall,x,y,z,s,lat,r,p,yaw,lo,hi,dy,fz,cmd = a.T
    # Unfold only the distance metric at a commanded reversal. A continued
    # forward drift now counts against progress. Original poses stay unchanged.
    progress = s.copy()
    turn = np.flatnonzero(cmd < 0)
    if turn.size:
        idx = turn[0]
        progress[idx:] = 2*s[idx] - s[idx:]
    # Stagnation assessed while a foot can be on the stairs, excluding intentional stop.
    mask = (hi>=0)&(lo<=LENGTH)&(cmd!=0)
    vtime = np.arange(t[0],t[-1],.2)
    v = np.diff(np.interp(vtime,t,progress))/.2
    use = np.interp(vtime[1:],t,mask.astype(float))>.5
    slow = [np.interp(t[i]+1.,t,progress)-progress[i] for i in np.flatnonzero(mask)
            if t[i]+1 <= t[-1] and np.interp(t[i]+1.,t,lo)<=LENGTH]
    stalled = bool(slow and min(slow)<.03)
    outcome = 'stutter' if reason=='landed' and stalled else reason
    return dict(outcome=outcome, landed=reason=='landed', passed=outcome=='landed',
                sim_s=t[-1]-t[0], wall_s=wall[-1]-wall[0], max_s=s.max(), end_s=s[-1],
                end_x=x[-1], end_z=z[-1], max_z=z.max(),
                mean_v=(progress[-1]-progress[0])/(t[-1]-t[0]), min_progress_1s=min(slow,default=None),
                pause_s=.2*np.sum(use & (abs(v)<.01)), reverse_s=.2*np.sum(use & (v<-.01)),
                max_dy=abs(lat).max(), max_foot_dy=dy.max(),
                roll_deg=np.degrees(abs(r).max()),pitch_deg=np.degrees(abs(p).max()),
                yaw_deg=np.degrees(abs(yaw).max()),max_gap=np.diff(t).max())


def stop_simulation(proc):
    """Stop this run's private session, including gz children left by the Ruby launcher."""
    if proc.pid == os.getpgrp():
        raise ValueError("Expected a private process group")
    for sig, wait in ((signal.SIGINT, 9.), (signal.SIGTERM, 3.), (signal.SIGKILL, 1.)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline:
            proc.poll()
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(.05)
    proc.wait(timeout=2.)


def run(args, direction, index):
    edge = LEFT if direction==1 else RIGHT
    start = edge-direction*.75
    name = ('east' if direction==1 else 'west') + str(index)
    out = (args.out/name).resolve()
    out.mkdir(parents=True)
    assert hashlib.sha256(WORLD.read_bytes()).hexdigest()==HASH
    os.environ.update(GZ_PARTITION=f'standard_{os.getpid()}_{name}', GZ_IP='127.0.0.1',
                      ROS_DOMAIN_ID=str(args.domain),ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                      ROS_LOG_DIR=str(out/'ros'))
    if args.trace:
        os.environ['ME332_RL_TRACE_DIR'] = str(out)
    rclpy.init(args=[])
    node=Trace(False)
    cmd=['ros2','launch','me332_go2','base.launch.py',f'world:={WORLD}',
         'world_name:=standard_maze_stairs_only',f'x:={start}',f'y:={Y}',
         f'yaw:={0. if direction==1 else math.pi}', 'stairs_mode:=true','stair_controller:=rl',
         'balance_assist:=false','stair_heading_assist:=false','stair_lateral_damping:=false',
         'stair_longitudinal_damping:=false', f'rl_alpha:={args.alpha}',
         f'rl_reverse_descent:={args.reverse_descent}', f'rl_ascent_trim:={args.ascent_trim}',
         f'rl_descent:={args.descent}', f'rl_landing_fade:={args.landing_fade}', f'rl_head:={args.head}', f'rl_rate_z:={args.rate_z}',
         f'record_dir:={out/"replay"}']
    rows=[]
    reason='interrupted'
    with (out/'launch.log').open('w') as log:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            reason=traverse(node,proc,direction,edge,args.speed,args.yaw_limit,rows,args.back_down,args.turn_at)
        finally:
            result=metrics(rows,reason)
            result.update(case=name, back_down=args.back_down, turn_at=args.turn_at,
                          landing_fade=args.landing_fade, reverse_descent=args.reverse_descent, rate_z=args.rate_z, ascent_trim=args.ascent_trim, descent=args.descent, speed=args.speed, yaw_limit=args.yaw_limit, alpha=args.alpha, head=args.head,
                          world_sha256=HASH, total_wall_s=time.monotonic()-node.started)
            (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
            with (out/'path.csv').open('w') as f:
                writer=csv.writer(f)
                writer.writerow(HEADER)
                writer.writerows(rows)
            report=node.report()
            report.update(cmd=cmd,poses=node.times,outcome=result['outcome'])
            (out/'run.json').write_text(json.dumps(report,allow_nan=False))
            print(name,result,flush=True)
            last_sample = len(node.times)
            until=time.monotonic()+1.5
            while proc.poll() is None and time.monotonic()<until:
                rclpy.spin_once(node,timeout_sec=.05)
            (out/'post_stop.json').write_text(json.dumps(dict(events=node.events,
                poses=node.times[last_sample:]),allow_nan=False))
            node.destroy_node()
            rclpy.try_shutdown()
            stop_simulation(proc)


def parse_args(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--repeat',type=int,default=3,choices=range(1,7))
    parser.add_argument('--back-down',action='store_true',help='Climb forward then reverse down the same steps without turning')
    parser.add_argument('--turn-at',type=float,
                        help='Earliest position for reversal in m from the first edge')
    parser.add_argument('--smooth',action='store_true',help='Use IMU delta, 0.025 uphill trim and 0.08 downhill compensation')
    parser.add_argument('--landing-fade',type=float,default=0.,help='Fade time for forward descent correction in seconds')
    parser.add_argument('--reverse-descent',type=float,help='Max reverse downhill correction, m/s (smooth back-down: 0.10, otherwise 0)')
    parser.add_argument('--ascent-trim',type=float,help='Maximum uphill speed trim, m/s')
    parser.add_argument('--descent',type=float,help='Max downhill command correction, m/s')
    parser.add_argument('--rate-z',choices=['gyro','imu_delta'])
    parser.add_argument('--trace',action='store_true',help='Record actual collision pairs and controller inputs')
    parser.add_argument('--direction',choices=['east','west','both'],default='both')
    parser.add_argument('--domain',type=int,default=190)
    parser.add_argument('--speed',type=float,default=.20)
    parser.add_argument('--yaw-limit',type=float,default=.22)
    parser.add_argument('--alpha',type=float,default=.65)
    parser.add_argument('--head',default=str(Path('src/me332_go2/config/rl_residual.json').resolve()))
    args = parser.parse_args(argv)
    if not 0 < args.speed <= .6:
        parser.error('speed must be a positive magnitude. Use --back-down for a reverse descent')
    if args.smooth:
        if any(v is not None for v in (args.rate_z, args.descent, args.ascent_trim)):
            parser.error('--smooth selects rate-z, descent and ascent-trim together')
        args.rate_z, args.descent, args.ascent_trim = 'imu_delta', .08, .025
    else:
        args.rate_z = args.rate_z or 'gyro'
        args.descent = args.descent or 0.
        args.ascent_trim = args.ascent_trim or 0.
    if not 0 <= args.landing_fade <= 1.2:
        parser.error('expected landing-fade in [0, 1.2]')
    if args.turn_at is None:
        # Reserve the remaining crest for the front swing during reversal.
        args.turn_at = .62 if args.smooth and args.back_down else .675
    if not .60 <= args.turn_at <= .70:
        parser.error('expected turn-at in [0.60, 0.70]')
    if args.reverse_descent is None:
        args.reverse_descent = .10 if args.smooth and args.back_down else 0.
    if not 0 <= args.reverse_descent <= .12:
        parser.error('expected reverse-descent in [0, 0.12]')
    if not (0 <= args.descent <= .12 and 0 <= args.ascent_trim <= .05):
        parser.error('expected descent in [0, 0.12] and ascent-trim in [0, 0.05]')
    return args


if __name__=='__main__':
    args = parse_args()
    for index in range(1,args.repeat+1):
        if args.direction!='west':
            run(args,1,index)
        if args.direction!='east':
            run(args,-1,index)
