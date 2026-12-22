"""Known-route empty-load standard stair-maze pilot.

Migrated from evidence/rl/hybrid-maze-20261214/run.py trial-03.
The pilot uses a single RL traversal between two measured ground handoffs.
This demonstration does not include grasping, gesture, or voice interaction.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import signal
import secrets
import subprocess
import sys
import time

from me332_go2 import STANDARD_SWING_HEIGHT


STANDARD_ROUTE_SPEED = .50
STANDARD_ROUTE_ANGULAR_SPEED = 1.80
STANDARD_STAIR_SPEED = .88
STANDARD_STANCE_DURATION = .14
STANDARD_ROUTE_ACCELERATION = 2.0
STANDARD_ROUTE_ANGULAR_ACCELERATION = 4.0
STANDARD_APPROACH_TOLERANCE = .14
STANDARD_DEPARTURE_TOLERANCE = .16
STANDARD_STARTUP_SETTLE = 1.6
STANDARD_LANDING_SETTLE = .25


class RouteClock:
    """Budget motion in Gazebo seconds, but detect a frozen simulator in real time."""

    def __init__(self, start, wall_limit=None):
        self.start = self.last_advance = start
        self.wall_limit = wall_limit
        self.first = self.latest = None
        self.consumed = None
        self.last_refresh = start

    def refresh_due(self, now):
        """Refresh a recent command between slow frames without advancing control."""
        if (self.latest is None or self.latest != self.consumed
                or now-self.last_advance >= .6 or now-self.last_refresh < .12):
            return False
        self.last_refresh = now
        return True

    def take_sample(self, crossing=None):
        """Control once per new odometry stamp, even at low real-time factors."""
        if self.latest == self.consumed:
            return False
        # When already stopped for a handoff, let joint and load callbacks
        # catch up before consuming this odometry stamp. Keep moving commands
        # on the original once-per-odometry schedule.
        if crossing is not None and crossing.waiting_for_feedback(self.latest):
            return False
        self.consumed = self.latest
        self.last_refresh = self.last_advance
        return True

    def expired(self, now, stamp):
        if self.wall_limit is not None and now - self.start >= self.wall_limit:
            return 'explicit wall time limit exceeded'
        if self.latest is None:
            if now - self.start >= 90.:
                return 'no odometry during simulator startup'
            if stamp is None:
                return None
            self.first = stamp
        elif now - self.last_advance >= 5.:
            return 'odometry stopped advancing'
        if stamp is None or not math.isfinite(stamp) or (self.latest is not None and stamp < self.latest):
            return 'invalid or reset odometry clock'
        if self.latest is None or stamp > self.latest:
            self.last_advance = now
            self.latest = stamp
        if stamp - self.first >= 255.:
            return 'route exceeded 255 simulation seconds'
        return None


def route_command(x, y, target_x, target_y, yaw, tolerance=.10):
    """Plan a stair-course segment while keeping turns in place."""
    dx, dy = target_x-x, target_y-y
    distance = math.hypot(dx, dy)
    if distance < tolerance:
        return None
    delta = math.atan2(math.sin(math.atan2(dy, dx)-yaw),
                       math.cos(math.atan2(dy, dx)-yaw))
    angular = max(-STANDARD_ROUTE_ANGULAR_SPEED,
                  min(STANDARD_ROUTE_ANGULAR_SPEED, 1.8*delta))
    linear = min(STANDARD_ROUTE_SPEED, max(.10, distance*.85)) if abs(delta) < .34 else 0.
    return linear, 0., angular


def slew_route_command(previous_linear, previous_angular, target_linear,
                       target_angular, elapsed):
    """Ramp the route command within the acceleration limits."""
    dt = max(0., min(.1, elapsed))
    linear_step = STANDARD_ROUTE_ACCELERATION * dt
    angular_step = STANDARD_ROUTE_ANGULAR_ACCELERATION * dt
    linear = max(previous_linear-linear_step,
                 min(previous_linear+linear_step, target_linear))
    angular = max(previous_angular-angular_step,
                  min(previous_angular+angular_step, target_angular))
    return linear, angular


def goal_approach(waypoints):
    """Hold the final corridor heading across the 20 mm lip of the goal disc."""
    from me332_nav.controller import WaypointFollower
    start, goal = waypoints[-2:]
    heading = math.atan2(goal[1]-start[1], goal[0]-start[0])
    return WaypointFollower([start, goal], heading, max_linear=STANDARD_ROUTE_SPEED,
                            max_angular=STANDARD_ROUTE_ANGULAR_SPEED,
                            dock_tolerance=.055)


def stair_alignment(yaw, heading=math.pi):
    """Turn on the level corridor before the foot-based approach takes over."""
    delta = math.atan2(math.sin(heading-yaw), math.cos(heading-yaw))
    if abs(delta) <= .12:
        return 0.
    return math.copysign(min(STANDARD_ROUTE_ANGULAR_SPEED, max(.24, 1.5*abs(delta))), delta)


def standard_crossing(course_name='isolated_west'):
    from me332_nav.stair_crossing import StairCrossing
    from me332_nav.stairs import STAIR_COURSES
    if course_name not in ('isolated_east', 'isolated_west'):
        raise ValueError(f'unsupported standard-maze stair course {course_name}')
    return StairCrossing(STAIR_COURSES[course_name],
                         speed=STANDARD_STAIR_SPEED, max_speed=STANDARD_STAIR_SPEED,
                         continuous_rl=True, max_approach_speed=STANDARD_ROUTE_SPEED)


def prepare_champ_speed_profile(args):
    """Create a run-local CHAMP profile for the stair-maze demo."""
    return write_champ_speed_profile(args.workspace_root / 'src/me332_go2',
                                     args.output / 'champ-speed-profile')


def write_champ_speed_profile(go2_share, profile):
    """Keep the standard stair gait separate from the shared CHAMP defaults."""
    import yaml
    from shutil import copytree

    copytree(Path(go2_share) / 'config/champ', profile)
    gait_path = profile / 'gait.yaml'
    gait = yaml.safe_load(gait_path.read_text())
    gait['max_linear_velocity_x'] = STANDARD_ROUTE_SPEED
    gait['max_angular_velocity_z'] = STANDARD_ROUTE_ANGULAR_SPEED
    gait['stance_duration'] = STANDARD_STANCE_DURATION
    gait_path.write_text(yaml.safe_dump(gait, sort_keys=False))
    tracking_path = profile / 'tracking.yaml'
    tracking = yaml.safe_load(tracking_path.read_text())
    tracking['champ_straight_tracker']['ros__parameters']['max_longitudinal_speed'] = STANDARD_ROUTE_SPEED
    tracking_path.write_text(yaml.safe_dump(tracking, sort_keys=False))
    return profile


def default_workspace_root():
    configured = os.environ.get('ME332_WORKSPACE_ROOT')
    if configured:
        return Path(configured).expanduser().resolve()
    return next((parent for parent in Path(__file__).resolve().parents
                 if (parent/'src/me332_project/package.xml').is_file()), Path.cwd())


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-root', type=Path, default=default_workspace_root())
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gui', choices=('true', 'false'), default='false')
    parser.add_argument('--record', choices=('true', 'false'), default='false')
    parser.add_argument('--swing-height', type=float, default=STANDARD_SWING_HEIGHT)
    parser.add_argument('--goal-high-step', choices=('true', 'false'), default='true')
    parser.add_argument('--timeout', type=float, help='Optional additional wall-clock limit in seconds')
    args = parser.parse_args(argv)
    if not math.isfinite(args.swing_height) or args.swing_height <= 0:
        parser.error('--swing-height must be finite and positive')
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('--timeout must be finite and positive')
    args.workspace_root = args.workspace_root.expanduser().resolve()
    args.output = (args.output or args.workspace_root/'outputs/standard-maze-demo').expanduser().resolve()
    return args


def standard_base_command(root, world, go2_share, profile, *, gui,
                          swing_height=STANDARD_SWING_HEIGHT, goal_camera='false'):
    """Use one CHAMP and RL configuration for both standard-maze pilots."""
    return ['ros2', 'launch', 'me332_project', 'hybrid_base.launch.py',
            f'world:={world}', 'balance_assist:=false',
            'world_name:=standard_maze', 'x:=0', 'y:=0', 'yaw:=-1.57079632679',
            'stairs_mode:=true', 'stair_controller:=rl', 'rl_rate_z:=imu_delta',
            'rl_ascent_trim:=0.025', 'rl_descent:=0.08', 'rl_landing_fade:=1.0',
            'rl_alpha:=0.65', 'rl_entry_duration:=1.2', f'rl_root:={root}/.local/rl',
            f'rl_head:={go2_share}/config/rl_residual.json',
            f'champ_profile:={profile}', f'gui:={gui}',
            f'goal_camera:={goal_camera}', f'swing_height:={swing_height}']


def build_launch_command(args, nav_share, go2_share):
    command = standard_base_command(
        args.workspace_root, Path(nav_share) / 'worlds/me332_standard_stairs.sdf',
        go2_share, args.output / 'champ-speed-profile', gui=args.gui,
        swing_height=args.swing_height, goal_camera=args.goal_high_step)
    if args.record == 'true':
        command.append(f'record_dir:={args.output}/replay')
    return command


def local_ros_domains():
    """Read domain IDs used by this user's processes without stopping any process."""
    domains = set()
    for path in Path('/proc').glob('[0-9]*/environ'):
        try:
            for entry in path.read_bytes().split(b'\0'):
                if entry.startswith(b'ROS_DOMAIN_ID='):
                    domains.add(int(entry.split(b'=', 1)[1]))
        except (OSError, ValueError):
            continue
    return domains


def run_environment(args, inherited, active_domains=None):
    explicit = inherited.get('ROS_DOMAIN_ID')
    if explicit:
        domain = explicit
    else:
        active_domains = local_ros_domains() if active_domains is None else active_domains
        candidates = sorted(set(range(1, 233)) - set(active_domains))
        if not candidates:
            raise RuntimeError('No unused local ROS domain was found')
        domain = str(secrets.choice(candidates))
    return dict(
        GZ_PARTITION=f'me332_standard_maze_{os.getpid()}', GZ_IP='127.0.0.1',
        ROS_DOMAIN_ID=domain, ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
        ROS_LOG_DIR=str(args.output/'ros'), ME332_RL_TRACE_DIR=str(args.output),
        ME332_CHAMP_ROOT=str(args.workspace_root/'evidence/local-reproduction/go2-controller-comparison/champ'))


def stop_simulation(proc):
    """Stop only the private process group created by this pilot."""
    if proc.pid == os.getpgrp():
        raise ValueError('Expected a private process group')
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
                proc.wait(timeout=2.)
                return
            time.sleep(.05)
    proc.wait(timeout=2.)


def finalize_run(output, outcome, events, samples, proc, runlog,
                 zero_commands, destroy_node, shutdown):
    """Attempt every cleanup step and save the outcome after ROS has stopped."""
    errors = []

    def attempt(label, action):
        try:
            action()
        except BaseException as exc:
            errors.append(f'{label} {type(exc).__name__} {exc}')

    for index, publish in enumerate(zero_commands):
        attempt(f'zero command {index}', publish)
    if proc is not None:
        attempt('simulation process group', lambda: stop_simulation(proc))
    if runlog is not None:
        attempt('launch log', runlog.close)
    attempt('ROS node', destroy_node)
    attempt('ROS context', shutdown)

    def write_path():
        with (output/'path.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sim', 'x', 'y', 'z', 'yaw', 'speed', 'phase', 'rl_status'])
            writer.writerows(samples)

    attempt('trajectory output', write_path)
    result = {'outcome': outcome, 'events': events, 'samples': len(samples)}
    if errors:
        result['cleanup_errors'] = errors
    (output/'result.json').write_text(json.dumps(result, indent=2))
    print('RESULT', outcome, flush=True)
    return 0 if outcome == 'reached_goal' and not errors else 1


def run(args):
    from ament_index_python.packages import get_package_share_directory
    from control_msgs.msg import DynamicJointState
    from me332_go2.stairs import JOINTS, Point, Quaternion
    from controller_manager_msgs.srv import ListControllers, SwitchController
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from me332_nav.controller import Pose
    from me332_nav.goal_gait import GoalGait
    from me332_nav.hybrid_control import VerifiedHybridSwitch
    from me332_nav.joint_handoff_client import JointHandoffClient
    import rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
    root = args.workspace_root
    OUT = args.output
    # Keep completed evidence intact. A fresh timestamped child is used on reruns.
    if OUT.exists():
        OUT = OUT / time.strftime('%Y%m%d-%H%M%S')
        args.output = OUT
    OUT.mkdir(parents=True)
    os.environ.update(run_environment(args, os.environ))
    prepare_champ_speed_profile(args)
    command = build_launch_command(args, get_package_share_directory('me332_nav'),
                                   get_package_share_directory('me332_go2'))
    wrap=lambda x: math.atan2(math.sin(x),math.cos(x))
    rclpy.init(args=[])
    n=rclpy.create_node('standard_maze_hybrid_pilot')
    pose=None; joint={}; status='waiting'; index=0; phase='startup'
    def odom(m):
     nonlocal pose
     p=m.pose.pose.position; q=m.pose.pose.orientation; v=m.twist.twist
     t=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
     pose=(t,p.x,p.y,p.z,Quaternion(q.x,q.y,q.z,q.w),
           math.hypot(v.linear.x,v.linear.y,v.linear.z),math.hypot(v.angular.x,v.angular.y,v.angular.z))
    def joints(m):
     nonlocal joint
     joint=dict(zip(m.name,m.position))
     crossing.receive_joints(m)
    def state(m):
     nonlocal status
     status=m.data
    n.create_subscription(Odometry,'/odom',odom,qos_profile_sensor_data)
    n.create_subscription(JointState,'/joint_states',joints,qos_profile_sensor_data)
    n.create_subscription(String,'/me332/stair_gait_status',state,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    # The hybrid command mux is the only velocity router.  Publishing one
    # shared input keeps the mode transition atomic with controller-manager's
    # strict switch.
    base_pub=n.create_publisher(Twist,'/cmd_vel',1)
    mode_pub=n.create_publisher(String, '/me332/hybrid/controller_mode',
                                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    sw=n.create_client(SwitchController,'/controller_manager/switch_controller')
    ls=n.create_client(ListControllers,'/controller_manager/list_controllers')
    crossing=standard_crossing()
    pending_target=None
    def loads(m):
     crossing.receive_loads(m)
    n.create_subscription(DynamicJointState,'/dynamic_joint_states',loads,qos_profile_sensor_data)
    def call(client,req):
     f=client.call_async(req)
     rclpy.spin_until_future_complete(n,f,timeout_sec=5.)
     if not f.done() or f.result() is None: raise RuntimeError('controller manager timeout')
     return f.result()
    events=[]
    def log(detail):
     events.append({'sim':pose[0] if pose else None,'phase':phase,'detail':detail,
     'xy':pose[1:3] if pose else None})
     print(events[-1],flush=True)
    def guard_handoff():
     if pending_target is None:
      return
     if pose is None:
      raise RuntimeError('missing odometry during controller handoff')
     t,x,y,z,q,vel,w=pose
     return crossing.validate_handoff(pending_target,t,Point(x,y,z),q,vel,abs(w),status=='idle')
    last_motion=Twist()
    last_route_linear=last_route_angular=0.
    last_route_stamp=None
    def motion(mode,vx=0.,vy=0.,w=0.):
     nonlocal last_motion,last_route_linear,last_route_angular,last_route_stamp
     if mode == 'champ' and (vx != 0. or vy != 0. or w != 0.):
      now=pose[0] if pose is not None else None
      elapsed=(.034 if last_route_stamp is None or now is None
               else max(0.,now-last_route_stamp))
      vx,w=slew_route_command(last_route_linear,last_route_angular,vx,w,elapsed)
      last_route_linear,last_route_angular=vx,w
      last_route_stamp=now
     else:
      last_route_linear=last_route_angular=0.
      last_route_stamp=pose[0] if pose is not None else None
     last_motion=Twist()
     last_motion.linear.x=float(vx);last_motion.linear.y=float(vy);last_motion.angular.z=float(w)
     base_pub.publish(last_motion)
    switcher=VerifiedHybridSwitch(
        sw,ls,zero=lambda:motion('stop'),
        mode=lambda value:mode_pub.publish(String(data=value)),guard=guard_handoff,
        handoff=JointHandoffClient(n),settle_clock=lambda:pose[0] if pose is not None else None)
    def forward_to(x,y,tx,ty,yaw,tol=.10):
     return route_command(x,y,tx,ty,yaw,tol)
    # Turn at the corridor entrance, then follow the stair lane all the way
    # to the measured brake. The old intermediate stop broke the trot mid-step.
    goals=[(0,-3.60),(-3.49,-2.40),(-6.,-2.40),(-6.,-6.)]
    dock=goal_approach(goals)
    goal_gait=None
    clock = RouteClock(time.monotonic(), args.timeout)
    phase_since=0.; steady=None; samples=[]
    initial_mode_confirmed=False
    last_reason=None
    runlog=(OUT/'launch.log').open('w')
    proc=None
    outcome='timeout'
    try:
     proc=subprocess.Popen(command,cwd=root,stdout=runlog,stderr=subprocess.STDOUT,start_new_session=True)
     while True:
      rclpy.spin_once(n,timeout_sec=.02)
      if proc.poll() is not None:raise RuntimeError('launch exited')
      timeout_reason = clock.expired(time.monotonic(), pose[0] if pose else None)
      if timeout_reason:
       log(timeout_reason)
       break
      if not initial_mode_confirmed and switcher.target is None:
       # hybrid_base.launch loads and activates CHAMP during startup. This
       # waits for and adopts that ownership without issuing a switch while
       # no gait controller is active.
       switcher.start('champ')
      if switcher.target is not None:
       requested=switcher.target
       motion('stop')
       if switcher.poll():
        if requested == 'champ' and not initial_mode_confirmed and phase == 'startup':
         initial_mode_confirmed=True
         log('verified CHAMP controller ownership')
        elif pending_target is not None:
         crossing.switched(pending_target)
         log(f'verified {pending_target} controller ownership in {crossing.traversal.phase}')
         pending_target=None
       if switcher.target is not None or not initial_mode_confirmed:
        continue
      if pending_target is not None:
       motion('stop')
       continue
      if not pose or not all(j in joint for j in JOINTS):continue
      if not clock.take_sample(crossing if phase=='stair_approach' else None):
       if clock.refresh_due(time.monotonic()):
        base_pub.publish(last_motion)
       continue
      t,x,y,z,q,vel,w=pose;yaw=q.yaw()
      up=1-2*(q.x*q.x+q.y*q.y)
      if t-phase_since>75 or (phase!='startup' and (z<.14 or up<.77)):raise RuntimeError('phase timeout or fall')
      if phase=='align' and not stair_alignment(yaw):
       phase='stair_approach';phase_since=t;log('CHAMP stair approach')
      if phase=='startup':
       motion('champ')
       if t>STANDARD_STARTUP_SETTLE and .228<=z<=.257 and vel<.025 and abs(w)<.09:
        phase='approach';phase_since=t;log('CHAMP flat start')
      elif phase in ('approach','departure'):
       tolerance = (STANDARD_DEPARTURE_TOLERANCE if phase == 'departure'
                    else STANDARD_APPROACH_TOLERANCE)
       cmd=forward_to(x,y,*goals[index],yaw,tolerance)
       if cmd is not None:
        motion('champ',*cmd)
       else:
        motion('champ');log(f'waypoint {index}: {goals[index]}')
        index+=1
        if index==1:phase='align';phase_since=t
        if index==len(goals)-1:
         dock.step(Pose(x,y,yaw))
         # Only subscribe on the last corridor, after verified CHAMP handback.
         if args.goal_high_step == 'true':
          goal_gait=GoalGait.attach(n, normal_height=args.swing_height)
         phase='finish';phase_since=t;steady=None
      elif phase=='align':
       motion('champ',0,0,stair_alignment(yaw))
      elif phase=='stair_approach':
       if status.startswith('blocked:'):raise RuntimeError(status)
       dy=y+3.6; h=wrap(math.pi-yaw)
       if abs(dy)>.32 or abs(h)>.65:raise RuntimeError('left stairs lane')
       decision=crossing.update(t,Point(x,y,z),q,vel,abs(w),status=='idle')
       if decision.reason and decision.reason != last_reason:
        log(f'{decision.phase}: {decision.reason}')
       last_reason=decision.reason
       if decision.switch:
        motion('stop')
        pending_target=decision.switch
        switcher.start(pending_target)
        log(f'requesting {pending_target} at measured {crossing.traversal.phase} support')
       elif decision.done:
        motion('champ')
        phase='post_switch';phase_since=t;log('two ground controller handoffs complete')
       else:
        motion('crossing',decision.linear,decision.lateral,decision.angular)
      elif phase=='post_switch':
       motion('champ')
       if t-phase_since>STANDARD_LANDING_SETTLE and z>.21:
        phase='departure';phase_since=t;log('CHAMP resumed on ground')
      elif phase=='finish':
       if goal_gait is not None:
        goal_gait.update(math.dist((x,y), goals[-1]), t)
       cmd=dock.step(Pose(x,y,yaw))
       motion('champ',cmd.linear,cmd.lateral,cmd.angular)
       if cmd.done and vel<.03:
        steady=t if steady is None else steady
        if t-steady>.3:
         outcome='reached_goal';log('goal reached');break
       else:
        steady=None
      samples.append((t,x,y,z,yaw,vel,phase,status))
    except BaseException as exc:
     outcome=f'{type(exc).__name__} {exc}';log(outcome)
    finally:
     exit_status = finalize_run(OUT, outcome, events, samples, proc, runlog,
                  [lambda: motion('stop')],
                  n.destroy_node, rclpy.try_shutdown)
    return exit_status


def main(argv=None):
    args = parse_arguments(argv)
    try:
        return run(args)
    except BaseException as exc:
        # Includes startup failures before the node or child process exists.
        outcome = f'{type(exc).__name__} {exc}'
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output/'result.json').write_text(json.dumps({
            'outcome': outcome, 'events': [], 'samples': 0}, indent=2))
        print('RESULT', outcome, file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
