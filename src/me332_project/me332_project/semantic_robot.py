"""Shared ROS 2 execution for confirmed maze plans."""

import json
import math
import subprocess
from contextlib import contextmanager
from threading import Event, Lock, Thread
from time import monotonic, sleep

from action_msgs.srv import CancelGoal
from control_msgs.msg import DynamicJointState, JointTrajectoryControllerState
from controller_manager_msgs.srv import ListControllers, SwitchController
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Contacts
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from me332_interaction import standard_maze as maze
from me332_interaction.maze_semantics import check_cargo, check_start, compile_plan, pickup_dock
from me332_interaction.standard_maze import safe_transport_route
from me332_interfaces.action import Rotate
from me332_nav.controller import Pose, WaypointFollower
from me332_go2.stairs import Point, Quaternion
from me332_nav.cargo_safety import CargoSafety
from me332_nav.hybrid_control import VerifiedHybridSwitch
from me332_nav.joint_handoff_client import JointHandoffClient
from me332_nav.rotation import (RelativeRotation, position_hold_velocity,
                                ROTATION_POSITION_TOLERANCE_M, ROTATION_MAX_POSITION_DRIFT_M,
                                ROTATION_SWING_HEIGHT_M)
from me332_project.standard_maze_demo import (
    STANDARD_APPROACH_TOLERANCE, STANDARD_DEPARTURE_TOLERANCE, STANDARD_LANDING_SETTLE,
    RouteClock, route_command, slew_route_command, stair_alignment, standard_crossing,
)

SCENE_OBJECT_MODELS = frozenset(model for model, _shape, _point in maze.OBJECTS.values())


class HybridControl:
    """Synchronous adapter for the shared, guarded hybrid switch."""

    def __init__(self, node):
        self.node = node
        self.switch = node.create_client(SwitchController, "/controller_manager/switch_controller")
        self.list = node.create_client(ListControllers, "/controller_manager/list_controllers")
        self.mode = node.create_publisher(
            String, "/me332/hybrid/controller_mode",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.current = None
        self.switcher = VerifiedHybridSwitch(
            self.switch, self.list,
            zero=node.stop_motion,
            mode=lambda value: self.mode.publish(String(data=value)),
            guard=node.validate_pending_handoff,
            handoff=JointHandoffClient(node), settle_clock=lambda: node.sim_time,
        )

    def set(self, target):
        self.switcher.start(target)
        # Initial CHAMP activation is owned by the launch bootstrap. It may
        # take longer than a normal controller handoff, so keep polling while
        # that bootstrap is loading the first gait.
        deadline = self.switcher.startup_deadline + 5.
        while not self.switcher.poll():
            if monotonic() >= deadline:
                self.switcher.zero()
                self.switcher.mode('transition')
                raise RuntimeError('hybrid controller switch exceeded its wall-clock deadline')
            sleep(.025)
        self.current = target
        self.node.get_logger().info(f"hybrid controller active: {target} {sorted(self.switcher.active)}")


class Robot(Node):
    def __init__(self, output, *, control_arbiter=False, hybrid_control=False):
        self.output = output
        super().__init__('qwen_standard_maze_console', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.pose = None
        self.stair_odom = None
        self.pose_at = 0.
        self.sim_time = None
        self.sim_time_at_wall = 0.
        self.previous_sim_time = None
        self.hybrid_control = hybrid_control
        self.gait = 'idle' if hybrid_control else 'waiting'
        self.generation = 0
        self.held = 'unknown'
        self.cargo = None
        self.placement_release_in_progress = False
        self.manipulation_target = None
        self.active_crossing = None
        self.crossing_expected_cargo = None
        self.active_stair_course = None
        self.cargo_safety = CargoSafety(self.stair_terrain_height)
        self.observation_at = 0.
        self.objects = {}
        self.object_baselines = {}
        self.object_motion_events = []
        self.object_motion_alert = None
        self.object_motion_log = self.output / 'object_motion.jsonl'
        self.contact_events = []
        self.contact_alert = None
        self.contact_log = self.output / 'contact_events.jsonl'
        self.cancel = Event()
        self.lock = Lock()
        self.busy = False
        self.use_control_arbiter = control_arbiter
        self.control_owned = False
        self.control_release_future = None
        self.state = dict(phase='idle', message='等待仿真反馈', step=0, total=0)
        velocity_topic = '/me332/control/semantic_cmd_vel' if control_arbiter else '/cmd_vel'
        self.velocity = self.create_publisher(Twist, velocity_topic, 1)
        self.hybrid = HybridControl(self) if hybrid_control else None
        if control_arbiter:
            self.control_services = {
                name: self.create_client(Trigger, path) for name, path in {
                    'claim': '/me332/control/semantic/claim',
                    'release': '/me332/control/semantic/release',
                    'stop': '/me332/control/stop',
                    'reset': '/me332/control/reset_claim',
                }.items()
            }
            self.create_subscription(Empty, '/me332/control/emergency_stop', self.on_control_stop, 1)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Contacts, '/me332/world_contacts', self.on_contacts, 10)
        self.create_subscription(JointState, '/joint_states', self.on_stair_joints,
                                 qos_profile_sensor_data)
        self.create_subscription(DynamicJointState, '/dynamic_joint_states', self.on_stair_loads,
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/me332/stair_gait_status', self.on_gait,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String, '/me332/arm/observations', self.on_objects, 10)
        self.create_subscription(
            JointTrajectoryControllerState, '/arm_controller/controller_state',
            lambda message: self.cargo_safety.receive_controller('arm_controller', message), 10)
        self.create_subscription(
            JointTrajectoryControllerState, '/gripper_controller/controller_state',
            lambda message: self.cargo_safety.receive_controller('gripper_controller', message), 10)
        self.params = AsyncParameterClient(self, '/me332_arm')
        self.champ_params = (AsyncParameterClient(self, '/quadruped_controller_node')
                             if hybrid_control else None)
        self.arm_services = {name: self.create_client(Trigger, '/me332/' + name)
                         for name in ('arm_ready', 'pick', 'place', 'carry_stow')}
        self.cancellers = [self.create_client(CancelGoal, f'/{name}/follow_joint_trajectory/_action/cancel_goal')
                           for name in ('arm_controller', 'gripper_controller')]

        self.rotation_server = ActionServer(
            self, Rotate, '/me332/rotate', execute_callback=self.execute_rotation,
            goal_callback=self.accept_rotation, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())

    def destroy_node(self):
        self.rotation_server.destroy()
        return super().destroy_node()

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        if (not all(math.isfinite(value) for value in (p.x, p.y, p.z))
                or not .95 < math.hypot(q.x, q.y, q.z, q.w) < 1.05):
            self.pose = None
            return
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        tilt = math.acos(min(1., max(-1., 1-2*(q.x*q.x+q.y*q.y))))
        self.pose = (p.x, p.y, p.z, tilt, yaw)
        self.pose_at = monotonic()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1.e-9
        if math.isfinite(stamp):
            norm = math.hypot(q.x, q.y, q.z, q.w)
            self.stair_odom = (
                stamp, Point(p.x, p.y, p.z),
                Quaternion(q.x / norm, q.y / norm, q.z / norm, q.w / norm),
                math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                           msg.twist.twist.linear.z),
                math.hypot(msg.twist.twist.angular.x, msg.twist.twist.angular.y,
                           msg.twist.twist.angular.z),
            )
            old_sim_time = self.sim_time
            self.previous_sim_time = old_sim_time
            self.sim_time = stamp
            # Keep this wall-clock marker tied to forward simulation progress.
            # A repeated odometry stamp must still trip the frozen guard.
            if old_sim_time is None or stamp > old_sim_time + 1.e-6:
                self.sim_time_at_wall = self.pose_at

    def on_gait(self, msg):
        self.gait = msg.data

    @staticmethod
    def _contact_model(name):
        """Extract a Gazebo model name from a collision or link name."""
        if not isinstance(name, str):
            return ''
        model = name.split('::', 1)[0]
        if model in SCENE_OBJECT_MODELS or model.startswith('me332_go2'):
            return model
        for known in (*SCENE_OBJECT_MODELS, 'me332_go2'):
            if known in name:
                return known
        return ''

    def on_contacts(self, msg):
        """Record contacts involving the robot or an unselected scene object."""
        for contact in getattr(msg, 'contacts', ()):
            first = self._contact_model(getattr(contact.collision1, 'name', ''))
            second = self._contact_model(getattr(contact.collision2, 'name', ''))
            if not first or not second or first == second:
                continue
            objects = {name for name in (first, second) if name in SCENE_OBJECT_MODELS}
            selected = {self.cargo, self.held}
            # A target is expected to touch the robot only while its arm is
            # handling that target.  Keep target-target collisions guarded.
            if 'me332_go2' in (first, second):
                selected.add(self.manipulation_target)
            unselected = sorted(objects - selected)
            if not unselected:
                continue
            event = {
                'sim_time': self.sim_time,
                'models': [first, second],
                'collision_names': [getattr(contact.collision1, 'name', ''),
                                    getattr(contact.collision2, 'name', '')],
                'unselected_objects': unselected,
                'wall_time': monotonic(),
                'contact_suspected': True,
            }
            if contact.positions:
                point = contact.positions[0]
                event['contact_xy'] = [round(point.x, 4), round(point.y, 4)]
            self.contact_events.append(event)
            self.contact_alert = event
            with self.contact_log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            self.get_logger().error(
                f"Contact involving unselected object(s) {','.join(unselected)}; stopping")
            return

    def on_stair_joints(self, msg):
        if self.active_crossing is not None:
            self.active_crossing.receive_joints(msg)

    def on_stair_loads(self, msg):
        if self.active_crossing is not None:
            self.active_crossing.receive_loads(msg)

    def stair_terrain_height(self, x, y):
        course = self.active_stair_course
        if course is None or abs(y - (course.origin[1] + course.direction*course.lane)) > course.lane_limit + .20:
            return 0.0
        progress = course.direction * (x - course.origin[0])
        return max((surface.height for surface in course.surfaces
                    if surface.left <= progress <= surface.right), default=0.0)

    def guard_stair_cargo(self):
        expected = self.crossing_expected_cargo
        if expected is None:
            return
        problem = self.cargo_safety.problem(expected, half_height=.045)
        if problem:
            raise RuntimeError(f'携带物越阶安全检查失败：{problem}')

    def validate_pending_handoff(self):
        self.guard()
        crossing = self.active_crossing
        target = self.hybrid.switcher.target if self.hybrid is not None else None
        if crossing is None or target is None:
            return
        self.guard_stair_cargo()
        if self.stair_odom is None:
            raise RuntimeError('controller handoff is missing current odometry')
        seconds, body, orientation, speed, angular = self.stair_odom
        if abs(seconds - self.sim_time) > .001:
            raise RuntimeError('odometry changed time base during controller handoff')
        return crossing.validate_handoff(target, seconds, body, orientation, speed, angular,
                                  self.gait == 'idle')

    def cross_stairs(self, course_name):
        if self.hybrid is None:
            raise RuntimeError('shared stair crossing requires hybrid controller ownership')
        crossing = standard_crossing(course_name)
        self.active_stair_course = crossing.course
        self.active_crossing = crossing
        self.crossing_expected_cargo = self.cargo
        started = self._navigation_time()
        last_progress = started
        last_xy = self.pose[:2]
        switch_target = None
        landed_at = None
        clock, last = RouteClock(monotonic()), Twist()
        try:
            while True:
                self.guard()
                self.guard_stair_cargo()
                if self.stair_odom is None:
                    raise RuntimeError('stair crossing is waiting for measured odometry')
                seconds, body, orientation, speed, angular = self.stair_odom
                if seconds - started > 180.:
                    raise RuntimeError(f'stair crossing timed out during {crossing.traversal.phase}')
                if math.dist(self.pose[:2], last_xy) >= .025:
                    last_xy, last_progress = self.pose[:2], seconds
                elif seconds - last_progress > 12.:
                    raise RuntimeError(f'stair crossing stopped progressing during {crossing.traversal.phase}')
                if landed_at is not None:
                    self.stop_motion()
                    if seconds - landed_at > STANDARD_LANDING_SETTLE and body.z > .21:
                        return
                    sleep(.025)
                    continue
                if not self._motion_sample(clock, seconds, last, crossing):
                    continue
                decision = crossing.update(seconds, body, orientation, speed, angular,
                                           self.gait == 'idle')
                if decision.switch:
                    last = Twist()
                    self.stop_motion()
                    switch_target = decision.switch
                    self.hybrid.set(decision.switch)
                    crossing.switched(decision.switch)
                    switch_target = None
                    continue
                if decision.done:
                    self.stop_motion()
                    landed_at = seconds
                    continue
                last = Twist()
                last.linear.x = decision.linear
                last.linear.y = decision.lateral
                last.angular.z = decision.angular
                self.drive(last)
                sleep(.005)
        except Exception as error:
            self.stop_motion()
            report = crossing.fail(error)
            detail = (
                f"{report['reason']} | confirmed_phase_mode={report['controller']}"
                f" | switch_target={switch_target or 'none'} | actual_controller_state=unknown"
                f" | location={report['location']}"
            )
            snapshot = getattr(getattr(self.hybrid, 'switcher', None),
                               'last_failure_snapshot', None)
            if snapshot is not None:
                detail += (" | last_confirmed_controller_readback="
                           f"{json.dumps(snapshot, sort_keys=True)}")
            raise RuntimeError(detail) from error
        finally:
            self.stop_motion()
            self.active_crossing = None
            self.active_stair_course = None
            self.crossing_expected_cargo = None

    def on_objects(self, msg):
        self.cargo_safety.receive_observations(msg)
        parts = msg.data.split()
        if parts and (len(parts)-1) % 8 == 0:
            try:
                objects = {parts[i]: tuple(map(float, parts[i+1:i+8])) for i in range(1, len(parts), 8)}
            except ValueError:
                return
            self.objects, self.held = objects, parts[0]
            self._check_object_motion()
            self.observation_at = monotonic()

    def set_state(self, **data):
        self.state = {**self.state, **data}
        with (self.output/'events.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(wall_time=monotonic(), **self.state), ensure_ascii=False)+'\n')

    def status(self):
        return dict(**self.state, busy=self.busy, pose=self.pose, gait=self.gait,
                    held=self.held, odom_age=monotonic()-self.pose_at,
                    sim_time=self.sim_time, objects=list(self.objects),
                    object_motion_events=list(self.object_motion_events),
                    contact_events=list(self.contact_events))

    def reset_scene_feedback(self):
        """Forget latched scene alerts and simulation time after an explicit reset."""
        self.manipulation_target = None
        self.sim_time = None
        self.previous_sim_time = None
        self.sim_time_at_wall = 0.
        self.object_baselines = {}
        self.object_motion_alert = None
        self.contact_alert = None

    def _check_object_motion(self):
        """Stop when an unselected scene object moves as if it was contacted."""
        if not self.object_baselines:
            return
        selected = {self.cargo, self.held, self.manipulation_target}
        for model, baseline in self.object_baselines.items():
            if model in selected or model not in self.objects:
                continue
            current = self.objects[model]
            try:
                displacement = math.hypot(current[0] - baseline[0], current[1] - baseline[1])
            except (IndexError, TypeError):
                continue
            if displacement <= .06:
                continue
            event = {
                'model': model,
                'displacement_m': round(displacement, 4),
                'baseline_xy': [baseline[0], baseline[1]],
                'current_xy': [current[0], current[1]],
                'wall_time': monotonic(),
            }
            if self.pose is not None:
                event['robot_xy'] = [self.pose[0], self.pose[1]]
                event['robot_object_distance_m'] = round(
                    math.hypot(self.pose[0] - current[0], self.pose[1] - current[1]), 4)
            event['contact_suspected'] = True
            self.object_motion_events.append(event)
            self.object_motion_alert = event
            with self.object_motion_log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            self.get_logger().error(
                f"Unselected object {model} moved {displacement:.3f} m; stopping before contact continues")
            return

    def guard(self):
        if self.cancel.is_set():
            raise RuntimeError('用户停止了本次执行')
        if (self.pose is None or not all(map(math.isfinite, self.pose))
                or monotonic()-self.pose_at > 1.5):
            raise RuntimeError('仿真里程计丢失或暂停，已停车')
        # Odometry is the authoritative source during a live run. Small local
        # action tests and replay tools may provide a clock without publishing
        # odometry, so accept a positive ROS clock in that mode and keep the
        # same monotonic-progress checks.
        clock_now = self.get_clock().now().nanoseconds / 1.e9
        if (self.stair_odom is None and math.isfinite(clock_now)
                and clock_now > 0. and
                (self.sim_time is None or clock_now > self.sim_time + 1.e-6)):
            self.previous_sim_time = self.sim_time
            self.sim_time = clock_now
            self.sim_time_at_wall = monotonic()
        if self.sim_time is None or not math.isfinite(self.sim_time):
            raise RuntimeError('仿真时钟反馈缺失，已停车')
        if (self.previous_sim_time is not None and
                self.sim_time + .05 < self.previous_sim_time):
            raise RuntimeError('仿真时钟倒退，已停车')
        if self.sim_time_at_wall and monotonic() - self.sim_time_at_wall > 5.:
            raise RuntimeError('仿真时钟冻结或里程计时间未推进，已停车')
        if self.pose[2] < .18 or self.pose[3] > .65 or self.gait.startswith('blocked:'):
            raise RuntimeError('机器人姿态或步态异常，已停车，请复位场景')
        observation_age = monotonic()-self.observation_at
        if self.placement_release_in_progress and self.held == 'empty':
            # The arm publishes the confirmed release before it finishes
            # retracting and verifying the deposited object. Keep requiring a
            # fresh observation while allowing that one expected transition.
            if type(observation_age) not in (int, float) or not 0 <= observation_age <= 2:
                raise RuntimeError('机械臂反馈丢失或过期，已停止任务')
        else:
            check_cargo(self.cargo, self.held, observation_age)
        self._check_object_motion()
        if self.object_motion_alert is not None:
            event = self.object_motion_alert
            raise RuntimeError(
                f"未选目标 {event['model']} 发生 {event['displacement_m']:.3f} m 位移，疑似接触，已停车等待重新规划")
        if self.contact_alert is not None:
            event = self.contact_alert
            raise RuntimeError(
                f"检测到未选物体接触（{'、'.join(event['unselected_objects'])}），已停车等待重新规划")

    def drive(self, twist):
        with self.lock:
            if self.cancel.is_set():
                raise RuntimeError('用户停止了本次执行')
            self.velocity.publish(twist)

    def stop_motion(self):
        if self.context.ok():
            self.velocity.publish(Twist())

    def on_control_stop(self, _message):
        with self.lock:
            self.cancel.set()
            self.manipulation_target = None
            self.generation += 1
            # The arbiter drops ownership before broadcasting this event. A release
            # request here would be rejected and could race with the stop response.
            self.control_owned = False
            self.stop_motion()

    def trigger_control_stop(self):
        if not self.use_control_arbiter:
            self.cancel.set()
            self.stop_motion()
            return
        client = self.control_services['stop']
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError('底盘控制仲裁器不可用，紧急停止未确认')
        result = self.wait(client.call_async(Trigger.Request()), 5, guard=False)
        if not result.success:
            raise RuntimeError(result.message or '紧急停止未确认')
        self.cancel.set()
        self.stop_motion()
        self.control_owned = False

    def acquire_control(self, *, reset=False):
        if not self.use_control_arbiter:
            return
        if self.control_release_future is not None and not self.control_release_future.done():
            raise ValueError('上一任务正在释放底盘控制权，请稍后再试')
        client = self.control_services['reset' if reset else 'claim']
        if not client.wait_for_service(timeout_sec=3.):
            raise ValueError('底盘控制仲裁服务不可用')
        future = client.call_async(Trigger.Request())
        try:
            result = self.wait(future, 5, guard=False)
        except Exception as error:
            # A delayed grant must never retain ownership after its caller has failed.
            self.control_release_future = future

            def release_late(done):
                try:
                    if done.result().success:
                        self.control_release_future = self.control_services['release'].call_async(Trigger.Request())
                except Exception as late_error:
                    self.get_logger().warning(f'Control claim failed: {late_error}')

            future.add_done_callback(release_late)
            raise ValueError(str(error)) from error
        if not result.success:
            raise ValueError(result.message)
        self.control_owned = True
        if self.cancel.is_set() and not reset:
            self.release_control()
            raise ValueError('仿真已停止，请先复位')

    def release_control(self):
        if not self.use_control_arbiter or not self.control_owned:
            return
        self.stop_motion()
        self.control_release_future = self.control_services['release'].call_async(Trigger.Request())
        try:
            result = self.wait(self.control_release_future, 5, guard=False)
            if not result.success:
                raise RuntimeError(result.message or '底盘控制权释放失败')
            self.control_owned = False
        except Exception as error:
            self.cancel.set()
            stop_error = None
            try:
                # Ownership is uncertain after a failed release. Latch the arbiter
                # stop so an unacknowledged lease cannot continue driving the base.
                self.trigger_control_stop()
            except Exception as emergency_error:
                stop_error = emergency_error
            message = f'底盘控制权释放未确认：{error}'
            if stop_error is None:
                message += '，已锁存紧急停止，请复位场景'
            else:
                message += f'，紧急停止也未确认：{stop_error}'
            self.set_state(phase='failed', message=message)
            raise RuntimeError(message) from error

    def stop(self, report=True):
        with self.lock:
            self.cancel.set()
            self.manipulation_target = None
            self.generation += 1
            self.stop_motion()
        stop_error = None
        try:
            self.trigger_control_stop()
        except RuntimeError as error:
            stop_error = error
        for client in self.cancellers:
            if self.context.ok() and client.service_is_ready():
                client.call_async(CancelGoal.Request())
        try:
            result = subprocess.run(['gz','service','-s','/world/standard_maze/control',
                                     '--reqtype','gz.msgs.WorldControl','--reptype','gz.msgs.Boolean',
                                     '--timeout','2000','--req','pause: true'],
                                    capture_output=True, text=True, timeout=5)
            if result.returncode or (result.stdout and 'data: true' not in result.stdout):
                raise RuntimeError('已发送停车指令，但未确认仿真暂停，请检查 Gazebo')
        except (OSError, subprocess.TimeoutExpired) as error:
            self.set_state(phase='failed', message='已发送停车指令，但仿真暂停请求超时或失败')
            raise RuntimeError(self.state['message']) from error
        except RuntimeError as error:
            self.set_state(phase='failed', message=str(error))
            raise
        if report:
            message = '已停止并暂停仿真，下次任务前请复位'
            if stop_error is not None:
                message += f'。紧急停止确认失败：{stop_error}'
            self.set_state(phase='stopped', message=message)

    def wait(self, future, timeout, guard=True):
        until = monotonic()+timeout
        while not future.done():
            if guard:
                self.guard()
            if monotonic() > until:
                raise RuntimeError('等待仿真服务超时')
            sleep(.05)
        return future.result()

    def service(self, name):
        client = self.arm_services[name]
        if not client.wait_for_service(timeout_sec=3.):
            raise RuntimeError('仿真机械臂服务不可用')
        result = self.wait(client.call_async(Trigger.Request()), 100)
        if not result.success:
            raise RuntimeError(result.message)

    @contextmanager
    def manipulation(self, model):
        """Permit the current arm target to touch the robot for this action."""
        with self.lock:
            if self.cancel.is_set():
                raise RuntimeError('用户停止了本次执行')
            self.manipulation_target = model
        try:
            yield
        finally:
            with self.lock:
                self.manipulation_target = None
                # The handled object's old position is no longer a valid
                # navigation baseline. Preserve all other object baselines.
                self.object_baselines.pop(model, None)

    def _navigation_sim_budget(self, path):
        distance = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        # This is a simulation-time allowance.  Wall time is used only for
        # stale feedback and a frozen simulator check in guard().
        return 120. + distance * 30.

    def _navigation_time(self):
        """Use Gazebo time in a live run, with a monotonic fallback for tools."""
        return self.sim_time if self.sim_time is not None else monotonic()

    def _verify_dock(self, target, final_yaw, position_tolerance=.05, yaw_tolerance=.075):
        if self.pose is None:
            return False
        x, y, _, _, yaw = self.pose
        return (math.dist((x, y), target) <= position_tolerance and
                abs(math.atan2(math.sin(yaw-final_yaw), math.cos(yaw-final_yaw))) <= yaw_tolerance)

    def _validate_scene_object_observations(self):
        missing = SCENE_OBJECT_MODELS - self.objects.keys()
        if missing:
            raise RuntimeError(
                f"场景物体观测不完整，缺少{'、'.join(sorted(missing))}，已停止任务")

    def _begin_object_monitor(self):
        self._validate_scene_object_observations()
        self.object_baselines = {
            name: (float(pose[0]), float(pose[1]))
            for name, pose in self.objects.items()
            if name in SCENE_OBJECT_MODELS and len(pose) >= 2
        }
        baseline = {
            'wall_time': monotonic(),
            'held': self.cargo or self.held,
            'objects': {name: [xy[0], xy[1]] for name, xy in self.object_baselines.items()},
        }
        with (self.output / 'object_motion_baselines.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(baseline, ensure_ascii=False) + '\n')

    def _motion_sample(self, clock, stamp, last, crossing=None):
        """Advance once per odometry sample, allowing delayed foot loads at a stop."""
        now = monotonic()
        expired = clock.expired(now, stamp)
        if expired:
            raise RuntimeError(expired)
        if clock.take_sample(crossing):
            return True
        if clock.refresh_due(now):
            self.drive(last)
        sleep(.005)
        return False

    def follow_route(self, points, *, stair_heading=None):
        """Run the standard CHAMP cruise and turn before docking or a stair approach."""
        self._validate_scene_object_observations()
        clock = RouteClock(monotonic())
        last = Twist()
        previous = None
        index = 0
        tolerance = (STANDARD_APPROACH_TOLERANCE if stair_heading is not None
                     else STANDARD_DEPARTURE_TOLERANCE)
        try:
            while True:
                self.guard()
                stamp = self._navigation_time()
                if not self._motion_sample(clock, stamp, last):
                    continue
                x, y, _, _, yaw = self.pose
                if index < len(points):
                    target = route_command(x, y, *points[index], yaw, tolerance)
                    if target is None:
                        index += 1
                        last = Twist()
                        self.stop_motion()
                        previous = stamp
                        if index == len(points) and stair_heading is None:
                            return
                        sleep(.005)
                        continue
                    linear, _, angular = target
                else:
                    linear, angular = 0., stair_alignment(yaw, stair_heading)
                    if not angular:
                        return
                elapsed = .034 if previous is None else stamp - previous
                twist = Twist()
                twist.linear.x, twist.angular.z = slew_route_command(
                    last.linear.x, last.angular.z, linear, angular, elapsed)
                last = twist
                previous = stamp
                self.drive(last)
                sleep(.005)
        finally:
            self.stop_motion()

    def move(self, points, final_yaw, precise=False):
        points = [tuple(point) for point in points]
        if not points:
            raise ValueError('导航至少需要一个目标点')
        self._validate_scene_object_observations()
        # A loaded CHAMP stop can shift the heading twice in the same
        # direction. Use the settled feedback for bounded local corrections.
        last_error = correction = 0.
        for attempt in range(4):
            # A stopped dock correction starts at the destination, so earlier
            # route points would send the robot backwards through obstacles.
            active_points = points if attempt == 0 else [points[-1]]
            # On retry, leave room for drift while CHAMP finishes braking.
            # Keep the normal approach and the final acceptance limits intact.
            tight_dock = precise or attempt > 0
            heading_limit = .03 if correction else (.045 if tight_dock else .075)
            follower = WaypointFollower(active_points, final_yaw+correction, max_linear=.16, max_angular=.35,
                                        corner_tolerance=.02 if precise else .10,
                                        dock_tolerance=.02 if tight_dock else .05,
                                        dock_yaw_tolerance=heading_limit,
                                        max_lateral=.10,
                                        maintain_heading=precise and bool(self.cargo))
            path = [(self.pose[0], self.pose[1]), *active_points]
            sim_start = self._navigation_time()
            sim_budget = self._navigation_sim_budget(path)
            last_progress_xy = self.pose[:2]
            last_progress_sim = sim_start
            last_progress_wall = monotonic()
            last_follower_index = follower.index
            try:
                while True:
                    self.guard()
                    x, y, _, _, yaw = self.pose
                    command = follower.step(Pose(x, y, yaw))
                    if command.done:
                        break
                    if (math.dist((x, y), last_progress_xy) >= .03 or
                            follower.index != last_follower_index):
                        last_progress_xy = (x, y)
                        last_progress_sim = self._navigation_time()
                        last_progress_wall = monotonic()
                        last_follower_index = follower.index
                    sim_now = self._navigation_time()
                    # The simulator may spend a long wall-clock interval
                    # before a route starts moving. Let the route's measured
                    # simulation budget expire first. Live runs still stop
                    # earlier through the stale-odometry guard.
                    if (monotonic() - last_progress_wall > sim_budget + 30.
                            and sim_now - last_progress_sim > 8.):
                        raise RuntimeError('导航到达超时，已停车（导航长时间没有推进）')
                    twist = Twist()
                    twist.linear.x, twist.linear.y, twist.angular.z = command.linear, command.lateral, command.angular
                    self.drive(twist)
                    if sim_now - sim_start > sim_budget:
                        raise RuntimeError('导航仿真时间超时，已停车（导航长时间没有推进）')
                    sleep(.05)
            finally:
                self.stop_motion()
            self.settle()
            if self._verify_dock(points[-1], final_yaw):
                return
            distance = math.dist(self.pose[:2], points[-1])
            error = math.remainder(final_yaw-self.pose[4], math.tau)
            if attempt == 3 or (attempt > 0 and (distance > .10 or abs(error) > .20)):
                raise RuntimeError(f'导航停稳后位置或朝向仍超出误差范围，已停车'
                                   f'（位置 {distance:.3f} m，朝向 {error:.3f} rad）')
            # Only compensate a repeated bias. Even the requested heading
            # plus the tighter follower tolerance stays inside .075 rad.
            correction = (math.copysign(.035, error)
                          if abs(error) > .075 and error*last_error > 0. else 0.)
            last_error = error
            self.get_logger().warning(f'停车偏差 {distance:.3f} m / {error:.3f} rad，'
                                      f'执行第 {attempt+1} 次微调')

    def settle(self, observe=None):
        # CHAMP decelerates in simulation time. Rendering can make eight
        # wall seconds expire just as the first idle sample arrives.
        start, ready = self._navigation_time(), None
        deadline = monotonic() + 120.
        while self._navigation_time() - start < 8. and monotonic() < deadline:
            self.guard()
            self.stop_motion()
            if observe is not None:
                observe()
            if self.gait == 'idle':
                ready = ready or monotonic()
                if monotonic()-ready > .5:
                    return
            else:
                ready = None
            sleep(.05)
        raise RuntimeError('机器人未能在到达后站稳')

    def reserve(self, *, at_start=True, generation=None):
        """Claim the only velocity publisher for an entire plan or standalone action."""
        with self.lock:
            if self.busy:
                raise ValueError('上一任务尚未结束')
            if self.cancel.is_set():
                raise ValueError('仿真已停止，请先复位')
            if generation is not None and generation != self.generation:
                raise ValueError('场景或任务已改变，请重新解析')
            pose = self.pose
            now = monotonic()
            if pose is None or now - self.observation_at > 2:
                raise ValueError('等待仿真里程计和机械臂反馈')
            if at_start:
                check_start(pose, self.held, self.gait, now - self.pose_at)
            elif (now - self.pose_at > 2 or self.gait != 'idle' or pose[2] < .23
                  or abs(pose[3]) > .4):
                raise ValueError('机器人尚未站稳，等待新鲜里程计反馈')
            self.generation += 1
            self.manipulation_target = None
            self.cargo = None if at_start or self.held == 'empty' else self.held
            self.busy = True
        try:
            self.acquire_control()
            if self.hybrid is not None:
                self.hybrid.set('champ')
        except Exception:
            with self.lock:
                self.busy = False
            raise

    def accept_rotation(self, request):
        try:
            RelativeRotation(request.direction, request.degrees, 0.)
            self.reserve(at_start=False)
        except ValueError as error:
            self.get_logger().warning(str(error))
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute_rotation(self, goal):
        request = goal.request
        result = Rotate.Result()
        try:
            self.set_state(phase='running', message='正在原地旋转', step=1, total=1, rotation=None)
            self.rotate(request.direction, request.degrees, goal)
            result.success = True
            result.message = '已站稳并确认旋转角度'
        except Exception as error:
            result.message = str(error)
        finally:
            try:
                self.stop_motion()
            except Exception as error:
                result.success = False
                result.message = f'发送零速度失败：{error}'
            release_error = None
            try:
                self.release_control()
            except Exception as error:
                release_error = error
                result.success = False
                result.message = str(error)
            rotation = self.state.get('rotation')
            result.actual_degrees = rotation['actual_degrees'] if rotation else 0.
            if release_error is not None:
                phase = 'failed'
                goal.abort()
            elif goal.is_cancel_requested:
                phase = 'canceled'
                result.success, result.message = False, '旋转已取消，已发送零速度'
                goal.canceled()
            elif result.success:
                phase = 'completed'
                goal.succeed()
            else:
                phase = 'failed'
                goal.abort()
            try:
                if not self.cancel.is_set() or release_error is not None:
                    self.set_state(phase=phase, message=result.message)
            finally:
                with self.lock:
                    self.busy = False
        return result

    def champ_swing_height(self, value=None, *, guard=True):
        client = self.champ_params
        if client is None or not client.wait_for_services(timeout_sec=3.):
            raise RuntimeError('CHAMP步态参数服务不可用')
        if value is not None:
            if not math.isfinite(value) or not 0. < value <= .10:
                raise ValueError('CHAMP摆腿高度无效')
            result = self.wait(client.set_parameters([
                Parameter('gait.swing_height', value=float(value))]), 5., guard=guard)
            if len(result.results) != 1 or not result.results[0].successful:
                raise RuntimeError('CHAMP摆腿高度修改失败')
        result = self.wait(client.get_parameters(['gait.swing_height']), 5., guard=guard)
        if len(result.values) != 1 or result.values[0].type != Parameter.Type.DOUBLE.value:
            raise RuntimeError('CHAMP摆腿高度回读类型无效')
        observed = result.values[0].double_value
        if not math.isfinite(observed) or not 0. < observed <= .10:
            raise RuntimeError('CHAMP摆腿高度回读无效')
        if value is not None and not math.isclose(observed, value, abs_tol=1.e-9):
            raise RuntimeError('CHAMP摆腿高度未通过回读确认')
        return observed

    def rotate(self, direction, degrees, goal=None):
        if not self.hybrid_control:
            return self._rotate(direction, degrees, goal)
        self.guard()
        original = self.champ_swing_height()
        self.stop_motion()
        profile_restored = False

        def profile(restored):
            nonlocal profile_restored
            selected = self.champ_swing_height(original if restored else ROTATION_SWING_HEIGHT_M)
            profile_restored = restored
            self.set_state(rotation_profile=dict(original_swing_height_m=original,
                                                 selected_swing_height_m=ROTATION_SWING_HEIGHT_M,
                                                 restored_swing_height_m=selected if restored else None,
                                                 restored=restored))

        try:
            profile(False)
            return self._rotate(direction, degrees, goal, profile=profile)
        finally:
            self.stop_motion()
            restored = self.champ_swing_height(None if profile_restored else original, guard=False)
            if not math.isclose(restored, original, abs_tol=1.e-9):
                raise RuntimeError('CHAMP正常步态恢复回读不一致')
            self.set_state(rotation_profile=dict(original_swing_height_m=original,
                                                 selected_swing_height_m=ROTATION_SWING_HEIGHT_M,
                                                 restored_swing_height_m=restored,
                                                 restored=True))

    def _rotate(self, direction, degrees, goal=None, *, profile=None):
        self.guard()
        pose = self.pose
        controller = RelativeRotation(direction, degrees, pose[4])
        anchor = pose[:2]
        # Leave one centimetre for the asynchronous final odometry sample.
        position_target = min(.04, ROTATION_POSITION_TOLERANCE_M)
        clock = self.get_clock()
        start = clock.now().nanoseconds
        duration = 30 + math.radians(degrees) / .06
        reported = -math.inf

        def report(force=False):
            nonlocal reported
            if not force and monotonic() - reported < .2:
                return
            actual = round(controller.turned_degrees, 3)
            drift = math.dist(anchor, self.pose[:2])
            self.set_state(rotation=dict(direction=direction, target_degrees=degrees,
                                         actual_degrees=actual, position_error_m=round(drift, 4),
                                         position_tolerance_m=ROTATION_POSITION_TOLERANCE_M,
                                         safety_drift_limit_m=ROTATION_MAX_POSITION_DRIFT_M))
            if goal is not None:
                goal.publish_feedback(Rotate.Feedback(
                    actual_degrees=actual, remaining_degrees=math.degrees(controller.target) - actual))
            reported = monotonic()

        def observe():
            if goal is not None and goal.is_cancel_requested:
                raise RuntimeError('用户取消了旋转')
            self.guard()
            current = self.pose
            controller.observe(current[4])
            if math.dist(anchor, current[:2]) > ROTATION_MAX_POSITION_DRIFT_M:
                raise RuntimeError('原地旋转位置漂移超过20厘米，已停车')
            if not 0 <= (clock.now().nanoseconds - start) / 1e9 <= duration:
                raise RuntimeError('旋转仿真时间异常或到达超时，已停车')
            report()
            return current[4]

        try:
            while True:
                command = controller.step(observe())
                if command.done:
                    current = self.pose
                    linear, lateral = position_hold_velocity(
                        anchor, current[:2], current[4], gain=3.0, max_speed=.12)
                    if math.dist(anchor, current[:2]) > position_target:
                        twist = Twist()
                        twist.linear.x, twist.linear.y = linear, lateral
                        # A translating trot also changes yaw. Keep the target
                        # heading closed-loop until the anchor is recovered.
                        yaw_error = controller.target - controller.turned
                        if abs(yaw_error) > controller.tolerance:
                            twist.angular.z = math.copysign(
                                min(.35, max(.24, 1.5 * abs(yaw_error))), yaw_error)
                        self.drive(twist)
                        sleep(.05)
                        continue
                    self.stop_motion()
                    self.settle(observe)
                    # Restoring the normal gait can shift the standing pose.
                    # Keep that motion inside the same angle and anchor check.
                    if profile is not None:
                        profile(True)
                        self.settle(observe)
                    if math.dist(anchor, self.pose[:2]) > position_target:
                        if profile is not None:
                            profile(False)
                        continue
                    if controller.settled(observe()):
                        return
                    if profile is not None:
                        profile(False)
                else:
                    linear, lateral = position_hold_velocity(
                        anchor, self.pose[:2], self.pose[4], deadband=.04)
                    twist = Twist()
                    twist.linear.x, twist.linear.y = linear, lateral
                    twist.angular.z = command.angular
                    self.drive(twist)
                sleep(.01 if degrees < 5 else .05)
        finally:
            self.stop_motion()
            report(force=True)

    def execute(self, label, generation=None):
        steps = compile_plan(label)
        self.reserve(generation=generation)
        Thread(target=self.run_plan, args=(steps,), daemon=True).start()

    def run_plan(self, steps):
        position = 'start'
        aligned_for_stairs = False
        try:
            self._begin_object_monitor()
            self.set_state(phase='running', message='开始执行', step=0, total=len(steps), rotation=None)
            for index, step in enumerate(steps, 1):
                self.guard()
                self.set_state(step=index, message=f"执行动作 {index} / {len(steps)}  {step['action']}")
                if step['action'] == 'move':
                    source, destination = maze.POINTS[position], maze.POINTS[step['to']]
                    points = step['waypoints']
                    previous = points[-2] if len(points)>1 else source
                    yaw = math.atan2(destination[1]-previous[1], destination[0]-previous[0])
                    if (self.cargo and position == 'east' and step['to'] == 'turn'):
                        # Do not drive the stowed cargo through the live target row.
                        # The planner either returns a clear centre lane or stops
                        # with a reason that can be shown to the operator.
                        if monotonic() - self.observation_at > 2.:
                            raise RuntimeError('东侧目标观测已过期，无法规划携物路线')
                        points = safe_transport_route(self.pose[:2], destination,
                                                      self.objects, self.cargo)
                        previous = points[-2] if len(points) > 1 else self.pose[:2]
                        yaw = math.atan2(destination[1]-previous[1], destination[0]-previous[0])
                        self.move(points, yaw, precise=True)
                        position = step['to']
                        continue
                    if step['via'] == 'stairs':
                        # From an east-side pickup or a return route, align on
                        # level ground. StairCrossing chooses the actual brake
                        # point from measured feet, leaving the RL run-up clear.
                        if not aligned_for_stairs:
                            self.move([source], yaw)
                        course = 'isolated_west' if position == 'east' else 'isolated_east'
                        self.cross_stairs(course)
                        aligned_for_stairs = False
                        self.move(points, yaw)
                    elif (position == 'start' and step['to'] == 'east' and len(points) > 1
                          and index < len(steps) and steps[index].get('via') == 'stairs'):
                        # The next action continues down this same lane. Turn at
                        # its entrance and leave the entire approach to CHAMP.
                        self.follow_route(points[:-1], stair_heading=yaw)
                        aligned_for_stairs = True
                    elif step['via'] in ('corridor', 'central') and len(points) > 1:
                        self.follow_route(points)
                        self.move([destination], yaw)
                    else:
                        # Keep the narrow paths along the object row at docking
                        # speed and follow every clearance waypoint.
                        self.move(points, yaw)
                    position = step['to']
                elif step['action'] == 'pick':
                    model = step['model']
                    if model not in self.objects:
                        raise RuntimeError('当前仿真没有目标物体的真实观测')
                    x,y,yaw = pickup_dock(step['source'], step['color'],
                                          self.objects if step['source'] == 'east' else None)
                    if step['source'] == 'east':
                        if monotonic() - self.observation_at > 2.:
                            raise RuntimeError('东侧目标观测已过期，无法规划抓取接近路线')
                        points = safe_transport_route(self.pose[:2], (x, y), self.objects,
                                                      object_margin=.075)
                        self.move(points, yaw, precise=True)
                    else:
                        self.move([(x,y)], yaw)
                    params = [Parameter('target_model', value=model),
                              Parameter('target_color', value=step['color']),
                              Parameter('target_half_height', value=.045)]
                    values = self.wait(self.params.set_parameters(params), 5)
                    if not all(item.successful for item in values.results):
                        raise RuntimeError('目标参数设置失败')
                    with self.manipulation(model):
                        self.service('arm_ready')
                        self.service('pick')
                        self.cargo = model
                        self.service('carry_stow')
                    if step['source'] == 'east':
                        if model in maze.CARRY_STAGES:
                            # Validate each stage using the latest observed target positions
                            # and the settled pose from the preceding stage.
                            for target, heading in maze.CARRY_STAGES[model]:
                                if monotonic() - self.observation_at > 2.:
                                    raise RuntimeError('东侧目标观测已过期，无法检查携物路线')
                                maze.check_carry_stage(
                                    (self.pose[0], self.pose[1], self.pose[4]),
                                    target, heading, self.objects, self.cargo)
                                self.move([target], heading, precise=True)
                        else:
                            points = safe_transport_route(self.pose[:2], maze.POINTS[position],
                                                          self.objects, self.cargo, object_margin=.075)
                            self.move(points, math.pi, precise=True)
                    else:
                        self.move([maze.POINTS[position]], -math.pi/2 if position=='start' else math.pi)
                elif step['action'] == 'place':
                    with self.manipulation(self.cargo or self.held):
                        self.placement_release_in_progress = True
                        try:
                            self.service('place')
                        finally:
                            self.placement_release_in_progress = False
                        self.cargo = None
                elif step['action'] == 'rotate':
                    self.rotate(step['direction'], step['degrees'])
                else:
                    raise ValueError('未实现的执行动作')
                self.guard()
            self.set_state(phase='completed', message='动作全部完成，已由仿真反馈确认')
        except Exception as error:
            try:
                self.stop(report=False)
            except RuntimeError as stop_error:
                error = RuntimeError(f'{error}，同时{stop_error}')
            self.set_state(phase='stopped' if self.cancel.is_set() and str(error).startswith('用户') else 'failed',
                           message=str(error))
        finally:
            try:
                self.stop_motion()
            finally:
                try:
                    self.release_control()
                except Exception as error:
                    self.set_state(phase='failed', message=str(error))
                finally:
                    with self.lock:
                        self.manipulation_target = None
                        self.cargo = None
                        self.busy = False


def make_robot(output, *, control_arbiter=False, hybrid_control=False):
    return Robot(output, control_arbiter=control_arbiter, hybrid_control=hybrid_control)
