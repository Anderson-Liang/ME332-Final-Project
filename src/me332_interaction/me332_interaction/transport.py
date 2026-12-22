import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from controller_manager_msgs.srv import ListControllers
from control_msgs.msg import JointTrajectoryControllerState
from rclpy.qos import qos_profile_sensor_data
from me332_arm.kinematics import stow
from me332_nav.cargo_safety import CONTROLLER_JOINTS

from me332_nav.stairs import LANE_Y, SURFACES, WIDTH


COLORS = ('red', 'green', 'blue')
TERMINAL_STATES = frozenset(('succeeded', 'failed'))


def ready_controllers(active):
    required = {'joint_state_broadcaster', 'imu_sensor_broadcaster',
                'joint_group_effort_controller', 'arm_controller', 'gripper_controller'}
    return required.issubset(active) and not ({'stair_leg_controller', 'rl_kp', 'rl_kd'} & set(active))


def recovery_arm_problem(observation, feedback, now):
    if observation is None or now - observation[0] > 2.0:
        return 'Arm sensor observation is missing or stale'
    if observation[1] != 'empty':
        return f'Gripper still holds {observation[1]}'
    goals = {'arm_controller': stow,
             'gripper_controller': (.026, .026)}
    for name, target in goals.items():
        state = feedback.get(name)
        if state is None or now - state[0] > 2.0:
            return f'{name} feedback is missing or stale'
        joints, positions, velocities = state[1:]
        if (len(positions) != len(target) or len(velocities) != len(target)
                or max(abs(actual - expected) for actual, expected in zip(positions, target)) >
                (.22 if name == 'arm_controller' else .006)):
            return f'{name} is outside its safe recovery position'
    return None


class CargoReturn:
    """Guarded CHAMP route around the long stair course."""
    targets = ((6.45, -0.60), (0.80, -0.60), (0.80, 0.80))

    def __init__(self):
        self.index = 0

    def command(self, x, y, yaw):
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            raise ValueError('Non-finite recovery pose')
        if 1.45 < x < 5.88 and y > -0.20:
            raise ValueError('Recovery pose is on the stair course')
        while self.index < len(self.targets):
            tx, ty = self.targets[self.index]
            if math.hypot(tx - x, ty - y) <= .025:
                self.index += 1
                continue
            break
        if self.index == len(self.targets):
            return None
        tx, ty = self.targets[self.index]
        dx, dy = tx - x, ty - y
        forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        lateral = -math.sin(yaw) * dx + math.cos(yaw) * dy
        message = Twist()
        def axis_command(error, minimum, maximum):
            if abs(error) <= .012:
                return 0.
            return math.copysign(min(maximum, max(minimum, .85 * abs(error))), error)
        message.linear.x = axis_command(forward, .14, .16)
        message.linear.y = axis_command(lateral, .10, .10)
        message.angular.z = max(-.22, min(.22, -.9 * yaw))
        return message


def request_identifier(recipe):
    """Return a stable identifier for one request.

    Older command-line and replay tools omitted ``request_id``. Keep those
    callers compatible by assigning an id at the transport boundary, while
    rejecting malformed ids that would make feedback correlation ambiguous.
    """
    request_id = recipe.get('request_id')
    if request_id is None:
        return uuid4().hex
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError('request_id must be a non-empty string')
    return request_id.strip()


def cube_clearance(point):
    x, y, z = point
    surface_z = 0.0
    if abs(y - LANE_Y) <= WIDTH / 2:
        for surface in SURFACES:
            if surface.left <= x < surface.right:
                surface_z = surface.height
                break
    return z - surface_z - 0.025


class TransportMission(Node):
    def __init__(self):
        super().__init__('me332_speech_transport')
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, '/me332/speech_mission_status', latched)
        self.status_detail = self.create_publisher(String, '/me332/speech_mission_detail', latched)
        self.create_subscription(String, '/me332/speech_request', self.request, 10)
        self.create_subscription(String, '/me332/stairs_status', self.stairs, latched)
        self.create_subscription(String, '/me332/stair_gait_status',
                                 lambda message: setattr(self, 'gait_status', message.data), latched)
        self.create_subscription(String, '/me332/arm/observations', self.arm, 10)
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.create_subscription(String, '/me332/hybrid/controller_mode', self.mode, latched)
        for name in CONTROLLER_JOINTS:
            self.create_subscription(
                JointTrajectoryControllerState, f'/{name}/controller_state',
                lambda message, name=name: self.arm_controller(name, message),
                qos_profile_sensor_data,
            )
        names = ('arm_ready', 'carry_stow', 'traverse_steps', 'cancel_steps', 'rearm_steps', 'place',
                 *(f'pick_{color}' for color in COLORS))
        self.operations = {name: self.create_client(Trigger, f'/me332/{name}') for name in names}
        self.stairs_state = ''
        self.gait_status = 'waiting'
        self.cargo_name = None
        self.cargo_reading = None
        self.pending = None
        self.deadline = 0.0
        self.checked = 0
        self.clearance = math.inf
        self.state = ''
        self.request_id = None
        self.results = {}
        self.position = None
        self.return_route = None
        self.return_deadline = 0.0
        self.return_samples = []
        self.last_color = None
        self.controller_mode = ''
        self.result_events = {}
        self.result_directory = Path(os.environ.get('ROS_LOG_DIR', '~/.ros/log')).expanduser() / 'speech_transport_results'
        self.placement_detail = ''
        self.pending_controllers = None
        self.controller_read_at = 0.0
        self.arm_feedback = {}
        self.velocity = self.create_publisher(Twist, '/cmd_vel', 10)
        self.controller_client = self.create_client(ListControllers, '/controller_manager/list_controllers')
        self.change('idle')
        self.create_timer(0.15, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def change(self, state, detail='', previous_request_id=None):
        self.state = state
        self.status.publish(String(data=state))
        self.status_detail.publish(String(data=json.dumps({
            'request_id': self.request_id, 'state': state, 'detail': detail,
            'previous_request_id': previous_request_id,
        }, ensure_ascii=False)))
        if state in TERMINAL_STATES and self.request_id:
            self.results[self.request_id] = {'request_id': self.request_id, 'state': state,
                                             'detail': detail, 'time_utc': time.time()}
        if self.request_id:
            event = {'request_id': self.request_id, 'state': state, 'detail': detail,
                     'time_utc': time.time()}
            events = self.result_events.setdefault(self.request_id, [])
            if not events or (events[-1]['state'], events[-1]['detail']) != (state, detail):
                events.append(event)
            self.save_result(self.request_id)
        if state == 'succeeded':
            self.last_color = self.color
        self.get_logger().info(f'TRANSPORT {state}' + (f' | {detail}' if detail else ''))

    def save_result(self, request_id):
        safe_id = ''.join(ch if ch.isalnum() or ch in '-_' else '_' for ch in request_id)
        try:
            self.result_directory.mkdir(parents=True, exist_ok=True)
            target = self.result_directory / f'{safe_id}.json'
            temporary = target.with_suffix('.json.tmp')
            temporary.write_text(json.dumps({'request_id': request_id,
                                             'events': self.result_events[request_id],
                                             'outcome': self.results.get(request_id)},
                                            ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            temporary.replace(target)
        except OSError as error:
            self.get_logger().error(f'Could not save result for {request_id}: {error}')

    def reset_for_next_request(self):
        """Clear mission-local state so a second voice request can run."""
        previous_request_id = self.request_id
        self.pending = None
        self.cargo_reading = None
        self.checked = 0
        self.clearance = math.inf
        self.request_id = None
        self.color = None
        self.cargo_name = None
        self.deadline = 0.0
        self.next_ready_check = 0.0
        self.state = ''
        self.pending_controllers = None
        self.active_controllers = set()
        self.placement_detail = ''
        self.change('idle', previous_request_id=previous_request_id)
        if previous_request_id:
            self.result_events.setdefault(previous_request_id, []).append({
                'request_id': previous_request_id, 'state': 'idle',
                'detail': 'Return and rearm completed', 'time_utc': time.time(),
            })
            self.save_result(previous_request_id)

    def request(self, message):
        try:
            recipe = json.loads(message.data)
            color = recipe['color']
            if recipe['kind'] != 'transport' or color not in COLORS:
                raise ValueError('Unknown transport intent')
            request_id = request_identifier(recipe)
        except (TypeError, ValueError, KeyError):
            self.get_logger().warning('Ignored malformed speech request')
            return
        if request_id in self.results:
            self.get_logger().warning(f'Ignored duplicate completed request {request_id}')
            return
        if self.state != 'idle':
            self.get_logger().warning(f'Transport is already {self.state}')
            return
        self.request_id = request_id
        self.color = color
        self.cargo_name = f'me332_{color}_cube'
        self.cargo_reading = None
        self.checked = 0
        self.clearance = math.inf
        self.deadline = time.monotonic() + 180
        self.next_ready_check = 0.0
        self.change('waiting', str(recipe.get('transcript', '')))

    def stairs(self, message):
        self.stairs_state = message.data

    def mode(self, message):
        self.controller_mode = message.data

    def arm_controller(self, name, message):
        expected = CONTROLLER_JOINTS[name]
        if tuple(message.joint_names) != expected:
            self.arm_feedback.pop(name, None)
            return
        positions = tuple(message.feedback.positions)
        velocities = tuple(message.feedback.velocities)
        if (len(positions) != len(expected) or len(velocities) != len(expected)
                or not all(map(math.isfinite, (*positions, *velocities)))):
            self.arm_feedback.pop(name, None)
            return
        self.arm_feedback[name] = (time.monotonic(), expected, positions, velocities)

    def arm(self, message):
        words = message.data.split()
        if not words or (len(words) - 1) % 8:
            return
        self.cargo_reading = (time.monotonic(), words[0], None)
        for i in range(1, len(words), 8):
            if words[i] != self.cargo_name:
                continue
            try:
                point = tuple(map(float, words[i + 1:i + 4]))
            except ValueError:
                return
            if all(map(math.isfinite, point)):
                self.cargo_reading = (time.monotonic(), words[0], cube_clearance(point))
            return

    def odom(self, message):
        p = message.pose.pose.position
        q = message.pose.pose.orientation
        self.position = (p.x, p.y, math.atan2(2 * (q.w*q.z + q.x*q.y),
                                             1 - 2 * (q.y*q.y + q.z*q.z)),
                         time.monotonic())

    def start_recovery(self):
        self.return_route = CargoReturn()
        self.return_samples = []
        self.return_deadline = time.monotonic() + 150.
        self.next_ready_check = 0.
        self.change('recovering', 'Placed cargo. Returning around the stair course to the pickup lane.')

    def recovery_tick(self):
        if time.monotonic() > self.return_deadline:
            self.velocity.publish(Twist())
            self.fail('Recovery timed out. Robot remains stopped and cannot accept a new request.')
            return
        if self.position is None or time.monotonic() - self.position[3] > .5:
            self.velocity.publish(Twist())
            return
        now = time.monotonic()
        if (self.pending_controllers is None and self.controller_client.service_is_ready()
                and now >= self.next_ready_check):
            self.pending_controllers = self.controller_client.call_async(ListControllers.Request())
            self.next_ready_check = now + .5
        future = self.pending_controllers
        active = getattr(self, 'active_controllers', None)
        if future is not None and future.done():
            try:
                active = {c.name for c in future.result().controller if c.state == 'active'}
            except Exception as error:
                self.fail(f'Cannot verify controller ownership during recovery: {error}')
                return
            self.pending_controllers = None
            self.active_controllers = active
            self.controller_read_at = now
        # RL reports its own rest state while CHAMP moves. It has no ownership
        # here, and waiting for it to become idle interrupts CHAMP repeatedly.
        if (not ready_controllers(active or set()) or now - self.controller_read_at > .75
                or self.controller_mode != 'champ' or self.stairs_state != 'succeeded'):
            self.velocity.publish(Twist())
            return
        problem = recovery_arm_problem(self.cargo_reading, self.arm_feedback, now)
        if problem is not None:
            self.velocity.publish(Twist())
            if problem.startswith('Gripper still holds'):
                self.fail(f'Recovery stopped because {problem.lower()}')
            return
        x, y, yaw, _ = self.position
        try:
            command = self.return_route.command(x, y, yaw)
        except ValueError as error:
            self.velocity.publish(Twist())
            self.fail(f'Unsafe recovery pose: {error}')
            return
        if command is not None:
            self.velocity.publish(command)
            return
        self.velocity.publish(Twist())
        self.return_samples.append((time.monotonic(), x, y, yaw))
        self.return_samples = [sample for sample in self.return_samples
                               if time.monotonic() - sample[0] <= 1.2]
        if (len(self.return_samples) < 5 or math.hypot(x-.80, y-.80) > .12
                or abs(yaw) > .16 or self.gait_status != 'idle'):
            return
        self.rearm_accepted = False
        self.rearm_retry_at = 0.
        self.call('rearm_steps', 'rearming', timeout=30)

    def rearming_tick(self):
        self.velocity.publish(Twist())
        now = time.monotonic()
        if now > self.deadline:
            self.fail('Deadline while rearming')
            return
        if self.pending is not None:
            if not self.pending.done():
                return
            try:
                response = self.pending.result()
            except Exception as error:
                self.fail(f'Stair rearm request failed: {error}')
                return
            self.pending = None
            if not response.success:
                if 'cannot rearm before a settled CHAMP return' not in response.message:
                    self.fail(f'Stair rearm rejected: {response.message}')
                    return
                self.rearm_retry_at = now + .5
            else:
                self.rearm_accepted = True
            self.next_ready_check = 0.
        if self.position is None or now - self.position[3] > .5:
            return
        if (self.pending_controllers is None and self.controller_client.service_is_ready()
                and now >= self.next_ready_check):
            self.pending_controllers = self.controller_client.call_async(ListControllers.Request())
            self.next_ready_check = now + .5
        future = self.pending_controllers
        if future is not None and future.done():
            try:
                self.active_controllers = {c.name for c in future.result().controller
                                           if c.state == 'active'}
            except Exception as error:
                self.fail(f'Cannot verify controllers after rearming: {error}')
                return
            self.pending_controllers = None
            self.controller_read_at = now
        if (self.controller_mode != 'champ'
                or not ready_controllers(getattr(self, 'active_controllers', set()))
                or now - self.controller_read_at > .75 or self.gait_status != 'idle'):
            return
        problem = recovery_arm_problem(self.cargo_reading, self.arm_feedback, now)
        if problem is not None:
            if problem.startswith('Gripper still holds'):
                self.fail(f'Rearming stopped because {problem.lower()}')
            return
        x, y, yaw, _ = self.position
        if math.hypot(x-.80, y-.80) > .12 or abs(yaw) > .16:
            return
        if not self.rearm_accepted:
            if (self.stairs_state == 'succeeded' and now >= self.rearm_retry_at
                    and self.operations['rearm_steps'].service_is_ready()):
                self.pending = self.operations['rearm_steps'].call_async(Trigger.Request())
            return
        if self.stairs_state != 'idle':
            return
        detail = f'{self.placement_detail}; measured return, empty gripper, settled arm, CHAMP ownership, and fresh stair idle confirmed'
        if self.pending is not None and not self.pending.done():
            self.pending.cancel()
        self.pending = None
        self.change('succeeded', detail)
        self.reset_for_next_request()

    def call(self, name, state, timeout=100):
        self.pending = self.operations[name].call_async(Trigger.Request())
        self.deadline = time.monotonic() + timeout
        self.change(state)

    def fail(self, detail):
        if self.state in ('starting_crossing', 'crossing'):
            self.operations['cancel_steps'].call_async(Trigger.Request())
        if self.pending is not None and not self.pending.done():
            self.pending.cancel()
        self.pending = None
        self.velocity.publish(Twist())
        self.change('failed', detail)

    def cargo_problem(self):
        if self.cargo_reading is None:
            return 'No arm observation received'
        stamp, held, gap = self.cargo_reading
        age = time.monotonic() - stamp
        if age > 3.0:
            return f'Last arm observation is {age:.2f} s old'
        if held != self.cargo_name:
            return f'Arm reports holding {held} while expected cargo is {self.cargo_name}'
        if gap is None:
            return f'Arm observation is missing the pose of {self.cargo_name}'
        if gap < 0.04:
            return f'Cargo clearance is {gap:.3f} m below the required 0.040 m'
        self.checked += 1
        self.clearance = min(self.clearance, gap)
        return None

    def tick(self):
        if self.state == 'recovering':
            self.recovery_tick()
            return
        if self.state == 'rearming':
            self.rearming_tick()
            return
        if self.state in ('idle', 'succeeded', 'failed'):
            return
        if time.monotonic() > self.deadline:
            self.fail(f'Deadline while {self.state}')
            return
        if self.state == 'waiting':
            if self.stairs_state != 'idle' or not all(client.service_is_ready()
                                                     for client in self.operations.values()):
                return
            if self.pending is None:
                if time.monotonic() >= self.next_ready_check:
                    self.pending = self.operations['arm_ready'].call_async(Trigger.Request())
                return
            if not self.pending.done():
                return
            try:
                result = self.pending.result()
            except Exception as error:
                self.fail(f'Arm readiness check failed: {error}')
                return
            self.pending = None
            self.next_ready_check = time.monotonic() + 1.0
            if result.success:
                self.call(f'pick_{self.color}', 'picking')
            return
        if self.state == 'waiting_to_cross':
            if self.stairs_state == 'idle' and self.cargo_problem() is None:
                self.call('traverse_steps', 'starting_crossing')
            return
        if self.state == 'crossing':
            problem = self.cargo_problem()
            if problem is not None:
                self.fail(problem)
            elif self.stairs_state == 'failed':
                self.fail('The stair navigator reported failure')
            elif self.stairs_state == 'succeeded':
                self.get_logger().info(f'Cargo clearance minimum {self.clearance:.3f} m over {self.checked} checks')
                self.call('place', 'placing')
            return
        if not self.pending.done():
            return
        try:
            response = self.pending.result()
        except Exception as error:
            self.fail(str(error))
            return
        self.pending = None
        if not response.success:
            self.fail(response.message)
        elif self.state == 'picking':
            self.call('carry_stow', 'stowing')
        elif self.state == 'stowing':
            self.deadline = time.monotonic() + 35
            self.change('waiting_to_cross', response.message)
        elif self.state == 'starting_crossing':
            # The stair navigator enforces its simulation-time limit. Allow
            # the course VM to advance more slowly than wall-clock time.
            self.deadline = time.monotonic() + 1800
            self.change('crossing', response.message)
        elif self.state == 'placing':
            self.placement_detail = response.message
            self.start_recovery()


def main(args=None):
    rclpy.init(args=args)
    node = TransportMission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
