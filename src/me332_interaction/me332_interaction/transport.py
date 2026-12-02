import json
import math
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger

from me332_nav.stairs import LANE_Y, SURFACES, WIDTH


COLORS = ('red', 'green', 'blue')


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
        self.create_subscription(String, '/me332/speech_request', self.request, 10)
        self.create_subscription(String, '/me332/stairs_status', self.stairs, latched)
        self.create_subscription(String, '/me332/arm/observations', self.arm, 10)
        names = ('arm_ready', 'carry_stow', 'traverse_steps', 'cancel_steps', 'place',
                 *(f'pick_{color}' for color in COLORS))
        self.operations = {name: self.create_client(Trigger, f'/me332/{name}') for name in names}
        self.stairs_state = ''
        self.cargo_name = None
        self.cargo_reading = None
        self.pending = None
        self.deadline = 0.0
        self.checked = 0
        self.clearance = math.inf
        self.state = ''
        self.change('idle')
        self.create_timer(0.15, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def change(self, state, detail=''):
        self.state = state
        self.status.publish(String(data=state))
        self.get_logger().info(f'TRANSPORT {state}' + (f' | {detail}' if detail else ''))

    def request(self, message):
        try:
            recipe = json.loads(message.data)
            color = recipe['color']
            if recipe['kind'] != 'transport' or color not in COLORS:
                raise ValueError('Unknown transport intent')
        except (TypeError, ValueError, KeyError):
            self.get_logger().warning('Ignored malformed speech request')
            return
        if self.state != 'idle':
            self.get_logger().warning(f'Transport is already {self.state}')
            return
        self.color = color
        self.cargo_name = f'me332_{color}_cube'
        self.deadline = time.monotonic() + 180
        self.next_ready_check = 0.0
        self.change('waiting', str(recipe.get('transcript', '')))

    def stairs(self, message):
        self.stairs_state = message.data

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
        else:
            self.change('succeeded', response.message)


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
