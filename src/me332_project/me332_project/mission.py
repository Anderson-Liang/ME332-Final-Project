import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger


class Mission(Node):
    """Progress only when the navigation and manipulation nodes report outcomes."""

    def __init__(self):
        super().__init__('me332_mission')
        self.declare_parameter('autostart', True)
        self.declare_parameter('startup_timeout', 180.0)
        self.declare_parameter('navigation_timeout', 360.0)
        self.declare_parameter('arm_timeout', 120.0)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.status = self.create_publisher(String, '/me332/mission_status', latched)
        self.create_subscription(String, '/me332/navigation_status', self.receive_navigation, latched)
        self.create_service(Trigger, '/me332/run', self.request_start)
        self.service_clients = {
            name: self.create_client(Trigger, f'/me332/{name}')
            for name in ('arm_ready', 'navigate', 'pick', 'place')
        }
        self.finishing = False
        if self.declare_parameter('finish_maze', False).value:
            self.service_clients['finish_maze'] = self.create_client(Trigger, '/me332/finish_maze')
        self.navigation_cancel = self.create_client(Trigger, '/me332/cancel_navigation')
        self.navigation_status = ''
        self.navigation_sequence = 0
        self.navigation_at_request = 0
        self.pending = None
        self.stage = 'idle'
        self.deadline = 0.0
        self.next_probe = 0.0
        self.publish_status('idle')
        if self.get_parameter('autostart').value:
            self.begin()
        self.create_timer(0.2, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def receive_navigation(self, message):
        self.navigation_status = message.data
        self.navigation_sequence += 1

    def publish_status(self, stage, detail=''):
        self.stage = stage
        self.status.publish(String(data=stage))
        line = f'MISSION {stage}' + (f' — {detail}' if detail else '')
        if stage == 'failed':
            self.get_logger().error(line)
        else:
            self.get_logger().info(line)

    def begin(self):
        self.deadline = time.monotonic() + self.get_parameter('startup_timeout').value
        self.publish_status('waiting_for_simulator')

    def request_start(self, _request, response):
        response.success = self.stage == 'idle'
        if response.success:
            self.begin()
            response.message = 'Mission started. See /me332/mission_status.'
        else:
            response.message = f'Mission already started ({self.stage}). Relaunch for another run.'
        return response

    def call(self, name, stage, timeout_parameter):
        self.pending = self.service_clients[name].call_async(Trigger.Request())
        self.deadline = time.monotonic() + self.get_parameter(timeout_parameter).value
        self.publish_status(stage)

    def finish_call(self):
        future = self.pending
        self.pending = None
        try:
            response = future.result()
        except Exception as exc:
            self.publish_status('failed', f'{self.stage}: {exc}')
            return False
        if not response.success:
            self.publish_status('failed', f'{self.stage}: {response.message}')
            return False
        self.get_logger().info(f'{self.stage}: {response.message}')
        return True

    def cancel_timed_out_navigation(self, acceptance=None):
        if acceptance is not None:
            try:
                accepted = acceptance.result().success
            except Exception as exc:
                self.get_logger().warning(f'Could not confirm navigation acceptance: {exc}')
                return
            if not accepted:
                return
        if not self.navigation_cancel.service_is_ready():
            self.get_logger().warning('Navigation timed out and its cancellation service is unavailable')
            return
        future = self.navigation_cancel.call_async(Trigger.Request())
        future.add_done_callback(self.report_navigation_cancellation)

    def report_navigation_cancellation(self, future):
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().warning(f'Navigation cancellation failed: {exc}')
            return
        if response.success:
            self.get_logger().info(response.message)
        else:
            self.get_logger().warning(response.message)

    def tick(self):
        if self.stage in ('idle', 'succeeded', 'failed'):
            return
        now = time.monotonic()
        if now >= self.deadline:
            if self.stage == 'navigating':
                self.cancel_timed_out_navigation()
            elif self.stage == 'requesting_navigation':
                # Cancelling the ROS future cannot stop an accepted Trigger request.
                self.pending.add_done_callback(self.cancel_timed_out_navigation)
            elif self.pending is not None:
                self.pending.cancel()
            self.pending = None
            self.publish_status('failed', f'{self.stage} exceeded its deadline')
            return

        if self.stage == 'waiting_for_simulator':
            self.probe_simulator(now)
        elif self.stage == 'requesting_navigation':
            if self.pending.done() and self.finish_call():
                self.publish_status('navigating')
        elif self.stage == 'navigating':
            if self.navigation_sequence <= self.navigation_at_request:
                return
            if self.navigation_status == 'failed':
                self.publish_status('failed', 'Navigator reported failure')
            elif self.navigation_status == 'succeeded':
                if self.finishing:
                    self.publish_status('succeeded', 'Lift, placement and maze goal confirmed')
                else:
                    self.call('pick', 'picking', 'arm_timeout')
        elif self.stage == 'picking':
            if self.pending.done() and self.finish_call():
                self.call('place', 'placing', 'arm_timeout')
        elif self.stage == 'placing':
            if self.pending.done() and self.finish_call():
                if 'finish_maze' in self.service_clients:
                    self.finishing = True
                    self.navigation_at_request = self.navigation_sequence
                    self.call('finish_maze', 'requesting_navigation', 'navigation_timeout')
                else:
                    self.publish_status('succeeded', 'Arrival, lift and ground placement confirmed')

    def probe_simulator(self, now):
        if not all(client.service_is_ready() for client in self.service_clients.values()):
            return
        if self.navigation_status != 'idle':
            return
        if self.pending is not None:
            if not self.pending.done():
                return
            try:
                ready = self.pending.result().success
            except Exception:
                ready = False
            self.pending = None
            if ready:
                self.navigation_at_request = self.navigation_sequence
                self.call('navigate', 'requesting_navigation', 'navigation_timeout')
                return
        if now >= self.next_probe:
            self.pending = self.service_clients['arm_ready'].call_async(Trigger.Request())
            self.next_probe = now + 1.0


def main(args=None):
    rclpy.init(args=args)
    mission = Mission()
    try:
        rclpy.spin(mission)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        mission.destroy_node()
        rclpy.try_shutdown()
