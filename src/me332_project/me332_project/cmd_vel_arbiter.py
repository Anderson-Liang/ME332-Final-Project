"""Exclusive velocity routing for semantic and gesture control."""

import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from std_srvs.srv import Trigger
from std_msgs.msg import Empty

from me332_project.control_arbiter import ControlArbiterPolicy


class CommandArbiter(Node):
    def __init__(self):
        super().__init__('me332_control_arbiter')
        self.policy = ControlArbiterPolicy()
        durable = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.owner_status = self.create_publisher(String, '/me332/control_owner', durable)
        self.emergency_event = self.create_publisher(Empty, '/me332/control/emergency_stop', 1)
        self.output = self.create_publisher(Twist, '/cmd_vel', 1)
        self.create_subscription(
            Twist, '/me332/control/semantic_cmd_vel',
            lambda msg: self.receive('semantic', msg), 1)
        self.create_subscription(
            Twist, '/me332/control/gesture_cmd_vel',
            lambda msg: self.receive('gesture', msg), 1)
        for owner in ('semantic', 'gesture'):
            self.create_service(Trigger, f'/me332/control/{owner}/claim',
                                lambda request, response, source=owner: self.claim(source, response))
            self.create_service(Trigger, f'/me332/control/{owner}/release',
                                lambda request, response, source=owner: self.release(source, response))
        self.create_service(Trigger, '/me332/control/stop', self.emergency_stop)
        self.create_service(Trigger, '/me332/control/reset_claim', self.claim_reset)
        self.create_timer(0.02, self.publish_command, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.publish_owner()

    def receive(self, owner, message):
        vertical = message.linear.z if owner == 'gesture' else 0.0
        self.policy.receive(owner, (message.linear.x, message.linear.y, vertical, message.angular.z),
                            time.monotonic())

    def publish_owner(self):
        if self.policy.stopped:
            value = 'stopped'
        else:
            value = self.policy.owner or 'none'
        self.owner_status.publish(String(data=value))

    def claim(self, owner, response):
        response.success, response.message = self.policy.claim(owner)
        self.publish_owner()
        return response

    def release(self, owner, response):
        response.success = self.policy.release(owner)
        response.message = '' if response.success else f'{owner} does not own the base'
        self.publish_owner()
        return response

    def emergency_stop(self, _request, response):
        self.policy.emergency_stop()
        self.publish_owner()
        self.emergency_event.publish(Empty())
        response.success = True
        response.message = 'Emergency stop latched. Reset is required before motion resumes.'
        return response

    def claim_reset(self, _request, response):
        response.success, response.message = self.policy.claim_reset()
        self.publish_owner()
        return response

    def publish_command(self):
        command = Twist()
        (command.linear.x, command.linear.y, command.linear.z,
         command.angular.z) = self.policy.output(time.monotonic())
        self.output.publish(command)


def main(args=None):
    rclpy.init(args=args)
    node = CommandArbiter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.policy.emergency_stop()
        if rclpy.ok():
            node.publish_command()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
