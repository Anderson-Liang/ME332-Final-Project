"""Route the shared base velocity command to the selected hybrid adapter.

The controller-manager switch is the authority for joint ownership.  This node
keeps the command topics consistent with that authority so an inactive adapter
does not keep receiving motion commands during a handoff.
"""

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String


class HybridCommandMux(Node):
    def __init__(self):
        super().__init__("me332_hybrid_command_mux")
        self.mode = "champ"
        self.command = Twist()
        self.received_at = None
        self.champ = self.create_publisher(Twist, "/hybrid/champ_cmd", 1)
        self.rl = self.create_publisher(Twist, "/hybrid/rl_cmd", 1)
        self.create_subscription(Twist, "/cmd_vel", self.on_command, 10)
        self.create_subscription(String, "/me332/hybrid/controller_mode", self.on_mode, 10)
        self.create_timer(0.02, self.publish, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.publish_zero()

    @staticmethod
    def valid_twist(message):
        values = (message.linear.x, message.linear.y, message.linear.z,
                  message.angular.x, message.angular.y, message.angular.z)
        return all(math.isfinite(value) for value in values)

    def on_command(self, message):
        if self.valid_twist(message):
            self.command = message
            self.received_at = time.monotonic()
        else:
            self.command = Twist()
            self.received_at = None

    def on_mode(self, message):
        mode = message.data.strip().lower()
        if mode not in ("champ", "rl", "transition") or mode == self.mode:
            return
        self.publish_zero()
        self.mode = mode
        self.command = Twist()
        self.received_at = None

    def publish_zero(self):
        zero = Twist()
        self.champ.publish(zero)
        self.rl.publish(zero)

    def publish(self):
        if self.mode == "transition":
            self.publish_zero()
            return
        if self.received_at is None or time.monotonic() - self.received_at > 0.30:
            message = Twist()
        else:
            message = self.command
        if self.mode == "rl":
            self.rl.publish(message)
        else:
            self.champ.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = HybridCommandMux()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.publish_zero()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
