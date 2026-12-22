from control_input_msgs.msg import Inputs
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_srvs.srv import SetBool
from tf2_ros import TransformBroadcaster

from me332_go2.drive import GaitInput


class BaseAdapter(Node):
    def __init__(self):
        super().__init__("me332_go2_base_adapter")
        timeout = self.declare_parameter("command_timeout", 0.5).value
        self.gait = GaitInput(command_timeout=timeout)
        self.guide_input = self.create_publisher(Inputs, "/control_input", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "/cmd_vel", self.on_twist, 10)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_service(SetBool, "/me332/base_stand", self.on_stand)
        self.create_timer(0.05, self.publish_control)

    def seconds(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_twist(self, twist):
        self.gait.set_twist(self.seconds(), twist.linear.x, twist.linear.y, twist.angular.z)

    def on_odom(self, odom):
        pose = odom.pose.pose
        self.gait.set_height(self.seconds(), pose.position.z)
        transform = TransformStamped()
        transform.header = odom.header
        transform.child_frame_id = odom.child_frame_id
        transform.transform.translation.x = pose.position.x
        transform.transform.translation.y = pose.position.y
        transform.transform.translation.z = pose.position.z
        transform.transform.rotation = pose.orientation
        self.tf.sendTransform(transform)

    def on_stand(self, request, response):
        response.success, response.message = self.gait.request_stand(self.seconds(), request.data)
        return response

    def publish_control(self):
        command, lx, ly, rx = self.gait.sample(self.seconds())
        self.guide_input.publish(Inputs(command=command, lx=lx, ly=ly, rx=rx))


def main(args=None):
    rclpy.init(args=args)
    node = BaseAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
