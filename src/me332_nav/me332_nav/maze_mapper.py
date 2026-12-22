"""Live lidar occupancy grid and sensor-derived landmarks for the flat maze."""
from array import array
from collections import deque
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, LaserScan

from me332_go2.front_camera import IMAGE_TOPIC

from .lidar_explore import floor_center, magenta, stamp
from .lidar_search import Mapping, ORIGIN, RES, SIZE, rot
from .lidar_view import LidarView
from .maze_sensing import integrate_scan, red_ball


def exposure_pose(history, t):
    """Interpolate position and attitude at sensor time, including a yaw wrap."""
    previous = None
    for time, point, q in history:
        if abs(time-t) < 1.e-6:
            return point, Rotation.from_quat(q)
        if time > t:
            if previous is None or time-previous[0] > .15:
                return None
            before, position, orientation = previous
            f = (t-before)/(time-before)
            if np.dot(q, orientation) < 0:
                q = -q
            return position + f*(point-position), Rotation.from_quat(orientation + f*(q-orientation))
        previous = time, point, q
    return None


class MazeMapper(Node):
    def __init__(self):
        super().__init__('maze_mapper')
        self.grid = Mapping().grid
        self.history = deque(maxlen=40)
        self.pending = deque(maxlen=12)
        self.last = {}
        self.tracks = {}
        self.confirmed = {}
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.occupancy = self.create_publisher(OccupancyGrid, '/map', latched)
        self.view = LidarView(self, latched)
        self.landmarks = {key: self.create_publisher(PoseStamped, '/maze/'+key, latched)
                          for key in ('goal', 'pickup')}
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.listen(LaserScan, '/scan', self.scan)
        self.listen(Image, IMAGE_TOPIC, self.camera)
        self.get_logger().info('Starting with an empty map, no landmarks or route')

    def listen(self, msg_type, topic, callback):
        def received(msg):
            t = stamp(msg)
            if t > self.last.get(topic, -1.):
                self.last[topic] = t
                self.pending.append((t, msg, callback))
                self.process()
        self.create_subscription(msg_type, topic, received, qos_profile_sensor_data)

    def odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        xyz, orientation = np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])
        if (msg.header.frame_id != 'odom' or not np.isfinite(xyz).all()
                or not .95 < np.linalg.norm(orientation) < 1.05
                or (self.history and stamp(msg) <= self.history[-1][0])):
            return
        self.history.append((stamp(msg), xyz, orientation))
        self.process()

    def process(self):
        while self.history and self.pending and self.pending[0][0] <= self.history[-1][0]:
            t, msg, callback = self.pending.popleft()
            if self.history[-1][0]-t > .35:
                continue
            pose = exposure_pose(self.history, t)
            if pose is not None:
                callback(msg, *pose)

    def scan(self, msg, xyz, attitude):
        angles = msg.angle_min + np.arange(len(msg.ranges))*msg.angle_increment
        ranges = np.asarray(msg.ranges)
        if not integrate_scan(self.grid, xyz, attitude, angles, ranges, msg.range_max):
            if ranges.size and np.allclose(ranges, msg.range_min):
                self.get_logger().warning(
                    f'All {ranges.size} /scan beams report the minimum range ({msg.range_min:.3f} m). '
                    'Check the Gazebo GPU lidar renderer. No map update.',
                    throttle_duration_sec=5.)
            return
        grid = OccupancyGrid()
        grid.header.stamp, grid.header.frame_id = msg.header.stamp, 'odom'
        grid.info.width = grid.info.height = SIZE
        grid.info.resolution = RES
        grid.info.origin.position.x = grid.info.origin.position.y = ORIGIN
        grid.info.origin.orientation.w = 1.
        # ROS uses row-major [y,x]. The planner stores [x,y].
        values = np.where(self.grid < 0, 0, np.where(self.grid >= 4, 100, -1))
        grid.data = array('b', values.T.astype(np.int8).tobytes())
        self.occupancy.publish(grid)
        self.view.publish(msg, grid)

    def observe(self, key, header, xy, yaw=0.):
        track = self.tracks.setdefault(key, deque(maxlen=5))
        t = header.stamp.sec + header.stamp.nanosec*1.e-9
        if track and (t-track[-1][0] > .4 or math.dist(track[-1][1], xy) > .085
                      or math.cos(track[-1][2]-yaw) < .99):
            track.clear()
        track.append((t, xy, yaw))
        if len(track) < 3:
            return
        x, y = np.median([p for _, p, _ in track], axis=0)
        pose = PoseStamped()
        pose.header.stamp, pose.header.frame_id = header.stamp, 'odom'
        pose.pose.position.x, pose.pose.position.y = float(x), float(y)
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        self.landmarks[key].publish(pose)
        if key not in self.confirmed:
            self.get_logger().info(f'{key} confirmed by sensors at ({x:.3f}, {y:.3f}), t={t:.3f}')
        self.confirmed[key] = (x, y)

    def camera(self, msg, xyz, attitude):
        if (msg.encoding not in ('rgb8', 'bgr8') or msg.step < 3*msg.width
                or not msg.width or not msg.height or len(msg.data) != msg.step*msg.height):
            return
        data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        rgb = data[:, :3*msg.width].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            rgb = rgb[:, :, ::-1]
        roll, pitch, yaw = attitude.as_euler('xyz')
        if 'pickup' not in self.confirmed:
            ball = red_ball(rgb, xyz, attitude)
            if ball is not None:
                self.observe('pickup', msg.header, ball, yaw)
        arc = magenta(rgb)
        if arc is None:
            return
        # Marker top stands 21 mm above the floor. Use current body height
        # and attitude rather than assuming a level camera during the trot.
        local = floor_center(arc[-1], msg.width, msg.height, pitch=pitch, roll=roll,
                             body_height=xyz[2]-.021)
        if local is not None and np.linalg.norm(local) < 1.8:
            self.observe('goal', msg.header, xyz[:2] + rot(yaw) @ local)


def main():
    rclpy.init()
    node = MazeMapper()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
