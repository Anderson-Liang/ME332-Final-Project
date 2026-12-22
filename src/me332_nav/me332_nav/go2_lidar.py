"""Level the Go2's organized 3-D L1 cloud at acquisition time for planar navigation."""
import math

from geometry_msgs.msg import TransformStamped
import numpy as np
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import LaserScan, PointField
from tf2_ros import TransformBroadcaster

from me332_go2.front_lidar import COLUMNS, MAX_RANGE, MIN_RANGE, OFFSET, RATE, ROWS, RPY, SCAN_TOPIC

MOUNT_ROTATION = Rotation.from_euler('xyz', RPY)
# The vendor azimuth interval is centred on pi in the inverted sensor frame.
# Use a full circular array so trunk tilt cannot wrap side returns into the front.
BINS = 1152
STEP = math.tau / BINS


def unpack_xyz(msg):
    """Respect the Gazebo point and row padding, including intensity and ring fields."""
    fields = {f.name: f for f in msg.fields}
    if (msg.header.frame_id != 'lidar' or (msg.height, msg.width) != (ROWS, COLUMNS)
            or msg.row_step < msg.width * msg.point_step or len(msg.data) != msg.row_step * msg.height
            or any(k not in fields or fields[k].datatype != PointField.FLOAT32
                   or fields[k].count != 1 or fields[k].offset + 4 > msg.point_step for k in 'xyz')):
        raise ValueError('Invalid Go2 L1 cloud layout or frame')
    return np.stack([np.ndarray((msg.height, msg.width), dtype='>f4' if msg.is_bigendian else '<f4',
                                buffer=msg.data, offset=fields[k].offset,
                                strides=(msg.row_step, msg.point_step)) for k in 'xyz'], axis=-1)


def project(cloud, tilt, body_height):
    """Select the nearest wall in each level azimuth. Unobserved bins stay NaN."""
    xyz = unpack_xyz(cloud).reshape(-1, 3)
    distance = np.linalg.norm(xyz, axis=1)
    valid = np.isfinite(distance) & (distance > MIN_RANGE + 1.e-5) & (distance < MAX_RANGE)
    points = (tilt * MOUNT_ROTATION).apply(xyz[valid])
    height = body_height + tilt.apply(OFFSET)[2] + points[:, 2]
    # The maze balls and raised discs are below the wall band. Reject the
    # floor and high rays that could otherwise see past a 1.5 m wall.
    points = points[(height > .12) & (height < 1.35)]
    r = np.hypot(points[:, 0], points[:, 1])
    keep = r > MIN_RANGE
    angles = np.arctan2(points[keep, 1], points[keep, 0])
    indices = np.rint((angles + math.pi) / STEP).astype(int) % BINS
    ranges = np.full(BINS, np.inf, dtype=np.float32)
    np.minimum.at(ranges, indices, r[keep])
    # Missing 3-D returns may point above the walls. Never clear the rear
    # blind sector or an occluded ray just because it has no valid point.
    ranges[~np.isfinite(ranges)] = np.nan
    scan = LaserScan(angle_min=-math.pi, angle_max=math.pi-STEP, angle_increment=STEP,
                     range_min=MIN_RANGE, range_max=MAX_RANGE, scan_time=1./RATE)
    scan.header.stamp = cloud.header.stamp
    scan.header.frame_id = 'lidar_scan'
    scan.ranges.frombytes(ranges.tobytes())
    return scan


class LidarProjection:
    """Publish a level scan at the physical lens, with its own matching TF."""

    def __init__(self, node):
        self.logger = node.get_logger()
        self.tf = TransformBroadcaster(node)
        self.publisher = node.create_publisher(LaserScan, SCAN_TOPIC, 5)

    def convert(self, cloud, tilt, body_height):
        try:
            scan = project(cloud, tilt, body_height)
        except ValueError as exc:
            self.logger.warning(str(exc), throttle_duration_sec=3.)
            return None
        if np.isfinite(scan.ranges).sum() < 60:
            self.logger.warning('Too few usable Go2 returns on /scan/points. Check the OGRE 2 renderer.',
                                throttle_duration_sec=5.)
            return None
        tf = TransformStamped()
        tf.header.stamp = scan.header.stamp
        tf.header.frame_id = 'trunk'
        tf.child_frame_id = scan.header.frame_id
        p, q = tf.transform.translation, tf.transform.rotation
        p.x, p.y, p.z = OFFSET
        q.x, q.y, q.z, q.w = tilt.inv().as_quat().tolist()
        self.tf.sendTransform(tf)
        self.publisher.publish(scan)
        return scan
