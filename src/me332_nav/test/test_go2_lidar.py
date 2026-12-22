"""Go2 L1 organized cloud, level scan and motion compensation."""
import math
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2, PointField

from me332_nav.go2_lidar import LidarProjection, project, unpack_xyz
from me332_nav.lidar_search import Mapping, cell
from me332_nav.maze_sensing import integrate_scan


def cloud(points, big=False):
    msg = PointCloud2(height=16, width=640, point_step=32, row_step=640*32+8, is_bigendian=big,
                      fields=[PointField(name=k, offset=4*i, datatype=PointField.FLOAT32, count=1)
                              for i, k in enumerate('xyz')])
    msg.header.frame_id = 'lidar'
    msg.header.stamp.sec = 3
    data = bytearray(msg.height*msg.row_step)
    xyz = np.ndarray((16, 640, 3), dtype='>f4' if big else '<f4', buffer=data,
                     strides=(msg.row_step, msg.point_step, 4))
    xyz[:] = np.nan
    for row, column, point in points:
        xyz[row, column] = point
    msg.data.frombytes(data)
    return msg


@pytest.mark.parametrize('big', [True, False])
def test_padded_xyz_and_invalid_layout(big):
    msg = cloud([(15, 639, (1., 2., 3.))], big)
    np.testing.assert_array_equal(unpack_xyz(msg)[15, 639], [1., 2., 3.])
    msg.row_step -= 10
    with pytest.raises(ValueError):
        unpack_xyz(msg)


def test_project_all_layers_keeps_nearest_wall_and_rejects_ground_overhead_and_blind_sector():
    # Build rays independently in level coordinates relative to the lens.
    tilt = Rotation.from_euler('xy', [.08, -.06])
    sensor = tilt * Rotation.from_euler('y', 2.8782)
    local = sensor.inv().apply([[1., 0., .10], [.65, 0., .20], [.35, 0., -.2],
                                [2., 0., 1.5], [0., .55, .04], [0., -.82, .08]])
    msg = cloud([(i, 320, p) for i, p in enumerate(local)])
    scan = project(msg, tilt, .24)
    assert scan.header.frame_id == 'lidar_scan' and scan.header.stamp == msg.header.stamp
    assert scan.range_max == 10. and scan.scan_time == pytest.approx(.1)
    r = np.array(scan.ranges)
    assert np.isfinite(r).sum() == 3
    assert np.isnan(r[0])
    assert r[len(r)//2] == pytest.approx(.65)
    assert r[len(r)//4] == pytest.approx(.82)
    assert r[3*len(r)//4] == pytest.approx(.55)


def test_all_minimum_cloud_never_marks_free_space_or_refreshes_scan():
    node = Mock()
    projection = LidarProjection(node)
    msg = cloud([(r, c, (.05, 0., 0.)) for r in range(16) for c in range(640)])
    assert projection.convert(msg, Rotation.identity(), .24) is None
    projection.publisher.publish.assert_not_called()
    node.get_logger().warning.assert_called_once()


def test_stamp_tf_and_odom_projection_use_offset_and_tilt_once():
    tilt = Rotation.from_euler('xy', [.12, -.09])
    directions = np.linspace(-.4, .4, 200)
    rays = np.c_[np.ones(200), np.tan(directions), np.full(200, .15)]
    local = (tilt * Rotation.from_euler('y', 2.8782)).inv().apply(rays)
    msg = cloud([(15, i, point) for i, point in enumerate(local)])
    node = Mock()
    projection = LidarProjection(node)
    projection.tf = Mock()
    scan = projection.convert(msg, tilt, .24)
    tf = projection.tf.sendTransform.call_args.args[0]
    assert tf.header.frame_id == 'trunk' and tf.child_frame_id == scan.header.frame_id
    assert tf.header.stamp == scan.header.stamp
    v, q = tf.transform.translation, tf.transform.rotation
    np.testing.assert_allclose([v.x, v.y, v.z], [.28945, 0., -.046825])
    np.testing.assert_allclose([q.x, q.y, q.z, q.w], tilt.inv().as_quat())
    grid = Mapping().grid
    xyz = np.array([.2, .1, .24])
    attitude = Rotation.from_euler('z', math.pi/2) * tilt
    a = scan.angle_min + np.arange(len(scan.ranges))*scan.angle_increment
    assert integrate_scan(grid, xyz, attitude, a, np.asarray(scan.ranges), scan.range_max)
    start = xyz + attitude.apply([.28945, 0., -.046825])
    assert grid[cell(start[:2]+[0., 1.])] >= 4
    assert grid[cell(start[:2]+[0., .6])] < 0
    assert grid[cell(start[:2]+[0., 1.2])] == 0
