"""Exercise the real callbacks and outgoing ROS messages without DDS or Gazebo."""
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest
from rclpy.node import Node
from rclpy.time import Time

from me332_nav import lidar_explore as nav
from me332_nav.go2_lidar import BINS, STEP
from me332_nav.lidar_search import ProgressWatch, xy


@pytest.fixture
def explorer(tmp_path, monkeypatch):
    from unittest.mock import Mock

    outputs = {}

    def publisher(node, message, topic, depth):
        outputs[topic] = []
        return SimpleNamespace(publish=outputs[topic].append)

    monkeypatch.setattr(Node, '__init__', lambda *a: None)
    monkeypatch.setattr(Node, 'create_publisher', publisher)
    monkeypatch.setattr(Node, 'create_subscription', lambda *a: None)
    monkeypatch.setattr(Node, 'create_timer', lambda *a: None)
    monkeypatch.setattr(Node, 'get_logger', lambda self: SimpleNamespace(info=lambda msg: None))
    monkeypatch.setattr('me332_nav.goal_gait.AsyncParameterClient', lambda *_: Mock())
    clock = SimpleNamespace(seconds=10.)
    clock.now = lambda: Time(seconds=clock.seconds)
    monkeypatch.setattr(Node, 'get_clock', lambda self: clock)
    node = nav.Explorer(tmp_path)
    node.t0 = 0.
    node.scan_t = 10.
    node.wall = node.last_frame = time.monotonic()
    node.frame_t = 10.
    node.map.grid[135:201, 135:186] = -10
    angles = -np.pi + STEP*np.arange(BINS)
    node.safety = (angles, np.where(np.abs(angles) < np.deg2rad(100.), 2., np.nan))
    try:
        yield node, outputs, clock
    finally:
        node.f.close()


def lock(node):
    node.target = np.array([1., 0.])
    node.target_t = 10.
    node.near_t = 10.
    node.phase = 'visual_goal'


def route(node):
    node.phase = 'explore'
    node.path = [(i, 160) for i in range(160, 178)]
    node.plan_since = 9.
    node.watch = ProgressWatch([xy(c) for c in node.path], 9.)


@pytest.mark.parametrize('distance', [.30, .16])
def test_near_wall_stops_visual_approach_immediately(explorer, distance):
    node, outputs, _ = explorer
    lock(node)
    a, z = node.safety
    z[abs(a) < .12] = distance
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == 0


def test_visual_approach_moves_when_clear(explorer):
    node, outputs, _ = explorer
    lock(node)
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x > 0


@pytest.mark.parametrize('distance, expected_speed', [(.05, 0.), (.07, .0385)])
def test_visual_approach_holds_within_parking_tolerance(explorer, distance, expected_speed):
    node, outputs, _ = explorer
    lock(node)
    node.target = np.array([distance, 0.])
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == pytest.approx(expected_speed)
    assert (node.park_since is not None) is (distance <= nav.PARK_TOLERANCE)
    assert node.result is None


@pytest.mark.parametrize('visual', [False, True])
def test_new_wall_invalidates_route_before_near_guard(explorer, visual):
    node, outputs, _ = explorer
    (lock if visual else route)(node)
    node.map.grid[169, 135:186] = 9
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == 0
    assert not node.path


def test_partial_obstruction_keeps_visual_lock_and_steers_to_open_side(explorer):
    node, outputs, _ = explorer
    lock(node)
    node.target = np.array([1.65, 0.])
    node.map.grid[170, 135:162] = 9
    node.tick()
    assert node.target is not None
    # A wall across the direct path has a gap only on the left.
    assert outputs['/cmd_vel'][-1].angular.z > 0


def test_visible_goal_beyond_scan_front_can_approach_in_known_free_space(explorer):
    node, outputs, _ = explorer
    lock(node)
    node.target = np.array([2., 0.])
    node.map.grid[183:, :] = 0
    node.tick()
    assert node.target is not None
    assert outputs['/cmd_vel'][-1].linear.x > 0.


def test_guard_brakes_on_transient_but_replans_only_after_persistent_wall(explorer):
    node, outputs, clock = explorer
    route(node)
    a, z = node.safety
    z[abs(a) < .1] = .30
    node.tick()
    assert node.path and outputs['/cmd_vel'][-1].linear.x == 0
    clock.seconds = node.scan_t = node.frame_t = 10.5
    node.tick()
    assert not node.path and outputs['/cmd_vel'][-1].linear.x == 0
    assert len(list(node.out.glob('guard-*.npz'))) == 1


def test_front_lidar_allows_ordered_pivot_past_side_wall_but_never_advances(explorer):
    node, outputs, clock = explorer
    route(node)
    node.map.pose[2] = math.pi/2  # Route points right while the head sees the side wall.
    a, z = node.safety
    z[(a > -.25) & (a < .1)] = .31
    node.tick()
    stop = outputs['/cmd_vel'][-1]
    assert stop.linear.x == stop.angular.z == 0.
    clock.seconds = node.scan_t = node.frame_t = 10.5
    node.tick()
    turn = outputs['/cmd_vel'][-1]
    assert node.path and turn.linear.x == 0. and turn.angular.z < 0.
    z[abs(a) < .12] = .09
    clock.seconds = node.scan_t = node.frame_t = 10.6
    node.tick()
    assert not node.path and outputs['/cmd_vel'][-1].linear.x == 0.


def test_independent_explorer_publishes_scan_tilt_in_odom(explorer):
    from scipy.spatial.transform import Rotation
    node, outputs, _ = explorer
    node.tilt = Rotation.from_euler('xy', [.08, -.07])
    node.map.pose[2] = .52
    node.publish_odom()
    q = outputs['/odom'][-1].pose.pose.orientation
    attitude = Rotation.from_quat([q.x, q.y, q.z, q.w])
    np.testing.assert_allclose(attitude.as_euler('xyz'), [.08, -.07, .52])


def test_odom_heartbeat_starts_at_the_scan_stamp_and_cannot_overwrite_the_next_scan(explorer):
    node, outputs, clock = explorer
    for tick in range(5):
        clock.seconds = 10.017 + .025*tick
        node.publish_odom()
    times = [nav.stamp(m) for m in outputs['/odom']]
    assert times == pytest.approx([10., 10.025, 10.05, 10.075])


def test_explorer_requires_a_fresh_imu_for_each_new_cloud(explorer):
    from unittest.mock import Mock
    from sensor_msgs.msg import PointCloud2
    from scipy.spatial.transform import Rotation
    node, outputs, clock = explorer
    node.lidar.convert = Mock(return_value=object())
    node.scan = Mock()
    cloud = PointCloud2()
    cloud.header.stamp = Time(seconds=10.1).to_msg()
    node.attitudes.append((9.7, .2, .2))
    node.cloud(cloud)
    assert node.safety is None and outputs['/cmd_vel'][-1].linear.x == 0.
    node.publish_odom()
    assert not outputs['/odom']
    node.lidar.convert.assert_not_called()
    node.attitudes.append((10.08, -.07, .08))
    node.cloud(cloud)
    node.scan.assert_called_once_with(node.lidar.convert.return_value)
    expected = Rotation.from_euler('xy', [.08, -.07]).apply([.28945, 0., -.046825])
    np.testing.assert_allclose(node.mount, expected[:2])
    # A delayed packet must not replace the tilt or invalidate the newer scan.
    cloud.header.stamp = clock.now().to_msg()
    node.cloud(cloud)
    node.lidar.convert.assert_called_once()


def test_sparse_close_noise_does_not_trigger_wall_brake(explorer):
    node, outputs, _ = explorer
    lock(node)
    _, z = node.safety
    z[BINS//2-30:BINS//2+35:5] = .10
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x > 0


def test_camera_dropout_stops_and_ends_with_a_diagnostic(explorer):
    node, outputs, clock = explorer
    route(node)
    node.scan_t = clock.seconds = 11.
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == 0
    node.scan_t = clock.seconds = 16.
    node.tick()
    assert node.result['outcome'] == 'no_fresh_camera'


def test_map_change_repairs_route_without_switching_to_a_different_corridor(explorer):
    node, outputs, clock = explorer
    route(node)
    node.explore_started = True
    endpoint = node.path[-1]
    node.map.grid[169, 157:162] = 9
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == 0 and not node.path
    clock.seconds = node.frame_t = node.scan_t = 10.4
    node.tick()
    assert node.path and node.path[-1] == endpoint
    assert any(abs(j - 160) >= 5 for i, j in node.path)


def test_temporary_disconnection_does_not_force_immediate_turnaround(explorer):
    node, outputs, clock = explorer
    route(node)
    node.explore_started = True
    node.map.grid[169, 135:186] = 9
    node.tick()
    clock.seconds = node.frame_t = node.scan_t = 10.4
    node.tick()
    assert not node.path and outputs['/cmd_vel'][-1].angular.z == 0
    node.map.grid[169, 135:186] = -5
    clock.seconds = node.frame_t = node.scan_t = 10.8
    node.tick()
    assert node.path and node.path[-1] == (177, 160)


def test_distant_frontier_disappearing_preserves_a_safe_observation_segment(explorer):
    node, outputs, clock = explorer
    route(node)
    node.explore_started = True
    node.path = [(i, 160) for i in range(160, 196)]
    node.map.grid[187:, :] = 0
    node.tick()
    assert not node.path and outputs['/cmd_vel'][-1].linear.x == 0
    clock.seconds = node.frame_t = node.scan_t = 10.4
    node.tick()
    assert node.path and 172 <= node.path[-1][0] < 187
    assert outputs['/cmd_vel'][-1].linear.x > 0.


def test_steering_prefers_clear_corridor_over_newly_invalid_end_cell(explorer):
    node, outputs, clock = explorer
    route(node)
    node.explore_started = True
    node.path = [(i, 160) for i in range(160, 196)]
    node.map.grid[189, :] = 8
    node.tick()
    clock.seconds = node.frame_t = node.scan_t = 10.4
    node.tick()
    assert node.path and 172 <= node.path[-1][0] <= 185
    assert all(node.map.grid[c] < 0 for c in node.path)


def test_long_turn_shortcut_must_not_cross_occupied_gap(explorer):
    node, outputs, _ = explorer
    route(node)
    node.map.pose[:2] = xy((160, 146))
    node.map.grid[135:201, 152] = 9
    node.tick()
    assert not node.path and outputs['/cmd_vel'][-1].linear.x == 0


def test_old_lidar_cannot_refresh_odom_or_drive(explorer):
    node, outputs, clock = explorer
    lock(node)
    clock.seconds += .8
    node.publish_odom()
    node.tick()
    assert outputs['/odom'] == []
    assert outputs['/cmd_vel'][-1].linear.x == 0
    clock.seconds += 6.
    node.tick()
    assert node.result['outcome'] == 'localization_lost'


def test_transient_scan_loss_resumes_only_after_fresh_localization(explorer):
    node, outputs, clock = explorer
    route(node)
    clock.seconds += .6
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == 0
    node.scan_t = node.frame_t = clock.seconds
    node.tick()
    assert node.result is None
    assert outputs['/cmd_vel'][-1].linear.x > 0


def test_unusable_scan_stops_without_reusing_previous_free_space(explorer):
    from sensor_msgs.msg import LaserScan
    node, outputs, clock = explorer
    route(node)
    clock.seconds = 10.1
    msg = LaserScan()
    msg.header.stamp = clock.now().to_msg()
    msg.ranges = [math.nan] * BINS
    node.scan(msg)
    node.tick()
    node.publish_odom()
    assert outputs['/cmd_vel'][-1].linear.x == 0
    assert outputs['/odom'] == []


def test_scan_passes_sensor_range_limit_to_mapping(explorer):
    from sensor_msgs.msg import LaserScan
    node, _, clock = explorer
    captured = {}

    def capture_update(*args, **kwargs):
        captured.update(kwargs)
        return True

    node.map.update = capture_update
    clock.seconds = 10.1
    msg = LaserScan()
    msg.header.stamp = clock.now().to_msg()
    msg.range_max = 4.0
    msg.ranges = [.6] * BINS
    node.scan(msg)

    assert captured.get('range_max') == 4.0


def test_blocked_target_cannot_immediately_interrupt_recovery(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.visual_watch = ProgressWatch([[0., 0.], [1., 0.]], 1.)
    node.visual_watch.stalled([0., 0.], 1.)
    node.tick()
    assert node.target is None
    for k in range(6):
        node.observe_center(10.125 + .125*k, np.array([1., 0.]), 1.)
    assert node.target is None
    for k in range(6):
        node.observe_center(14.125 + .125*k, np.array([1., 0.]), 1.)
    assert node.target is not None


def test_fresh_camera_without_disc_releases_distant_lock(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([1.8, 0.])
    node.near_t = None
    clock.seconds = node.scan_t = node.frame_t = 13.
    node.tick()
    assert node.target is None
    assert outputs['/cmd_vel'][-1].linear.x == 0


def test_final_blind_spot_requires_a_recent_close_fit(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([.01, 0.])
    node.near_t = None
    node.tick()
    clock.seconds = node.scan_t = node.frame_t = 11.6
    node.tick()
    assert node.result is None
    assert outputs['/cmd_vel'][-1].linear.x == 0


def test_confirmed_blind_approach_uses_a_full_stride_without_turning_on_the_rim(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([.09, -.02])
    clock.seconds = node.scan_t = node.frame_t = 11.
    node.tick()
    advance = outputs['/cmd_vel'][-1]
    assert advance.angular.z == 0.
    assert advance.linear.x > .12 and advance.linear.y < 0.
    assert advance.linear.y/advance.linear.x == pytest.approx(-2/9)
    node.map.pose[0] = .06
    clock.seconds = node.scan_t = node.frame_t = 11.2
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x == outputs['/cmd_vel'][-1].linear.y == 0.


def test_scanner_holds_heading_and_settles_a_rear_foot_on_the_disc_rim(explorer):
    from scipy.spatial.transform import Rotation
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([.64, 0.])
    node.tick()
    assert outputs['/cmd_vel'][-1].linear.x > .17
    node.map.pose[:] = [.40, -.04, 0.]
    node.tilt = Rotation.from_euler('y', -.23)
    clock.seconds = node.frame_t = node.scan_t = 10.4
    node.tick()
    hold = outputs['/cmd_vel'][-1]
    assert hold.linear.x == hold.linear.y == hold.angular.z == 0.
    node.tilt = Rotation.identity()
    clock.seconds = node.frame_t = node.scan_t = 10.9
    node.tick()
    forward = outputs['/cmd_vel'][-1]
    assert forward.linear.x > .17 and forward.linear.y > 0.
    assert forward.angular.z == 0.


def test_scanner_approach_raises_hind_feet_only_after_center_confirmation(explorer):
    from concurrent.futures import Future
    node, _, clock = explorer
    gait = node.goal_gait
    ack = Future()
    gait.client.set_parameters.return_value = ack
    for i in range(5):
        t = 9.6 + .1*i
        node.observe_center(t, np.array([.47, .01]), .47)
    node.tick()
    assert gait.client.set_parameters.call_args.args[0][0].value == .05
    ack.set_result(SimpleNamespace(results=[SimpleNamespace(successful=True)]))
    node.map.pose[0] = .22
    clock.seconds = node.scan_t = node.frame_t = 10.9
    node.tick()
    assert gait.applied == .05
    node.map.pose[0] = .40
    clock.seconds = node.scan_t = node.frame_t = 11.6
    node.tick()
    assert gait.client.set_parameters.call_args.args[0][0].value == .03


def test_near_lock_survives_blind_spot_and_reports_after_settling(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([.06, 0.])
    clock.seconds = node.scan_t = node.frame_t = 13.
    node.tick()
    assert node.result is None
    clock.seconds = node.scan_t = node.frame_t = 14.6
    node.tick()
    assert node.result['outcome'] == 'goal_center_stopped'
    assert outputs['/cmd_vel'][-1].linear.x == 0


def test_confirmed_goal_can_settle_under_close_lidar_guard(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([.03, 0.])
    a, z = node.safety
    z[abs(a) < .12] = .16

    node.tick()
    assert node.result is None
    assert outputs['/cmd_vel'][-1].linear.x == 0

    clock.seconds = node.scan_t = node.frame_t = 11.6
    node.tick()
    assert node.result['outcome'] == 'goal_center_stopped'
    assert outputs['/cmd_vel'][-1].linear.x == 0


def test_close_guard_still_releases_a_goal_far_from_confirmed_center(explorer):
    node, outputs, clock = explorer
    lock(node)
    node.target = np.array([.8, 0.])
    a, z = node.safety
    z[abs(a) < .12] = .16

    node.tick()
    clock.seconds = node.scan_t = node.frame_t = 10.5
    node.tick()

    assert node.result is None
    assert node.target is None
    assert outputs['/cmd_vel'][-1].linear.x == 0


def test_goal_guard_settling_restarts_after_position_drifts(explorer):
    node, _, clock = explorer
    lock(node)
    node.target = np.array([.03, 0.])
    a, z = node.safety
    z[abs(a) < .12] = .16
    node.tick()

    node.map.pose[0] = .025
    clock.seconds = node.scan_t = node.frame_t = 11.4
    node.tick()
    clock.seconds = node.scan_t = node.frame_t = 12.8
    node.tick()
    assert node.result is None

    clock.seconds = node.scan_t = node.frame_t = 13.0
    node.tick()
    assert node.result['outcome'] == 'goal_center_stopped'


def test_consistent_new_near_fits_can_replace_wrong_lock(explorer):
    node, _, _ = explorer
    lock(node)
    for k in range(8):
        node.observe_center(10.125 + .125 * k, np.array([.75, -.01]), .75)
        if k == 0:
            np.testing.assert_allclose(node.target, [1., 0.])
    np.testing.assert_allclose(node.target, [.75, -.01], atol=.01)
    assert node.near_t > 10.5


def test_discontinuous_frames_cannot_form_a_single_consensus(explorer):
    node, _, _ = explorer
    for k in range(10):
        node.observe_center(2. * k, np.array([1., 0.]), 1.)
    assert node.target is None


def test_bounded_gripper_occlusion_requires_measured_approach(explorer):
    node, outputs, clock = explorer
    for ts in (9.6, 9.725, 9.85, 9.975):
        node.observe_center(ts, np.array([2.25, 0.]), 2.25)
    node.tick()
    node.map.pose[0] = .55
    clock.seconds = node.scan_t = node.frame_t = 13.
    node.tick()
    assert node.target is not None and outputs['/cmd_vel'][-1].linear.x > 0
    clock.seconds = node.scan_t = node.frame_t = 18.
    node.tick()
    assert node.target is None and outputs['/cmd_vel'][-1].linear.x == 0


def test_image_pose_interpolates_short_yaw_arc_and_rejects_stale_data():
    history = [(1., np.array([0., 0., math.pi - .1])),
               (1.1, np.array([.02, .04, -math.pi + .1]))]
    got = nav.pose_at(history, 1.05)
    np.testing.assert_allclose(got[:2], [.01, .02], atol=1e-8)
    assert np.isclose(abs(got[2]), math.pi)
    assert nav.pose_at(history, 1.5) is None


def test_floor_projection_compensates_roll_and_pitch_with_camera_offset():
    from scipy.spatial.transform import Rotation
    t = np.linspace(0, 2 * math.pi, 150)
    center = np.array([1.25, .14])
    xyz = np.c_[center + .4 * np.c_[np.cos(t), np.sin(t)], np.full(len(t), -.22)]
    attitude = Rotation.from_euler('xyz', [.10, .06, 0.])
    camera = attitude.inv().apply(xyz) - [.32715, 0., .04297]
    pixels = [640, 360] - (640 / np.tan(2.094/2)) * camera[:, 1:] / camera[:, :1]
    got = nav.floor_center(pixels, 1280, 720, pitch=.06, roll=.10)
    np.testing.assert_allclose(got, center, atol=.005)


@pytest.mark.parametrize('distance, y', [(1.05, 0.), (1.50, 0.), (1.9, .27), (.75, -.05)])
def test_center_fit_uses_visible_arcs_on_both_sides_of_the_gripper(distance, y):
    import cv2
    t = np.linspace(0, math.tau, 400)
    depth = np.maximum(distance + .4 * np.cos(t) - .32715, .1)
    lateral = y + .4 * np.sin(t)
    f = 640 / np.tan(2.094/2)
    pixels = np.c_[640 - f*lateral/depth, 360 + f*.26297/depth]
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.fillPoly(image, [pixels.round().astype(np.int32)], (255, 0, 255))
    # Mask the middle of the disc, preserving only the outer arcs.
    image[:, 610:670] = 0
    contour = nav.magenta(image)
    assert contour is not None
    got = nav.floor_center(contour[-1], 1280, 720)
    assert got is not None
    np.testing.assert_allclose(got, [distance, y], atol=.045)


def test_level_camera_recovers_disc_position_with_visible_vertical_rim():
    import cv2
    angle = np.linspace(0, math.tau, 400)
    x = 1.60 + .40*np.cos(angle) - .32715
    y = .40*np.sin(angle)
    f = 640 / np.tan(2.094/2)
    edges = np.vstack([np.c_[640 - f*y/x, 360 + f*z/x] for z in (.26297, .28297)])
    image = np.zeros((720, 1280, 3), np.uint8)
    cv2.fillConvexPoly(image, cv2.convexHull(edges.round().astype(np.int32)), (255, 121, 255))
    arc = nav.magenta(image)
    got = nav.floor_center(arc[-1], 1280, 720, body_height=.22)
    np.testing.assert_allclose(got, [1.60, 0.], atol=.025)
