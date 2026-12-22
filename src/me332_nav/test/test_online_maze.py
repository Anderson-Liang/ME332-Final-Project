"""Sensor-only fixtures. No course file or goal coordinates are required."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from me332_nav.lidar_search import Mapping, cell, line_cells, path_clear
from me332_nav.maze_mapper import exposure_pose
from me332_nav.maze_sensing import integrate_scan, red_ball
from me332_nav.online_maze import OnlineMaze, Openings


def test_startup_names_the_missing_sensor_and_recovers_when_data_arrives():
    from me332_nav.navigator import Navigator

    node = Mock()
    node.follower = node.goal_gait = None
    node.state = 'waiting_for_odom'
    node.body_tilt, node.tilt_guard.limit, node.odom_sim_time = 0., .4, 2.
    node.get_clock().now().nanoseconds = 2_000_000_000
    node.odometry_available.return_value = True
    node.online.ready.return_value = False
    node.online.pickup = ((.3, 0.), 0.)
    node.readiness_status.side_effect = lambda: Navigator.readiness_status(node)
    node.set_status.side_effect = lambda state: setattr(node, 'state', state)

    Navigator.control(node)
    assert node.state == 'waiting_for_lidar_map'
    Navigator.control(node)
    node.set_status.assert_called_once()
    node.online.ready.return_value = True
    node.online.pickup = None
    Navigator.control(node)
    assert node.state == 'waiting_for_red_ball'
    node.online.pickup = ((.3, 0.), 0.)
    Navigator.control(node)
    assert node.state == 'idle'
    node.odometry_available.return_value = False
    Navigator.control(node)
    assert node.state == 'waiting_for_odom'
    node.state = 'succeeded'
    Navigator.control(node)
    assert node.state == 'succeeded'


def test_sensor_registration_interpolates_turns_and_stops_on_odom_gaps():
    first = Rotation.from_euler('z', 179, degrees=True).as_quat()
    last = Rotation.from_euler('z', -179, degrees=True).as_quat()
    history = [(2., np.zeros(3), first), (2.1, np.ones(3), last)]
    position, attitude = exposure_pose(history, 2.05)
    assert position == pytest.approx([.5, .5, .5])
    assert attitude.apply([1, 0, 0]) == pytest.approx([-1, 0, 0])
    assert exposure_pose(history, 2.11) is None
    history.append((3., np.ones(3), last))
    assert exposure_pose(history, 2.5) is None


def test_both_flat_mazes_report_the_foot_lift_only_after_champ_acknowledges_it():
    from concurrent.futures import Future
    from me332_nav.goal_gait import GoalGait
    from me332_nav.navigator import Navigator

    changes = []
    client = Mock()
    service_calls = [Future(), Future()]
    client.set_parameters.side_effect = service_calls
    node = SimpleNamespace(goal_gait=GoalGait(client, Mock()), odom_sim_time=1.2,
                           latest_pose=SimpleNamespace(x=0., y=0.),
                           online=SimpleNamespace(goal=(.50, 0.)),
                           on_goal_approach=lambda: True, odometry_available=lambda: True,
                           report_progress=changes.append)
    node.goal_gait.disc.hits.extend([(1., .52), (1.125, .51)])
    Navigator.update_goal_gait(node)
    assert not changes
    for i, height in enumerate((5, 3)):
        service_calls[i].set_result(SimpleNamespace(results=[SimpleNamespace(successful=True)]))
        Navigator.update_goal_gait(node)
        assert len(changes) == i+1 and f'{height} cm' in changes[-1]
        node.latest_pose.x = .42
        Navigator.update_goal_gait(node)
        assert len(changes) == i+1


def test_live_navigation_uses_observed_goal_and_stops_on_stale_maps():
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import OccupancyGrid
    from me332_nav.controller import Pose
    from me332_nav.lidar_search import ORIGIN, RES, SIZE

    plans = []
    node = SimpleNamespace(create_subscription=lambda *args: None,
                           create_publisher=lambda *args: SimpleNamespace(publish=plans.append),
                           get_logger=lambda: SimpleNamespace(info=lambda text: None))
    updates = []
    live = OnlineMaze(node, notify=updates.append)
    pose = Pose(2., 1., 0.)
    live.begin(pose)
    assert live.goal is None and not live.ready(1.)
    msg = OccupancyGrid()
    msg.header.frame_id = 'odom'
    msg.header.stamp.sec = 1
    msg.info.resolution = RES
    msg.info.width = msg.info.height = SIZE
    msg.info.origin.position.x = msg.info.origin.position.y = ORIGIN
    values = np.full((SIZE, SIZE), -1, np.int8)
    i, j = cell((pose.x, pose.y))
    values[j-8:j+8, i-5:i+20] = 0
    msg.data.frombytes(values.tobytes())
    live.on_map(msg)
    assert live.grid[i+16, j] < 0 and live.grid[i, j+16] == 0
    assert not live.docking
    observed = PoseStamped(header=msg.header)
    observed.pose.position.x, observed.pose.position.y = 2.93, 1.02
    live.on_landmark('goal', observed)
    assert live.step(pose, 1.1).linear > 0
    assert live.docking and plans[-1].poses[-1].pose.position == observed.pose.position
    assert len(updates) == 1 and '紫圈' in updates[0]
    live.step(pose, 1.15)
    assert len(updates) == 1
    stale = live.step(pose, 2.)
    assert not stale.done and stale.linear == stale.lateral == stale.angular == 0.
    with pytest.raises(RuntimeError, match='No fresh lidar grid'):
        live.step(pose, 6.)


def test_disc_approach_settles_excessive_rocking_without_pausing_normal_strides():
    from std_msgs.msg import Header

    from me332_nav.controller import Command, Pose

    live = OnlineMaze(Mock())
    live.header = Header(frame_id="odom")
    live.grid = np.full_like(Mapping().grid, -1)
    live.map_time = live.goal_time = 11.
    live.goal = (1., 2.)
    live.begin(Pose(0., 2., 0.))
    assert live.step(Pose(0., 2., 0.), 11., tilt=.21).linear > 0.
    rim = Pose(.73, 2., 0.)
    assert live.step(rim, 11.05, tilt=.08).linear > 0.
    assert live.step(rim, 11.1, tilt=.19) == Command(0., 0.)
    assert live.step(rim, 11.48, tilt=.03) == Command(0., 0.)
    live.map_time = 11.5
    assert live.step(rim, 11.6, tilt=.03).linear > 0.
    assert live.step(rim, 11.7, tilt=.19).linear > 0.
    live.map_time = 12.3
    assert live.step(rim, 12.3, tilt=.19) == Command(0., 0.)


def test_only_a_short_observed_exit_from_the_goal_clearance_margin_is_allowed():
    from std_msgs.msg import Header

    from me332_nav.controller import Pose
    from me332_nav.lidar_search import xy

    live = OnlineMaze(Mock())
    live.header = Header(frame_id="odom")
    # The base slipped towards a wall corner, 2 cells away on both axes.
    # The first step towards the previously observed disc increases clearance.
    p = (134, 151)
    pose = Pose(*xy(p), -math.pi/2)
    live.begin(pose)
    live.grid = Mapping().grid
    live.grid[124:140, 140:158] = -1
    live.map_time = live.goal_time = 8.
    live.goal = tuple(xy((130, 145)))
    assert live.step(pose, 8.).linear > 0 and live.docking
    live.grid[136:, 153:] = 10
    cmd = live.step(pose, 8.1)
    assert 0 < cmd.linear <= .14 and -.14 <= cmd.lateral < 0 and cmd.angular == 0.
    assert live.step(pose, 8.8).linear == 0.  # A stale scan must still stop motion.
    # No recovery over unknown cells, through a wall or into a tight corner.
    for obstacle, value in [((133, 150), 0), ((133, 151), 0), ((131, 147), 10),
                            ((135, 152), 10), ((132, 149), 10)]:
        live.grid[obstacle] = value
        cmd = live.step(pose, 8.2)
        assert cmd.linear == cmd.lateral == cmd.angular == 0.
        live.grid[obstacle] = -1


def test_rviz_scan_keeps_only_real_hits():
    from sensor_msgs.msg import LaserScan
    from me332_nav.lidar_view import scan_lines

    scan = LaserScan(angle_min=0., angle_increment=.01, range_min=.05, range_max=10.)
    scan.header.frame_id = 'lidar_scan'
    scan.ranges = [float('inf')] * 360
    scan.ranges[0], scan.ranges[120], scan.ranges[240] = 1.3, float('nan'), 10.
    lines = scan_lines(scan)
    assert lines.header == scan.header
    assert len(lines.points) == 2
    assert lines.points[1].x == pytest.approx(1.3)


def test_rviz_costmap_matches_planner_margin_and_preserves_map():
    from nav_msgs.msg import OccupancyGrid
    from me332_nav.lidar_search import RES, traversable
    from me332_nav.lidar_view import clearance_costmap

    grid = OccupancyGrid()
    grid.header.frame_id = 'odom'
    grid.header.stamp.sec = 8
    grid.info.resolution = RES
    grid.info.origin.position.x = -12.
    grid.info.origin.orientation.w = 1.
    grid.info.height, grid.info.width = 7, 12
    cells = np.zeros((7, 12), np.int8)
    cells[1, 2], cells[2, 2] = 100, -1
    grid.data.frombytes(cells.tobytes())
    overlay = clearance_costmap(grid)
    assert overlay.header == grid.header and overlay.info == grid.info
    assert grid.data.tobytes() == cells.tobytes()
    costs = np.frombuffer(overlay.data, np.int8).reshape(cells.shape)
    assert costs[1, 2:11].tolist() == [100, 99, 99, 99, 98, 67, 35, 3, 0]
    assert costs[2, 2] == -1
    planner_grid = np.where(cells == 0, -1, np.where(cells == 100, 10, 0)).T
    safe, _ = traversable(planner_grid)
    np.testing.assert_array_equal((costs >= 0) & (costs < 99), safe.T)


def test_rviz_costmap_skips_unsubscribed_scans_and_has_no_phantom_walls():
    from nav_msgs.msg import OccupancyGrid
    from me332_nav.lidar_search import RES
    from me332_nav.lidar_view import LidarView

    node = Mock()
    costmap, rays = Mock(), Mock()
    node.create_publisher.side_effect = [costmap, rays]
    view = LidarView(node, 1)
    node.create_publisher.assert_any_call(OccupancyGrid, '/maze/costmap', 1)
    grid = OccupancyGrid()
    grid.info.resolution = RES
    grid.info.height, grid.info.width = 2, 3
    grid.data = [0, -1, -1, 0, 0, -1]
    rays.get_subscription_count.return_value = 0
    costmap.get_subscription_count.return_value = 0
    view.publish(None, grid)
    costmap.publish.assert_not_called()
    costmap.get_subscription_count.return_value = 1
    view.publish(None, grid)
    assert costmap.publish.call_args.args[0].data == grid.data
    rays.publish.assert_not_called()


def test_mapping_starts_unknown_and_only_clears_the_measured_corridor():
    grid = Mapping().grid
    assert not grid.any()
    bearings = np.linspace(-1.7, 1.7, 640)
    xyz = np.array([1., -.4, .24])
    assert integrate_scan(grid, xyz, Rotation.identity(), bearings, np.full(640, 1.5), 10.)
    assert path_clear(grid, [cell((1., -.4)), cell((2., -.4))])
    assert grid[cell((2.9, -.4))] == 0
    assert not path_clear(grid, [cell((2.78, -.4))])
    assert grid[cell((.4, -.4))] == 0
    before = grid.copy()
    assert not integrate_scan(grid, xyz, Rotation.identity(), bearings, np.full(640, np.nan), 10.)
    np.testing.assert_array_equal(grid, before)


@pytest.mark.parametrize('occluded', [False, True])
def test_red_ball_pickup_uses_camera_projection_and_body_pose(occluded):
    rgb = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(rgb, (471, 514), 27, (154, 0, 0), -1)
    if occluded:
        # At the Go2 lens height a folded finger cuts through the red ball.
        rgb[:, 466:483] = 0
    xyz = np.array([2., -1., .258])
    point = red_ball(rgb, xyz, Rotation.from_euler('z', math.pi/2))
    assert point == pytest.approx((1.72, -.06), abs=.025)
    assert red_ball(rgb[:, :, ::-1], xyz, Rotation.identity()) is None


def test_red_ball_projection_tracks_camera_offset_during_body_tilt():
    xyz = np.array([.1, -.3, .25])
    attitude = Rotation.from_euler('xyz', [.08, -.06, .42])
    ball = np.array([1.1, -.16, .045])
    x, y, z = attitude.inv().apply(ball-xyz) - [.32715, 0., .04297]
    focal = 640 / math.tan(2.094/2)
    pixel = round(640 - focal*y/x), round(360 - focal*z/x)
    rgb = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(rgb, pixel, round(focal*.045/x), (100, 0, 0), -1)
    np.testing.assert_allclose(red_ball(rgb, xyz, attitude), ball[:2], atol=.005)


def test_two_distant_red_strips_do_not_form_a_gripper_occluded_ball():
    rgb = np.zeros((720, 1280, 3), np.uint8)
    rgb[490:542, 445:455, 0] = 255
    rgb[490:542, 489:499, 0] = 255
    assert red_ball(rgb, np.array([0., 0., .258]), Rotation.identity()) is None


@pytest.mark.parametrize('direction', [-1, 1])
def test_astar_discovers_openings_from_the_scan_and_rejects_a_ray_through_a_slit(direction):
    grid = Mapping().grid
    start = np.array([1.5, -1.5])
    explore = Openings(start)
    assert not explore.plan(grid, start, 0.)
    x, y = cell(start)
    grid[x-39:x+40, y-7:y+8] = -1
    grid[x-8*direction, y-7:y+8] = 10
    grid[x-8*direction, y-2:y+2] = -1
    route = explore.plan(grid, start, 0.)
    assert (route[-1][0]-start[0])*direction > 1.
    assert abs(route[-1][1]-start[1]) < .08
    grid[x+8*direction, y-7:y+8] = 10
    assert not explore.plan(grid, start, 0.)


@pytest.mark.parametrize("direction", [-1, 1])
def test_longer_opening_wins_on_either_side_of_a_t_junction(direction):
    grid = Mapping().grid
    start = np.array([2.1, -1.5])
    explore = Openings(start)
    fork = start - [2*explore.pitch, 0.]
    x, y = cell(fork)
    grid[x-7:x+40, y-7:y+8] = -1
    left, right = (39, 23) if direction == -1 else (23, 39)
    grid[x-7:x+8, y-left:y+right+1] = -1
    explore.visit(start - [explore.pitch, 0.])
    end = explore.plan(grid, fork, math.pi)[-1]
    assert explore.alternatives == 2
    assert end == pytest.approx(fork + [0., 2*direction*explore.pitch])
    explore.visit((fork+end)/2)
    next_goal = explore.plan(grid, end, direction*math.pi/2)[-1]
    assert explore.return_via == pytest.approx(fork)
    assert next_goal == pytest.approx(fork - [0., direction*explore.pitch])


def test_dead_end_backtracks_to_a_measured_branch_without_crossing_the_corner():
    grid = Mapping().grid
    start = np.array([.4, -.8])
    explore = Openings(start)
    x, y = cell(start)
    grid[x-7:x+40, y-7:y+8] = -1
    grid[x-7:x+8, y-7:y+24] = -1
    # The longer opening ends in a cul-de-sac. Only the junction leads out.
    end = explore.plan(grid, start, 0.)[-1]
    assert end == pytest.approx(start + [2*explore.pitch, 0.])
    assert explore.alternatives == 2 and explore.return_via is None
    explore.visit(start + [explore.pitch, 0.])
    route = explore.plan(grid, end, 0.)
    assert route[-1] == pytest.approx(start + [0., explore.pitch])
    assert explore.return_via == pytest.approx(start)
    assert not path_clear(grid, line_cells(cell(end), cell(route[-1])))
    for p, q in zip(route, route[1:]):
        assert path_clear(grid, line_cells(cell(p), cell(q)))

    # A new scan closes the branch before the robot reaches the junction.
    grid[x-7:x+8, y+10] = 10
    assert not explore.plan(grid, end, 0.)
    assert explore.return_via is None and explore.alternatives == 0


def test_blind_sector_turn_is_continuous_until_next_scan_plan_and_stops_on_stale_map():
    from me332_nav.controller import Pose
    live = OnlineMaze(Mock())
    pose = Pose(0., 0., 0.)
    live.begin(pose)
    live.grid = Mapping().grid
    live.map_time = 5.
    for t in (5., 5.05, 5.2, 5.4):
        assert live.step(pose, t).angular == -live.turn
    assert live.step(pose, 5.8).angular == 0.


def test_reversing_from_pickup_requires_an_observed_unobstructed_return():
    from std_msgs.msg import Header
    from me332_nav.controller import Pose
    live = OnlineMaze(Mock())
    live.header = Header(frame_id='odom')
    live.begin(Pose(0., 0., 0.))
    live.grid = Mapping().grid
    live.map_time = 5.
    dock = Pose(.34, .26, 0.)
    hold = live.step(dock, 5.)
    assert hold.linear == hold.lateral == hold.angular == 0.
    live.grid[150:176, 150:176] = -1
    reverse = live.step(dock, 5.1)
    assert reverse.linear < 0. and reverse.lateral < 0. and reverse.angular == 0.
    live.grid[cell((.17, .13))] = 10
    hold = live.step(dock, 5.2)
    assert hold.linear == hold.lateral == hold.angular == 0.


def test_gait_drift_during_blind_side_scan_does_not_restart_the_retreat():
    from std_msgs.msg import Header
    from me332_nav.controller import Pose
    live = OnlineMaze(Mock())
    live.header = Header(frame_id='odom')
    live.begin(Pose(0., 0., 0.))
    live.grid = Mapping().grid
    live.grid[153:168, 153:168] = -1
    live.map_time = 5.
    assert live.step(Pose(.34, .26, 0.), 5.).linear < 0.
    assert live.step(Pose(.02, .05, 0.), 5.1).angular == -live.turn
    drift = live.step(Pose(-.14, .03, -.12), 5.3)
    assert drift.angular == -live.turn
    assert drift.linear == drift.lateral == 0.
