import math
import time

import pytest

rclpy = pytest.importorskip("rclpy")
from rclpy.parameter import Parameter

from me332_interaction.motion import GestureMotion


def test_walk_distance_rejects_out_of_range_and_nonfinite_values():
    rclpy.init(args=[])
    node = GestureMotion()
    try:
        assert node.has_parameter("walk_distance_m")
        for distance in (0.01, 0.60):
            assert node.set_parameters([Parameter("walk_distance_m", value=distance)])[0].successful
        for distance in (-0.5, 0.0, 0.009, 0.601, math.inf, math.nan):
            assert not node.set_parameters([Parameter("walk_distance_m", value=distance)])[0].successful
        assert node.get_parameter("walk_distance_m").value == 0.60
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize("gesture, direction", [("summon", 1), ("dismiss", -1)])
@pytest.mark.parametrize("override, target", [(False, 0.24), (True, 0.50)])
def test_walk_stops_at_distance_selected_at_start(monkeypatch, gesture, direction, override, target):
    args = ["--ros-args", "-p", "walk_distance_m:=0.50"] if override else []
    rclpy.init(args=args)
    node = GestureMotion()
    try:
        commands = []
        monkeypatch.setattr(node.velocity, "publish", commands.append)
        node.goal, node.phase = gesture, "verifying_posture"
        node.standing_z, node.settled_since = 0.24, 0.0
        node.deadline = time.monotonic() + 45

        def tick_at(progress):
            # The standard maze starts with Go2 facing along the negative Y axis.
            node.pose = (0., -direction * progress, 0.24, -math.pi / 2, 0., 1., time.monotonic())
            node.tick()

        tick_at(0.)
        tick_at(target - 0.01)
        assert node.phase == "walking"
        assert commands[-1].linear.x == direction * 0.12
        if override:
            assert node.set_parameters([Parameter("walk_distance_m", value=0.60)])[0].successful
        tick_at(target)
        assert node.phase == "succeeded"
        assert commands[-1].linear.x == 0.
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize('direction', [1, -1])
def test_champ_walk_ramps_tracks_straight_and_stops_before_reporting_success(monkeypatch, direction):
    rclpy.init(args=['--ros-args', '-p', 'hybrid_control:=true',
                     '-p', 'walk_distance_m:=0.5', '-p', 'walk_speed_mps:=0.18'])
    node = GestureMotion()
    try:
        commands = []
        monkeypatch.setattr(node.velocity, 'publish', commands.append)
        node.goal = 'summon' if direction > 0 else 'dismiss'
        node.phase = 'verifying_posture'
        node.standing_z, node.settled_since = .24, 0.
        node.deadline = time.monotonic() + 40.

        def tick(sim, progress, yaw=0.):
            node.pose = (direction*progress, 0., .24, yaw, 0., sim, time.monotonic())
            node.tick()

        tick(1., 0.)
        tick(1.1, .001)
        assert 0. < direction*commands[-1].linear.x < .18
        tick(2., .13, .03)
        assert direction*commands[-1].linear.x == .18
        assert commands[-1].angular.z == 0.  # Leave steering to CHAMP's straight tracker.
        tick(4., .48)
        assert 0. < direction*commands[-1].linear.x < .18
        tick(4.2, .503)
        assert commands[-1].linear.x == 0. and node.goal is not None
        tick(4.8, .51)
        assert node.phase == 'succeeded' and node.goal is None
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_champ_walk_allows_slow_rendering_but_not_an_unbounded_walk(monkeypatch):
    rclpy.init(args=['--ros-args', '-p', 'hybrid_control:=true',
                     '-p', 'walk_distance_m:=0.5', '-p', 'walk_speed_mps:=0.18'])
    node = GestureMotion()
    try:
        wall = time.monotonic()
        monkeypatch.setattr(time, 'monotonic', lambda: wall)
        node.goal, node.phase = 'summon', 'verifying_posture'
        node.standing_z, node.settled_since = .24, 0.
        node.deadline = wall + 45.
        node.pose = (0., 0., .24, 0., 0., 1., wall)
        node.tick()
        wall += 47.
        node.pose = (.44, 0., .24, 0., 0., 5., wall)
        node.tick()
        assert node.phase == 'walking'
        node.pose = (.45, 0., .24, 0., 0., 15., wall)
        node.tick()
        assert node.phase == 'failed'
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_walk_speed_defaults_to_the_validated_rate():
    rclpy.init(args=[])
    node = GestureMotion()
    try:
        assert node.get_parameter("walk_speed_mps").value == 0.12
        limits = node.describe_parameter("walk_speed_mps").floating_point_range[0]
        assert limits.from_value == 0.01
        assert limits.to_value == 0.20
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_walk_speed_can_change_between_requests_but_rejects_values_outside_limits():
    rclpy.init(args=[])
    node = GestureMotion()
    try:
        for speed in (0.085, 0.15, 0.20):
            assert node.set_parameters([Parameter("walk_speed_mps", value=speed)])[0].successful
            assert node.get_parameter("walk_speed_mps").value == speed
        for speed in (0.0, -0.01, 0.201, float("nan")):
            assert not node.set_parameters([Parameter("walk_speed_mps", value=speed)])[0].successful
        assert node.get_parameter("walk_speed_mps").value == 0.20
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_controller_reports_idle_only_with_fresh_odometry_and_posture_service(monkeypatch):
    rclpy.init(args=[])
    node = GestureMotion()
    try:
        assert node.phase == 'waiting_for_base'
        monkeypatch.setattr(node.posture, 'service_is_ready', lambda: True)
        node.tick()
        assert node.phase == 'waiting_for_base'
        monkeypatch.setattr(node, 'fresh_pose', lambda: True)
        node.tick()
        assert node.phase == 'idle'
        monkeypatch.setattr(node.posture, 'service_is_ready', lambda: False)
        node.tick()
        assert node.phase == 'waiting_for_base'
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
