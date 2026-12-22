import math

import pytest
from me332_nav.controller import Pose, WaypointFollower


@pytest.mark.parametrize('yaw,dx,dy', [
    (3 * math.pi / 4, 0., -.53), (-3 * math.pi / 4, 0., .53),
    (math.pi / 4, 0., .53), (-math.pi / 4, 0., -.53),
    (0., 1., 0.), (0., 0., 1.), (.2, .12, .02), (.9, -.03, .16),
])
@pytest.mark.parametrize('limit,gain', [(.16, 1.), (.12, 2.), (.15, 2.)])
def test_body_axis_limits_preserve_world_direction(yaw, dx, dy, limit, gain):
    pose = Pose(-1., -3.7, yaw)
    follower = WaypointFollower([(pose.x + dx, pose.y + dy)], yaw,
                                max_linear=.16, max_lateral=.10)
    command = follower.motion(pose, (pose.x + dx, pose.y + dy), .1, limit, gain)
    wx = math.cos(yaw) * command.linear - math.sin(yaw) * command.lateral
    wy = math.sin(yaw) * command.linear + math.cos(yaw) * command.lateral
    assert abs(wx * dy - wy * dx) < 1e-12
    assert wx * dx + wy * dy > 0
    assert abs(command.linear) <= .16 + 1e-12
    assert abs(command.lateral) <= .10 + 1e-12
    assert max(abs(command.linear), abs(command.lateral)) <= limit + 1e-12
    assert command.angular == .1


def test_near_target_stops_translation():
    follower = WaypointFollower([(0., 0.)], 0.)
    command = follower.motion(Pose(0., 0., 0.), (.017, 0.), .1, .12, 2.)
    assert command.linear == command.lateral == 0.
    assert command.angular == .1
