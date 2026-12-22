"""CHAMP can resume walking after the measured stand posture has settled."""

import pytest
rclpy = pytest.importorskip('rclpy')
from nav_msgs.msg import Odometry
from me332_go2.champ_adapter import ChampAdapter


def feed_stable_pose(node, height):
    for tick in range(32):
        odom = Odometry()
        odom.header.stamp.sec = tick // 20
        odom.header.stamp.nanosec = (tick % 20) * 50_000_000
        odom.pose.pose.position.z = height
        odom.pose.pose.orientation.w = 1.0
        node.on_odom(odom)


@pytest.mark.parametrize('height, ready', [(0.2615, True), (0.21, False), (0.34, False)])
def test_stable_standing_height_allows_walk_without_accepting_extreme_height(height, ready):
    rclpy.init()
    node = ChampAdapter()
    try:
        feed_stable_pose(node, height)
        assert node.walk_ready is ready
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_live_posture_freezes_reverses_and_clamps_without_restarting(monkeypatch):
    from geometry_msgs.msg import Twist
    from std_srvs.srv import SetBool
    import time

    rclpy.init(args=[])
    node = ChampAdapter()
    clock = 0.
    heights, velocities = [], []
    limits = []
    monkeypatch.setattr(node.height_limit, "publish", lambda msg: limits.append(msg.data))
    monkeypatch.setattr(time, 'monotonic', lambda: clock)
    monkeypatch.setattr(node, 'fresh_odom', lambda: True)
    monkeypatch.setattr(node.body_pose, 'publish', lambda msg: heights.append(msg.position.z))
    monkeypatch.setattr(node.velocity, 'publish', velocities.append)

    def advance(ticks, vz=None, vx=0.):
        nonlocal clock
        for _ in range(ticks):
            if vz is not None:
                twist = Twist()
                twist.linear.z, twist.linear.x = vz, vx
                node.on_twist(twist)
            clock = round(clock + .05, 2)
            odom = Odometry()
            odom.header.stamp.sec = int(clock)
            odom.header.stamp.nanosec = round((clock - int(clock)) * 1e9)
            odom.pose.pose.orientation.w = 1.
            odom.pose.pose.position.z = .24 + node.height_offset
            node.on_odom(odom)

    try:
        advance(30, 0.)
        assert node.walk_ready
        advance(5, -.06)
        assert node.height_offset == pytest.approx(-.015)
        assert not node.walk_ready
        advance(10, 0.)
        assert len(heights) == 5
        advance(2, .06)
        assert node.height_offset == pytest.approx(-.009)
        advance(25, -.06)
        assert node.height_offset == pytest.approx(-.045)
        at_bottom = len(heights)
        advance(6, -.06)
        assert len(heights) == at_bottom
        advance(25, .06)
        assert node.height_offset == 0.
        at_top = len(heights)
        advance(6, .06)
        assert len(heights) == at_top
        assert limits == ["stand", "partial", "crouch", "partial", "stand"]
        assert all(v.linear.z == 0. for v in velocities)
        advance(3, -.06)
        advance(10)
        frozen = node.height_offset
        assert -.045 < frozen < 0.
        advance(5)
        assert node.height_offset == frozen
        # Walking can only raise the body while the walk request is still fresh.
        advance(2, 0., .12)
        assert frozen < node.height_offset < 0. and velocities[-1].linear.x == 0.
        partial = node.height_offset
        advance(6, 0.)
        assert node.height_offset == partial
        advance(40, 0., .12)
        assert node.height_offset == 0. and velocities[-1].linear.x == .12
        # Existing one-shot posture commands remain independent of velocity refresh.
        advance(4, -.06)
        node.on_stand(SetBool.Request(data=True), SetBool.Response())
        advance(10, 0.)
        assert node.height_offset == 0.
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
