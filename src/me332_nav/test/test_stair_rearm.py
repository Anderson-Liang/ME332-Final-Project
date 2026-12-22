from types import SimpleNamespace

from me332_nav.stairs import STAIR_COURSES, StairSample
from me332_nav.stairs_navigator import StairsNavigator
from std_srvs.srv import Trigger


def test_rearm_refuses_far_landing_then_requires_new_baseline():
    nav = StairsNavigator.__new__(StairsNavigator)
    nav.state = 'succeeded'
    nav.course_name = 'long'
    nav.course = STAIR_COURSES['long']
    nav.rl = True
    nav.controller_mode = 'champ'
    nav.mode_target = None
    nav.gait_status = 'idle'
    nav.value = lambda name: {'autostart': False, 'crossing_speed': .20,
                              'require_gait_ready': True}[name]
    nav.fresh_pose = lambda: True
    nav.report = lambda state, *args: setattr(nav, 'state', state)
    nav.pose = StairSample(55., 6.20, .80, .34, 0.)
    nav.baseline = [nav.pose]
    nav.witness = SimpleNamespace(done=True)
    nav.landing_guard = SimpleNamespace(reset=lambda: None)
    nav.heading_recovery = None
    nav.start_time = 10.
    nav.landing_since = nav.stair_entry_since = None
    assert not nav.request_rearm(None, Trigger.Response()).success
    nav.pose = StairSample(96., .80, .80, .34, 0.)
    nav.controller_mode = 'rl'
    assert not nav.request_rearm(None, Trigger.Response()).success
    nav.controller_mode = 'champ'
    # ROS retains this callback across the rearm service call.
    from me332_nav.cargo_safety import CargoSafety
    nav.cargo_safety = CargoSafety(nav.stair_terrain_height)
    prior_monitor = nav.cargo_safety
    callback = nav.receive_arm_observations
    assert nav.request_rearm(None, Trigger.Response()).success
    assert nav.state == 'settling' and not nav.baseline and nav.witness is None
    assert nav.cargo_safety is not prior_monitor
    callback(SimpleNamespace(data='me332_blue_cube'))
    assert nav.cargo_safety.held == 'me332_blue_cube'
    assert nav.cargo_safety.observed_at is not None
    assert prior_monitor.observed_at is None
    assert not nav.request_start(None, Trigger.Response()).success


def test_ros_arm_subscription_updates_fresh_monitor_after_rearm():
    import rclpy
    from std_msgs.msg import String

    rclpy.init()
    nav = StairsNavigator()
    try:
        callback = next(sub.callback for sub in nav.subscriptions
                        if sub.topic_name == '/me332/arm/observations')
        previous = nav.cargo_safety
        callback(String(data='empty'))
        assert previous.held == 'empty'
        nav.state = 'succeeded'
        nav.controller_mode = 'champ'
        nav.gait_status = 'idle'
        nav.fresh_pose = lambda: True
        nav.pose = StairSample(96., .80, .80, .34, 0.)
        assert nav.request_rearm(None, Trigger.Response()).success
        current = nav.cargo_safety
        assert current is not previous and current.observed_at is None
        callback(String(data='me332_blue_cube'))
        assert current.held == 'me332_blue_cube' and current.observed_at is not None
        assert previous.held == 'empty'
    finally:
        nav.destroy_node()
        rclpy.shutdown()
