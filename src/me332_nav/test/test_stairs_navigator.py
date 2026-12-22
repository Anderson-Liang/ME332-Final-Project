import unittest
from types import SimpleNamespace

from geometry_msgs.msg import Twist

from me332_nav.stairs import STAIR_COURSES, StairSample
from me332_nav.stairs_navigator import StairsNavigator


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class StairsNavigatorLandingTest(unittest.TestCase):
    def make_navigator(self, gait_status="settling"):
        navigator = StairsNavigator.__new__(StairsNavigator)
        navigator.rl = True
        navigator.course = STAIR_COURSES["long"]
        navigator.gait_status = gait_status
        navigator.landing_since = None
        navigator.finish_recovery_started = None
        navigator.finish_recovery_authorized = False
        navigator.mode_target = None
        navigator.controller_mode = 'rl'
        navigator.crossing = None
        navigator.switcher = SimpleNamespace(current='rl', active={'stair_leg_controller'})
        navigator.witness = SimpleNamespace(ground_z=0.337)
        navigator.velocity = FakePublisher()
        navigator.state = "settling_after_descent"
        navigator.reports = []
        navigator.finished = []
        navigator.value = lambda name: {
            "require_gait_ready": True,
            "finish_recovery_speed": .14,
            "finish_recovery_timeout": 8.,
        }[name]
        navigator.report = lambda state, detail="": navigator.reports.append((state, detail))
        def finish(state, detail):
            navigator.velocity.publish(Twist())
            navigator.finished.append((state, detail))

        navigator.finish = finish
        navigator.publish_evidence = lambda record: setattr(navigator, "landing_evidence", record)
        return navigator

    def test_landing_refuses_rl_recovery_motion_on_flat_ground(self):
        navigator = self.make_navigator("idle")
        short_pose = StairSample(38.25, 5.994, 0.756, 0.337, 0.018)

        navigator.settle_at_finish(short_pose)
        self.assertEqual(navigator.velocity.messages[-1].linear.x, 0.0)
        self.assertEqual(navigator.finished[0][0], "failed")
        self.assertIn("exclusive CHAMP ownership", navigator.finished[0][1])

    def test_landing_waits_for_idle_and_grounded_pose_before_finishing(self):
        navigator = self.make_navigator("walking")
        navigator.settle_at_finish(StairSample(39.0, 6.10, 0.756, 0.337, 0.018))
        self.assertEqual(navigator.velocity.messages[-1].linear.x, 0.0)
        self.assertIsNone(navigator.landing_since)

        navigator.gait_status = "idle"
        navigator.settle_at_finish(StairSample(39.1, 6.10, 0.756, 0.337, 0.018))
        self.assertAlmostEqual(navigator.landing_since, 39.1)
        navigator.settle_at_finish(StairSample(39.55, 6.10, 0.756, 0.337, 0.018))
        self.assertEqual(navigator.finished[0][0], "succeeded")


if __name__ == "__main__":
    unittest.main()


def test_controller_switch_requires_crossing_authorization():
    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.rl = True
    navigator.controller_mode = 'rl'
    navigator.mode_target = None
    navigator.crossing = SimpleNamespace(pending=None)
    navigator.velocity = FakePublisher()
    navigator.mode_pub = FakePublisher()
    navigator.switcher = SimpleNamespace(start=lambda target: None)
    navigator.report = lambda *args: None
    navigator.finish = lambda *args: None

    # A controller request without measured support must fail closed.
    assert not navigator.request_controller('champ')
    assert navigator.mode_target is None

    starts = []
    navigator.crossing.pending = 'champ'
    navigator.switcher.start = starts.append
    assert navigator.request_controller('champ')
    assert starts == ['champ']
    assert navigator.mode_target == 'champ'


def test_autostart_begins_champ_approach_without_rl_handoff():
    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.pose = StairSample(3., .8, .8, .24, 0.)
    navigator.baseline = [StairSample(1., .8, .8, .24, 0.), StairSample(2., .8, .8, .24, 0.)]
    navigator.gait_status = 'idle'
    navigator.rl = True
    navigator.fresh_pose = lambda: True
    navigator.ready_pose = lambda: True
    navigator.value = lambda name: {'require_gait_ready': True, 'startup_settle_time': 2., 'autostart': True}[name]
    navigator.report = lambda *args: None
    requests = []
    navigator.request_controller = lambda target: requests.append(target)
    begun = []
    navigator.begin = lambda: begun.append(True)
    navigator.prepare()
    assert requests == []
    assert begun == [True]


def test_manual_start_begins_champ_approach_without_rl_handoff():
    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.state = 'idle'
    navigator.rl = True
    navigator.fresh_pose = lambda: True
    navigator.ready_pose = lambda: True
    begun = []
    navigator.begin = lambda: begun.append(True)
    requests = []
    navigator.request_controller = lambda target: requests.append(target)
    response = SimpleNamespace(success=False, message='')

    result = navigator.request_start(None, response)

    assert result.success
    assert requests == []
    assert begun == [True]


def test_failure_on_stairs_stops_without_switching_to_champ():
    from me332_nav.stair_crossing import StairCrossing

    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.rl = True
    navigator.controller_mode = 'rl'
    navigator.crossing = StairCrossing(STAIR_COURSES['long'])
    navigator.crossing.switched('rl')
    navigator.velocity = FakePublisher()
    reports, switches = [], []
    navigator.report = lambda *args: reports.append(args)
    navigator.request_controller = lambda *args, **kwargs: switches.append(args)

    navigator.finish('failed', 'stair obstruction')

    assert navigator.velocity.messages[-1].linear.x == 0.
    assert reports and reports[0][0] == 'failed'
    assert 'confirmed_phase_mode=rl' in reports[0][1]
    assert 'switch_target=none' in reports[0][1]
    assert 'actual_controller_state=unknown' in reports[0][1]
    assert 'location=unknown' in reports[0][1]
    assert navigator.crossing.traversal.stopped
    assert switches == []


def test_success_requires_all_four_shared_controller_transitions():
    from me332_nav.stair_crossing import StairCrossing

    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.rl = True
    navigator.controller_mode = 'rl'
    navigator.crossing = StairCrossing(STAIR_COURSES['long'])
    navigator.crossing.switched('rl')
    navigator.velocity = FakePublisher()
    navigator.reports = []
    navigator.report = lambda *args: navigator.reports.append(args)
    switches = []
    navigator.request_controller = lambda *args, **kwargs: switches.append(args)

    navigator.finish('succeeded', 'apparently arrived')

    assert navigator.reports[-1][0] == 'failed'
    assert 'four verified controller transitions' in navigator.reports[-1][1]
    assert navigator.crossing.traversal.stopped
    assert switches == []


def test_short_stair_navigator_passes_loaded_feet_to_the_height_witness():
    from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, inverse_leg
    from me332_nav.stair_crossing import StairCrossing
    from me332_nav.stairs import StairWitness

    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.course = STAIR_COURSES['isolated_east']
    navigator.crossing = StairCrossing(navigator.course)
    navigator.witness = StairWitness(.237, course=navigator.course)
    events = []
    # At progress=-.11 the two front feet lie near the centre of tread01.
    for now in (10., 10.1, 10.2, 10.31):
        header = SimpleNamespace(stamp=SimpleNamespace(
            sec=int(now), nanosec=round(now % 1 * 1e9)))
        feet = (Point(.19, -.14, -.28), Point(.19, .14, -.28),
                Point(-.19, -.14, -.28), Point(-.19, .14, -.28))
        positions = [angle for leg, foot in enumerate(feet)
                     for angle in inverse_leg(leg, foot)]
        navigator.crossing.receive_joints(SimpleNamespace(
            header=header, name=list(JOINTS), position=positions))
        navigator.crossing.receive_loads(SimpleNamespace(
            header=header, joint_names=['foot_force'], interface_values=[
                SimpleNamespace(interface_names=[f'{leg}_foot_force' for leg in LEGS],
                                values=[10.] * 4)]))
        navigator.crossing.update(
            now, Point(-2.995, -3.6, .40), Quaternion(0., 0., 0., 1.), 0., 0., True)
        navigator.handoff_pose = (now, Point(-2.995, -3.6, .40),
                                  Quaternion(0., 0., 0., 1.), 0., 0.)
        pose = StairSample(now, -.11, 0., .40, 0.)
        event = navigator.observe_stair_evidence(pose)
        if event is not None:
            events.append(event)
    assert len(events) == 1
    assert events[0].surface == 'ascending_1'
    assert events[0].supporting_legs == ('FR', 'FL')


def test_failed_handoff_reports_target_and_does_not_assert_actual_owner():
    from me332_nav.stair_crossing import StairCrossing

    for error in ('manager unavailable', 'support failed after controller switch'):
        navigator = StairsNavigator.__new__(StairsNavigator)
        navigator.crossing = StairCrossing(STAIR_COURSES['long'])
        navigator.crossing.switched('rl')
        navigator.crossing.pending = 'champ'
        navigator.mode_target = 'champ'
        navigator.velocity = FakePublisher()
        navigator.switcher = SimpleNamespace(
            poll=lambda: (_ for _ in ()).throw(RuntimeError(error)),
            active={'joint_group_effort_controller'},
            last_failure_snapshot={
                'last_confirmed_mode': 'champ',
                'active_controllers': ['joint_group_effort_controller'],
                'readback_age_s': .17,
                'readback_stage': 'after_result',
                'switch_stage': 'support_guard',
                'requested_target': 'champ',
            })
        reports = []
        navigator.report = lambda *args: reports.append(args)
        navigator.poll_controller_switch()
        assert reports[0][0] == 'failed'
        detail = reports[0][1]
        assert error in detail
        assert 'confirmed_phase_mode=rl' in detail
        assert 'switch_target=champ' in detail
        assert 'actual_controller_state=unknown' in detail
        assert 'last_confirmed_controller_readback=' in detail
        assert '"last_confirmed_mode": "champ"' in detail
        assert '"readback_stage": "after_result"' in detail
        assert ' | controller=' not in detail
        assert navigator.mode_target is None
        assert navigator.crossing.traversal.stopped


def test_failed_handoff_without_crossing_still_reports_target_as_unknown():
    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.crossing = None
    navigator.mode_target = 'rl'
    navigator.velocity = FakePublisher()
    navigator.switcher = SimpleNamespace(
        poll=lambda: (_ for _ in ()).throw(RuntimeError('unavailable')))
    reports = []
    navigator.report = lambda *args: reports.append(args)
    navigator.poll_controller_switch()
    assert 'confirmed_phase_mode=unknown' in reports[0][1]
    assert 'switch_target=rl' in reports[0][1]
    assert 'actual_controller_state=unknown' in reports[0][1]
    assert 'last_confirmed_controller_readback=' not in reports[0][1]


def recovery_navigator():
    from me332_go2.stairs import Point, Quaternion
    n = StairsNavigatorLandingTest().make_navigator('idle')
    n.course = STAIR_COURSES['isolated_east']
    n.controller_mode = 'champ'
    n.switcher = SimpleNamespace(current='champ', active={'joint_group_effort_controller'})
    n.handoff_pose = (10., Point(-1.2, -3.6, .24), Quaternion(0., 0., 0., 1.), 0., 0.)
    n.guard = SimpleNamespace(half_width=.5, surface_z=0., failure=None,
                              update=lambda *args: True)
    n.support = ([Point(-1.0, -3.7, .02), Point(-1.0, -3.5, .02),
                  Point(-1.45, -3.7, .02), Point(-1.45, -3.5, .02)], [10.]*4)
    n.crossing = SimpleNamespace(traversal=SimpleNamespace(complete=True),
        guards={'landing': n.guard}, measured_support=lambda *args: n.support)
    return n


def test_confirmed_champ_uses_measured_landing_to_continue_to_finish():
    n = recovery_navigator()
    n.settle_at_finish(StairSample(10., 1.65, 0., .24, 0.))
    assert n.finish_recovery_authorized
    assert n.velocity.messages[-1].linear.x == .14
    assert not n.finished
    n.settle_at_finish(StairSample(10.2, 1.71, 0., .337, 0.))
    assert n.velocity.messages[-1].linear.x == 0.
    n.settle_at_finish(StairSample(10.7, 1.71, 0., .337, 0.))
    assert n.finished[-1][0] == 'succeeded'


def test_recovery_waits_for_fresh_support_and_new_stable_four_foot_witness():
    n = recovery_navigator()
    n.support = None
    n.settle_at_finish(StairSample(10., 1.65, 0., .24, 0.))
    assert n.velocity.messages[-1].linear.x == 0.
    assert not n.finish_recovery_authorized
    n = recovery_navigator()
    n.guard.update = lambda *args: False
    n.settle_at_finish(StairSample(10., 1.65, 0., .24, 0.))
    assert n.velocity.messages[-1].linear.x == 0.
    assert not n.finish_recovery_authorized


def test_recovery_rejects_unsafe_ownership_or_boundary_and_times_out():
    from me332_go2.stairs import Point
    for kind in ('other_active', 'stale_mode', 'boundary'):
        n = recovery_navigator()
        if kind == 'other_active':
            n.switcher.active.add('stair_leg_controller')
        elif kind == 'stale_mode':
            n.switcher.current = None
        else:
            n.support[0][-1] = Point(-1.58, -3.5, .02)
        n.settle_at_finish(StairSample(10., 1.65, 0., .24, 0.))
        assert n.finished[-1][0] == 'failed'
        assert n.velocity.messages[-1].linear.x == 0.
    n = recovery_navigator()
    n.support = None
    n.settle_at_finish(StairSample(10., 1.65, 0., .24, 0.))
    n.settle_at_finish(StairSample(18.1, 1.65, 0., .24, 0.))
    assert 'Timed out' in n.finished[-1][1]


def test_recovery_pauses_if_support_feedback_disappears_during_motion():
    n = recovery_navigator()
    pose = StairSample(10., 1.65, 0., .24, 0.)
    n.settle_at_finish(pose)
    assert n.velocity.messages[-1].linear.x == .14
    n.support = None
    n.settle_at_finish(pose)
    assert n.velocity.messages[-1].linear.x == 0.
    n.support = ([], [0.]*4)
    n.settle_at_finish(pose)
    assert n.velocity.messages[-1].linear.x == 0.


def test_landing_recovery_emits_one_command_without_a_transient_stop():
    n = recovery_navigator()
    n.witness.done = True
    n.approach_flat_finish(StairSample(10., 1.65, -.13, .24, 0.))
    assert [message.linear.x for message in n.velocity.messages] == [.14]
    assert [state for state, _ in n.reports] == ['approaching_finish']
    n.handoff_pose = None
    n.approach_flat_finish(StairSample(10.1, 1.67, -.10, .24, 0.))
    assert [message.linear.x for message in n.velocity.messages] == [.14, 0.]


def test_landing_requires_uninterrupted_settling_beyond_finish_line():
    n = recovery_navigator()
    n.settle_at_finish(StairSample(9.8, 1.71, 0., .337, 0.))
    n.settle_at_finish(StairSample(10., 1.69, 0., .337, 0.))
    n.settle_at_finish(StairSample(10.3, 1.71, 0., .337, 0.))
    assert not n.finished
    n.settle_at_finish(StairSample(10.8, 1.71, 0., .337, 0.))
    assert n.finished[-1][0] == 'succeeded'
