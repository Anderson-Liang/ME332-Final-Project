"""Measured crossing decisions must preserve all four ownership changes."""
import math
from types import SimpleNamespace

import pytest

from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, inverse_leg
from me332_nav.stairs import STAIR_COURSES
from me332_nav.stair_crossing import StairCrossing


def sample(crossing, t, progress, *, height=0., speed=0., force=10.):
    course = crossing.course
    body = Point(course.origin[0] + course.direction*progress,
                 course.origin[1] + course.direction*course.lane, height+.30)
    q = Quaternion(0., 0., 0., 1.) if course.direction == 1 else Quaternion(0., 0., 1., 0.)
    local = [Point(.19, -.14, -.28), Point(.19, .14, -.28),
             Point(-.19, -.14, -.28), Point(-.19, .14, -.28)]
    positions = [value for i, point in enumerate(local) for value in inverse_leg(i, point)]
    header = SimpleNamespace(stamp=SimpleNamespace(sec=int(t), nanosec=round(t%1*1e9)))
    crossing.receive_joints(SimpleNamespace(header=header, name=list(JOINTS), position=positions))
    crossing.receive_loads(SimpleNamespace(header=header, joint_names=['foot_force'],
        interface_values=[SimpleNamespace(interface_names=[f'{leg}_foot_force' for leg in LEGS],
                                         values=[force]*4)]))
    return crossing.update(t, body, q, speed, 0., True)


def test_requested_speed_is_bounded_by_the_explicit_course_limit():
    course = STAIR_COURSES['isolated_west']
    assert StairCrossing(course, speed=.24).speed == pytest.approx(.20)
    assert StairCrossing(course, speed=.24, max_speed=.22).speed == pytest.approx(.22)
    assert StairCrossing(course, speed=.88, max_speed=.88).speed == pytest.approx(.88)
    with pytest.raises(ValueError, match='max_speed'):
        StairCrossing(course, speed=.24, max_speed=.91)


@pytest.mark.parametrize('course', ['long', 'isolated_east', 'isolated_west'])
def test_both_stair_directions_require_platform_and_four_confirmed_switches(course):
    crossing = StairCrossing(STAIR_COURSES[course])
    geo = crossing.course
    top = geo.surfaces[2]
    far = geo.surfaces[5].left
    requested = []
    sequence = [(geo.first_edge-.30, 0.), ((top.left+top.right)/2, .30),
                (top.right-.30, .30), (far+.45, 0.)]
    for progress, height in sequence:
        decision = None
        for tick in range(8):
            decision = sample(crossing, 10.+len(requested)*2+.1*tick, progress, height=height)
        assert decision.switch is not None
        requested.append(decision.switch)
        crossing.switched(decision.switch)
    assert requested == ['rl', 'champ', 'rl', 'champ']
    assert crossing.traversal.complete


def test_unloaded_platform_foot_does_not_authorize_switch():
    crossing = StairCrossing(STAIR_COURSES['isolated_west'])
    crossing.switched('rl')
    for tick in range(8):
        decision = sample(crossing, 10.+.1*tick, .65, height=.30, force=0.)
        assert decision.switch is None
    assert crossing.traversal.mode == 'rl'


@pytest.mark.parametrize('course', ['isolated_east', 'isolated_west'])
def test_ascent_keeps_climbing_speed_until_rear_feet_reach_the_crest_approach(course):
    crossing = StairCrossing(STAIR_COURSES[course], speed=.20)
    crossing.switched('rl')
    # Front feet have reached the old slowdown point, but rear feet still
    # support the lower treads. Low actor commands can settle into a fixed pose.
    decision = sample(crossing, 10., .10, height=.10)
    assert decision.linear == pytest.approx(.20)
    assert not crossing.top_braking

    # Slow down only once the trailing feet approach the last riser, leaving
    # the remainder of the platform for the zero-command support transition.
    top = crossing.course.surfaces[2]
    decision = sample(crossing, 10.1, top.left+.10, height=.20)
    assert decision.linear == pytest.approx(.14)
    assert not crossing.top_braking


def test_continuous_rl_slowly_crosses_short_loaded_treads_then_recovers_speed():
    crossing = StairCrossing(STAIR_COURSES['isolated_west'], speed=.88,
                             max_speed=.88, continuous_rl=True)
    crossing.switched('rl')
    decision = sample(crossing, 10., .10, height=.10)
    assert decision.linear == pytest.approx(.50)
    decision = sample(crossing, 10.1, .46, height=.30)
    assert decision.linear == pytest.approx(.88)


@pytest.mark.parametrize('course', ['isolated_east', 'isolated_west'])
def test_ascent_brakes_to_zero_inside_the_existing_four_foot_platform_margins(course):
    crossing = StairCrossing(STAIR_COURSES[course], speed=.20)
    crossing.switched('rl')
    top = crossing.course.surfaces[2]
    decision = sample(crossing, 10., (top.left+top.right)/2, height=top.height)
    assert crossing.top_braking
    assert decision.linear == 0.
    assert decision.switch is None
    assert crossing.traversal.mode == 'rl'


@pytest.mark.parametrize('course', ['isolated_east', 'isolated_west'])
def test_crest_braking_reserves_lowering_distance_inside_the_handoff_boundary(course):
    crossing = StairCrossing(STAIR_COURSES[course], speed=.20)
    crossing.switched('rl')
    top = crossing.course.surfaces[2]
    # The trailing foot is .06 m inside the platform. That is safe support,
    # but leaves too little reserve for the subsequent CHAMP lowering ramp.
    decision = sample(crossing, 10., top.left+.25, height=top.height)
    assert decision.linear == pytest.approx(.14)
    assert not crossing.top_braking
    decision = sample(crossing, 10.1, top.left+.29, height=top.height)
    assert crossing.top_braking
    assert decision.linear == 0.
    # The final handoff still accepts the original .05 m support clearance.
    for tick in range(8):
        decision = sample(crossing, 10.2+.1*tick, top.left+.25, height=top.height)
    assert decision.switch == 'champ'


@pytest.mark.parametrize('course', ['isolated_east', 'isolated_west'])
def test_descent_brakes_with_clearance_for_landing_posture_transition(course):
    crossing = StairCrossing(STAIR_COURSES[course], speed=.20)
    for mode in ('rl', 'champ', 'rl'):
        crossing.switched(mode)
    edge = crossing.course.surfaces[5].left
    decision = sample(crossing, 10., edge+.29)
    assert not crossing.landing_braking
    assert decision.linear == pytest.approx(.20)
    # At +.35 m the rear feet are on the floor, but lowering from RL to
    # CHAMP still folds the calves back into the 10 cm riser.
    for tick in range(8):
        decision = sample(crossing, 10.1 + .1*tick, edge+.35)
        assert decision.linear > 0.
        assert decision.switch is None
    decision = sample(crossing, 11., edge+.45)
    assert crossing.landing_braking
    assert decision.linear == 0.


def test_long_course_keeps_its_existing_landing_brake():
    crossing = StairCrossing(STAIR_COURSES['long'], speed=.20)
    for mode in ('rl', 'champ', 'rl'):
        crossing.switched(mode)
    edge = crossing.course.surfaces[5].left
    assert sample(crossing, 10., edge+.29).linear > 0.
    assert sample(crossing, 10.1, edge+.35).linear == 0.


@pytest.mark.parametrize('course', ['isolated_east', 'isolated_west'])
def test_champ_crest_motion_keeps_monitoring_the_loaded_platform_boundary(course):
    crossing = StairCrossing(STAIR_COURSES[course], speed=.20)
    crossing.switched('rl')
    top = crossing.course.surfaces[2]
    for tick in range(8):
        decision = sample(crossing, 10.+.1*tick, (top.left+top.right)/2,
                          height=top.height)
    assert decision.switch == 'champ'
    crossing.switched('champ')
    # A later commanded CHAMP step must retain the same loaded-foot boundary
    # protection as the stationary handoff that preceded it.
    # Stay before the descent handoff trigger while CHAMP owns movement.
    decision = sample(crossing, 10.8, top.left+.25, height=top.height)
    assert decision.linear == pytest.approx(.14)
    sample(crossing, 10.9, top.left+.15, height=top.height)
    with pytest.raises(RuntimeError, match='loaded foot crossed the landing boundary'):
        sample(crossing, 11.03, top.left+.15, height=top.height)


def test_fault_reports_support_location_without_forcing_champ():
    crossing = StairCrossing(STAIR_COURSES['isolated_west'])
    crossing.switched('rl')
    sample(crossing, 10., .2, height=.10)
    report = crossing.fail('cargo lost')
    assert report['controller'] == 'rl'
    assert report['location'] == 'stairs'
    assert report['reason'] == 'cargo lost'
    assert crossing.traversal.stopped


def crest_handoff():
    crossing = StairCrossing(STAIR_COURSES['long'])
    crossing.switched('rl')
    top = crossing.course.surfaces[2]
    progress = (top.left + top.right) / 2
    for tick in range(8):
        decision = sample(crossing, 10.+.1*tick, progress, height=.30)
    assert decision.switch == 'champ'
    return crossing, progress


def validate_crest(crossing, t, progress, height, *, idle=True, force=10., speed=0.):
    sample(crossing, t, progress, height=height, force=force, speed=speed)
    body = Point(progress, .8, height+.30)
    return crossing.validate_handoff('champ', t, body, Quaternion(0., 0., 0., 1.),
                                     speed, 0., idle)


def test_one_height_transient_waits_then_requires_a_fresh_stable_support_window():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .36) is False
    for tick in range(6):
        assert validate_crest(crossing, 10.9+.1*tick, progress, .30) is False
    assert validate_crest(crossing, 11.5, progress, .30) is True


def test_persistent_height_violation_aborts_instead_of_waiting_indefinitely():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .36) is False
    with pytest.raises(RuntimeError, match='support height'):
        for tick in range(1, 8):
            validate_crest(crossing, 10.8+.1*tick, progress, .36)


def test_transient_non_idle_gait_has_bounded_recovery_then_fresh_support_window():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .30, idle=False) is False
    # A gait transition may take longer than one control tick, but the
    # recovery remains bounded while no controller is enabled.
    assert validate_crest(crossing, 12.7, progress, .30, idle=False) is False
    with pytest.raises(RuntimeError, match='waiting for idle gait'):
        validate_crest(crossing, 12.81, progress, .30, idle=False)

    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .30, idle=False) is False
    # Once idle returns, support must be witnessed continuously again before
    # the switch can complete.
    for tick in range(6):
        assert validate_crest(crossing, 10.9 + .1*tick, progress, .30) is False
    assert validate_crest(crossing, 11.5, progress, .30) is True


def test_idle_wait_does_not_shorten_a_new_height_recovery_window():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .30, idle=False) is False
    assert validate_crest(crossing, 11.3, progress, .36, idle=False) is False
    assert validate_crest(crossing, 11.7, progress, .36, idle=False) is False
    with pytest.raises(RuntimeError, match='support height'):
        validate_crest(crossing, 11.76, progress, .36, idle=False)


def test_changed_fault_still_requires_a_fresh_continuous_support_window():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .30, idle=False) is False
    assert validate_crest(crossing, 11.3, progress, .36) is False
    for tick in range(6):
        assert validate_crest(crossing, 11.4+.1*tick, progress, .30) is False
    assert validate_crest(crossing, 12., progress, .30) is True


def test_height_wait_does_not_shorten_a_new_load_recovery_window():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .36) is False
    assert validate_crest(crossing, 11., progress, .30, force=0.) is False
    assert validate_crest(crossing, 11.3, progress, .30, force=0.) is False
    with pytest.raises(RuntimeError, match='carry load'):
        validate_crest(crossing, 11.46, progress, .30, force=0.)


@pytest.mark.parametrize('state', ['idle', 'stationary'])
def test_height_wait_does_not_shorten_a_new_posture_recovery_window(state):
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .36) is False
    values = {'idle': False} if state == 'idle' else {'speed': .04}
    assert validate_crest(crossing, 11., progress, .30, **values) is False
    assert validate_crest(crossing, 12.9, progress, .30, **values) is False
    with pytest.raises(RuntimeError, match='idle gait|stationary level body'):
        validate_crest(crossing, 13.01, progress, .30, **values)


def test_height_fault_timer_restarts_after_a_different_fault_interrupts_it():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .36) is False
    assert validate_crest(crossing, 10.9, progress, .30, idle=False) is False
    assert validate_crest(crossing, 11.1, progress, .36) is False
    assert validate_crest(crossing, 11.5, progress, .36) is False
    with pytest.raises(RuntimeError, match='support height'):
        validate_crest(crossing, 11.56, progress, .36)


def test_a_prior_idle_wait_does_not_delay_a_loaded_foot_boundary_failure():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .30, idle=False) is False
    assert validate_crest(crossing, 10.9, 4.0, .30, idle=False) is False
    with pytest.raises(RuntimeError, match='loaded foot crossed the landing boundary'):
        validate_crest(crossing, 11.03, 4.0, .30, idle=False)


def test_contact_witness_uses_time_aligned_joints_and_loads_without_extrapolating():
    crossing = StairCrossing(STAIR_COURSES['isolated_east'])
    sample(crossing, 10., -.5)
    body = Point(-3.385, -3.6, .30)
    orientation = Quaternion(0., 0., 0., 1.)
    feet, loads = crossing.measured_support(10., body, orientation)
    assert len(feet) == len(loads) == 4
    assert all(.015 < foot.z < .025 for foot in feet)
    assert loads == (10.,)*4
    assert crossing.measured_support(10.02, body, orientation) is None
    sample(crossing, 10.04, -.5)
    feet, loads = crossing.measured_support(10.02, body, orientation)
    assert all(.015 < foot.z < .025 for foot in feet)
    assert loads == (10.,)*4


def test_handoff_failure_reports_measured_platform_edges_and_foot_loads():
    crossing, progress = crest_handoff()
    assert validate_crest(crossing, 10.8, progress, .36) is False
    with pytest.raises(RuntimeError) as failure:
        validate_crest(crossing, 11.3, progress, .36)
    message = str(failure.value)
    assert 'foot_xyz' in message
    assert 'edge_clearance_m' in message
    assert 'other_edge_clearance_m' in message
    assert 'lane_clearance_m' in message
    assert 'loads_n' in message


def test_long_crest_braking_reserves_extra_retraction_clearance():
    crossing = StairCrossing(STAIR_COURSES['long'], speed=.20)
    crossing.switched('rl')
    top = crossing.course.surfaces[2]
    decision = sample(crossing, 10., top.left+.28, height=top.height)
    assert decision.linear == pytest.approx(.14)
    assert not crossing.top_braking
    decision = sample(crossing, 10.1, top.left+.31, height=top.height)
    assert crossing.top_braking
    assert decision.linear == 0.
    for tick in range(8):
        decision = sample(crossing, 10.2+.1*tick, top.left+.25, height=top.height)
    assert decision.switch == 'champ'
