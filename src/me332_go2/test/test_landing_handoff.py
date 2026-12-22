"""Measured support and continuity required before handing ground back to CHAMP."""
import math
from types import SimpleNamespace

import pytest

from me332_go2 import handoff
from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion


def joint_message(t, positions=None):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=int(t), nanosec=round((t % 1)*1e9))),
        name=list(JOINTS), position=positions or [0., .72, -1.42]*4)


def load_message(t, loads=(10., 12., 11., 13.)):
    return SimpleNamespace(
        header=joint_message(t).header, joint_names=['foot_force'],
        interface_values=[SimpleNamespace(interface_names=[f'{leg}_foot_force' for leg in LEGS],
                                         values=loads)])


def observe(guard, t, *, body=Point(6., .8, .343), loads=(10., 12., 11., 13.),
            speed=0., angular=0., idle=True, joint_at=None, load_at=None,
            orientation=Quaternion(0., 0., 0., 1.)):
    guard.receive_joints(joint_message(t if joint_at is None else joint_at))
    guard.receive_loads(load_message(t if load_at is None else load_at, loads))
    return guard.update(t, body, orientation, speed, angular, idle)


def test_handoff_requires_continuous_stable_support_and_resets_on_one_unloaded_foot():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    for t in (10., 10.1, 10.2, 10.3, 10.4, 10.5):
        assert not observe(guard, t)
    assert observe(guard, 10.6)
    assert not observe(guard, 10.7, loads=(10., 12., 0., 13.))
    assert guard.failure is None
    for t in (10.8, 10.9, 11., 11.1, 11.2, 11.3):
        assert not observe(guard, t)
    assert observe(guard, 11.4)


@pytest.mark.parametrize('change', [
    dict(body=Point(5.74, .8, .343)),  # Trailing feet still inside the clearance.
    dict(body=Point(6., 1.5, .343)),  # Foot beyond the physical side of the lane.
    dict(body=Point(6., .8, .403)),   # All feet too far above the ground.
    dict(body=Point(6., .8, .273)),   # Invalid penetration below the ground.
    dict(speed=.031), dict(angular=.081), dict(idle=False),
    dict(joint_at=9.8), dict(load_at=9.8), dict(joint_at=10.2),
    dict(loads=(10., math.nan, 12., 13.)),
    dict(orientation=Quaternion(.15, 0., 0., math.sqrt(1-.15**2))),
])
def test_handoff_rejects_unsafe_or_stale_support(change):
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    assert not observe(guard, 10., **change)
    assert guard.stable_since is None


@pytest.mark.parametrize('leg', range(4))
def test_low_positive_load_permits_handoff_after_the_stable_window(leg):
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    loads = [10.]*4
    loads[leg] = .5165
    for tick in range(6):
        assert not observe(guard, 10. + .1*tick, loads=loads)
    assert observe(guard, 10.6, loads=loads)


@pytest.mark.parametrize('load', [0., -.1])
def test_handoff_rejects_nonpositive_load_on_any_foot(load):
    for leg in range(4):
        guard = handoff.LandingHandoff(5.53, 1, .8, .725)
        loads = [10.]*4
        loads[leg] = load
        for tick in range(8):
            assert not observe(guard, 10. + .1*tick, loads=loads)
        assert guard.stable_since is None


def test_low_positive_load_counts_as_contact_for_landing_boundary_guard():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    assert not observe(guard, 10., body=Point(6., .8, .343), loads=(.5165,)*4)
    for tick in range(1, 4):
        assert not observe(guard, 10. + .1*tick, body=Point(5.4, .8, .343),
                           loads=(.5165,)*4)
    assert guard.failure == 'loaded foot crossed the landing boundary'


def test_handoff_waits_inside_preferred_margin_and_only_faults_on_persistent_real_crossing():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    assert not observe(guard, 10.)
    assert not observe(guard, 10.1, body=Point(5.76, .8, .343))
    assert guard.failure is None
    assert not observe(guard, 10.2, body=Point(5.70, .8, .343))
    assert guard.failure is None  # A single boundary sample cannot abort.
    assert not observe(guard, 10.3)
    assert guard.failure is None
    for t in (10.4, 10.5, 10.6):
        assert not observe(guard, t, body=Point(5.70, .8, .343))
    assert guard.failure is not None


def test_handoff_discontinuous_or_backwards_time_cannot_count_as_stable():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    assert not observe(guard, 10.)
    assert not observe(guard, 11.)
    assert not observe(guard, 10.9)
    for t in (11., 11.1, 11.2, 11.3, 11.4):
        assert not observe(guard, t)


def test_repeated_odometry_does_not_advance_or_erase_a_valid_support_window():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    for tick in range(6):
        t = 10. + .1*tick
        assert not observe(guard, t)
        for _ in range(3):
            assert not observe(guard, t)
    assert observe(guard, 10.6)
    assert observe(guard, 10.6)
    assert guard.stable_since == 10.


def test_westbound_handoff_uses_actual_world_heading_and_far_side_of_riser():
    guard = handoff.LandingHandoff(-2.885, -1, -3.6, .5)
    for tick in range(8):
        ready = observe(guard, 10.+.1*tick, body=Point(-3.4, -3.6, .343),
                        orientation=Quaternion(0., 0., 1., 0.))
    assert ready
    assert all(foot.x < -2.935 for foot in guard.feet)


def test_missing_or_incomplete_force_feedback_never_permits_handoff():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    for tick in range(8):
        t = 10.+.1*tick
        guard.receive_joints(joint_message(t))
        guard.receive_loads(load_message(t, (10., 10., 10.)))
        assert not guard.update(t, Point(6., .8, .343), Quaternion(0., 0., 0., 1.), 0., 0., True)


def test_handoff_interpolates_joints_at_the_odometry_time_instead_of_mixing_samples():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    # Symmetric thigh/knee motion has a midpoint leg height of 0.323 m.
    guard.receive_joints(joint_message(9.96, [0., .62, -1.22]*4))
    guard.receive_joints(joint_message(10.04, [0., .82, -1.62]*4))
    guard.receive_loads(load_message(9.96))
    guard.receive_loads(load_message(10.04))
    guard.update(10., Point(6., .8, .343), Quaternion(0., 0., 0., 1.), 0., 0., True)
    assert all(.015 < foot.z < .025 for foot in guard.feet)
    assert guard.reason == 'measured support is settling'


def test_handoff_waits_for_a_bracket_instead_of_extrapolating_old_joints():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    assert not observe(guard, 10., joint_at=9.94)
    assert not guard.has_geometry


def test_interpolated_force_does_not_hide_an_unloaded_foot():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    guard.receive_joints(joint_message(10.))
    guard.receive_loads(load_message(9.96, (0., 10., 10., 10.)))
    guard.receive_loads(load_message(10.04, (20., 10., 10., 10.)))
    assert not guard.update(10., Point(6., .8, .343), Quaternion(0., 0., 0., 1.), 0., 0., True)
    assert guard.reason == 'waiting for all four feet to carry load'


def test_asynchronous_feedback_can_finish_the_same_odometry_sample_without_erasing_support():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    body, orientation = Point(6., .8, .343), Quaternion(0., 0., 0., 1.)
    for tick in range(8):
        now = 10.+tick*.1
        guard.receive_joints(joint_message(now-.01))
        guard.receive_loads(load_message(now-.01))
        assert not guard.update(now, body, orientation, 0., 0., True)
        guard.receive_joints(joint_message(now+.01))
        guard.receive_loads(load_message(now+.01))
        ready = guard.update(now, body, orientation, 0., 0., True)
    assert ready
    assert guard.stable_since == 10.


def test_motion_during_a_handoff_requires_a_new_stationary_window():
    guard = handoff.LandingHandoff(5.53, 1, .8, .725)
    for tick in range(8):
        observe(guard, 10.+tick*.1)
    assert guard.ready
    assert not observe(guard, 10.8, speed=.04)
    assert guard.stable_since is None
