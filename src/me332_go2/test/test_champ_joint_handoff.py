"""Measured joint targets must stay continuous across a CHAMP takeover."""
import math

import pytest

from me332_go2.champ_handoff import JointHandoff


def test_champ_holds_measured_pose_until_exclusive_ownership_is_confirmed():
    handoff = JointHandoff(duration=1.)
    handoff.hold('run-1', (0., .7, -1.4) * 4)
    target = (0., 1., -2.) * 4
    assert handoff.sample(10., target) == (0., .7, -1.4) * 4
    assert not handoff.ready
    handoff.release('old-request', 10.)
    assert handoff.sample(10.5, target) == (0., .7, -1.4) * 4
    handoff.release('run-1', 10.5)
    assert handoff.sample(10.5, target) == (0., .7, -1.4) * 4
    assert not handoff.ready
    assert handoff.sample(11., target) == pytest.approx((0., .85, -1.7) * 4)
    assert handoff.sample(11.5, target) == target
    assert handoff.ready


def test_repeated_hold_or_release_messages_do_not_restart_the_ramp():
    handoff = JointHandoff(duration=1.)
    handoff.hold('run-1', (0.,) * 12)
    handoff.release('run-1', 5.)
    handoff.hold('run-1', (.9,) * 12)
    handoff.release('run-1', 5.5)
    assert handoff.sample(5.5, (1.,) * 12) == pytest.approx((.5,) * 12)
    assert handoff.sample(6., (1.,) * 12) == (1.,) * 12


def test_abort_holds_current_feedback_and_ignores_a_late_release():
    handoff = JointHandoff(duration=1.)
    handoff.hold('run-1', (0.,) * 12)
    handoff.release('run-1', 5.)
    handoff.abort('run-1', (.2,) * 12)
    handoff.release('run-1', 5.5)
    assert handoff.sample(10., (1.,) * 12) == (.2,) * 12
    assert not handoff.ready
    handoff.hold('run-2', (.3,) * 12)
    handoff.release('run-2', 10.)
    assert handoff.sample(11., (1.,) * 12) == (1.,) * 12


def test_invalid_targets_and_backwards_time_cannot_complete_a_handoff():
    handoff = JointHandoff(duration=1.)
    with pytest.raises(ValueError):
        handoff.hold('run-1', (math.nan,) * 12)
    handoff.hold('run-1', (0.,) * 12)
    handoff.release('run-1', 5.)
    with pytest.raises(ValueError):
        handoff.sample(4.9, (1.,) * 12)
    assert not handoff.ready


def test_release_cannot_reset_a_previously_observed_clock_reversal():
    handoff = JointHandoff()
    handoff.hold('run-1', (0.,)*12)
    handoff.sample(10., (1.,)*12)
    with pytest.raises(ValueError, match='backwards'):
        handoff.release('run-1', 9.9)
    assert handoff.started is None
