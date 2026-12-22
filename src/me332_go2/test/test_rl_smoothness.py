"""Physical contracts for forward-command shaping. No simulator or weights needed."""
import pytest

from me332_go2 import rl_policy


def test_downhill_does_not_leave_a_slow_robot_at_flat_command():
    # At a measured 0.11 m/s on a 13 degree descent the old limiter did nothing.
    assert .25 < rl_policy.forward_target(.20, .11, .225, .08) <= .28


def test_no_assist_when_not_descending_or_disabled():
    for slope, amount in [(-.31, .08), (-.10, .08), (0., .08), (.22, 0.)]:
        assert rl_policy.forward_target(.20, .13, slope, amount) == pytest.approx(.20)


def test_correction_is_bounded_and_never_overrides_braking_or_zero():
    for command in [0., -.15, -.6]:
        assert rl_policy.forward_target(command, .15, .25, .08) == command
    assert 0 < rl_policy.forward_target(.01, .0, .32, .08) <= .015
    assert rl_policy.forward_target(.60, .18, .32, .08) <= .60
    assert rl_policy.forward_target(.20, .26, .23, .08) == pytest.approx(.165)
    assert rl_policy.forward_target(.20, .70, .23, .08) == pytest.approx(-.12)


def test_ascent_trim_limits_uphill_surges_but_keeps_flat_walk_and_braking():
    request = .20
    def target(speed, gravity_x):
        return rl_policy.forward_target(request, speed, gravity_x, .08, .025)
    assert target(.2, -.1) == request
    assert target(.2, -.30) == pytest.approx(.175)
    assert .175 < target(.2, -.205) < .20
    assert target(.26, -.3) == pytest.approx(.165)
    assert target(.15, .25) == pytest.approx(.28)


def test_reverse_descent_assists_only_while_moving_downhill_backwards():
    # Negative body speed and negative gravity_x when the rear feet step lower.
    assist = rl_policy.reverse_target
    assert assist(-.20, -.11, -.32, .10) == pytest.approx(-.30)
    assert -.30 < assist(-.20, -.13, -.18, .10) < -.20
    for gravity_x in [-.1, 0., .23]:
        assert assist(-.20, -.1, gravity_x, .10) == -.20
    for speed in [.08, -.24]:
        assert assist(-.20, speed, -.31, .10) == -.20
    assert assist(-.20, -.1, -.30, 0.) == -.20


def test_reverse_boost_obeys_stop_small_commands_and_speed_limits():
    assist = rl_policy.reverse_target
    for request in (.2, 0.):
        assert assist(request, -.1, -.34, .10) == request
    assert -.015 <= assist(-.01, -.006, -.31, .10) <= -.01
    assert assist(-.59, -.20, -.31, .10) == -.60


@pytest.mark.parametrize('wxyz,step', [
    ((1., 0., 0., 0.), (.04, .01)),
    ((0., 0., 0., 1.), (-.04, .01)),
    ((2**-.5, 0., 0., 2**-.5), (.01, .04)),
])
def test_body_speed_sign_independent_of_heading(wxyz, step):
    dx, dy = step
    assert rl_policy.body_speed(wxyz, dx, dy, .2) == pytest.approx(.2)
    assert rl_policy.body_speed(wxyz, -dx, -dy, .2) == pytest.approx(-.2)


def test_forward_landing_fades_by_sim_time_without_delaying_stop_or_reverse():
    f = rl_policy.landing_tilt
    assert f(.20, .26, 0., .02, 1.) == .225
    assert f(.20, .03, .225, .5, 1.) == pytest.approx(.1125)
    assert f(.20, -.07, .225, 1., 1.) == 0
    for request in [0., -.20]:
        assert f(request, .21, .20, .02, 1.) == 0
    assert f(.20, -.14, .20, .02, 1.) == 0
    assert f(.20, .03, .20, .02, 0.) == 0
    assert f(.20, -.07, 0., .02, 1.) == 0
