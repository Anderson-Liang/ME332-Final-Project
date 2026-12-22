import math

import pytest

from straight_tracker import Settings, StraightTracker, ZERO


FORWARD = (0.18, 0.0, 0.0, 0.0, 0.0, 0.0)
REVERSE = (-0.18, 0.0, 0.0, 0.0, 0.0, 0.0)


def observe(tracker, stamp, x=0.0, y=0.0, yaw=0.0, frame="odom"):
    rotation = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
    tracker.observe_odometry(stamp, x, y, rotation, (frame, "base_link"))


@pytest.mark.parametrize("command,scaled", [(FORWARD, 0.1692), (REVERSE, -0.1584)])
def test_first_straight_command_uses_directional_scale(command, scaled):
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0, x=4.0, y=-3.0, yaw=2.5)
    assert tracker.command(1.0, command) == pytest.approx((scaled, 0, 0, 0, 0, 0))


def test_longitudinal_feedback_uses_previous_requested_velocity_and_elapsed_time():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, FORWARD)
    observe(tracker, 1.1, x=0.01)
    command = (0.1, *FORWARD[1:])
    assert tracker.command(1.1, command)[0] == pytest.approx(0.1004)
    observe(tracker, 1.2, x=0.028)
    assert tracker.command(1.2, command)[0] == pytest.approx(0.094)


def test_direction_change_restarts_path_reference():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, FORWARD)
    observe(tracker, 1.1, x=0.1, y=0.2, yaw=math.pi / 2)
    assert tracker.command(1.1, REVERSE) == pytest.approx((-0.1584, 0, 0, 0, 0, 0))


@pytest.mark.parametrize("command,body_y", [(FORWARD, -0.055), (REVERSE, -0.0285595)])
def test_lateral_and_heading_feedback_are_bounded_and_keep_body_axis_sign(command, body_y):
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0, yaw=math.pi / 2)
    tracker.command(1.0, command)
    observe(tracker, 1.1, x=-0.4, yaw=math.pi / 2 + 0.15)
    output = tracker.command(1.1, command)
    assert output[1] == pytest.approx(body_y)
    assert output[5] == pytest.approx(-0.18)


def test_reverse_sign_in_projection_when_body_has_turned():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, REVERSE)
    observe(tracker, 1.1, x=-0.018, yaw=0.1)
    output = tracker.command(1.1, REVERSE)
    assert output[1] == pytest.approx(0.0158136)
    assert output[5] == pytest.approx(-0.16)


def test_reverse_heading_gain_only_changes_reverse_straight_tracking():
    settings = Settings(heading_gain=1.8, reverse_heading_gain=2.4)
    forward = StraightTracker(settings)
    reverse = StraightTracker(settings)
    for tracker in (forward, reverse):
        observe(tracker, 1.0)
    forward.command(1.0, FORWARD)
    reverse.command(1.0, REVERSE)
    for tracker in (forward, reverse):
        observe(tracker, 1.1, x=0.01, yaw=0.05)

    assert forward.command(1.1, FORWARD)[5] == pytest.approx(-0.09)
    assert reverse.command(1.1, REVERSE)[5] == pytest.approx(-0.12)


def test_reverse_heading_gain_leaves_combined_turning_commands_unchanged():
    settings = Settings(heading_gain=1.8, reverse_heading_gain=2.4)
    tracker = StraightTracker(settings)
    observe(tracker, 1.0)
    command = (-0.18, 0.0, 0.0, 0.0, 0.0, 0.3)
    observe(tracker, 1.1, yaw=0.05)
    assert tracker.command(1.1, command) == command


def test_longitudinal_feedback_cannot_reverse_or_exceed_speed_limit():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, (0.01, *FORWARD[1:]))
    observe(tracker, 1.1, x=1.0)
    assert tracker.command(1.1, (0.01, *FORWARD[1:]))[0] == 0.0
    observe(tracker, 1.2, x=-1.0)
    assert tracker.command(1.2, (0.3, *FORWARD[1:]))[0] == pytest.approx(0.3)


@pytest.mark.parametrize("bypass", [ZERO, (0.18, 0.02, 0, 0, 0, 0), (0.18, 0, 0, 0, 0, -0.3)])
def test_zero_and_explicit_motion_pass_through_and_clear_reference(bypass):
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, FORWARD)
    assert tracker.command(1.4, bypass) == bypass
    observe(tracker, 1.5, x=1.0, y=1.0, yaw=1.0)
    assert tracker.command(1.5, FORWARD) == pytest.approx((0.1692, 0, 0, 0, 0, 0))


def test_watchdog_stops_once_for_missing_input_during_a_turn():
    tracker = StraightTracker(Settings())
    turn = (0, 0, 0, 0, 0, 0.3)
    assert tracker.command(1.0, turn) == turn
    assert tracker.watchdog(1.15) is None
    assert tracker.watchdog(1.4) == ZERO
    assert tracker.watchdog(1.45) is None


def test_old_or_invalid_odometry_does_not_refresh_feedback():
    tracker = StraightTracker(Settings())
    assert tracker.command(1.0, FORWARD) == ZERO
    observe(tracker, 1.1)
    tracker.command(1.1, FORWARD)
    observe(tracker, 1.0)
    observe(tracker, 1.11, x=math.nan)
    tracker.observe_odometry(1.12, 0.0, 0.0, (0, 0, 0, 0), ("odom", "base_link"))
    assert tracker.watchdog(1.3) is None
    assert tracker.watchdog(1.36) == ZERO
    assert tracker.command(1.37, FORWARD) == ZERO


def test_clock_rewind_stops_and_discards_old_odometry():
    tracker = StraightTracker(Settings())
    observe(tracker, 10.0)
    tracker.command(10.0, FORWARD)
    assert tracker.watchdog(1.0) == ZERO
    assert tracker.command(1.1, FORWARD) == ZERO
    observe(tracker, 1.1)
    assert tracker.command(1.15, FORWARD)[0] == pytest.approx(0.1692)


def test_odom_frame_change_restarts_reference():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, FORWARD)
    observe(tracker, 1.1, x=1.0, y=1.0, yaw=1.0, frame="next_odom")
    assert tracker.command(1.1, FORWARD) == pytest.approx((0.1692, 0, 0, 0, 0, 0))


def test_future_odometry_cannot_replace_the_live_sample():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.observe_odometry(2.0, 0.0, 0.0, (0, 0, 0, 1), ("odom", "base_link"), received_at=1.0)
    assert tracker.command(1.05, FORWARD)[0] == pytest.approx(0.1692)


def test_heading_error_wraps_at_pi():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0, yaw=math.pi - 0.02)
    tracker.command(1.0, FORWARD)
    observe(tracker, 1.1, yaw=-math.pi + 0.01)
    assert tracker.command(1.1, FORWARD)[5] == pytest.approx(-0.048)


def test_invalid_twist_stops_without_leftover_correction():
    tracker = StraightTracker(Settings())
    observe(tracker, 1.0)
    tracker.command(1.0, FORWARD)
    assert tracker.command(1.1, (math.inf, *FORWARD[1:])) == ZERO
    assert tracker.watchdog(1.2) is None


@pytest.mark.parametrize("invalid", [dict(forward_scale=0), dict(heading_gain=-1),
                                     dict(reverse_heading_gain=-1), dict(turn_position_gain=-1),
                                     dict(odom_timeout=math.nan)])
def test_configuration_rejects_invalid_limits(invalid):
    with pytest.raises(ValueError):
        Settings(**invalid)


@pytest.mark.parametrize("command,expected", [(0.3, 0.267), (-0.3, -0.2724)])
def test_pure_turn_uses_direction_specific_scale_and_passes_stop(command, expected):
    tracker = StraightTracker(Settings(turn_left_scale=0.89, turn_right_scale=0.908))
    assert tracker.command(1.0, (0, 0, 0, 0, 0, command)) == pytest.approx((0, 0, 0, 0, 0, expected))
    assert tracker.command(1.1, ZERO) == ZERO


@pytest.mark.parametrize("straight", [FORWARD, REVERSE])
def test_turn_scales_leave_straight_and_combined_commands_unchanged(straight):
    tracker = StraightTracker(Settings(turn_left_scale=0.89, turn_right_scale=0.908))
    reference = StraightTracker(Settings())
    for candidate in (tracker, reference):
        observe(candidate, 1.0)
    assert tracker.command(1.0, straight) == reference.command(1.0, straight)
    for candidate in (tracker, reference):
        observe(candidate, 1.1, x=0.016, y=0.025, yaw=0.06)
    assert tracker.command(1.1, straight) == reference.command(1.1, straight)
    combined = (0.18, 0, 0, 0, 0, 0.3)
    assert tracker.command(1.2, combined) == combined
    assert tracker.command(1.3, (0, 0.1, 0, 0, 0, -0.3)) == (0, 0.1, 0, 0, 0, -0.3)


@pytest.mark.parametrize("direction", [-1, 1])
def test_turn_feedback_corrects_integrated_yaw_error_without_changing_direction(direction):
    tracker = StraightTracker(Settings(turn_left_scale=0.9, turn_right_scale=0.9, turn_heading_gain=1.0))
    command = (0, 0, 0, 0, 0, direction * 0.3)
    observe(tracker, 1.0, yaw=math.pi - 0.005)
    assert tracker.command(1.0, command)[5] == pytest.approx(direction * 0.27)
    observe(tracker, 1.1, yaw=math.remainder(math.pi - 0.005 + direction * 0.01, math.tau))
    assert tracker.command(1.1, command)[5] == pytest.approx(direction * 0.29)
    observe(tracker, 1.2, yaw=math.remainder(math.pi - 0.005 + direction * 0.20, math.tau))
    assert tracker.command(1.2, command)[5] == pytest.approx(direction * 0.215)
    assert tracker.command(1.21, ZERO) == ZERO


@pytest.mark.parametrize("direction", [-1, 1])
def test_turn_feedback_holds_world_position_in_current_body_frame(direction):
    tracker = StraightTracker(Settings(
        turn_position_gain=1.5, turn_max_translation_correction=0.05))
    turn = (0, 0, 0, 0, 0, direction * 0.3)
    observe(tracker, 1.0, yaw=math.pi / 2)
    assert tracker.command(1.0, turn)[:2] == (0, 0)

    observe(tracker, 1.1, x=0.04, y=0.02, yaw=math.pi / 2)
    output = tracker.command(1.1, turn)
    assert output[:2] == pytest.approx((-0.03, 0.05))
    assert math.copysign(1, output[5]) == direction


def test_turn_position_feedback_rotates_world_error_into_the_current_body_frame():
    tracker = StraightTracker(Settings(turn_position_gain=1.0, turn_heading_gain=0.0))
    turn = (0, 0, 0, 0, 0, 0.3)
    observe(tracker, 1.0)
    tracker.command(1.0, turn)
    observe(tracker, 1.1, x=0.03, y=-0.02, yaw=math.pi / 2)
    assert tracker.command(1.1, turn) == pytest.approx((0.02, 0.03, 0, 0, 0, 0.3))


def test_turn_feedback_reanchors_after_feedback_timeout_or_direction_change():
    tracker = StraightTracker(Settings(turn_heading_gain=1.0, turn_position_gain=1.5))
    turn = (0, 0, 0, 0, 0, 0.3)
    observe(tracker, 1.0)
    tracker.command(1.0, turn)
    observe(tracker, 1.1, x=0.02)
    assert tracker.command(1.1, turn)[:2] == pytest.approx((-0.03, 0.0))
    observe(tracker, 1.2, x=0.04)
    assert tracker.watchdog(1.46) == ZERO
    observe(tracker, 1.5, x=0.05, yaw=1.0)
    assert tracker.command(1.5, turn) == pytest.approx((0, 0, 0, 0, 0, 0.3))
    observe(tracker, 1.6, x=0.07)
    assert tracker.command(1.6, (0, 0, 0, 0, 0, -0.3)) == pytest.approx((0, 0, 0, 0, 0, -0.3))
    observe(tracker, 1.7, x=0.09)
    assert tracker.command(1.7, (0, 0, 0, 0, 0, -0.3))[:2] == pytest.approx((-0.03, 0.0))


def test_turn_error_filter_attenuates_a_single_heading_sample():
    tracker = StraightTracker(Settings(turn_heading_gain=1.0, turn_error_filter_s=0.3))
    turn = (0, 0, 0, 0, 0, 0.3)
    observe(tracker, 1.0)
    tracker.command(1.0, turn)
    observe(tracker, 1.1)
    assert tracker.command(1.1, turn)[5] == pytest.approx(0.3075)
