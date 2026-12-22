"""Unit tests for the RL controller's measured, small crouch target."""

import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src/me332_go2'))

from me332_go2.rl_posture import (
    crouch_target, posture_height_reached, posture_request_allowed,
)


def leg_foot_xy(hip, thigh, calf, length):
    return (-length * (math.sin(thigh) + math.sin(thigh + calf)),
            -length * (math.cos(thigh) + math.cos(thigh + calf)))


def test_crouch_target_lowers_the_body_without_changing_each_footprint():
    stand = [angle for _ in range(4) for angle in (0.0, 0.72, -1.42)]
    crouch = crouch_target(stand)

    assert len(crouch) == 12
    for index in range(4):
        hip, thigh, calf = stand[index*3:index*3+3]
        target_hip, target_thigh, target_calf = crouch[index*3:index*3+3]
        x0, z0 = leg_foot_xy(hip, thigh, calf, 0.213)
        x1, z1 = leg_foot_xy(target_hip, target_thigh, target_calf, 0.213)
        assert target_hip == hip
        assert abs(x1-x0) < 1e-8
        assert abs((z1-z0)-0.10) < 1e-8
        assert -1.5708 <= target_thigh <= 3.4907
        assert -2.7227 <= target_calf <= -0.83776


def test_crouch_target_rejects_unsafe_or_invalid_joint_targets():
    stand = [angle for _ in range(4) for angle in (0.0, 0.72, -1.42)]

    for lowering in (0.0, -0.01, 0.101, float('nan')):
        try:
            crouch_target(stand, lowering_m=lowering)
        except ValueError:
            pass
        else:
            raise AssertionError(f'Accepted unsafe lowering request {lowering!r}')

    try:
        crouch_target(stand[:-1])
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted a partial joint target')


def test_posture_changes_are_only_accepted_from_a_ready_stationary_gait():
    assert posture_request_allowed(True, 'idle', False, (0.0, 0.0, 0.0)) == (True, '')
    assert posture_request_allowed(False, 'waiting', False, (0.0, 0.0, 0.0))[0] is False
    assert posture_request_allowed(True, 'walking', True, (0.1, 0.0, 0.0))[0] is False
    assert posture_request_allowed(True, 'blocked:fall', False, (0.0, 0.0, 0.0))[0] is False


def test_posture_completion_uses_the_gesture_controller_height_thresholds():
    assert posture_height_reached(True, .29)
    assert not posture_height_reached(True, .289)
    assert posture_height_reached(False, .245)
    assert not posture_height_reached(False, .246)
    assert not posture_height_reached(False, float('nan'))
