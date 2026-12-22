import math

import pytest

from me332_arm.kinematics import stow
from me332_interaction import transport


def test_champ_route_stays_on_floor_and_avoids_stairs_and_pickup_cubes():
    route = transport.CargoReturn()
    x, y, yaw = 6.21, .84, .04
    for _ in range(2400):
        command = route.command(x, y, yaw)
        if command is None:
            break
        vx, vy, wz = command.linear.x, command.linear.y, command.angular.z
        x += .05 * (vx * math.cos(yaw) - vy * math.sin(yaw))
        y += .05 * (vx * math.sin(yaw) + vy * math.cos(yaw))
        yaw += .05 * wz
        assert -.15 < x < 6.85 and -.65 < y < 2.25
        if 1.45 < x < 5.88:
            assert y < -.20
        if .28 < y < .70:
            assert x < .90 or x > 5.88
    else:
        pytest.fail('Did not reach pickup')
    assert math.hypot(x-.80, y-.80) < .03
    assert abs(yaw) < .06


def test_return_rejects_unsafe_position():
    with pytest.raises(ValueError):
        transport.CargoReturn().command(4.20, .80, .05)


def test_controller_ownership_requires_feedback_and_excludes_rl():
    active = {'arm_controller', 'gripper_controller', 'joint_group_effort_controller',
              'imu_sensor_broadcaster', 'joint_state_broadcaster'}
    assert transport.ready_controllers(active)
    assert not transport.ready_controllers(active | {'rl_kp'})
    assert not transport.ready_controllers(active - {'arm_controller'})
    assert not transport.ready_controllers(active - {'joint_group_effort_controller'})


def test_recovery_requires_fresh_empty_gripper_and_settled_arm_feedback():
    feedback = {
        'arm_controller': (10., ('yaw', 'shoulder', 'elbow', 'wrist'),
                           stow, (0., 0., 0., 0.)),
        'gripper_controller': (10., ('left', 'right'), (.026, .026), (0., 0.)),
    }
    assert transport.recovery_arm_problem((10., 'empty', None), feedback, 10.) is None
    assert 'holds' in transport.recovery_arm_problem((10., 'blue', None), feedback, 10.)
    assert 'stale' in transport.recovery_arm_problem((10., 'empty', None), feedback, 12.1)
    feedback['gripper_controller'] = (10., ('left', 'right'), (0., 0.), (0., 0.))
    assert 'safe recovery position' in transport.recovery_arm_problem(
        (10., 'empty', None), feedback, 10.)
