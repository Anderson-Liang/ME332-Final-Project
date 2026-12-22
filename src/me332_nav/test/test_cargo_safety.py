"""Cargo checks remain active during motion and controller handoff waits."""
from types import SimpleNamespace
import time

import pytest

from me332_nav.cargo_safety import CargoSafety
from me332_nav.stairs_navigator import StairsNavigator


def monitor():
    safety = CargoSafety(lambda x, y: .3 if 1. <= x <= 2. else 0., now=lambda: 10.)
    safety.receive_observations(SimpleNamespace(data=(
        'crate arm_base 1.5 0 .8 0 0 0 1 palm 1.5 0 .7 0 0 0 1 '
        'crate 1.5 0 .7 0 0 0 1')))
    for name, joints, positions in [
        ('arm_controller', ['arm_yaw_joint', 'arm_shoulder_joint', 'arm_elbow_joint', 'arm_wrist_joint'],
         [0., -1.4, 2.25, .72]),
        ('gripper_controller', ['gripper_left_joint', 'gripper_right_joint'], [0., 0.])]:
        safety.receive_controller(name, SimpleNamespace(joint_names=joints,
            feedback=SimpleNamespace(positions=positions, velocities=[0.]*len(joints))))
    return safety


def test_cargo_check_accepts_stowed_live_arm_and_measured_clearance():
    safety = monitor()
    # The declared stow pose places the palm about 0.428 m from its mount.
    # This is farther than the former 0.35 m geometric threshold.
    safety.objects['palm'] = (1.9277, 0., .809, 0., 0., 0., 1.)
    assert safety.problem('crate', half_height=.025) is None
    assert safety.minimum_clearance == pytest.approx(.375)


@pytest.mark.parametrize('name', ['target_blue_cube', 'target_green_cyl', 'start_red_ball'])
def test_short_stairs_require_the_raised_transport_pose_for_standard_targets(name):
    from me332_arm.kinematics import solve

    safety = monitor()
    safety.held = name
    safety.objects[name] = safety.objects.pop('crate')
    assert 'stowed transport pose' in safety.problem(name)
    stamp, names, _, velocities = safety.feedback['arm_controller']
    raised = solve((.39, 0., .10))
    safety.feedback['arm_controller'] = (stamp, names, raised, velocities)
    assert safety.problem(name) is None
    safety.feedback['arm_controller'] = (stamp, names, (.31, *raised[1:]), velocities)
    assert 'stowed transport pose' in safety.problem(name)


def test_stowed_arm_uses_position_and_fresh_controller_feedback_not_velocity_noise():
    safety = monitor()
    stamp, names, positions, _ = safety.feedback['arm_controller']
    safety.feedback['arm_controller'] = (stamp, names, positions, (.25,)*4)
    assert safety.problem('crate') is None
    safety.feedback['arm_controller'] = (stamp, names, (0., -1.0, 2.25, .72), (.25,)*4)
    assert 'stowed transport pose' in safety.problem('crate')


@pytest.mark.parametrize('change, message', [
    ('lost', 'holding'), ('low', 'clearance'), ('missing', 'missing'),
    ('arm_stale', 'arm_controller'), ('gripper_stale', 'gripper_controller'),
    ('arm_moving', 'stowed'), ('old', 'observation'),
])
def test_cargo_check_rejects_loss_height_and_arm_state_faults(change, message):
    safety = monitor()
    if change == 'lost':
        safety.held = 'empty'
    elif change == 'low':
        safety.objects['crate'] = (1.5, 0., .34, 0., 0., 0., 1.)
    elif change == 'missing':
        safety.objects.pop('palm')
    elif change in ('arm_stale', 'gripper_stale'):
        safety.feedback.pop('arm_controller' if change == 'arm_stale' else 'gripper_controller')
    elif change == 'arm_moving':
        stamp, names, positions, velocities = safety.feedback['arm_controller']
        safety.feedback['arm_controller'] = (stamp, names, (0., 0., 0., 0.), velocities)
    else:
        safety.observed_at = 5.
    assert message in safety.problem('crate')


def test_cargo_check_rejects_wrong_or_incomplete_joint_feedback():
    safety = monitor()
    safety.receive_controller('arm_controller', SimpleNamespace(
        joint_names=['wrong']*4,
        feedback=SimpleNamespace(positions=[0.]*4, velocities=[0.]*4)))
    assert 'arm_controller' in safety.problem('crate')


def test_stair_runner_waits_for_arm_stow_feedback_before_approaching():
    navigator = StairsNavigator.__new__(StairsNavigator)
    navigator.crossing_expected_cargo = 'me332_red_cube'
    navigator.cargo_safety = SimpleNamespace(
        held='me332_red_cube',
        observed_at=time.monotonic(),
        problem=lambda *_args, **_kwargs: 'arm_controller is still moving during cargo transport',
    )
    navigator.initial_cargo_settle_until = time.monotonic() + 4.
    assert navigator.guard_cargo(allow_initial_settling=True)
    navigator.initial_cargo_settle_until = time.monotonic() - 1.
    with pytest.raises(RuntimeError, match='still moving'):
        navigator.guard_cargo(allow_initial_settling=True)
