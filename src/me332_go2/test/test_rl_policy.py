"""Contract tests without a downloaded checkpoint or a running simulator."""
from unittest.mock import Mock

import numpy as np
import pytest

from me332_go2.rl_policy import Policy, gravity, hind_swing_clearance, indices
from me332_go2.stairs import JOINTS


def test_gravity_wxyz_and_bad_quaternions():
    np.testing.assert_allclose(gravity([1,0,0,0]), [0,0,-1])
    np.testing.assert_allclose(gravity([.5**.5,0,.5**.5,0]), [1,0,0], atol=1e-6)
    np.testing.assert_allclose(gravity([.5**.5,.5**.5,0,0]), [0,-1,0], atol=1e-6)
    for q in [[0]*4, [float('nan')]*4]:
        with pytest.raises(ValueError):
            gravity(q)


def test_joint_mapping_roundtrip():
    names = [f'{leg}_{joint}_joint' for leg in ['FL','FR','RL','RR']
             for joint in ['hip','thigh','calf']]
    order = indices(names, JOINTS)
    assert order == [3,4,5,0,1,2,9,10,11,6,7,8]
    assert np.array(order)[indices(JOINTS,names)].tolist() == list(range(12))
    with pytest.raises(ValueError):
        indices(names[:-1],JOINTS)
    with pytest.raises(ValueError):
        indices(names+names[:1],JOINTS)


def test_action_scales_and_feedback():
    p = Policy.__new__(Policy)
    p.rest = np.arange(12,dtype=np.float32)
    p.scales = np.array([.5,1,1])
    p.cfg = dict(ang_vel_scale=.25,dof_pos_scale=1.,dof_vel_scale=.05,
                 action_scale=.25,action_clip=100.)
    p.action = np.zeros(12,dtype=np.float32)
    p.infer = Mock(return_value=np.arange(12,dtype=np.float32))
    p.residual = None
    for _ in range(2):
        target = p.step([4,8,12], [0,0,-1], np.array([.2,.1,-.1]), p.rest+1, np.ones(12)*2)
        np.testing.assert_allclose(target, np.arange(12)*1.25)
    expected = np.r_[1,2,3,0,0,-1,.1,.1,-.1,np.ones(12),np.ones(12)*.1,np.arange(12)]
    np.testing.assert_allclose(p.infer.call_args.args[0], expected)


def test_residual_file_rejects_invalid_version(tmp_path):
    file = tmp_path/'bad.json'
    file.write_text('{"base":"old","weights":[0,0,0,0,0,0]}')
    with pytest.raises(ValueError):
        Policy.__new__(Policy).load_head(file)


def test_body_rate_z_uses_body_axes_and_shortest_rotation():
    from me332_go2.rl_policy import body_rate_z
    # Start with a pitched body and rotate it about its own z axis.
    a, b = np.cos(.3), np.sin(.3)
    c, d = np.cos(.01), np.sin(.01)
    q = [a, 0., b, 0.]
    moved = np.array([a*c, b*d, b*c, a*d])
    assert body_rate_z(q, moved, .02) == pytest.approx(1.)
    assert body_rate_z(q, -moved, .02) == pytest.approx(1.)
    assert body_rate_z(moved, q, .02) == pytest.approx(-1.)
    assert body_rate_z(q, q, .02) == pytest.approx(0.)
    with pytest.raises(ValueError):
        body_rate_z(q, moved, 0.)


def test_flat_stop_preserves_footprint():
    from me332_go2.rl_policy import level_stance
    from me332_go2.stairs import feet_from_joints, Quaternion
    q = np.array([.04,.8,-1.4, -.06,.66,-1.22, .07,.96,-1.45, -.03,1.02,-1.52])
    pitch = Quaternion(0., np.sin(-.06), 0., np.cos(-.06))
    stance = level_stance(q, (pitch.w, pitch.x, pitch.y, pitch.z))
    order = [3,4,5,0,1,2,9,10,11,6,7,8]
    for x, y in zip(feet_from_joints(q[order]), feet_from_joints(stance[order])):
        landed = pitch.rotate(x)
        assert (y.x, y.y) == pytest.approx((landed.x, landed.y), abs=1.e-5)
        assert y.z == pytest.approx(-.323)


@pytest.mark.parametrize('yaw', [np.pi/4, np.pi/2, -np.pi/2, np.pi])
def test_level_stop_keeps_world_footprint_at_current_heading(yaw):
    from me332_go2.rl_policy import level_stance
    from me332_go2.stairs import feet_from_joints

    roll, pitch = .08, -.12
    cr, sr = np.cos(roll/2), np.sin(roll/2)
    cp, sp = np.cos(pitch/2), np.sin(pitch/2)
    cy, sy = np.cos(yaw/2), np.sin(yaw/2)
    orientation = [cy*cp*cr + sy*sp*sr, cy*cp*sr - sy*sp*cr,
                   cy*sp*cr + sy*cp*sr, sy*cp*cr - cy*sp*sr]
    q = np.tile([0., .72, -1.42], 4)
    stance = level_stance(q, orientation)

    # Compute world projections independently with Euler rotation matrices.
    heading = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                        [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
    tilt = np.array([[np.cos(pitch), 0., np.sin(pitch)], [0., 1., 0.],
                     [-np.sin(pitch), 0., np.cos(pitch)]]) @ np.array([
                         [1., 0., 0.], [0., np.cos(roll), -np.sin(roll)],
                         [0., np.sin(roll), np.cos(roll)]])
    order = [3,4,5,0,1,2,9,10,11,6,7,8]
    before = feet_from_joints(q[order])
    after = feet_from_joints(stance[order])
    for old, new in zip(before, after):
        world_before = heading @ tilt @ [old.x, old.y, old.z]
        world_after = heading @ [new.x, new.y, new.z]
        np.testing.assert_allclose(world_after[:2], world_before[:2], atol=1.e-6)
        assert world_after[2] == pytest.approx(-.323, abs=1.e-6)


def test_hind_clearance_only_changes_forward_swing_targets():
    q = np.tile([0., .8, -1.4], 4)
    config = dict(clearance=.03, swing_start=.02, swing_full=.16)
    stationary = hind_swing_clearance(q, q, np.zeros(12), [1., 0., 0., 0.],
                                      [0., 0., .35], [0., 0., 0.], [0., 0., 0.],
                                      [0., 0., 0.], 0., config)
    np.testing.assert_allclose(stationary, q)

    walking = hind_swing_clearance(q, q, np.zeros(12), [1., 0., 0., 0.],
                                   [0., 0., .35], [.3, 0., 0.], [0., 0., 0.],
                                   [.3, 0., 0.], 0., config)
    np.testing.assert_allclose(walking[:6], q[:6])
    assert np.max(np.abs(walking[6:] - q[6:])) > .05

    with pytest.raises(ValueError, match='orientation'):
        hind_swing_clearance(q, q, np.zeros(12), [0., 0., 0., 0.],
                             [0., 0., .35], [.3, 0., 0.], [0., 0., 0.],
                             [.3, 0., 0.], 0., config)
