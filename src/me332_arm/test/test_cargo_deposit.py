from me332_arm import controller
from me332_arm.kinematics import Pose


def test_separate_speech_deposit_when_previous_target_is_occupied():
    base = Pose((6.17, .80, .34), (0., 0., 0., 1.))
    poses = {'arm_base': base, 'me332_red_cube': Pose((6.56, 1.05, .025), base.rotation)}
    x, y = controller.free_cargo_target(poses, 'me332_blue_cube', .39, .25)
    assert 6.40 < x < 6.8 and y < .9
