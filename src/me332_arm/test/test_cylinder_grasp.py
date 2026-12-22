"""Exercise the production pickup sequence with deterministic motion feedback."""
from math import atan2, cos, pi, sin
from types import SimpleNamespace

import pytest

from me332_arm.controller import ARM_JOINTS, ArmNode, Observation
from me332_arm.kinematics import Pose, forward, stow, target_from_world, tool_offset


def test_horizontal_tool_axis_compensates_for_tilted_base():
    base = Pose((0., 0., .34), (0., sin(.05), 0., cos(.05)))
    local, pitch = target_from_world(base, (.59, .04, .045), horizontal=True)
    yaw = atan2(local[1], local[0] - .188)
    direction = base.rotate((cos(yaw) * cos(pitch), sin(yaw) * cos(pitch), -sin(pitch)))
    assert direction[2] == pytest.approx(0., abs=1e-12)


class MotionFeedback(ArmNode):
    """Replace only ROS I/O and physics, keeping production IK and sequencing."""
    def __init__(self, name='target_green_cyl', lifts=True):
        self.name, self.lifts = name, lifts
        self._arm, self._gripper = object(), object()
        self.held, self.closed, self.z = 'empty', False, .045
        self.time = 0.
        self.point = (.5, 0., .2)
        self.pitch = pi / 2
        self.path, self.grips, self.attachments = [], [], []
        self.base = Pose((0., 0., .34), (0., 0., 0., 1.))
        self._controller_state = {'arm_controller': {
            'joint_names': ARM_JOINTS, 'feedback': (0., *stow[1:]), 'reference': (), 'error': (),
        }}
        self.trajectories = []

    def get_parameter(self, _):
        return SimpleNamespace(value=self.name)

    def _observe(self):
        self.time += .05
        palm = Pose((self.point[0] - tool_offset * cos(self.pitch), self.point[1],
                     self.point[2] + tool_offset * sin(self.pitch)),
                    (0., sin(self.pitch / 2), 0., cos(self.pitch / 2)))
        return Observation(self.time, self.held, {
            'arm_base': self.base, 'palm': palm,
            self.name: Pose((.59, 0., self.z), (0., 0., 0., 1.)),
        })

    _ready = _observe

    def get_clock(self):
        return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(self.time * 1e9)))

    def _trajectory(self, client, joints, positions, seconds):
        assert client is self._arm
        self.trajectories.append((positions, seconds))
        for goal in positions:
            self._controller_state['arm_controller']['feedback'] = goal
            local, self.pitch = forward(goal)
            self.point = self.base.transform(local)
            if self.closed and self.lifts:
                self.z = self.point[2]
            self.path.append((self.point, self.pitch, self.closed))

    def _grip(self, gap):
        self.grips.append(gap)
        self.closed = gap < .024

    def _confirm_constraint(self, command, expected, seconds=5.):
        if command.startswith('hold'):
            self.attachments.append((self.z, len(self.path)))
        self.held = expected
        return self._observe()

    def _status(self, _):
        pass

    def get_logger(self):
        return SimpleNamespace(warning=lambda _: None)

def test_green_cylinder_enters_horizontally_then_lifts_before_attachment(monkeypatch):
    monkeypatch.setattr('me332_arm.controller.sleep', lambda _: None)
    node = MotionFeedback()
    result = node._pick('green')
    before_close = [(p, pitch) for p, pitch, closed in node.path if not closed]
    assert before_close[-1][0] == pytest.approx((.596, 0., .045))
    assert all(abs(pitch) < 1e-10 for _, pitch in before_close)
    assert node.grips[:2] == [.030, .018]
    assert node.attachments[0][0] >= .125
    assert node.z == pytest.approx(.185)
    assert 'Holding target_green_cyl' in result


def test_cylinder_that_does_not_lift_is_rejected_without_attachment(monkeypatch):
    monkeypatch.setattr('me332_arm.controller.sleep', lambda _: None)
    node = MotionFeedback(lifts=False)
    with pytest.raises(RuntimeError, match='Lift|lift'):
        node._pick('green')
    assert node.attachments == []
    assert node.closed is False


def test_green_cube_keeps_top_down_pickup():
    node = MotionFeedback(name='me332_green_cube')
    node._pick('green')
    assert node.path[0][1] == pytest.approx(pi / 2)
    assert node.attachments[0][0] == pytest.approx(.045)


@pytest.mark.parametrize('name', ['target_blue_cube', 'target_green_cyl', 'target_red_ball',
                                 'start_red_ball', 'start_green_ball', 'start_blue_ball'])
def test_standard_transport_retracts_and_raises_cargo_before_the_first_riser(name):
    node = MotionFeedback(name)
    node.held, node.closed = name, True
    node._carry()
    x, y, z = node.base.inverse_transform(node.path[-1][0])
    assert -.15 < x < 0.
    assert y == pytest.approx(0.)
    assert .17 <= z <= .21
    # At a measured pre-switch body height of 23 cm even the cube's
    # circumscribed sphere must clear the 20 cm tread by over 4 cm.
    assert .23 + z - .045 * 3**.5 - .20 > .04


def test_debug_course_carry_uses_the_same_rear_pose():
    node = MotionFeedback('me332_blue_cube')
    node.held, node.closed = node.name, True
    node._carry()
    assert node.base.inverse_transform(node.path[-1][0]) == pytest.approx(forward(stow)[0])


def test_rear_pick_and_carry_turn_only_while_folded():
    node = MotionFeedback('start_red_ball')
    node._controller_state['arm_controller']['feedback'] = stow
    node._pick('red')
    node._carry()
    turns = [node.trajectories[0], node.trajectories[-1]]
    for (poses, seconds), (start, end) in zip(turns, [(pi, 0.), (0., pi)]):
        assert poses[-1][0] == pytest.approx(end)
        for pose in poses:
            assert pose[1:] == stow[1:]
            assert abs(pose[0] - start) * len(poses) / seconds <= 2.4
            start = pose[0]
    assert node.trajectories[-2][0][-1] == (0., *stow[1:])
    assert node.held == 'start_red_ball'
    count = len(node.trajectories)
    node._carry()
    assert all(goal == stow for poses, _ in node.trajectories[count:] for goal in poses)
    node._face_front(node._observe())
    assert node.trajectories[-1][0][-1] == (0., *stow[1:])
    count = len(node.trajectories)
    node._face_front(node._observe())
    assert len(node.trajectories) == count


def test_missing_target_does_not_swing_arm_into_camera_view():
    node = MotionFeedback()
    node._controller_state['arm_controller']['feedback'] = stow
    node.get_parameter = lambda _: SimpleNamespace(value='start_red_ball')
    with pytest.raises(RuntimeError, match='absent'):
        node._pick('red')
    assert not node.trajectories


def test_off_axis_standard_cube_clears_both_fingers_before_closing():
    from pathlib import Path
    import math
    import xml.etree.ElementTree as ET
    import xacro

    node = MotionFeedback(name='target_blue_cube')
    node._pick('blue')
    opened, closed = node.grips[:2]
    arm = Path(__file__).resolve().parents[1] / 'urdf/arm.xacro'
    document = xacro.parse(f'''<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
        <xacro:include filename="{arm}"/><xacro:me332_arm parent="trunk"/></robot>''')
    xacro.process_doc(document)
    robot = ET.fromstring(document.toxml())

    def width(link):
        box = robot.find(f"link[@name='me332_{link}_link']/collision/geometry/box")
        return float(box.get('size').split()[1])

    # The 90 mm square is seen at an angle because the south wall keeps
    # the base north of its center. Size the gap for any in-plane yaw.
    for side in ('left', 'right'):
        joint = robot.find(f"joint[@name='gripper_{side}_joint']")
        offset = abs(float(joint.find('origin').get('xyz').split()[1]))
        pad = width(side+'_finger')/2
        assert 2*(offset + opened - pad) > .09*math.sqrt(2) + .006
        assert 2*(offset + closed - pad) < .09
        assert 0 <= closed < opened <= float(joint.find('limit').get('upper'))
        assert offset + opened <= width('palm')/2
    assert node.attachments[0][0] == pytest.approx(.045)
