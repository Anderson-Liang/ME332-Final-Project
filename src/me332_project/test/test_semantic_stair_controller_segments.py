"""Controller ownership around both standard-maze stair directions."""

from math import pi
from time import monotonic
from types import SimpleNamespace

import pytest
import rclpy

from me332_interaction.maze_semantics import compile_plan
from me332_interaction.standard_maze import POINTS
from me332_project.semantic_robot import SCENE_OBJECT_MODELS, make_robot


def test_stair_routes_keep_flat_approach_and_landing_on_champ(tmp_path):
    rclpy.init(args=[])
    robot = make_robot(tmp_path)
    events = []

    class Controller:
        def set(self, mode):
            events.append(("controller", mode))

    robot.pose = (0., 0., .32, 0., 0.)
    robot.pose_at = robot.observation_at = monotonic()
    robot.gait, robot.held = "idle", "empty"
    robot.objects = {name: (0., 0.) for name in SCENE_OBJECT_MODELS}
    robot.cargo = None
    robot.hybrid = Controller()
    robot.set_state = lambda **state: None
    robot.guard = lambda: None
    robot.follow_route = lambda points, stair_heading: events.append(
        ("approach", tuple(points), stair_heading))
    robot.move = lambda points, yaw: events.append(("move", tuple(points), yaw))
    robot.cross_stairs = lambda course: events.append(("crossing", course))

    try:
        robot.reserve(at_start=True)
        robot.run_plan(compile_plan(dict(intent="navigate", target=None, issue=None, actions=[
            dict(action="move", via="corridor", to="east"),
            dict(action="move", via="stairs", to="west"),
            dict(action="move", via="stairs", to="east"),
        ])))
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()

    assert events == [
        ("controller", "champ"),
        ("approach", ((0., -3.6),), pi),
        ("crossing", "isolated_west"),
        ("move", (POINTS["west"],), pi),
        ("move", (POINTS["west"],), 0.),
        ("crossing", "isolated_east"),
        ("move", (POINTS["east"],), 0.),
    ]


def test_failed_stair_crossing_keeps_rl_ownership(tmp_path):
    rclpy.init(args=[])
    robot = make_robot(tmp_path)
    modes = []
    robot.hybrid = SimpleNamespace(set=modes.append)
    robot.guard = lambda: None
    robot.stop = lambda **kwargs: None
    robot.pose = (0., 0., .32, 0., 0.)
    robot.pose_at = robot.observation_at = monotonic()
    robot.gait, robot.held = 'idle', 'empty'
    robot.objects = {name: (0., 0.) for name in SCENE_OBJECT_MODELS}
    robot.cargo = None
    robot.move = lambda points, yaw: None
    robot.set_state = lambda **state: setattr(robot, 'state', {**robot.state, **state})
    def fail_crossing(_course):
        modes.append('rl')
        raise RuntimeError('stair obstruction')
    robot.cross_stairs = fail_crossing
    try:
        robot.reserve(at_start=True)
        robot.run_plan([
            dict(action='move', via='corridor', to='east', waypoints=[POINTS['east']]),
            dict(action='move', via='stairs', to='west', waypoints=[POINTS['west']]),
        ])
        assert robot.state['phase'] == 'failed'
        assert 'stair obstruction' in robot.state['message']
        assert modes == ['champ', 'rl']
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize('course, direction, edge', [
    ('isolated_west', -1, -1.585), ('isolated_east', 1, -2.885),
])
def test_semantic_crossing_keeps_rl_through_crest_until_measured_landing(
        monkeypatch, tmp_path, course, direction, edge):
    from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, inverse_leg
    from me332_project import semantic_robot

    rclpy.init(args=[])
    robot = make_robot(tmp_path)
    robot.pose = (edge - direction, -3.6, .30, 0., 0.)
    robot.sim_time = 0.
    robot.gait = 'idle'
    robot.cargo = 'start_red_ball'
    checks, switches, commands = [], [], []
    robot.guard_stair_cargo = lambda: checks.append(robot.crossing_expected_cargo)
    robot.hybrid = SimpleNamespace(set=lambda mode: switches.append((mode, robot.sim_time)))
    robot.drive = lambda twist: commands.append((robot.sim_time, twist.linear.x))
    monkeypatch.setattr(semantic_robot, 'sleep', lambda _seconds: None)
    feet = [Point(x, y, -.28) for x in (.19, -.19) for y in (-.14, .14)]
    joints = [angle for leg, foot in enumerate(feet) for angle in inverse_leg(leg, foot)]
    q = Quaternion(0., 0., 1., 0.) if direction < 0 else Quaternion(0., 0., 0., 1.)
    samples = iter([(-1.5, 0., 20.)] + [(-.42, 0., 20.)]*7 +
                   [(.1, .1, 20.), (.6, .3, 20.), (.7, .3, 20.), (1.2, .1, 20.)] +
                   [(1.75, 0., 0.)]*8 + [(1.75, 0., 20.)]*16)

    def measured_feedback():
        if robot.sim_time == .1 and len(checks) == 1:
            return  # Same odometry stamp on a second executor poll.
        progress, height, load = next(samples)
        now = robot.sim_time = round(robot.sim_time + .1, 1)
        header = SimpleNamespace(stamp=SimpleNamespace(sec=int(now), nanosec=round(now%1*1e9)))
        robot.on_stair_joints(SimpleNamespace(header=header, name=JOINTS, position=joints))
        robot.on_stair_loads(SimpleNamespace(header=header, joint_names=['foot_force'],
            interface_values=[SimpleNamespace(interface_names=[f'{leg}_foot_force' for leg in LEGS],
                                             values=[load]*4)]))
        body = Point(edge+direction*progress, -3.6, height+.30)
        robot.pose = (body.x, body.y, body.z, 0., q.yaw())
        robot.stair_odom = now, body, q, 0., 0.

    robot.guard = measured_feedback
    try:
        robot.cross_stairs(course)
        assert switches == [('rl', .8), ('champ', 2.7)]
        assert [v for t, v in commands if t == .1] == pytest.approx([.5])
        assert dict(commands)[.9] == pytest.approx(.5)
        assert dict(commands)[1.] == dict(commands)[1.1] == pytest.approx(.88)
        assert all(v == 0. for t, v in commands if 1.3 <= t <= 2.6)
        assert robot.sim_time >= 2.95
        assert len(checks) >= 27 and set(checks) == {'start_red_ball'}
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_semantic_handoff_failure_distinguishes_phase_target_and_unknown_state(monkeypatch, tmp_path):
    from me332_go2.stairs import Point, Quaternion
    from me332_nav.stair_crossing import CrossingDecision
    from me332_project import semantic_robot

    rclpy.init(args=[])
    robot = make_robot(tmp_path)

    class Crossing:
        def __init__(self, course):
            self.course = course
            self.pending = 'champ'
            self.traversal = SimpleNamespace(phase='descent')
        def waiting_for_feedback(self, _now):
            return False
        def update(self, *_args):
            return CrossingDecision('descent', switch='champ')
        def fail(self, error):
            self.pending = None
            return dict(reason=str(error), controller='rl', location='landing')

    robot.pose = (0., -2., .32, 0., 0.)
    robot.stair_odom = (1., Point(0., -2., .32), Quaternion(0., 0., 0., 1.), 0., 0.)
    robot.gait = 'idle'
    robot.guard = lambda: None
    robot.guard_stair_cargo = lambda: None
    robot.stop_motion = lambda: None
    snapshot = {
        'last_confirmed_mode': 'champ',
        'active_controllers': ['joint_group_effort_controller'],
        'readback_age_s': .12,
        'readback_stage': 'after_result',
        'switch_stage': 'support_guard',
        'requested_target': 'champ',
    }
    robot.hybrid = SimpleNamespace(
        set=lambda _target: (_ for _ in ()).throw(
            RuntimeError('support became unsafe after switch')),
        switcher=SimpleNamespace(last_failure_snapshot=snapshot))
    monkeypatch.setattr(semantic_robot, 'standard_crossing', Crossing)
    try:
        with pytest.raises(RuntimeError) as error:
            robot.cross_stairs('isolated_east')
        detail = str(error.value)
        assert 'confirmed_phase_mode=rl' in detail
        assert 'switch_target=champ' in detail
        assert 'actual_controller_state=unknown' in detail
        assert 'last_confirmed_controller_readback=' in detail
        assert '"last_confirmed_mode": "champ"' in detail
        assert '"readback_stage": "after_result"' in detail
        assert ' | controller=' not in detail
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_semantic_handoff_failure_omits_controller_readback_without_snapshot(monkeypatch, tmp_path):
    from me332_go2.stairs import Point, Quaternion
    from me332_nav.stair_crossing import CrossingDecision
    from me332_project import semantic_robot

    rclpy.init(args=[])
    robot = make_robot(tmp_path)

    class Crossing:
        def __init__(self, course):
            self.course = course
            self.pending = 'champ'
            self.traversal = SimpleNamespace(phase='descent')
        def waiting_for_feedback(self, _now):
            return False
        def update(self, *_args):
            return CrossingDecision('descent', switch='champ')
        def fail(self, error):
            self.pending = None
            return dict(reason=str(error), controller='rl', location='landing')

    robot.pose = (0., -2., .32, 0., 0.)
    robot.stair_odom = (1., Point(0., -2., .32), Quaternion(0., 0., 0., 1.), 0., 0.)
    robot.gait = 'idle'
    robot.guard = lambda: None
    robot.guard_stair_cargo = lambda: None
    robot.stop_motion = lambda: None
    robot.hybrid = SimpleNamespace(
        set=lambda _target: (_ for _ in ()).throw(RuntimeError('manager unavailable')),
        switcher=SimpleNamespace())
    monkeypatch.setattr(semantic_robot, 'standard_crossing', Crossing)
    try:
        with pytest.raises(RuntimeError) as error:
            robot.cross_stairs('isolated_east')
        detail = str(error.value)
        assert 'confirmed_phase_mode=rl' in detail
        assert 'actual_controller_state=unknown' in detail
        assert 'last_confirmed_controller_readback=' not in detail
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()
