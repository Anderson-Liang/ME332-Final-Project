"""Navigation uses simulation time and has a separate no-progress guard."""
import pytest
import rclpy
from ros_gz_interfaces.msg import Contact, Contacts, Entity
from types import SimpleNamespace
from time import monotonic

from me332_project import semantic_robot
from me332_nav.controller import Command


def make_test_robot(tmp_path):
    rclpy.init(args=[])
    robot = semantic_robot.make_robot(tmp_path)
    robot.pose = (0., 0., .32, 0., 0.)
    robot.sim_time = 0.
    robot.sim_time_at_wall = 0.
    robot.objects = {
        'start_red_ball': (.94, .28), 'start_green_ball': (.94, .52),
        'start_blue_ball': (.94, .76), 'target_red_ball': (-1.5, -3.9),
        'target_green_cyl': (-.8, -4.4), 'target_blue_cube': (-1.5, -4.9),
    }
    robot.guard = lambda: None
    robot.settle = lambda: None
    return robot


def test_navigation_uses_sim_time_for_a_slow_wall_clock(tmp_path, monkeypatch):
    robot = make_test_robot(tmp_path)
    wall = [0.]
    sim = [0.]
    commands = []
    robot.drive = commands.append
    monkeypatch.setattr(semantic_robot, 'monotonic', lambda: wall[0])

    def advance(_duration):
        wall[0] += 1.
        sim[0] += .5
        robot.sim_time = sim[0]
        x = min(1., robot.pose[0] + .005)
        robot.pose = (x, 0., .32, 0., 0.)

    monkeypatch.setattr(semantic_robot, 'sleep', advance)
    try:
        robot.move([(1., 0.)], 0.)
        assert wall[0] >= 190.
        assert sim[0] < robot._navigation_sim_budget([(0., 0.), (1., 0.)])
        assert commands
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_navigation_stops_when_pose_has_no_progress(tmp_path, monkeypatch):
    robot = make_test_robot(tmp_path)
    wall = [0.]
    sim = [0.]
    robot.drive = lambda _command: None
    monkeypatch.setattr(semantic_robot, 'monotonic', lambda: wall[0])

    def advance(_duration):
        wall[0] += 1.
        sim[0] += 1.
        robot.sim_time = sim[0]

    monkeypatch.setattr(semantic_robot, 'sleep', advance)
    try:
        with pytest.raises(RuntimeError, match='导航长时间没有推进'):
            robot.move([(1., 0.)], 0.)
        assert wall[0] > 30.
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_navigation_budget_is_simulation_seconds(tmp_path):
    robot = make_test_robot(tmp_path)
    try:
        assert robot._navigation_sim_budget([(0., 0.), (1., 0.)]) == pytest.approx(150.)
        assert robot._navigation_sim_budget([(0., 0.), (3., 0.)]) == pytest.approx(210.)
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_repeated_simulation_stamp_is_not_treated_as_progress(tmp_path, monkeypatch):
    robot = make_test_robot(tmp_path)
    wall = [0.]
    robot.sim_time = 4.
    robot.sim_time_at_wall = 1.
    robot.pose_at = 7.
    robot.guard = semantic_robot.Robot.guard.__get__(robot, semantic_robot.Robot)
    monkeypatch.setattr(semantic_robot, 'monotonic', lambda: wall[0])
    try:
        wall[0] = 7.
        with pytest.raises(RuntimeError, match='仿真时钟冻结'):
            robot.guard()
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_unselected_target_contact_is_logged_and_stops_navigation(tmp_path):
    robot = make_test_robot(tmp_path)
    robot.guard = semantic_robot.Robot.guard.__get__(robot, semantic_robot.Robot)
    robot.pose_at = monotonic()
    robot.sim_time = 1.
    robot.sim_time_at_wall = monotonic()
    robot.held = 'empty'
    message = Contacts()
    contact = Contact()
    contact.collision1 = Entity(name='me332_go2::trunk::collision')
    contact.collision2 = Entity(name='target_red_ball::link::collision')
    message.contacts = [contact]
    try:
        robot.on_contacts(message)
        assert robot.contact_events[0]['unselected_objects'] == ['target_red_ball']
        assert robot.contact_events[0]['collision_names'] == [
            'me332_go2::trunk::collision', 'target_red_ball::link::collision']
        with pytest.raises(RuntimeError, match='未选物体接触'):
            robot.guard()
        assert (tmp_path / 'contact_events.jsonl').is_file()
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_stopped_dock_check_runs_a_second_alignment_pass(tmp_path, monkeypatch):
    robot = make_test_robot(tmp_path)
    robot.stop_motion = lambda: None
    outcomes = iter([
        (0.08, 0., .32, 0., .10),
        (0., 0., .32, 0., 0.),
    ])
    settled = []

    class AlreadyAtTarget:
        index = 0

        def __init__(self, *_args, **_kwargs):
            pass

        def step(self, _pose):
            return Command(0., 0., done=True)

    monkeypatch.setattr(semantic_robot, 'WaypointFollower', AlreadyAtTarget)
    monkeypatch.setattr(robot, 'settle', lambda: (settled.append(True), setattr(robot, 'pose', next(outcomes))))
    monkeypatch.setattr(robot, 'get_logger', lambda: SimpleNamespace(warning=lambda _message: None))
    try:
        robot.move([(0., 0.)], 0.)
        assert len(settled) == 2
        assert robot._verify_dock((0., 0.), 0.)
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


@pytest.mark.parametrize(('precise', 'cargo', 'expected'), [
    (True, 'target_green_cylinder', True),
    (False, 'target_green_cylinder', False),
    (True, None, False),
    (False, None, False),
])
def test_carrying_precise_navigation_maintains_heading(
        tmp_path, monkeypatch, precise, cargo, expected):
    robot = make_test_robot(tmp_path)
    robot.cargo = cargo
    captured = []

    class StopAfterConstruction(Exception):
        pass

    def inspect_follower(*_args, **kwargs):
        captured.append(kwargs['maintain_heading'])
        raise StopAfterConstruction

    monkeypatch.setattr(semantic_robot, 'WaypointFollower', inspect_follower)
    try:
        with pytest.raises(StopAfterConstruction):
            robot.move([(1., 0.)], 0., precise=precise)
        assert captured == [expected]
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_precise_navigation_targets_tighter_dock_heading(tmp_path, monkeypatch):
    robot = make_test_robot(tmp_path)
    captured = []

    class StopAfterConstruction(Exception):
        pass

    def inspect_follower(*_args, **kwargs):
        captured.append(kwargs.get('dock_yaw_tolerance'))
        raise StopAfterConstruction

    monkeypatch.setattr(semantic_robot, 'WaypointFollower', inspect_follower)
    try:
        with pytest.raises(StopAfterConstruction):
            robot.move([(1., 0.)], 0., precise=True)
        assert captured == [pytest.approx(.045)]
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_explicit_scene_reset_clears_latched_alerts_and_sim_clock(tmp_path):
    robot = make_test_robot(tmp_path)
    robot.previous_sim_time = 1.
    robot.object_baselines = {'target_red_ball': (-1., -4.)}
    robot.object_motion_alert = {'model': 'target_red_ball'}
    robot.contact_alert = {'unselected_objects': ['target_blue_cube']}
    robot.object_motion_events.append({'model': 'target_red_ball'})
    robot.contact_events.append({'models': ['me332_go2', 'target_blue_cube']})
    try:
        robot.reset_scene_feedback()
        assert robot.sim_time is None
        assert robot.previous_sim_time is None
        assert robot.object_baselines == {}
        assert robot.object_motion_alert is None
        assert robot.contact_alert is None
        assert len(robot.object_motion_events) == len(robot.contact_events) == 1
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_corridor_to_stairs_uses_standard_ramp_and_turns_at_the_corner(tmp_path, monkeypatch):
    import math
    from me332_interaction.maze_semantics import compile_plan

    robot = make_test_robot(tmp_path)
    robot.pose = (0., 0., .24, 0., -math.pi/2)
    robot.stop_motion = lambda: None
    robot.stop = lambda **kwargs: None
    commands, crossings = [], []
    robot.drive = lambda msg: commands.append((msg.linear.x, msg.angular.z))

    def advance(_duration):
        robot.sim_time += .034
        if len(commands) >= 10:
            yaw = -math.pi/2 if len(commands) < 14 else -math.pi
            robot.pose = (0., -3.50, .24, 0., yaw)
        if len(commands) > 20:
            raise RuntimeError('missed stair approach')

    def cross(course):
        crossings.append((course, robot.pose[:2]))
        robot.pose = (-3.49, -3.6, .24, 0., math.pi)

    monkeypatch.setattr(semantic_robot, 'sleep', advance)
    robot.cross_stairs = cross
    try:
        robot.run_plan(compile_plan(dict(intent='navigate', target=None, issue=None, actions=[
            dict(action='move', via='corridor', to='east'),
            dict(action='move', via='stairs', to='west')])))
        assert robot.state['phase'] == 'completed', robot.state
        assert commands[0] == pytest.approx((.068, 0.))
        assert commands[9] == pytest.approx((.5, 0.))
        assert any(x == 0. and w < 0. for x, w in commands)
        assert crossings == [('isolated_west', (0., -3.50))]
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_object_row_bypass_retains_all_low_speed_waypoints(tmp_path):
    from me332_interaction.maze_semantics import route_points
    robot = make_test_robot(tmp_path)
    points = route_points('turn', 'west', 'bypass')
    legs = []
    robot.move = lambda targets, *args, **kwargs: legs.append(targets)
    robot.stop = lambda **kwargs: None
    robot.follow_route = lambda *a, **kw: pytest.fail('cruising beside the unselected cube')
    try:
        robot.run_plan([
            dict(action='move', to='east', via='corridor', waypoints=[(-1.105, -3.6)]),
            dict(action='move', to='turn', via='flat', waypoints=[(-1.105, -4.67)]),
            dict(action='move', to='west', via='bypass', waypoints=points)])
        assert legs[-1] == points
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()
