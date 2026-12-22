"""Manipulation contact exceptions exist only for the active target and arm action."""
from types import SimpleNamespace

import pytest
import rclpy
from ros_gz_interfaces.msg import Contact, Contacts, Entity

from me332_project.semantic_robot import make_robot

RED = 'target_red_ball'
GREEN = 'target_green_cyl'
ROBOT = 'me332_go2'
START_RED = 'start_red_ball'
START_GREEN = 'start_green_ball'
START_BLUE = 'start_blue_ball'
BLUE = 'target_blue_cube'


@pytest.fixture
def robot(tmp_path):
    rclpy.init(args=[])
    node = make_robot(tmp_path)
    node.held = 'empty'
    node.pose = (0., 0., .32, 0., 0.)
    node.objects = {
        START_RED: (.94, .28), START_GREEN: (.94, .52), START_BLUE: (.94, .76),
        RED: (-1.5, -3.9), GREEN: (-.8, -4.4), BLUE: (-1.5, -4.9),
    }
    node.guard = lambda: None
    node.move = lambda *args, **kwargs: None
    node.wait = lambda *args, **kwargs: SimpleNamespace(results=[SimpleNamespace(successful=True)])
    node.params.set_parameters = lambda _params: None
    node.stop = lambda **kwargs: None
    node.stop_motion = lambda: None
    node.release_control = lambda: None
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def contact(robot, first, second):
    msg = Contacts()
    item = Contact()
    item.collision1 = Entity(name=f'{first}::link::collision')
    item.collision2 = Entity(name=f'{second}::link::collision')
    msg.contacts = [item]
    robot.on_contacts(msg)


def pick(model=GREEN, color='green'):
    return {'action': 'pick', 'model': model, 'source': 'start', 'color': color}


def test_selected_target_remains_protected_during_navigation(robot):
    def move(*args, **kwargs):
        contact(robot, ROBOT, GREEN)
        assert robot.contact_alert['unselected_objects'] == [GREEN]
    robot.move = move
    robot.service = lambda _name: None
    robot.run_plan([pick()])
    assert robot.manipulation_target is None


def test_pick_allows_only_active_target_robot_contact_and_keeps_motion_monitor(robot):
    robot.objects[RED] = (0., 0.)
    robot.objects[GREEN] = (1., 0.)
    seen = []
    def service(name):
        seen.append((name, robot.manipulation_target))
        contact(robot, ROBOT, GREEN)
        assert robot.contact_alert is None
        assert robot.object_baselines[RED] == (0., 0.)
        if name == 'pick':
            contact(robot, ROBOT, RED)
            assert robot.contact_alert['unselected_objects'] == [RED]
            robot.contact_alert = None
            contact(robot, GREEN, RED)
            assert RED in robot.contact_alert['unselected_objects']
            robot.contact_alert = None
    robot.service = service
    robot.run_plan([pick()])
    assert seen == [('arm_ready', GREEN), ('pick', GREEN), ('carry_stow', GREEN)]
    assert robot.manipulation_target is None
    assert GREEN not in robot.object_baselines
    assert RED in robot.object_baselines


@pytest.mark.parametrize('failed', ['arm_ready', 'pick', 'carry_stow'])
def test_pick_failure_always_clears_selection(robot, failed):
    def service(name):
        assert robot.manipulation_target == GREEN
        if name == failed:
            raise RuntimeError('arm failed')
    robot.service = service
    robot.run_plan([pick()])
    assert robot.state['phase'] == 'failed'
    assert robot.manipulation_target is None
    robot.cargo = None
    contact(robot, ROBOT, GREEN)
    assert robot.contact_alert['unselected_objects'] == [GREEN]


@pytest.mark.parametrize('failure', [False, True])
def test_place_scope_and_cleanup_even_if_held_feedback_changes(robot, failure):
    robot.cargo = GREEN
    robot.held = GREEN
    def service(name):
        assert name == 'place'
        robot.held = 'empty'
        robot.cargo = None
        contact(robot, ROBOT, GREEN)
        assert robot.contact_alert is None
        if failure:
            raise RuntimeError('place failed')
    robot.service = service
    robot.run_plan([{'action': 'place'}])
    assert robot.state['phase'] == ('failed' if failure else 'completed')
    assert robot.manipulation_target is None
    contact(robot, ROBOT, GREEN)
    assert robot.contact_alert['unselected_objects'] == [GREEN]


def test_place_can_finish_after_arm_confirms_release_before_service_returns(robot):
    robot.cargo = GREEN
    robot.held = GREEN
    robot.pose_at = robot.observation_at = __import__('time').monotonic()
    robot.sim_time = 10.
    robot.previous_sim_time = 10.
    robot.sim_time_at_wall = robot.pose_at
    robot.guard = type(robot).guard.__get__(robot, type(robot))

    def service(name):
        assert name == 'place'
        robot.held = 'empty'
        robot.observation_at = __import__('time').monotonic()
        robot.guard()

    robot.service = service
    robot.run_plan([{'action': 'place'}])

    assert robot.state['phase'] == 'completed'
    assert robot.cargo is None
    assert robot.held == 'empty'


def test_place_still_rejects_unexpected_nonempty_held_feedback(robot):
    robot.cargo = GREEN
    robot.held = GREEN
    robot.pose_at = robot.observation_at = __import__('time').monotonic()
    robot.sim_time = 10.
    robot.previous_sim_time = 10.
    robot.sim_time_at_wall = robot.pose_at
    robot.guard = type(robot).guard.__get__(robot, type(robot))

    def service(name):
        assert name == 'place'
        robot.held = BLUE
        robot.observation_at = __import__('time').monotonic()
        robot.guard()

    robot.service = service
    robot.run_plan([{'action': 'place'}])

    assert robot.state['phase'] == 'failed'
    assert '携带物体反馈丢失或过期' in robot.state['message']
    assert robot.manipulation_target is None


def test_reset_and_emergency_stop_clear_scope(robot):
    robot.manipulation_target = GREEN
    robot.reset_scene_feedback()
    assert robot.manipulation_target is None
    robot.manipulation_target = RED
    robot.on_control_stop(None)
    assert robot.manipulation_target is None


def test_consecutive_tasks_do_not_keep_previous_selection(robot):
    seen = []
    robot.service = lambda name: seen.append((name, robot.manipulation_target))
    robot.run_plan([pick()])
    robot.held = 'empty'
    robot.run_plan([pick(RED, 'red')])
    assert seen == [(name, model) for model in (GREEN, RED)
                    for name in ('arm_ready', 'pick', 'carry_stow')]
    assert robot.manipulation_target is None


def test_task_monitor_baselines_every_scene_object(robot):
    robot._begin_object_monitor()
    assert set(robot.object_baselines) == {
        START_RED, START_GREEN, START_BLUE, RED, GREEN, BLUE,
    }


def test_task_monitor_refuses_to_start_without_every_scene_object(robot):
    robot.objects.pop(START_BLUE)
    with pytest.raises(RuntimeError, match='场景物体观测不完整'):
        robot._begin_object_monitor()


def test_start_object_contact_is_protected_unless_it_is_the_active_arm_target(robot):
    robot.manipulation_target = START_RED
    contact(robot, ROBOT, START_RED)
    assert robot.contact_alert is None

    contact(robot, ROBOT, START_GREEN)
    assert robot.contact_alert['unselected_objects'] == [START_GREEN]


def test_start_and_east_objects_are_checked_for_unselected_motion(robot):
    robot._begin_object_monitor()
    robot.objects[START_BLUE] = (.94, .84)
    robot._check_object_motion()
    assert robot.object_motion_alert['model'] == START_BLUE
    assert robot.object_motion_alert['displacement_m'] == pytest.approx(.08)


def test_task_monitor_accumulates_unselected_motion_across_multiple_moves(robot):
    original = robot.objects[START_BLUE]
    move_count = 0

    def move(*args, **kwargs):
        nonlocal move_count
        move_count += 1
        assert robot.object_baselines[START_BLUE] == original
        robot.objects[START_BLUE] = (original[0], original[1] + .04 * move_count)
        robot._check_object_motion()
        if move_count == 1:
            assert robot.object_motion_alert is None

    def guard():
        if robot.object_motion_alert:
            raise RuntimeError('检测到物体位移')

    robot.move = move
    robot.guard = guard
    robot.run_plan([
        {'action': 'move', 'to': 'east', 'via': 'flat',
         'waypoints': [(0., 0.), (1., 0.)]},
        {'action': 'move', 'to': 'turn', 'via': 'flat',
         'waypoints': [(1., 0.), (2., 0.)]},
    ])

    assert move_count == 2
    assert robot.object_baselines[START_BLUE] == original
    assert robot.object_motion_alert['model'] == START_BLUE
    assert robot.object_motion_alert['displacement_m'] == pytest.approx(.08)
    assert robot.state['phase'] == 'failed'


def test_user_stop_clears_scope_even_when_pause_fails(robot, monkeypatch):
    robot.manipulation_target = GREEN
    robot.stop = type(robot).stop.__get__(robot, type(robot))
    monkeypatch.setattr(robot, 'trigger_control_stop', lambda: None)
    monkeypatch.setattr('me332_project.semantic_robot.subprocess.run',
                        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=''))
    with pytest.raises(RuntimeError, match='未确认仿真暂停'):
        robot.stop()
    assert robot.manipulation_target is None


def test_failed_reservation_clears_old_scope(robot, monkeypatch):
    from time import monotonic
    robot.manipulation_target = RED
    robot.gait = 'idle'
    robot.pose_at = robot.observation_at = monotonic()
    monkeypatch.setattr(robot, 'acquire_control', lambda: (_ for _ in ()).throw(RuntimeError('claim failed')))
    with pytest.raises(RuntimeError, match='claim failed'):
        robot.reserve(at_start=False)
    assert robot.manipulation_target is None
    assert not robot.busy
