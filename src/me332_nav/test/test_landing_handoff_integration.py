"""The shared crossing must guard its final RL-to-CHAMP handoff."""
from types import SimpleNamespace

import pytest

from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, inverse_leg
from me332_nav.stairs import STAIR_COURSES
from me332_nav.stair_crossing import StairCrossing


def observe(crossing, t, progress, *, height=0., speed=0., angular=0.,
            force=10., idle=True, include_loads=True):
    course = crossing.course
    body = Point(course.origin[0] + course.direction * progress,
                 course.origin[1] + course.direction * course.lane, height + .30)
    orientation = (Quaternion(0., 0., 0., 1.) if course.direction == 1
                   else Quaternion(0., 0., 1., 0.))
    local_feet = (Point(.19, -.14, -.28), Point(.19, .14, -.28),
                  Point(-.19, -.14, -.28), Point(-.19, .14, -.28))
    positions = [value for index, foot in enumerate(local_feet)
                 for value in inverse_leg(index, foot)]
    stamp = SimpleNamespace(sec=int(t), nanosec=round((t % 1.) * 1.e9))
    crossing.receive_joints(SimpleNamespace(
        header=SimpleNamespace(stamp=stamp), name=list(JOINTS), position=positions))
    if include_loads:
        crossing.receive_loads(SimpleNamespace(
            header=SimpleNamespace(stamp=stamp), joint_names=['foot_force'],
            interface_values=[SimpleNamespace(
                interface_names=[f'{leg}_foot_force' for leg in LEGS],
                values=[force] * 4)]))
    return crossing.update(t, body, orientation, speed, angular, idle)


def advance_to_descent(crossing):
    course = crossing.course
    top = course.surfaces[2]
    events = ((course.first_edge - .30, 0.),
              ((top.left + top.right) / 2., top.height),
              (top.right - .30, top.height))
    now = 10.
    for progress, height in events:
        decision = None
        for tick in range(8):
            decision = observe(crossing, now + .1 * tick, progress, height=height)
        assert decision.switch in ('rl', 'champ')
        crossing.switched(decision.switch)
        now += 2.
    assert crossing.traversal.phase == 'descent'
    return now


@pytest.mark.parametrize('course_name', ['long', 'isolated_east', 'isolated_west'])
@pytest.mark.parametrize('unsafe', [
    {'force': 0.},
    {'speed': .04},
    {'angular': .10},
    {'height': .06},
    {'include_loads': False},
])
def test_final_handoff_requires_measured_four_foot_landing(course_name, unsafe):
    crossing = StairCrossing(STAIR_COURSES[course_name])
    now = advance_to_descent(crossing)
    landing = crossing.course.surfaces[5].left + .45

    for tick in range(8):
        decision = observe(crossing, now + .1 * tick, landing, **unsafe)

    assert decision.switch is None
    assert crossing.traversal.phase == 'descent'
    assert crossing.traversal.mode == 'rl'


@pytest.mark.parametrize('course_name', ['long', 'isolated_east', 'isolated_west'])
def test_lightly_loaded_landing_reaches_champ_switch_after_settling(course_name):
    crossing = StairCrossing(STAIR_COURSES[course_name])
    now = advance_to_descent(crossing)
    # A .19 m rear offset leaves .26 m beyond the edge, past the brake point.
    landing = crossing.course.surfaces[5].left + .45
    for tick in range(6):
        assert observe(crossing, now + .1 * tick, landing, force=.5165).switch is None
    decision = observe(crossing, now + .6, landing, force=.5165)
    assert decision.switch == 'champ'
    crossing.switched(decision.switch)
    assert crossing.traversal.complete
