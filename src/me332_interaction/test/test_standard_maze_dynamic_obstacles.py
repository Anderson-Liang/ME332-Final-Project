"""Dynamic target clearance for east-side carried transport."""
from itertools import combinations
from math import dist, hypot

import pytest

from me332_interaction.maze_semantics import pickup_dock
from me332_interaction.standard_maze import (
    COLORS, OBJECTS as SCENE_OBJECTS, POINTS, TARGET_MIN_CLEARANCE_M,
    dynamic_obstacles, safe_transport_route,
)


OBJECTS = {
    model: (*point, .05, 0., 0., 0., 1.)
    for (source, _color), (model, _shape, point) in SCENE_OBJECTS.items()
    if source == 'east'
}


def test_dynamic_obstacles_only_include_unselected_targets():
    obstacles = dynamic_obstacles(OBJECTS, held='target_green_cyl')
    assert {obstacle.model for obstacle in obstacles} == {
        'target_red_ball', 'target_blue_cube'}
    assert all(obstacle.radius > 0. for obstacle in obstacles)


def test_every_target_pair_has_at_least_one_point_two_times_the_safe_transport_clearance():
    obstacles = dynamic_obstacles(OBJECTS)
    clearances = [dist((left.x, left.y), (right.x, right.y))
                  - left.radius - right.radius
                  for left, right in combinations(obstacles, 2)]
    assert min(clearances) >= TARGET_MIN_CLEARANCE_M


@pytest.mark.parametrize('color', COLORS)
def test_each_target_has_a_clear_approach_return_and_transport_route(color):
    model = SCENE_OBJECTS['east', color][0]
    dock = pickup_dock('east', color)
    routes = (
        (POINTS['east'], dock[:2], None),
        (dock[:2], POINTS['east'], model),
        (POINTS['east'], POINTS['turn'], model),
    )
    for start, destination, held in routes:
        route = safe_transport_route(start, destination, OBJECTS, held=held)
        assert route and route[-1] == destination
        assert all(first != second for first, second in zip([start, *route], route))


def test_too_close_live_targets_are_rejected_even_if_the_default_scene_is_safe():
    moved = {
        **OBJECTS,
        'target_red_ball': (-1.34, -4.06, .05, 0., 0., 0., 1.),
        'target_blue_cube': (-.86, -4.06, .05, 0., 0., 0., 1.),
    }
    with pytest.raises(RuntimeError, match='没有安全通道'):
        safe_transport_route(POINTS['east'], POINTS['turn'], moved,
                             held='target_green_cyl')


def test_missing_target_observation_is_rejected():
    with pytest.raises(ValueError, match='观测不完整'):
        safe_transport_route(POINTS['east'], POINTS['turn'], {}, held='target_green_cyl')


def test_incomplete_live_target_set_is_rejected():
    with pytest.raises(ValueError, match='观测不完整'):
        safe_transport_route(POINTS['east'], POINTS['turn'],
                             {'target_red_ball': OBJECTS['target_red_ball']},
                             held='target_green_cyl')


def test_green_return_route_keeps_extra_clearance_from_unselected_red_ball():
    # A real carry run displaced the ball at a measured centre distance of
    # about 0.343 m while approaching the former return-route corner.
    start = (-1.377, -4.399)
    destination = POINTS['east']
    obstacle = OBJECTS['target_red_ball'][:2]
    route = safe_transport_route(start, destination, OBJECTS, held='target_green_cyl')
    for first, last in zip([start, *route], route):
        dx, dy = last[0] - first[0], last[1] - first[1]
        length_sq = dx * dx + dy * dy
        ratio = max(0., min(1., ((obstacle[0] - first[0]) * dx
                                  + (obstacle[1] - first[1]) * dy) / length_sq))
        distance = hypot(obstacle[0] - first[0] - ratio * dx,
                         obstacle[1] - first[1] - ratio * dy)
        assert distance >= .395 - 1.e-9
