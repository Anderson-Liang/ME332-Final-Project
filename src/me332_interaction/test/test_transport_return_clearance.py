import math
import pytest
from me332_interaction import standard_maze as maze
from me332_interaction.maze_semantics import pickup_dock

OBSERVATIONS = {name: (*xy, .05, 0., 0., 0., 1.)
                for (source, _color), (name, _shape, xy) in maze.OBJECTS.items() if source == 'east'}

@pytest.mark.parametrize('color', ['red', 'green', 'blue'])
def test_three_colors_approach_return_and_carry(color):
    dock = pickup_dock('east', color)[:2]
    model = maze.OBJECTS['east', color][0]
    for start, end, held, extra in [
        (maze.POINTS['east'], dock, None, .075),
        (dock, maze.POINTS['east'], model, .075),
        (maze.POINTS['east'], maze.POINTS['turn'], model, .05),
    ]:
        route = maze.safe_transport_route(start, end, OBSERVATIONS, held, object_margin=extra)
        obstacles = maze.dynamic_obstacles(OBSERVATIONS, held)
        assert route[-1] == end
        for first, last in zip([start, *route], route):
            assert maze._segment_clear(first, last, obstacles,
                   radius=maze.ROBOT_NAV_RADIUS_M + maze.TRANSPORT_TRACKING_MARGIN_M + extra)
            assert maze._segment_clear_static(first, last,
                   radius=maze.ROBOT_NAV_RADIUS_M + maze.TRANSPORT_TRACKING_MARGIN_M)

@pytest.mark.parametrize('extra', [0., .049, -1., float('nan'), float('inf')])
def test_rejects_lower_or_nonfinite_clearance(extra):
    with pytest.raises(ValueError):
        maze.safe_transport_route(maze.POINTS['east'], maze.POINTS['turn'], OBSERVATIONS,
                                  held='target_green_cyl', object_margin=extra)

def test_green_measured_return_has_greater_red_clearance():
    start=(-1.372814, -4.3844)
    route=maze.safe_transport_route(start, maze.POINTS['east'], OBSERVATIONS,
                                    held='target_green_cyl', object_margin=.075)
    for a,b in zip([start,*route], route):
        assert maze._segment_clear(a,b, [maze.DynamicObstacle('red',-1.5,-3.9,.045)],
                                   radius=.25+.02+.075)


def test_green_staged_return_accepts_nominal_route():
    pose = (-.98, -3.80, -math.pi / 2)
    for target, heading in maze.GREEN_CARRY_STAGES:
        maze.check_green_carry_stage(pose, target, heading, OBSERVATIONS)
        pose = (*target, heading)


def test_blue_backs_out_of_the_diagonal_gap_before_turning_toward_stairs():
    pose = pickup_dock('east', 'blue', OBSERVATIONS)
    assert pose == pytest.approx((-1.29, -4.43, math.atan2(-.47, -.21)))
    stages = maze.CARRY_STAGES['target_blue_cube']
    assert stages[0][1] == pose[2]
    assert stages[0][0][1] >= -3.70
    for target, heading in stages:
        for i in range(8):
            for drift in (-.075, .075):
                start = (pose[0]+.05*math.cos(i*math.pi/4),
                         pose[1]+.05*math.sin(i*math.pi/4), pose[2]+drift)
                maze.check_carry_stage(start, target, heading, OBSERVATIONS, 'target_blue_cube')
        pose = (*target, heading)
    assert math.dist(pose[:2], maze.POINTS['east']) < .2
    assert pose[2] == math.pi


def test_blue_return_rejects_the_measured_rear_thigh_collision_and_missing_cylinder():
    held = 'target_blue_cube'
    # Gazebo reported RR_thigh contact with the unselected green cylinder
    # on the old west-facing, lateral return from the south of the cube.
    pose = (-1.130, -4.599, -3.046)
    with pytest.raises(RuntimeError, match='净空不足'):
        maze.check_carry_stage(pose, pose[:2], pose[2], OBSERVATIONS, held)
    missing = {k: v for k, v in OBSERVATIONS.items() if k != 'target_green_cyl'}
    with pytest.raises(ValueError, match='观测不完整'):
        maze.check_carry_stage(pose, pose[:2], pose[2], missing, held)


def test_loaded_green_returns_to_stair_lane_without_reentering_the_target_row():
    pose = (-.9737, -3.8035, -1.5663)
    total_turn = 0.
    total_distance = 0.
    for target, heading in maze.GREEN_CARRY_STAGES:
        total_turn += abs(math.remainder(heading-pose[2], math.tau))
        total_distance += math.dist(pose[:2], target)
        assert target[1] >= -3.70
        # The previous stage can settle anywhere in the dock tolerance.
        for i in range(8):
            for drift in (-.075, .075):
                start = (pose[0]+.05*math.cos(i*math.pi/4),
                         pose[1]+.05*math.sin(i*math.pi/4), pose[2]+drift)
                maze.check_green_carry_stage(start, target, heading, OBSERVATIONS)
        pose = (*target, heading)
    assert total_turn <= math.pi/2 + .01
    assert total_distance <= .5
    assert math.dist(pose[:2], maze.POINTS['east']) < .2
    assert pose[2] == math.pi


def test_green_pickup_departure_clears_wall_from_measured_pose():
    # The full-flow run settles the pickup slightly south of its planned point.
    # Holding that position while turning swings the stowed arm into the east
    # wall. Moving north before turning provides checked clearance.
    pose = (-1.000627363, -3.711358789, -1.618298848)
    objects = {name: (*xy, .05, 0., 0., 0., 1.)
               for (source, _color), (name, _shape, xy) in maze.OBJECTS.items()
               if source == 'east'}
    with pytest.raises(RuntimeError, match='净空不足'):
        maze.check_green_carry_stage(pose, (-1., -3.70), math.pi / 3, objects)
    for target, heading in maze.GREEN_CARRY_STAGES:
        maze.check_green_carry_stage(pose, target, heading, objects)
        pose = (*target, heading)


def test_green_loaded_turn_uses_oriented_base_footprint():
    # This settled pickup pose was rejected by the old 0.44 m all-direction
    # base circle. The blue cube is behind and to the left of the stowed arm.
    pose = (-1.0976841576, -4.6396531935, 1.0429241074)
    maze.check_green_carry_stage(pose, pose[:2], -math.pi / 2, OBSERVATIONS)


def test_green_legacy_return_clears_blue_cube_from_measured_pose():
    # The bccfa79 simulation stopped after stage three. Treating the cargo
    # envelope as a circle around this measured pose falsely intersected the
    # staggered blue cube, while the oriented base and stowed-arm checks clear.
    pose = (-1.0976841576, -4.6396531935, 1.0429241074)
    target, heading = (-1., -3.70), math.pi / 3
    maze.check_green_carry_stage(pose, target, heading, OBSERVATIONS)


def test_green_staged_return_rejects_obstacle_and_missing_observation():
    # Place the obstacle on the first staged segment. The route now clears
    # the old southern lane where the previous fixture put this cube.
    blocked = dict(OBSERVATIONS, target_blue_cube=(-1.0, -3.70))
    target, heading = maze.GREEN_CARRY_STAGES[0]
    with pytest.raises(RuntimeError, match='净空不足'):
        maze.check_green_carry_stage((-.98, -3.80, -math.pi / 2), target, heading, blocked)
    with pytest.raises(ValueError, match='观测不完整'):
        maze.check_green_carry_stage((-.98, -3.80, -math.pi / 2), target, heading, {})


def test_green_stage_checks_heading_independently_of_position():
    # A follower can translate before rotating.  Checking only simultaneous
    # position/yaw interpolation misses the obstacle on that trajectory.
    observations = dict(OBSERVATIONS, target_red_ball=(2.52, 2.63),
                        target_blue_cube=(10., 10.))
    with pytest.raises(RuntimeError, match='净空不足'):
        maze.check_green_carry_stage((2., 2., 0.), (2., 2.8), math.pi / 2,
                                     observations)
