import math
import pytest
from me332_arm.kinematics import solve
from me332_interaction.maze_semantics import pickup_dock
from me332_interaction import standard_maze as maze

@pytest.mark.parametrize('color', ['red', 'green', 'blue'])
def test_east_dock_inverse_kinematics_and_base_turn_clearance(color):
    x,y,yaw = pickup_dock('east',color)
    _,_,target=maze.OBJECTS['east',color]
    dx, dy = target[0]-x, target[1]-y
    forward = math.cos(yaw)*dx + math.sin(yaw)*dy
    lateral = -math.sin(yaw)*dx + math.cos(yaw)*dy
    assert .47 - 1e-9 <= forward <= .63 + 1e-9
    if color == 'green':
        assert forward == pytest.approx(.60)
        assert lateral == pytest.approx(.18)
    # Gripper and pre-grasp positions at the nominal observed base height.
    solve((forward, lateral, -.195))
    solve((forward, lateral, -.065))
    # Conservative circular check using 0.35 m base radius plus 0.04 m
    # observed tracking allowance. This does not model every link sweep.
    assert maze._segment_clear_static((x,y), (x,y), radius=.39)
    obstacles=maze.dynamic_obstacles({name:(*xy,.05) for (src,_),(name,_,xy) in maze.OBJECTS.items() if src=='east'})
    assert maze._segment_clear((x,y), (x,y), obstacles, radius=.39)


def test_green_dock_uses_live_target_position():
    objects = {name: xy for (source, _), (name, _, xy) in maze.OBJECTS.items()
               if source == 'east'}
    objects['target_green_cyl'] = (-.79, -4.40)
    dock = pickup_dock('east', 'green', objects)
    assert dock == pytest.approx((-.97, -3.80, -math.pi / 2))
    dx, dy = objects['target_green_cyl'][0]-dock[0], objects['target_green_cyl'][1]-dock[1]
    assert math.cos(dock[2])*dx + math.sin(dock[2])*dy == pytest.approx(.60)
    assert -math.sin(dock[2])*dx + math.cos(dock[2])*dy == pytest.approx(.18)


def test_east_dock_rejects_missing_live_target():
    with pytest.raises(ValueError, match='观测不完整'):
        pickup_dock('east', 'green', {'target_green_cyl': (-.8, -4.4)})
