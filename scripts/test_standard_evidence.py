"""Reject incomplete physical evidence even if the task server reported success."""
import csv
import math
from copy import deepcopy
from xml.etree import ElementTree as ET

import pytest

import standard_evidence as audit


def test_geometry_matches_the_two_supplied_worlds_and_loaded_stair_controller(tmp_path):
    profile = audit.verify_worlds(audit.FLAT, audit.STAIRS, audit.STAIRS)
    assert profile['grid'] == [6, 6]
    assert profile['gaps_m'] == pytest.approx([.32]*3)
    assert profile['depths_m'] == pytest.approx([.15, .20, .60, .20, .15])
    assert profile['rise_m'] == pytest.approx([.1, .1, .1, -.1, -.1, -.1])
    assert set(profile['east_objects']) == {'target_red_ball', 'target_green_cyl', 'target_blue_cube'}
    with pytest.raises(ValueError, match='Installed'):
        audit.verify_worlds(audit.FLAT, audit.STAIRS, audit.FLAT)
    for xpath, value in (
            (".//link[@name='tread_01']/collision/geometry/box/size", '.14 1 .1'),
            (".//link[@name='tread_02']/pose", '-2.65 -3.60 .10 0 0 0'),
            (".//link[@name='tread_03']/pose", '-2.235 -3.60 .15 .15 0 0'),
            (".//link[@name='trap_01']/pose", '-.6 -.39 0 0 0 0'),
            (".//model[@name='target_green_cyl']/link/collision/geometry/sphere/radius", '.10')):
        tree = ET.parse(audit.STAIRS)
        tree.find(xpath).text = value
        world = tmp_path / 'altered.sdf'
        tree.write(world)
        with pytest.raises(ValueError):
            audit.verify_worlds(audit.FLAT, world, world)


@pytest.mark.parametrize('xpath,value', [
    ("model[@name='start_marker']/pose", '.03 0 .011 0 0 0'),
    ("model[@name='goal_marker']/pose", '-5.95 -6 .011 0 0 0'),
    ("model[@name='start_green_ball']/link/collision/geometry/sphere/radius", '.025'),
    ("model[@name='start_blue_ball']/link/visual/material/diffuse", '1 0 0 1'),
])
def test_flat_world_must_keep_the_markers_and_all_three_balls(tmp_path, xpath, value):
    tree = ET.parse(audit.FLAT)
    tree.find('world/'+xpath).text = value
    world = tmp_path / 'flat.sdf'
    tree.write(world)
    with pytest.raises(ValueError):
        audit.verify_worlds(world, audit.STAIRS, audit.STAIRS)


def test_untouched_objects_are_measured_even_between_pick_and_release():
    poses = {name: [*xy, .045] for name, _, xy in audit.OBJECTS.values()}
    rows = [[t, 'empty', deepcopy(poses)] for t in (0., .1, .2)]
    rows[1][2]['target_blue_cube'][2] = .34
    assert audit.untouched_objects(rows, 'target_blue_cube')['unselected_max_shift_m'] == 0.
    # Movement below the runtime stop threshold must still be visible to the observer.
    rows[1][2]['target_green_cyl'][0] += .046
    with pytest.raises(ValueError, match='target_green_cyl'):
        audit.untouched_objects(rows, 'target_blue_cube')
    del rows[1][2]['target_green_cyl']
    with pytest.raises(ValueError, match='target_green_cyl'):
        audit.untouched_objects(rows, 'target_blue_cube')
    flat = [[t, state, {k: v for k, v in p.items() if k.startswith('start_')}]
            for t, state, p in rows]
    assert audit.untouched_objects(flat, 'start_red_ball', flat=True)['unselected_count'] == 2
    flat[1][2]['start_blue_ball'][2] = float('nan')
    with pytest.raises(ValueError, match='start_blue_ball'):
        audit.untouched_objects(flat, 'start_red_ball', flat=True)


def test_navigation_needs_each_cell_on_the_flat_route_and_the_physical_goal():
    path = [(0., 0.), (0., -1.2), (0., -2.4), (0., -3.6), (-1.2, -3.6), (-2.4, -3.6),
            (-3.6, -3.6), (-3.6, -2.4), (-4.8, -2.4), (-6., -2.4), (-6., -3.6),
            (-6., -4.8), (-6., -6.)]
    assert audit.verify_route(path)['goal_error_m'] < .001
    for incomplete in (path[:-1], path[1:], path[:5] + path[6:], [(0., 0.), (-6., -6.)]):
        with pytest.raises(ValueError):
            audit.verify_route(incomplete)


def test_second_world_requires_entering_a_dead_end_turning_and_returning_to_the_fork():
    maze, _ = audit.read_course(audit.BACKTRACK)
    solution = maze.plan(maze.start_cell, maze.goal_cell)
    assert audit.verify_route([maze.center(c) for c in solution], audit.BACKTRACK)['goal_error_m'] == 0.
    fork = (3, 3)
    i = solution.index(fork) + 1
    cells = solution[:i] + [(3, 2), (3, 1), (3, 1), (3, 2), fork] + solution[i:]
    trace = [dict(xyz_m=[*maze.center(cell), .25], stamp_s=float(t),
                  rpy_rad=[0., 0., -math.pi/2 if t < i+2 else math.pi/2])
             for t, cell in enumerate(cells)]
    result = audit.verify_backtrack(trace)
    assert result['branch_m'] == pytest.approx(2.4)
    assert result['turn_deg'] == pytest.approx(180.)
    assert result['entry_s'] < result['turn_start_s'] < result['turn_end_s'] < result['return_s']

    # Reaching the goal, briefly peeking into the branch, or backing out are insufficient.
    for invalid in (trace[:i] + trace[i+5:], trace[:i+1] + trace[i+3:],
                    trace[:i+4] + trace[i+5:], [dict(row, rpy_rad=[0., 0., 0.]) for row in trace]):
        with pytest.raises(ValueError, match='dead end'):
            audit.verify_backtrack(invalid)


def test_flat_pick_needs_a_real_lift_and_a_low_release_at_the_target():
    rows = []
    for i in range(40):
        held = 'start_red_ball' if 4 <= i <= 10 else 'empty'
        xyz = [.94, .28, .045] if i < 4 else [.82, .10, .18] if i <= 10 else [.74, .03, .045]
        if i == 10:
            xyz = [.74, .03, .066]
        rows.append([.1*i, held, {'start_red_ball': xyz, 'arm_base': [.35, .28, .24]}])
    assert audit.verify_pick(rows)['lift_m'] == pytest.approx(.135)
    for bad in (rows[:8], rows[11:]):
        with pytest.raises(ValueError):
            audit.verify_pick(bad)
    for i in range(4, 11):
        rows[i][2]['start_red_ball'][2] = .046
    with pytest.raises(ValueError):
        audit.verify_pick(rows)


def test_flat_deposit_is_measured_after_release_not_at_the_end_of_the_maze():
    rows = []
    for i in range(120):
        held = 'start_red_ball' if 4 <= i <= 10 else 'empty'
        xyz = ([.94, .28, .045] if i < 4 else [.82, .10, .18] if i <= 10 else
               [.74, .03+.0005*max(0, i-30), .045])
        if i == 10:
            xyz = [.74, .03, .066]
        rows.append([.1*i, held, {'start_red_ball': xyz, 'arm_base': [.35, .28, .24]}])
    summary = audit.verify_pick(rows)
    assert summary['deposit_xyz_m'] == pytest.approx([.74, .03, .045])
    assert summary['at_goal_xyz_m'] == rows[-1][2]['start_red_ball']
    assert summary['roll_after_deposit_m'] == pytest.approx(.0445)
    rows[12][2]['start_red_ball'] = [1.6, -.8, .045]
    rows[-1][2]['start_red_ball'] = [2., -1., .045]
    assert audit.verify_pick(rows)['deposit_xyz_m'] == [.74, .03, .045]
    for index, point in [(10, [.74, .03, .18]), (10, [.92, .24, .065]),
                         (11, [.90, .24, .045])]:
        bad = deepcopy(rows)
        bad[index][2]['start_red_ball'] = point
        with pytest.raises(ValueError):
            audit.verify_pick(bad)
    bad = deepcopy(rows)
    bad[7][1] = 'empty'
    with pytest.raises(ValueError):
        audit.verify_pick(bad)
    for row in rows[11:29]:
        row[2]['start_red_ball'][2] = .15
    with pytest.raises(ValueError):
        audit.verify_pick(rows)


def test_loaded_contact_reconstruction_uses_synchronized_joints_and_force():
    from me332_go2.stairs import JOINTS, LEGS, feet_from_joints
    from me332_go2.stairs import FOOT_RADIUS

    joints = dict(zip(JOINTS, [0., .9, -1.8]*4))
    foot = feet_from_joints(list(joints.values()))[0]
    trajectory = []
    for surface in audit.WEST.surfaces:
        x = audit.WEST.origin[0] - (surface.left+surface.right)/2 + foot.x
        for _ in range(5):
            t = len(trajectory)*.06
            trajectory.append(dict(stamp_s=t, joint_stamp_s=t, load_stamp_s=t,
                                   xyz_m=[x, -3.6, surface.height+FOOT_RADIUS-foot.z],
                                   quaternion_xyzw=[0., 0., 1., 0.], leg_joint_positions_rad=joints,
                                   foot_loads_n={leg+'_foot_force': 40. for leg in LEGS}))
    supports = audit.loaded_steps(trajectory)
    assert [s['height_m'] for s in supports] == pytest.approx([.1, .2, .3, .2, .1, 0])
    for bad in (trajectory[:-5], trajectory[5:]):
        with pytest.raises(ValueError):
            audit.loaded_steps(bad)
    for key, value in (('load_stamp_s', -1.), ('joint_stamp_s', -1.),
                       ('foot_loads_n', {leg+'_foot_force': 1. for leg in LEGS})):
        bad = [dict(row, **{key: value}) for row in trajectory]
        with pytest.raises(ValueError):
            audit.loaded_steps(bad)


def test_contact_order_uses_feet_only_and_requires_landing(tmp_path):
    path = tmp_path / 'contacts.csv'
    surfaces = ['tread_05', 'tread_04', 'tread_03', 'tread_02', 'tread_01', 'link']

    def write(sequence):
        with path.open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sim_ns', 'FR', 'FL', 'RR', 'RL', 'other'])
            for i, name in enumerate(sequence):
                for tick in range(200):
                    writer.writerow([(i*200+tick)*1_000_000, *([name]*4), 'RR_calf@tread_02'])

    write(surfaces)
    assert audit.stair_contacts(path)['sequence'] == surfaces
    for incomplete in (surfaces[:-1], surfaces[:3]+surfaces[4:], list(reversed(surfaces))):
        write(incomplete)
        with pytest.raises(ValueError):
            audit.stair_contacts(path)
    write(surfaces)
    data = path.read_text().splitlines()
    path.write_text('\n'.join(data[:1002] + data[-1:]))
    with pytest.raises(ValueError):
        audit.stair_contacts(path)


def test_confirmation_does_not_execute_a_different_model_or_take_the_bypass():
    label = dict(intent='transport', issue=None, target=dict(source='start', color='red'),
                 actions=[dict(action='pick'), dict(action='move', via='corridor', to='east'),
                          dict(action='move', via='stairs', to='west'), dict(action='place', at='west')])
    plan = {'label': label, 'executable': True}
    audit.verify_plan(plan, 'start_red_ball')
    for wrong in ('start_green_ball', 'target_red_ball'):
        with pytest.raises(ValueError):
            audit.verify_plan(plan, wrong)
    bypass = deepcopy(plan)
    bypass['label']['actions'][2:3] = [dict(action='move', via='flat', to='turn'),
                                      dict(action='move', via='bypass', to='west')]
    with pytest.raises(ValueError):
        audit.verify_plan(bypass, 'start_red_ball')
    plan['executable'] = False
    with pytest.raises(ValueError):
        audit.verify_plan(plan, 'start_red_ball')


def test_delivery_requires_observed_lift_unbroken_hold_and_stable_release():
    rows = []
    for i in range(61):
        x = max(-3.5, min(0., -.1*(i-8)))
        z = .54 if -2.9 <= x <= -1.58 else .24
        held = 'start_red_ball' if 5 <= i < 46 else 'empty'
        ball = ([.94, .28, .045] if i < 5 else
                [x-.4, -3.6, .60] if i < 46 else [-3.9, -3.6, .045])
        rows.append([.1*i, held, {'arm_base': [x, -3.6, z], 'start_red_ball': ball}])
    good = audit.verify_cargo(rows, 'start_red_ball', 2., 4.1)
    assert good['deposit_xyz_m'] == [-3.9, -3.6, .045]

    for index, column, value in (
            (28, 1, 'empty'), (28, 1, 'start_blue_ball'), (50, 0, 1.),
            (12, 2, {'arm_base': [-.4, -3.6, .24], 'start_red_ball': [-.8, -3.6, .06]}),
            (19, 2, {'arm_base': [-1.25, -3.6, .24], 'start_red_ball': [-1.68, -3.6, .22]}),
            (32, 2, {'arm_base': [-2.4, -3.6, .54], 'start_red_ball': [-2.4, -3.6, .33]}),
            (57, 2, {'arm_base': [-3.5, -3.6, .24], 'start_red_ball': [-3.6, -3.6, .045]}),
            (60, 2, {'arm_base': [-3.5, -3.6, .24], 'start_red_ball': [0., 0., .045]})):
        bad = deepcopy(rows)
        bad[index][column] = value
        with pytest.raises(ValueError):
            audit.verify_cargo(bad, 'start_red_ball', 2., 4.1)
    with pytest.raises(ValueError):
        audit.verify_cargo(rows[:42], 'start_red_ball', 2., 4.1)


def test_blue_cube_can_be_grasped_on_the_floor_but_must_be_lifted_before_return():
    name = 'target_blue_cube'
    rows = []
    for i in range(65):
        x = max(-3.5, min(-1.10, -1.1-.1*(i-20)))
        arm = [-1.29, -4.43, .24] if i < 10 else [x, -3.6, .54 if x < -1.58 else .24]
        cube = ([-1.5, -4.9, .045] if i < 6 else [-1.45, -4.78, .34] if i < 10 else
                [x-.39, -3.6, .60] if i < 48 else [-3.9, -3.6, .045])
        rows.append([i*.1, name if 4 <= i < 48 else 'empty', {'arm_base': arm, name: cube}])
    assert audit.verify_cargo(rows, name, 2.4, 4.2)['min_clearance_m'] > .04
    rows[11][2][name] = [-1.49, -3.6, .06]
    with pytest.raises(ValueError, match='too low'):
        audit.verify_cargo(rows, name, 2.4, 4.2)
