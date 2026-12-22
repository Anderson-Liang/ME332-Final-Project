"""Check standard maze demonstrations against physical observations."""
import csv
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from me332_go2.stairs import JOINTS, LEGS, Point, Quaternion, feet_from_joints
from me332_interaction.maze_semantics import compile_plan
from me332_interaction.standard_maze import OBJECTS, boxes, check_scene, coordinates
from me332_nav.standard_flat import read_course
from me332_nav.stairs import STAIR_COURSES, StairSample, StairWitness


ROOT = Path(__file__).resolve().parents[1]
FLAT = ROOT / '标准迷宫仿真/标准迷宫仿真.sdf'
BACKTRACK = ROOT / 'src/me332_nav/worlds/me332_backtrack.sdf'
FLAT_WORLDS = {'flat': FLAT, 'backtrack': BACKTRACK}
STAIRS = ROOT / '标准迷宫台阶仿真/标准迷宫台阶仿真.sdf'
WEST = STAIR_COURSES['isolated_west']
TREADS = ('tread_05', 'tread_04', 'tread_03', 'tread_02', 'tread_01')


def verify_worlds(flat, stairs, installed):
    """Check both selected SDFs, including assumptions used in the measurement code."""
    if installed.read_bytes() != stairs.read_bytes():
        raise ValueError('Installed stair world differs from the supplied file. Rebuild me332_nav.')
    maze, _ = read_course(flat)
    scene = check_scene(stairs)
    base, extended = (ET.parse(path).find('world') for path in (flat, stairs))
    for name in ('start_marker', 'goal_marker'):
        # The start disk is visual-only in the stair variant. Compare x/y.
        xpath = f"model[@name='{name}']"
        if coordinates(base.find(xpath)) != coordinates(extended.find(xpath)):
            raise ValueError(f'Changed marker position: {name}')
    for (source, _), (name, _, _) in OBJECTS.items():
        if source != 'start':
            continue
        xpath = f"model[@name='{name}']"
        for field in ('pose', 'link/collision/geometry/sphere/radius',
                      'link/visual/geometry/sphere/radius', 'link/visual/material/diffuse'):
            values = [tuple(map(float, world.findtext(f'{xpath}/{field}', '').split()))
                      for world in (base, extended)]
            if not values[0] or values[0] != values[1]:
                raise ValueError(f'Changed start ball: {name}/{field}')
    for name in ('wall_simple', 'maze_walls'):
        xpath = f"model[@name='{name}']"
        if list(boxes(base.find(xpath))) != list(boxes(extended.find(xpath))):
            raise ValueError(f'Changed walls in {name}')
    walls = base.find("model[@name='maze_walls']")
    traps = [box for link, box in zip(walls.findall('link'), boxes(walls))
             if link.get('name').startswith('trap_')]
    gaps = []
    for lower, upper in zip(traps[::2], traps[1::2]):
        x = lower[0]
        y = (lower[1]+upper[1])/2
        gap = upper[1]-lower[1]-lower[3]-upper[3]
        edge = frozenset(maze.cell_at(x+dx, y) for dx in (-.6, .6))
        if not (x == upper[0] and 0 < gap < .5 and edge not in maze.passages):
            raise ValueError('Narrow opening incorrectly treated as a route')
        gaps.append(round(gap, 6))
    if not gaps or min(maze.columns, maze.rows) < 4:
        raise ValueError('Missing narrow passages or undersized maze')
    depths = []
    heights = [0.]
    for name, surface in zip(TREADS, WEST.surfaces):
        link = extended.find(f"model[@name='standard_maze_double_sided_stairs']/link[@name='{name}']")
        x, y, z, roll, pitch, yaw = map(float, link.findtext('pose').split())
        depth, width, height = map(float, link.findtext('collision/geometry/box/size').split())
        center = WEST.origin[0] + WEST.direction*(surface.left+surface.right)/2
        expected = (center, WEST.origin[1], surface.height/2, 0., 0., 0.,
                    surface.right-surface.left, 1., surface.height)
        if depth < .15 or math.dist((x, y, z, roll, pitch, yaw, depth, width, height), expected) > 1e-6:
            raise ValueError(f'{name} does not match the physical stair controller')
        depths.append(depth)
        heights.append(z+height/2)
    rises = [round(b-a, 6) for a, b in zip(heights, heights[1:]+[0.])]
    if any(abs(rise) < .10 for rise in rises):
        raise ValueError('Riser below 10 cm')
    for info in scene['objects'].values():
        geometry = extended.find(f"model[@name='{info['model']}']/link/collision/geometry")
        if info['shape'] == 'box':
            dimensions = list(map(float, geometry.findtext('box/size').split()))
        else:
            dimensions = [2*float(geometry.findtext(f"{info['shape']}/radius"))]
            if info['shape'] == 'cylinder':
                dimensions.append(float(geometry.findtext('cylinder/length')))
        if not all(math.isclose(d, .09) for d in dimensions):
            raise ValueError('Cargo dimensions disagree with clearance measurements')
    return dict(grid=[maze.columns, maze.rows], gaps_m=gaps, depths_m=depths, rise_m=rises,
                east_objects=[v['model'] for k, v in scene['objects'].items() if k.startswith('east/')])


def verify_route(path, world=FLAT):
    """Check the measured flat path against the SDF rather than counting waypoints in logs."""
    maze, _ = read_course(world)
    cells = maze.plan(maze.start_cell, maze.goal_cell)
    remaining = iter(path)
    for cell in cells:
        if not any(math.dist(point[:2], maze.center(cell)) < .25 for point in remaining):
            raise ValueError(f'Missing odometry at maze cell {cell}')
    error = math.dist(path[-1][:2], maze.center(maze.goal_cell))
    if not error <= .055:
        raise ValueError('Robot is outside the goal tolerance')
    return dict(cells_visited=len(cells), goal_error_m=error, final_xy_m=path[-1][:2])


def verify_backtrack(trace):
    """Find a physical U-turn in a blind branch, independently of the planner's logs."""
    maze, _ = read_course(BACKTRACK)
    solution = maze.plan(maze.start_cell, maze.goal_cell)
    # Group consecutive observations near a cell centre. Keep the heading
    # both on arrival and on departure so backing out cannot count as a turn.
    visits = []
    for sample in trace:
        point = sample['xyz_m'][:2]
        cell = maze.cell_at(*point)
        if math.dist(maze.center(cell), point) > .33:
            continue
        if visits and visits[-1][0] == cell:
            visits[-1] = cell, visits[-1][1], sample
        else:
            visits.append((cell, sample, sample))
    cells = [cell for cell, _, _ in visits]
    for i, (end, arrival, departure) in enumerate(visits):
        if end in solution or sum(end in passage for passage in maze.passages) != 1:
            continue
        left = next((j for j in range(i-1, -1, -1) if cells[j] in solution), None)
        right = next((j for j in range(i+1, len(cells)) if cells[j] in solution), None)
        if left is None or right is None or cells[left] != cells[right]:
            continue
        fork = cells[left]
        branch = maze.plan(fork, end)
        if len(branch) < 3 or cells[left:i+1] != branch or cells[i:right+1] != branch[::-1]:
            continue
        angle = math.remainder(departure['rpy_rad'][2] - arrival['rpy_rad'][2], math.tau)
        if not math.isfinite(angle) or abs(angle) < math.radians(150):
            continue
        return dict(junction_xy_m=maze.center(fork), dead_end_xy_m=maze.center(end),
                    entry_s=visits[left][1]['stamp_s'], return_s=visits[right][1]['stamp_s'],
                    turn_start_s=arrival['stamp_s'], turn_end_s=departure['stamp_s'],
                    turn_deg=round(abs(math.degrees(angle)), 2),
                    branch_m=maze.cell_size * (len(branch)-1), unique_cells=len(set(cells)))
    raise ValueError('Missing measured turn at a dead end and return to the same junction')


def untouched_objects(rows, target, *, flat=False):
    """Measure deviations from the SDF even if the simulator reported no contact."""
    expected = {name: (*xy, .045) for (source, _), (name, _, xy) in OBJECTS.items()
                if name != target and (not flat or source == 'start')}
    if not rows:
        raise ValueError('No object observations')
    largest = 0.
    for stamp, _, poses in rows:
        for name, origin in expected.items():
            shift = math.dist(poses[name], origin) if name in poses else math.inf
            if not shift <= .01:
                raise ValueError(f'Unselected object {name} moved or disappeared at {stamp:.3f} s')
            largest = max(largest, shift)
    return dict(unselected_count=len(expected), unselected_max_shift_m=largest)


def verify_pick(rows):
    """Require an observed start-area lift and release before leaving for the goal."""
    target, _, origin = OBJECTS[('start', 'red')]
    held = [i for i, (_, name, _) in enumerate(rows) if name != 'empty']
    if (not held or not held[0] or held[-1] == len(rows)-1
            or any(rows[i][1] != target for i in range(held[0], held[-1]+1))):
        raise ValueError('Missing continuous pick and release of the start red ball')
    initial = rows[0][2][target]
    final = rows[-1][2][target]
    last, _, poses = rows[held[-1]]
    release, _, opened = rows[held[-1]+1]
    # Standard flat dock faces +X. The arm commands (+.39, -.25) in its
    # base frame. Allow the existing 75 mm tolerance for docking yaw.
    x, y, _ = poses['arm_base']
    goal = (x + .39, y - .25)
    lift = max(rows[i][2][target][2] for i in held) - initial[2]
    if not (math.dist(initial, (*origin, .045)) <= .01 and lift >= .08
            and 0 < release-last <= .25
            and all(.04 <= point[2] <= .08 and math.dist(point[:2], goal) <= .075
                    for point in (poses[target], opened[target]))):
        raise ValueError('Missing lift or low release at the flat deposit target')
    deposit = next((p[target] for t, _, p in rows[held[-1]+1:]
                    if 0 <= t-release <= .3 and abs(p[target][2]-.045) <= .005), None)
    if deposit is None or not math.dist(deposit[:2], goal) <= .075:
        raise ValueError('No ground contact observed at the flat deposit target')
    return dict(target=target, lift_m=lift, deposit_xyz_m=deposit, release_s=release,
                at_goal_xyz_m=final, roll_after_deposit_m=math.dist(deposit, final))


def loaded_steps(trajectory):
    """Reconstruct load-bearing contacts independently of the simulator collision log."""
    witness = StairWitness(.24, stable_time=.10, course=WEST)
    results = []
    for row in trajectory:
        t = row['stamp_s']
        body = Point(*row['xyz_m'])
        if body.x > -.9 or abs(body.y-WEST.origin[1]) > WEST.lane_limit:
            continue
        rotation = Quaternion(*row['quaternion_xyzw'])
        pose = WEST.project(StairSample(t, body.x, body.y, body.z, rotation.yaw()))
        support = None
        if all(row[k] is not None and abs(row[k]-t) <= .025 for k in ('joint_stamp_s', 'load_stamp_s')):
            joints = [row['leg_joint_positions_rad'][name] for name in JOINTS]
            feet = [body + rotation.rotate(foot) for foot in feet_from_joints(joints)]
            loads = [row['foot_loads_n'][leg+'_foot_force'] for leg in LEGS]
            support = feet, loads
        contact = witness.observe(pose, foot_support=support)
        if contact:
            results.append(dict(surface=contact.surface, sim_s=t, legs=contact.supporting_legs,
                                height_m=contact.measured_support_height))
    if not witness.done:
        raise ValueError(f'Missing load-bearing support on {witness.next_surface.name}')
    return results


def stair_contacts(path):
    """Read the Gazebo contact plugin's per-foot columns for an east-to-west crossing."""
    sequence = []
    times = []
    floor_since = None
    previous = None
    last_calf = None
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            stamp = int(row['sim_ns']) * 1.e-9
            if previous is not None:
                if stamp <= previous:
                    raise ValueError('Reversed contact timestamps')
                if stamp-previous > .01:
                    floor_since = None
            previous = stamp
            feet = [row[leg].split('|') for leg in ('FR', 'FL', 'RR', 'RL')]
            if 'calf@tread_01' in row['other']:
                last_calf = stamp
            if len(sequence) < len(TREADS):
                target = TREADS[len(sequence)]
                if any(target in contacts for contacts in feet):
                    sequence.append(target)
                    times.append(stamp)
            elif len(sequence) == len(TREADS):
                # A link named "link" can also be an object. The measured
                # trajectory must independently confirm landing west of the steps.
                if not all(contacts == ['link'] for contacts in feet):
                    floor_since = None
                elif floor_since is None:
                    floor_since = stamp
                elif stamp - floor_since >= .1:
                    sequence.append('link')
                    times.append(floor_since)
    if len(sequence) != 6:
        raise ValueError(f'Missing ordered foot contacts or landing, observed {sequence}')
    return dict(sequence=sequence, contact_s=times, last_calf_contact_s=last_calf)


def verify_plan(plan, target):
    """Compare the model output with the selected test case before confirmation."""
    if not plan.get('executable'):
        raise ValueError('Request was rejected or needs clarification')
    steps = compile_plan(plan['label'])
    actions = [step['action'] for step in steps]
    expected = (['pick', 'move'] if target.startswith('start_') else ['move', 'pick'])
    if (actions != expected + ['move', 'place']
            or steps[actions.index('pick')]['model'] != target
            or steps[actions.index('move')]['via'] != 'corridor'
            or steps[2]['via'] != 'stairs' or steps[2]['to'] != 'west'
            or steps[-1]['at'] != 'west'):
        raise ValueError(f'Unexpected delivery for {target}: {plan["label"]}')
    return steps


def tread_clearance(point, shape):
    """Lower bound on separation from the floor, tread tops and vertical risers."""
    x, y, z = point
    progress = WEST.direction * (x-WEST.origin[0])
    dy = max(0., abs(y-WEST.origin[1])-.5)
    # The local scene has 90 mm objects. Use a bounding sphere for unknown
    # orientations of the cylinder and cube, including the cube's corners.
    radius = .045 * math.sqrt({'sphere': 1, 'cylinder': 2, 'box': 3}[shape])
    distance = z
    for surface in WEST.surfaces:
        dx = max(0., surface.left-progress, progress-surface.right)
        dz = max(0., z-surface.height)
        distance = min(distance, math.hypot(dx, dy, dz))
    return distance-radius


def verify_cargo(rows, target, start, landing):
    """Use Gazebo poses and observed grasp states throughout a standard crossing."""
    if not rows or not rows[0][0] < start < landing < rows[-1][0] - 1.:
        raise ValueError('Missing approach, crossing or release samples')
    if any(not 0. <= b[0] - a[0] <= .25 for a, b in zip(rows, rows[1:])):
        raise ValueError('Missing or reversed simulation time in cargo observations')
    _, shape, origin = next(item for item in OBJECTS.values() if item[0] == target)
    initial, final = rows[0][2][target], rows[-1][2][target]
    if not math.dist(initial, (*origin, .045)) <= .01 or rows[0][1] != 'empty':
        raise ValueError('Unexpected initial object pose or gripper state')
    held = [i for i, (_, name, _) in enumerate(rows) if name != 'empty']
    if (not held or rows[held[0]][0] >= start or rows[held[-1]][0] <= landing
            or any(rows[i][1] != target for i in range(held[0], held[-1]+1))):
        raise ValueError('Incorrect or interrupted hold during delivery')
    crossing = [poses for t, _, poses in rows if start <= t <= landing]
    if not crossing or not any(-2.535 <= p['arm_base'][0] <= -1.935 and
                               abs(p['arm_base'][1]+3.60) <= .34 and p['arm_base'][2] > .48
                               for p in crossing):
        raise ValueError('No measured passage over the crest')
    # The cube dock is farther west than the stair approach, but south of
    # it. A threshold on world x counts grasping on the floor as a collision
    # and misses drops in the corridor. Start when the base leaves the dock.
    dock = rows[held[0]][2]['arm_base'][:2]
    departure = next((i for i in range(held[0], held[-1]+1)
                      if math.dist(rows[i][2]['arm_base'][:2], dock) >= .02), None)
    if departure is None or rows[departure][0] >= start:
        raise ValueError('Missing measured departure with cargo before the stairs')
    lift = rows[departure][2][target][2] - initial[2]
    if not lift >= .08:
        raise ValueError('Target too low at pickup departure')
    clearances = []
    for t, _, poses in rows[departure:held[-1]+1]:
        if t > landing:
            break
        clearance = tread_clearance(poses[target], shape)
        if not (clearance >= .04 and math.dist(poses['arm_base'], poses[target]) <= .55):
            raise ValueError(f'Target too low or separated from the robot at {t:.3f} s')
        clearances.append(clearance)
    settled = [p[target] for t, _, p in rows if t >= rows[-1][0] - 1.]
    if not (rows[held[-1]][0] < rows[-1][0] - 1. and rows[-1][1] == 'empty'
            and rows[-1][2]['arm_base'][0] < -2.885 and final[0] < -2.93
            and abs(final[2] - .045) <= .005 and all(math.dist(p, final) <= .01 for p in settled)):
        raise ValueError('Missing stable release on west-side ground')
    return dict(target=target, deposit_xyz_m=final, min_clearance_m=min(clearances),
                lift_at_departure_m=lift, departure_s=rows[departure][0],
                drift_m=max(math.dist(p, final) for p in settled), samples=len(rows))
