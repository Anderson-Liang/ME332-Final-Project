"""Semantic landmarks and collision-checked corridors for the standard Gazebo maze."""

from hashlib import sha256
import json
from math import ceil, dist
from pathlib import Path
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from heapq import heappop, heappush
import math

PROMPT = (
    "解析Go2标准迷宫口令，每次从start出发。只输出JSON(intent,target,actions,issue)。"
    "起点start有红绿蓝球，楼梯东端east也有红、绿、蓝三颗球。"
    "搬运transport的target含color和source，导航navigate的target=null。"
    "按序pick、move(via,to)、place(at)。未要求放下则保持夹持。"
    "双向路：corridor连接start和east，stairs连接east和西端west，"
    "flat连接east和南转身区turn，bypass连接turn和west，"
    "south连接turn和终点goal，central连接west和goal。"
    "默认去终点走南路，从东到西走楼梯；红球未指明来源要问。"
    "成功issue=null，信息不足clarify、不可执行reject均清空target和actions，issue写原因码。"
)
# Keep PROMPT unchanged for reproducible evaluation of the existing training set.
MOTION_PROMPT = PROMPT + (
    "新增原地旋转动作rotate(direction,degrees)，direction只能为left或right，degrees为1到360的数字角度。"
    "左转/逆时针为left，右转/顺时针为right。半圈为180度，一圈为360度。"
    "旋转相对于执行当时的朝向，不改变地标位置。"
    "禁止添加原句没要求的移动。起点抓取后原地转动无需move。"
    "旋转可按原句顺序与move、pick、place组合，否定的动作不得输出。"
    "只说左转或右转但没给角度时clarify，issue=angle，不猜测角度。"
    "只说旋转角度但未给方向时clarify，issue=direction。"
    "超出角度范围或要求前进指定距离仍reject/unsupported_task。"
    '例如向左旋转90度输出{"intent":"navigate","target":null,"actions":'
    '[{"action":"rotate","direction":"left","degrees":90}],"issue":null}。'
    '缺参数示例：原地右转输出{"intent":"clarify","target":null,"actions":[],"issue":"angle"}。'
    '抓取旋转示例：拿起起点绿球再右转60度输出{"intent":"transport","target":'
    '{"color":"green","source":"start"},"actions":[{"action":"pick"},'
    '{"action":"rotate","direction":"right","degrees":60}],"issue":null}。'
)

def motion_messages(text):
    """Give the existing LoRA examples of the new action contract, then the full draft."""
    examples = [
        ('向左转一会儿', dict(intent='clarify', target=None, actions=[], issue='angle')),
        ('原地右转', dict(intent='clarify', target=None, actions=[], issue='angle')),
        ('逆时针旋转', dict(intent='clarify', target=None, actions=[], issue='angle')),
        ('去东侧后左转', dict(intent='clarify', target=None, actions=[], issue='angle')),
        ('先左转60度再右转', dict(intent='clarify', target=None, actions=[], issue='angle')),
        ('顺时针转30度', dict(intent='navigate', target=None,
                         actions=[dict(action='rotate', direction='right', degrees=30)], issue=None)),
    ]
    messages = [dict(role='system', content=MOTION_PROMPT)]
    for utterance, label in examples:
        messages.extend([dict(role='user', content=utterance),
                         dict(role='assistant', content=json.dumps(label, ensure_ascii=False))])
    messages.append(dict(role='user', content=text))
    return tuple(messages)

# Backward-compatible aliases for callers using the generic command name.
COMMAND_PROMPT = MOTION_PROMPT
command_messages = motion_messages


NAMES = {"start": "起点", "east": "楼梯东侧", "west": "楼梯西侧",
         "turn": "南侧转身区", "goal": "终点"}
VIA_NAMES = {"corridor": "沿起点通道", "stairs": "跨越楼梯", "flat": "走平地",
             "bypass": "绕过楼梯", "south": "走南侧外廊", "central": "走中部通道"}
COLORS = {"red": "红", "green": "绿", "blue": "蓝"}
SHAPES = {"sphere": "球", "box": "方块", "cylinder": "圆柱"}
OBJECTS = {
    ("start", "red"): ("start_red_ball", "sphere", (0.94, 0.28)),
    ("start", "green"): ("start_green_ball", "sphere", (0.94, 0.52)),
    ("start", "blue"): ("start_blue_ball", "sphere", (0.94, 0.76)),
    ("east", "red"): ("target_red_ball", "sphere", (-1.500, -3.900)),
    ("east", "green"): ("target_green_cyl", "sphere", (-0.800, -4.400)),
    ("east", "blue"): ("target_blue_cube", "sphere", (-1.500, -4.900)),
}
POINTS = {"start": (0, 0), "east": (-1.105, -3.60), "west": (-3.49, -3.60),
          "turn": (-1.105, -4.67), "goal": (-6, -6)}


ROBOT_NAV_RADIUS_M = 0.25
OBJECT_CLEARANCE_M = 0.03
TRANSPORT_TRACKING_MARGIN_M = 0.02
# The 0.25 m base radius alone missed object movement during a loaded corner.
# Keep extra room around movable objects while retaining the existing
# static-wall clearance, and validate the resulting path in simulation.
TRANSPORT_OBJECT_MARGIN_M = 0.05
OBJECT_RADIUS_M = 0.045
TRANSPORT_PASSAGE_WIDTH_M = 0.50
BASE_HALF_LENGTH_M = 0.32
BASE_HALF_WIDTH_M = 0.20
TARGET_SPACING_FACTOR = 1.2
TARGET_MIN_CLEARANCE_M = TARGET_SPACING_FACTOR * (
    TRANSPORT_PASSAGE_WIDTH_M + 2 * OBJECT_CLEARANCE_M)
STAIR_EAST_EDGE_X_M = -1.585
EAST_WALL_WEST_EDGE_X_M = -0.60
TRANSPORT_STATIC_BLOCKS = (
    # Full stair footprint and the walls enclosing the east pickup area.
    (-2.235, -3.600, 0.650, 0.500),
    (0.000, -4.200, 0.600, 0.100),
    (-1.800, -3.000, 1.200, 0.100),
    (-1.800, -5.400, 1.200, 0.100),
    (0.600, -3.600, 0.100, 3.000),
)
TRANSPORT_ROUTE_BOUNDS = (-2.20, 0.22, -5.02, -3.38)


@dataclass(frozen=True)
class DynamicObstacle:
    model: str
    x: float
    y: float
    radius: float


def dynamic_obstacles(objects, held=None):
    """Return live target objects that must be cleared by the base."""
    obstacles = []
    for model, pose in (objects or {}).items():
        if model == held or not model.startswith("target_"):
            continue
        try:
            x, y = float(pose[0]), float(pose[1])
        except (IndexError, TypeError, ValueError):
            continue
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        radius = OBJECT_RADIUS_M * math.sqrt(2.) if model == "target_blue_cube" else OBJECT_RADIUS_M
        obstacles.append(DynamicObstacle(model, x, y, radius))
    return tuple(obstacles)


def _segment_clear(first, second, obstacles, radius=ROBOT_NAV_RADIUS_M):
    """Check a segment against inflated circular movable obstacles."""
    ax, ay = first
    bx, by = second
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    for obstacle in obstacles:
        along = 0. if length_sq <= 1.e-12 else max(
            0., min(1., ((obstacle.x - ax) * dx + (obstacle.y - ay) * dy) / length_sq))
        px, py = ax + along * dx, ay + along * dy
        clearance = radius + obstacle.radius + OBJECT_CLEARANCE_M
        if math.hypot(obstacle.x - px, obstacle.y - py) < clearance:
            return False
    return True


def _segment_clear_static(first, second, radius=ROBOT_NAV_RADIUS_M):
    """Check a transport segment against the stair footprint and pickup walls."""
    length = math.dist(first, second)
    count = max(1, math.ceil(length / 0.02))
    clearance = radius + OBJECT_CLEARANCE_M
    for index in range(count + 1):
        ratio = index / count
        x = first[0] + (second[0] - first[0]) * ratio
        y = first[1] + (second[1] - first[1]) * ratio
        for cx, cy, half_width, half_height in TRANSPORT_STATIC_BLOCKS:
            dx = max(abs(x - cx) - half_width, 0.)
            dy = max(abs(y - cy) - half_height, 0.)
            if math.hypot(dx, dy) <= clearance:
                return False
    return True


# Back along the pickup heading until the base AND load can turn in the
# clear part of the aisle. Moving sideways facing west swept the right rear
# thigh through the cylinder on the way back from the blue cube.
BLUE_PICKUP_YAW = math.atan2(-.47, -.21)
CARRY_STAGES = {
    model: (((-.85, -3.60), yaw), ((-.85, -3.60), math.pi), ((-.98, -3.60), math.pi))
    for model, yaw in (('target_green_cyl', -math.pi/2), ('target_blue_cube', BLUE_PICKUP_YAW))
}
GREEN_CARRY_STAGES = CARRY_STAGES['target_green_cyl']


def check_green_carry_stage(pose, target, heading, objects):
    return check_carry_stage(pose, target, heading, objects, 'target_green_cyl')


def check_carry_stage(pose, target, heading, objects, held):
    """Check a carrying stage against live obstacles.

    The sampled envelopes include the base, stowed arm and carried object.
    They cannot guarantee clearance for every real three-dimensional motion.
    """
    obstacles = dynamic_obstacles(objects, held)
    expected = {v[0] for (area, _), v in OBJECTS.items() if area == 'east' and v[0] != held}
    if not expected.issubset({o.model for o in obstacles}):
        raise ValueError('东侧目标观测不完整，无法检查携物路线')
    x, y, yaw = pose
    if not all(math.isfinite(v) for v in (x, y, yaw, *target, heading)):
        raise ValueError('携物路线包含无效位姿')
    distance = math.dist((x, y), target)
    delta = math.atan2(math.sin(heading-yaw), math.cos(heading-yaw))
    position_count = max(1, math.ceil(distance / .01))
    angle_count = max(1, math.ceil(abs(delta) / .03))
    for i in range(position_count + 1):
        t = i / position_count
        px = x + t * (target[0] - x)
        py = y + t * (target[1] - y)
        # Translation and rotation are not synchronized by the controller.
        # Check each sampled heading at each sampled position.
        for a in range(angle_count + 1):
            angle = yaw + delta * a / angle_count
            if (not _base_clear_static((px, py), angle)
                    or not _base_clear_dynamic((px, py), angle, obstacles)):
                raise RuntimeError('携物分段路线净空不足，已停车等待重新规划')
            for j in range(1, 9):
                reach = .43 * j / 8
                point = (px + reach * math.cos(angle), py + reach * math.sin(angle))
                radius = .105 if j == 8 else .08
                if (not _segment_clear_static(point, point, radius=radius)
                        or not _segment_clear(point, point, obstacles, radius=radius)):
                    raise RuntimeError('携物分段路线净空不足，已停车等待重新规划')


def _base_clear_dynamic(center, yaw, obstacles):
    """Check the oriented base rectangle against live circular objects."""
    x, y = center
    cosine, sine = math.cos(yaw), math.sin(yaw)
    for obstacle in obstacles:
        dx, dy = obstacle.x - x, obstacle.y - y
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        gap_x = max(abs(local_x) - BASE_HALF_LENGTH_M, 0.)
        gap_y = max(abs(local_y) - BASE_HALF_WIDTH_M, 0.)
        if math.hypot(gap_x, gap_y) <= obstacle.radius + OBJECT_CLEARANCE_M:
            return False
    return True


def _base_clear_static(center, yaw):
    """Check the oriented base rectangle against static axis-aligned blocks."""
    x, y = center
    cosine, sine = math.cos(yaw), math.sin(yaw)
    axes = ((cosine, sine), (-sine, cosine), (1., 0.), (0., 1.))
    for cx, cy, half_width, half_height in TRANSPORT_STATIC_BLOCKS:
        dx, dy = cx - x, cy - y
        separated = False
        for ax, ay in axes:
            base_radius = (BASE_HALF_LENGTH_M * abs(ax * cosine + ay * sine)
                           + BASE_HALF_WIDTH_M * abs(-ax * sine + ay * cosine))
            block_radius = half_width * abs(ax) + half_height * abs(ay)
            if abs(dx * ax + dy * ay) > base_radius + block_radius + OBJECT_CLEARANCE_M:
                separated = True
                break
        if not separated:
            return False
    return True


def safe_transport_route(start, destination, objects, held=None, *, object_margin=TRANSPORT_OBJECT_MARGIN_M):
    """Plan a collision-checked 2D route using current east target positions.

    An empty gripper keeps every target as an obstacle.  With cargo, only the
    held model is excluded.  The same planner handles approach and departure.
    """
    if not math.isfinite(object_margin) or object_margin < TRANSPORT_OBJECT_MARGIN_M:
        raise ValueError('目标避障余量不能小于默认安全余量')
    expected = {value[0] for (source, _color), value in OBJECTS.items()
                if source == 'east' and value[0] != held}
    obstacles = dynamic_obstacles(objects, held)
    observed = {obstacle.model for obstacle in obstacles}
    missing = sorted(expected - observed)
    if missing:
        raise ValueError(f"东侧目标观测不完整，缺少 {', '.join(missing)}，无法规划携物路线")
    if not obstacles:
        raise ValueError("没有新鲜的东侧目标观测，无法规划携物路线")
    start, destination = tuple(start), tuple(destination)

    def clear(first, second):
        route_radius = ROBOT_NAV_RADIUS_M + TRANSPORT_TRACKING_MARGIN_M
        return (_segment_clear(first, second, obstacles,
                               radius=route_radius + object_margin)
                and _segment_clear_static(first, second, radius=route_radius))

    def in_bounds(point):
        left, right, bottom, top = TRANSPORT_ROUTE_BOUNDS
        return (all(math.isfinite(value) for value in point)
                and left <= point[0] <= right and bottom <= point[1] <= top)

    if not all(in_bounds(point) for point in (start, destination)):
        raise ValueError('取物路线端点不在东侧安全规划区域内')

    # A visibility graph supports staggered targets.  Projecting every object
    # onto x would incorrectly treat a target farther south as a full-width row.
    candidates = []
    padding = (ROBOT_NAV_RADIUS_M + TRANSPORT_TRACKING_MARGIN_M
               + OBJECT_CLEARANCE_M + .01)
    for obstacle in obstacles:
        radius = obstacle.radius + padding + object_margin
        for index in range(32):
            angle = 2 * math.pi * index / 32
            candidates.append((obstacle.x + radius * math.cos(angle),
                               obstacle.y + radius * math.sin(angle)))
    for cx, cy, half_width, half_height in TRANSPORT_STATIC_BLOCKS:
        candidates.extend((cx + sx * (half_width + padding),
                           cy + sy * (half_height + padding))
                          for sx in (-1, 1) for sy in (-1, 1))
    nodes = [start, destination]
    nodes.extend(point for point in candidates if in_bounds(point) and clear(point, point))
    costs, previous, queue = {0: 0.}, {}, [(0., 0)]
    if clear(start, start) and clear(destination, destination):
        while queue:
            cost, index = heappop(queue)
            if cost > costs[index]:
                continue
            if index == 1:
                route = [destination]
                while previous[index] != 0:
                    index = previous[index]
                    route.append(nodes[index])
                return list(reversed(route))
            for following, point in enumerate(nodes):
                if following == index:
                    continue
                candidate_cost = cost + math.dist(nodes[index], point)
                if candidate_cost >= costs.get(following, math.inf):
                    continue
                if clear(nodes[index], point):
                    costs[following] = candidate_cost
                    previous[following] = index
                    heappush(queue, (candidate_cost, following))
    names = ", ".join(obstacle.model for obstacle in obstacles)
    raise RuntimeError(f"东侧取物区到转身区没有安全通道，已停车等待重新规划（障碍物：{names}）")
# These polylines check the geometry of semantic routes, not a robot trajectory.
CORRIDORS = {
    ("start", "east"): ("corridor", [(0, -3.6)]),
    ("east", "west"): ("stairs", []),
    ("east", "turn"): ("flat", []),
    ("turn", "west"): ("bypass", [(-3.49, -4.67)]),
    ("turn", "goal"): ("south", [(0, -4.67), (0, -6)]),
    ("west", "goal"): ("central", [(-3.49, -2.4), (-6, -2.4)]),
}
EDGES = {frozenset(pair): via for pair, (via, _) in CORRIDORS.items()}


def coordinates(element):
    pose = [float(value) for value in element.findtext("pose", "0 0 0 0 0 0").split()]
    if any(pose[3:]):
        raise ValueError("Expected axis-aligned models and collisions")
    return tuple(pose[:2])


def boxes(model):
    if coordinates(model) != (0, 0):
        raise ValueError("Maze geometry moved")
    for link in model.findall("link"):
        x, y = coordinates(link)
        collision = link.find("collision")
        dx, dy = coordinates(collision)
        width, height, z = map(float, collision.findtext("geometry/box/size").split())
        yield (x + dx, y + dy, width / 2, height / 2, z)


def check_scene(world: Path):
    """Check the supplied Gazebo SDF against the landmarks used by the parser."""
    path_to_world = Path(world)
    content = path_to_world.read_bytes()
    world = ET.fromstring(content).find("world")
    if world is None or world.get("name") != "standard_maze":
        raise ValueError("Unexpected world")
    models = {model.get("name"): model for model in world.findall("model")}
    for name in ("start", "goal"):
        if coordinates(models[name + "_marker"]) != POINTS[name]:
            raise ValueError(f"Marker moved: {name}")
    targets = {}
    for (source, color), (name, shape, point) in OBJECTS.items():
        model = models[name]
        rgb = list(map(float, model.findtext("link/visual/material/diffuse").split()[:3]))
        if (coordinates(model) != point or model.find(f"link/collision/geometry/{shape}") is None
                or tuple(COLORS)[rgb.index(max(rgb))] != color):
            raise ValueError(f"Unexpected geometry or color of {name}")
        targets[f"{source}/{color}"] = {"model": name, "shape": shape, "xy_m": point}
    walls = [*boxes(models["wall_simple"]), *boxes(models["maze_walls"])]
    stairs = list(boxes(models["standard_maze_double_sided_stairs"]))
    if [box[-1] for box in stairs] != [0.1, 0.2, 0.3, 0.2, 0.1]:
        raise ValueError("Unexpected stair profile")
    paths = {}
    for (src, dst), (via, waypoints) in CORRIDORS.items():
        path = [POINTS[src], *waypoints, POINTS[dst]]
        crossed = set()
        for first, last in zip(path, path[1:]):
            count = ceil(dist(first, last) / 0.02)
            for i in range(count + 1):
                x, y = [a + (b - a) * i / count for a, b in zip(first, last)]
                for cx, cy, hw, hh, _ in walls:
                    if abs(x - cx) <= hw + 0.25 and abs(y - cy) <= hh + 0.25:
                        raise ValueError(f"Route {via} near a wall at {(x, y)}")
                for index, (cx, cy, hw, hh, _) in enumerate(stairs):
                    if abs(x - cx) <= hw + 0.25 and abs(y - cy) <= hh + 0.25:
                        crossed.add(index)
        if crossed != (set(range(5)) if via == "stairs" else set()):
            raise ValueError(f"Stair crossing mismatch: {via}")
        paths[via] = {"endpoints": [src, dst], "centerline_m": path}
    return {"world": world.get("name"), "file": str(path_to_world),
            "sha256": sha256(content).hexdigest(), "objects": targets,
            "landmarks_m": POINTS, "corridors": paths, "wall_margin_m": 0.25}
