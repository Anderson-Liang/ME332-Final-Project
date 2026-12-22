"""Decode and validate Qwen commands for the standard maze simulation."""

from contextlib import closing
from dataclasses import dataclass, replace
from http import client
import json
import math
import re
from pathlib import Path
from sys import float_info
import unicodedata

from . import standard_maze as maze
from .rotation_text import validate_rotation_text
from .speech import DISTANCE_MOVE


SEED = 42
MAX_TOKENS = 256
# On CPU the cold ~700-token prompt and up to 256 generated tokens share
# one HTTP read timeout. Keep a finite budget even under simulator load.
DECODE_TIMEOUT = 180.
COLORS = tuple(maze.COLORS)
POSITIVE_INTENTS = ("navigate", "transport")
ISSUES = {
    "clarify": ("color", "destination", "route", "source"),
    "reject": ("contradiction", "invalid_order", "unsupported_location", "unsupported_object", "unsupported_task"),
}
INTENTS = (*POSITIVE_INTENTS, *ISSUES)
LABEL_KEYS = {"intent", "target", "actions", "issue"}
ACTION_KEYS = {
    "pick": {"action"},
    "move": {"action", "via", "to"},
    "place": {"action", "at"},
    "rotate": {"action", "direction", "degrees"},
}


def strict_object(**properties):
    return {
        "type": "object",
        "required": list(properties),
        "additionalProperties": False,
        "properties": properties,
    }


@dataclass(frozen=True)
class Scene:
    prompt: str
    test: Path | None
    nodes: tuple
    placements: tuple
    edges: dict
    pickups: dict
    rotations: bool = False

    @property
    def issues(self):
        return {**ISSUES, "clarify": (*ISSUES["clarify"], "angle", "direction")} if self.rotations else ISSUES

    @property
    def vias(self):
        return tuple(dict.fromkeys(self.edges.values()))


STANDARD = Scene(maze.PROMPT, None, tuple(maze.NAMES), tuple(maze.NAMES),
                 maze.EDGES, {"start": "start", "east": "east"})
STANDARD_MOTION = replace(STANDARD, prompt=maze.MOTION_PROMPT, rotations=True)


def scene_schema(scene):
    actions = [
        strict_object(action={"enum": ["pick"]}),
        strict_object(action={"enum": ["move"]}, via={"enum": list(scene.vias)}, to={"enum": list(scene.nodes)}),
        strict_object(action={"enum": ["place"]}, at={"enum": list(scene.placements)}),
    ]
    if scene.rotations:
        actions.append(strict_object(action={"enum": ["rotate"]}, direction={"enum": ["left", "right"]},
                                     degrees={"type": "number", "minimum": 1, "maximum": 360}))
    return strict_object(
        intent={"enum": list(INTENTS)},
        target={"anyOf": [{"type": "null"}, strict_object(color={"enum": list(COLORS)}, source={"enum": list(scene.pickups)})]},
        actions={"type": "array", "items": {"anyOf": actions}},
        issue={"enum": [None, *scene.issues["clarify"], *scene.issues["reject"]]},
    )


@dataclass(frozen=True)
class Prediction:
    label: dict | None = None
    error: str | None = None
    violations: tuple[str, ...] = ()


def unique_mapping(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Repeated JSON object key")
    return value


def schema_matches(label, scene=STANDARD_MOTION):
    if not isinstance(label, dict) or label.keys() != LABEL_KEYS or label["intent"] not in INTENTS:
        return False
    target = label["target"]
    if target is not None and (
        not isinstance(target, dict)
        or target.keys() != {"color", "source"}
        or target["color"] not in COLORS
        or not isinstance(target["source"], str)
        or target["source"] not in scene.pickups
    ):
        return False
    if label["issue"] not in (None, *scene.issues["clarify"], *scene.issues["reject"]):
        return False
    if not isinstance(label["actions"], list):
        return False
    for action in label["actions"]:
        allowed_actions = ("pick", "move", "place", *(("rotate",) if scene.rotations else ()))
        if not isinstance(action, dict) or action.get("action") not in allowed_actions:
            return False
        name = action["action"]
        if action.keys() != ACTION_KEYS[name]:
            return False
        if name == "move" and (action["via"] not in scene.vias or action["to"] not in scene.nodes):
            return False
        if name == "place" and action["at"] not in scene.placements:
            return False
        if name == "rotate" and (
                action["direction"] not in ("left", "right")
                or type(action["degrees"]) not in (int, float)
                or not 1 <= action["degrees"] <= 360):
            return False
    return True


def label_violations(label, scene=STANDARD_MOTION):
    if not schema_matches(label, scene):
        return ("schema_error",)
    intent, target, actions, issue = (label[key] for key in ("intent", "target", "actions", "issue"))
    if intent in ISSUES:
        return () if target is None and not actions and issue in scene.issues[intent] else ("nonexecution_fields",)

    violations = set()
    transporting = intent == "transport"
    if issue is not None or transporting != (target is not None):
        violations.add("execution_fields")
    if not actions:
        violations.add("missing_actions")
    pickup_site = None
    if transporting and target is not None:
        pickup_site = scene.pickups[target["source"]].format(color=target["color"])

    position = "start"
    picked = False
    for idx, action in enumerate(actions):
        name = action["action"]
        if name == "move":
            destination = action["to"]
            if scene.edges.get(frozenset((position, destination))) != action["via"]:
                violations.add("invalid_edge")
            position = destination
        elif name == "rotate":
            continue
        elif not transporting:
            violations.add("navigation_manipulation")
        elif name == "pick":
            if picked:
                violations.add("repeated_pick")
            if position != pickup_site:
                violations.add("wrong_pickup_location")
            picked = True
        else:
            if not picked or idx != len(actions) - 1:
                violations.add("invalid_place_order")
            if position != action["at"]:
                violations.add("wrong_placement_location")
    if transporting and not picked:
        violations.add("missing_pick")
    return tuple(sorted(violations))


def request_body(messages, alias, scene=STANDARD_MOTION):
    return {
        "model": alias,
        "messages": list(messages),
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "combined_speech", "strict": True, "schema": scene_schema(scene)},
        },
    }


def decode_prediction(payload, scene=STANDARD_MOTION):
    try:
        choice = payload["choices"][0]
        if choice["finish_reason"] != "stop":
            return Prediction(error="incomplete")
        content = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        return Prediction(error="invalid_envelope")
    try:
        label = json.loads(content, object_pairs_hook=unique_mapping)
    except (ValueError, TypeError, RecursionError):
        return Prediction(error="invalid_json")
    violations = label_violations(label, scene)
    if violations == ("schema_error",):
        return Prediction(error="schema_error")
    if violations:
        error = "unsafe_plan" if label["intent"] in POSITIVE_INTENTS else "invalid_label"
        return Prediction(label, error, violations)
    return Prediction(label)


def predict(messages, port, key, alias, timeout, scene=STANDARD_MOTION):
    """Request a structured response from the local llama-server."""
    body = json.dumps(request_body(messages, alias, scene), ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    try:
        with closing(client.HTTPConnection("127.0.0.1", port, timeout=timeout)) as connection:
            connection.request("POST", "/v1/chat/completions", body=body, headers=headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"llama-server HTTP {response.status}")
                payload = json.load(response, object_pairs_hook=unique_mapping)
    except TimeoutError:
        return Prediction(error="request_timeout")
    except (OSError, client.HTTPException):
        return Prediction(error="connection_error")
    except (ValueError, RecursionError):
        return Prediction(error="invalid_envelope")
    return decode_prediction(payload, scene)


_RED_ORIGINS = {
    'start': r'起点|出发|起始|初始|出生|起跑|起步|开始位置',
    'east': r'东[侧边端面头岸]|(?:楼梯|台阶)(?:右|旁|前|边|附近)|取物区|三色物品区|右侧|右边',
}


# The plan schema permits one object only. Check explicit enumeration, not
# the number of colours mentioned (e.g. "别拿红球，改拿绿球" is a single pick).
_OBJECT = r'(?:[红绿蓝黄]色?的?|小?球|圆柱体?|柱子|方块|立方体|积木|物体)'
_MULTIPLE = re.compile(
    rf'{_OBJECT}(?:和|与|跟|以及|还有|或(?:者)?|、)(?:起点|出发点|楼梯|台阶|东侧|东边|的)*{_OBJECT}'
    rf'|[两二三四五六2-6][个颗件只块]{_OBJECT}'
)


def validate_scope(text, label):
    """Block executable responses that omit unsupported parts of the request."""
    if label['intent'] in POSITIVE_INTENTS:
        compact = ''.join(unicodedata.normalize('NFKC', text).split())
        if DISTANCE_MOVE.search(compact.replace('.', '点')) or _MULTIPLE.search(compact):
            return dict(intent='reject', target=None, actions=[], issue='unsupported_task')
    return label


def validate_red_source(text, label):
    """Veto an inferred pick source when two identical red balls are present."""
    if label['intent'] != 'transport' or label['target']['color'] != 'red':
        return label
    before, _, after = ''.join(text.split()).rpartition('红')
    origin = _RED_ORIGINS[label['target']['source']]
    # A destination after the object ("把红球送去起点") does not identify it.
    # Allow a qualifier after the noun, e.g. "红球，起始区的那颗".
    qualifier = rf'^色?的?小?圆?球[，,（(]*(?:在|从)?(?:{origin})'
    if re.search(origin, before) or re.match(qualifier, after):
        return label
    return dict(intent='clarify', target=None, actions=[], issue='source')


def parse_motion(text: str, port: int) -> dict:
    """Parse a confirmed transcript, checking each rotation against the original wording."""
    if not isinstance(text, str) or not text.strip() or len(text) > 1000:
        raise ValueError("请输入不超过1000字的有效指令")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("本地模型端口无效")
    prediction = predict(maze.motion_messages(text), port, "", "standard-maze-qwen", DECODE_TIMEOUT)
    if prediction.error:
        raise RuntimeError(f"模型解析失败 {prediction.error} {prediction.violations}")
    label = validate_scope(text, prediction.label)
    return validate_red_source(text, validate_rotation_text(text, label))


def route_points(source, destination, via):
    for (a, b), (name, intermediate) in maze.CORRIDORS.items():
        if name == via and (source, destination) == (a, b):
            return [*intermediate, maze.POINTS[b]]
        if name == via and (source, destination) == (b, a):
            return [*reversed(intermediate), maze.POINTS[a]]
    raise ValueError('模型路线与地图连通关系不一致')


def compile_plan(label):
    if label_violations(label):
        raise ValueError('模型输出的动作或路线未通过结构检查')
    if label['intent'] not in ('navigate', 'transport'):
        raise ValueError('此指令需要澄清或无法执行')
    position = 'start'
    steps = []
    for action in label['actions']:
        step = dict(action)
        if action['action'] == 'move':
            step['source'] = position
            step['waypoints'] = route_points(position, action['to'], action['via'])
            position = action['to']
        elif action['action'] == 'pick':
            target = label['target']
            step.update(model=maze.OBJECTS[(target['source'], target['color'])][0],
                        source=target['source'], color=target['color'])
        steps.append(step)
    return steps


# Generic callers may keep using the command-oriented name.
parse_command = parse_motion


def check_start(pose, held, gait, age, *, at_start=True):
    if (type(age) not in (int, float) or not 0 <= age <= 2
            or not isinstance(pose, (tuple, list)) or len(pose) < 4
            or not all(type(v) in (int, float) and -float_info.max <= v <= float_info.max for v in pose)):
        raise ValueError('仿真里程计反馈缺失或过期')
    if at_start and math.hypot(pose[0], pose[1]) > .18:
        raise ValueError('模型以起点作为每条任务的起始位置，请先复位场景')
    if held != 'empty':
        raise ValueError('夹爪状态不是空闲，请先复位场景')
    if gait != 'idle' or pose[2] < .23 or abs(pose[3]) > .4:
        raise ValueError('机器人尚未站稳，请等待或复位场景')


def pickup_dock(source, color, objects=None):
    try:
        _, _, (x, y) = maze.OBJECTS[(source, color)]
    except (KeyError, TypeError):
        raise ValueError("未知的抓取位置或物体颜色") from None
    if source == 'start':
        return x - .57, y, 0.
    # Choose a dock in the free north lane for the green cylinder. Facing
    # south keeps the rear legs out of the neighboring red ball during the
    # final alignment and gives the arm a reachable forward/lateral approach.
    if color == 'green':
        yaw = -math.pi / 2
        forwards = (.60, .59, .61, .58, .62, .57, .63)
        laterals = (.18, .17, .19, .16, .20, .15, .21)
    elif color == 'blue':
        # Approach from the diagonal gap. The cube is directly ahead of
        # the jaws and the robot can back out without a loaded turn.
        yaw = maze.BLUE_PICKUP_YAW
        forwards = (math.hypot(.47, .21), .51, .52, .50, .53)
        laterals = (0., .01, -.01)
    else:
        yaw = math.pi
        forwards = (.48, .49, .50, .51, .52, .53, .54, .55, .56, .57)
        laterals = (0., .05, -.05, .10, -.10)
    observations = ({name: point for (area, _), (name, _, point) in maze.OBJECTS.items()
                     if area == source} if objects is None else objects)
    expected = {name for (area, _), (name, _, _) in maze.OBJECTS.items() if area == source}
    if not expected.issubset({obstacle.model for obstacle in maze.dynamic_obstacles(observations)}):
        raise ValueError('东侧目标观测不完整，无法选择抓取位')
    target_name = maze.OBJECTS[(source, color)][0]
    target = next(obstacle for obstacle in maze.dynamic_obstacles(observations)
                  if obstacle.model == target_name)
    x, y = target.x, target.y
    obstacles = maze.dynamic_obstacles(observations)
    for forward in forwards:
        for lateral in laterals:
            dock = (x - forward*math.cos(yaw) + lateral*math.sin(yaw),
                    y - forward*math.sin(yaw) - lateral*math.cos(yaw))
            if (maze._segment_clear_static(dock, dock, radius=.39)
                    and maze._segment_clear(dock, dock, obstacles, radius=.39)):
                return *dock, yaw
    raise RuntimeError('抓取位周围没有足够的转向空间')


def check_cargo(expected, actual, age):
    if expected and (actual != expected or type(age) not in (int, float) or not 0 <= age <= 2):
        raise RuntimeError('携带物体反馈丢失或过期，已停止任务')
