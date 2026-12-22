#!/usr/bin/env python3
"""Generate 30,000 Mandarin commands grounded in the standard_maze world."""

from collections import Counter
import csv
from hashlib import sha256
import json
from random import Random

from prepare_combined_speech_sft import DATA, Example, compact, normalized, write_dataset
from prepare_speech_sft import RATIOS, artifact_path, validate_splits
from standard_maze_speech import (
    COLORS, DATASET, EDGES, NAMES, OBJECTS, PROMPT, SHAPES, VIA_NAMES, check_scene,
)

SEED = 20261213
REVIEW = DATA / "speech_commands_standard_maze_30000.jsonl"
LOCATIONS = {
    "start": ("起点", "出发点", "起始区", "起点区", "出发区", "起点标记旁边", "起点附近", "出发位置"),
    "east": ("楼梯东侧", "台阶东边", "楼梯东端", "台阶东侧", "取物区", "楼梯右侧", "台阶右边", "三色物品区"),
    "turn": ("南侧转身区", "右边的转身区", "楼梯东南边的转身点", "取物区南边的转身点", "南边的掉头区", "右侧掉头区"),
    "west": ("楼梯西侧", "楼梯左边", "台阶西端", "台阶左侧", "西侧转身区", "楼梯西边的平地", "左边的转身区"),
    "goal": ("终点", "终点区", "终点标记旁", "终点附近", "迷宫终点", "终点位置", "终点那边", "终点的圆标处"),
}
SHAPE_WORDS = {"sphere": ("球", "色小球", "色的球", "色球", "色的那个球", "色的圆球"),
               "box": ("块", "色方块", "色的立方体", "色积木", "色小方块", "色的方块"),
               "cylinder": ("色圆柱", "色的圆柱体", "圆柱", "色柱子", "色小圆柱", "色的圆柱")}
PREFIX = ("", "", "", "", "", "请", "麻烦你", "帮我", "现在就", "现在", "这次", "机器人，", "小狗，", "请你", "这回")
JOIN = ("，", "，", "，", "，然后", "，再", "，接着", "。", "，之后")
PICK = {
    "train": ("取{obj}", "拿起{obj}", "抓住{obj}", "夹起{obj}", "把{obj}拿起来", "把{obj}夹住",
              "捡起{obj}", "抓取{obj}", "把{obj}抓起来", "带上{obj}", "把{obj}从地上捡起来",
              "夹取{obj}", "拿上{obj}", "把{obj}夹起来", "取走{obj}", "把{obj}拿上"),
    "validation": ("把{obj}捡起来带上", "用夹爪拿起{obj}", "把{obj}先取起来"),
    "test": ("把{obj}抓在手里", "捡上{obj}", "用爪子取一下{obj}", "把{obj}夹在爪子里"),
}
ENDINGS = {
    "hold": ("", "", "别放下", "不要放下", "先别松手", "保持夹持", "到了也别松爪", "拿着等我",
             "到地方继续夹着", "别把它搁下", "先拿稳了", "别撒手", "到那儿别放", "保持抓住它的状态"),
    "place": ("放下", "到那儿放下", "放到地上", "到了松开夹爪", "把它放好", "就地放下",
              "把它搁在地上", "把东西放下", "松爪放下", "把它放在{dest}", "到地方再放下", "最后轻轻放下"),
}

# Each clause starts at the preceding endpoint. Both pickup regions feed into east.
PATHS = {
    "east": ([], ("到{east}", "去{east}", "走到{east}", "沿通道到{east}", "去{east}那里")),
    "turn": (["turn"], ("到{turn}", "走到{turn}", "往{turn}走", "往南到{turn}")),
    "cross": (["west"], ("过台阶", "走过楼梯", "翻过台阶到对面", "从东往西过楼梯", "上三级再下三级到{west}",
                           "过楼梯去{west}", "跨过台阶到{west}", "走楼梯去对面", "走台阶去{west}")),
    "bypass": (["turn","west"], ("绕开楼梯到{west}", "不走台阶，绕到{west}", "从楼梯南边绕到{west}",
                                  "走平路绕到{west}", "经过{turn}绕到{west}", "别上楼梯，走旁边的平路到{west}")),
    "south": (["turn","goal"], ("沿南边外廊去{goal}", "走南侧通道到{goal}", "去{goal}", "沿最南边的走廊到{goal}",
                                "从{turn}走外廊到{goal}", "不要过台阶，走南边外廊去{goal}", "绕开台阶从南路到{goal}")),
    "central": (["west","goal"], ("过台阶去{goal}", "跨过楼梯，沿中间的路去{goal}", "走楼梯再走中路到{goal}",
                                    "走台阶到{west}，接着从中路去{goal}", "翻过台阶从中部通道到{goal}")),
    "detour": (["turn","west","goal"], ("绕过台阶到{west}，再从中路去{goal}", "不上楼梯，绕到{west}后走中间去{goal}",
                                       "先绕到{west}，再沿中部通道去{goal}", "走{turn}绕到{west}再去{goal}")),
    "reverse": (["turn","west","east"], ("绕到{west}后走楼梯回{east}", "从南侧绕到{west}，再向东跨过台阶",
                                         "绕开台阶去{west}，回来走楼梯到{east}")),
    "out_back": (["west","east"], ("走楼梯去对面，再原路过楼梯回来", "过台阶到{west}再过回来", "来回各过一次楼梯，回到{east}")),
    "round": (["west","turn","east"], ("过台阶再从南边绕回{east}", "走楼梯到{west}，回{east}的时候走南侧平路",
                                        "去{west}走楼梯，回来绕过台阶回{east}")),
    "return": (["start"], ("回到{start}", "沿起点通道回{start}", "返回{start}", "回{start}去", "原路回到{start}")),
    "cross_return": (["west","turn","east","start"], ("先过楼梯，再绕回{east}，然后回{start}", "跨到{west}后从南边绕回来，再返回{start}",
                                                        "走台阶到{west}，绕平路回{east}再去{start}")),
    "goal_return": (["turn","goal","turn","east","start"], ("沿南侧外廊走到{goal}，再按原路回{start}", "走南路去{goal}，然后沿原路返回{start}")),
    "stairs_return": (["west","goal","west","east","start"], ("从楼梯过去，沿中路到{goal}再原路回{start}", "过台阶从中间走到{goal}，再沿原路过台阶回{start}")),
}
NAV_STARTS = {
    "train": ("", "", "从{start}开始，", "沿起点通道过去，", "不用拿东西，", "直接出发，", "只导航，",
              "空手出发，", "从{start}沿通道到{east}，", "先走到{east}，", "经过{east}，", "别取物，"),
    "validation": ("从出发区动身，", "只要带路就行，", "这次只走路线，", "一路走到取物区后，"),
    "test": ("先从起始位置动身，", "这趟不用搬运，", "东西原地不动，", "沿通道走到楼梯东端以后，"),
}
NAV_ENDS = ("", "", "", "停下", "就停在那儿", "原地等我", "到地方就停", "到那儿就行", "在{dest}停一下",
            "最后停在{dest}", "到了先别动", "别再往前走", "在{dest}等着")
# The group stems in the two holdouts are absent from the training templates.
QUESTION_STEMS = {
    "train": ("", "", "我想让你", "麻烦", "现在请你", "接下来", "你来", "这趟你就", "我需要你", "这趟，", "请帮忙", "能不能", "帮忙", "这一次请", "麻烦你", "帮我"),
    "validation": ("下一件事是，", "这回麻烦你", "有个任务，"),
    "test": ("照我说的做，", "这一趟请你", "听好我的要求，", "劳驾帮我"),
}
ISSUE_TEXT = {
    "source": ("{take}红球，{route}", "{take}红色的小球，{route}，{finish}", "把红球拿上，{route}",
               "把那颗红色的球送到{dest}", "夹起一个红球带到{dest}", "{take}红的，{route}，{finish}",
               "把红色的球带去{dest}，{finish}", "找个红球，{route}，{finish}"),
    "color": ("从{start}{take}一个球，{route}", "{take}{start}的小球，{route}，{finish}",
              "在{east}拿一件东西，{route}", "{take}{east}那排里的一个，{route}，{finish}",
              "把{start}的球送到{dest}", "到{east}夹个物品，{route}，{finish}", "在{start}拿颗球带到{dest}"),
    "destination": ("{take}{obj}，送到刚说的地方放下", "把{obj}送到那个位置", "把{obj}带到指定地点放下",
                    "{take}{obj}，去那边放下", "把{obj}运到别处去", "{take}{obj}，放到我指的地方", "把{obj}带去那个地方，别放下"),
    "route": ("去{goal}，走我刚才指定的路线", "到{goal}，按之前指定的那条路走", "去{west}，选我说的那条路",
              "{take}{obj}，按我刚才指定的路线去{goal}", "带上{obj}去{west}，走我刚选的路",
              "{take}{obj}，去{goal}，走刚说的那条路，{finish}", "把{obj}沿那条指定的路线送到{goal}"),
    "unsupported_object": ("{take}{bad}，{route}", "把{bad}拿起来，{route}，{finish}", "把{bad}带到{dest}",
                           "{take}{bad}，{route}，{finish}", "把{bad}送到{dest}放好", "去找{bad}，{route}"),
    "unsupported_location": ("{take}{obj}，放在{outside}", "把{obj}送到{outside}", "带着{obj}去{outside}，{finish}",
                             "先去{east}，再去{outside}", "从{start}去{outside}等我", "过台阶再到{outside}去"),
    "invalid_order": ("先放下{obj}，再去拿它", "先把{obj}放到{dest}，再去抓它", "还没拿{obj}就先把它放下，然后再拿",
                      "先在{dest}放下{obj}，之后再去取它", "把{obj}先放到{dest}，最后才夹起来"),
    "contradiction": ("{take}{obj}，到{dest}既要放下又不能放下", "带{obj}到{dest}，同时放手和保持夹持",
                      "{take}{obj}，{route}，必须放下也必须一直夹着", "同一次过楼梯既要走台阶又禁止上台阶，带上{obj}",
                      "把{obj}送到{dest}，到了必须松爪同时绝对不能松爪"),
    "unsupported_task": ("{take}{obj}，把它{task}", "把{obj}{task}，再去{dest}", "{take}{obj}去{dest}，然后把它{task}",
                         "去{dest}之后{other}", "在{dest}{other}", "从{start}直接穿过红色窄缝到{goal}",
                         "带上{obj}，从红色窄缝挤过去", "别走通道，穿墙去{dest}"),
}
INTENTS = {"transport": "抓取搬运", "navigate": "导航", "clarify": "需要澄清", "reject": "拒绝"}
ISSUES = {"color": "目标不明确", "source": "同色多来源", "route": "缺少指定路线", "destination": "缺少目的地",
          "unsupported_object": "物体不存在", "unsupported_location": "地点不存在", "invalid_order": "动作顺序错误",
          "contradiction": "要求互相冲突", "unsupported_task": "不支持的任务"}


def move(start, end):
    return {"action": "move", "via": EDGES[frozenset((start, end))], "to": end}


def plan(path, target=None, place=False):
    actions = []
    position = "start"
    if target and target["source"] == "start":
        actions.append({"action": "pick"})
    for index, node in enumerate(path):
        actions.append(move(position, node))
        position = node
        if target and target["source"] == "east" and index == 0:
            actions.append({"action": "pick"})
    if place:
        actions.append({"action": "place", "at": position})
    return {"intent": "transport" if target else "navigate", "target": target, "actions": actions, "issue": None}


def target_text(rng, source, color, locations, explicit=False):
    shape = OBJECTS[source, color][1]
    word = COLORS[color] + rng.choice(SHAPE_WORDS[shape])
    if not explicit and color != "red" and rng.random() < 0.35:
        return word
    if rng.random() < 0.14:
        word = COLORS[color] + "色的那个"
    return locations[source] + "的" + word


def pick_route(rng, locations, source):
    choices = ["cross", "bypass", "south", "central", "turn", "cross", "south", "central",
               "detour", "reverse", "round", "out_back", "stairs_return", "cross_return", "goal_return"]
    choices += ["return", "return"] if source == "east" else ["east", "east"]
    key = rng.choice(choices)
    nodes, words = PATHS[key]
    text = rng.choice(words).format(**locations)
    if key == "cross" and rng.random() < 0.2:
        text = rng.choice(("别绕路，走台阶去对面", "走楼梯，别走旁路", "不绕了，跨过楼梯"))
    if key == "bypass" and rng.random() < 0.2:
        text = "本来想走楼梯，改成从南边绕到" + locations["west"]
    return key, ["east", *nodes], text


def join(rng, *phrases):
    parts = [part for part in phrases if part]
    result = parts[0]
    for part in parts[1:]:
        separator = "，" if part.startswith(("先", "别", "不", "到", "再", "最后", "原地", "本来", "就")) else rng.choice(JOIN)
        result += separator + part
    return result


def delivery(rng, split, locations, source, color, obj):
    """Short commands, including implicit pickup and destination-first phrasing."""
    key = rng.choice(["cross", "central", "south", "bypass", "turn", "east" if source == "start" else "return"])
    path = ["east", *PATHS[key][0]]
    dest = locations[path[-1]]
    method = {
        "cross": ("过楼梯", "走台阶", "翻过台阶"),
        "central": ("过台阶走中路", "走楼梯再走中间的路"),
        "south": ("走南边的外廊", "走南侧走廊", ""),
        "bypass": ("绕开楼梯", "从南边绕开台阶"),
        "turn": ("", "走平路"), "east": ("", "走起点通道"), "return": ("", "沿原通道走"),
    }
    via = rng.choice(method[key])
    patterns = {
        "train": ("把{obj}送到{dest}放下", "把{obj}带到{dest}，别松手", "带着{obj}去{dest}",
                  "把{obj}运到{dest}再放下", "{obj}拿到{dest}先别放", "把{obj}拿去{dest}放好"),
        "validation": ("{obj}送去{dest}后放下", "把{obj}带去{dest}等我，拿稳了"),
        "test": ("我要你把{obj}送去{dest}放下", "{obj}给我带到{dest}，到了也别放"),
    }
    pattern = rng.choice(patterns[split])
    text = pattern.format(obj=obj, dest=dest)
    if via:
        text += "，路上" + via
    place = pattern.endswith(("放下", "放好"))
    label = plan(path, {"color": color, "source": source}, place)
    return text, label, f"delivery/{pattern}/{key}"


def transport(rng, split, locations, source, color):
    obj = target_text(rng, source, color, locations)
    if rng.random() < 0.18:
        shape = OBJECTS[source, color][1]
        noun = COLORS[color] + SHAPES[shape]
        obj = rng.choice((locations[source] + noun, locations[source] + "的" + noun))
    if rng.random() < 0.24:
        return delivery(rng, split, locations, source, color, obj)
    template = rng.choice(PICK[split])
    pickup = template.format(obj=obj)
    if split == "train" and rng.random() < 0.12:
        # Concise single-breath commands with an explicit source for red.
        noun = COLORS[color] + SHAPES[OBJECTS[source, color][1]]
        obj_short = ({"start": "起点", "east": "楼梯旁"}[source] if color == "red" else "") + noun
        ending = rng.choice(("", "放下", "到对面放下", "不要放下", "到对面别松手", "到对面等我"))
        route = rng.choice(("过台阶", "走过楼梯", "翻过台阶", "过楼梯", "跨过台阶"))
        text = rng.choice(("取", "夹取", "拿", "拿起", "抓", "夹起", "带上")) + obj_short + route + ending
        label = plan(["east", "west"], {"color": color, "source": source}, ending in ("放下", "到对面放下"))
        return text, label, "short/cross"
    if rng.random() < 0.12:
        other = rng.choice([c for c in COLORS if c != color])
        prior = target_text(rng, source, other, locations, explicit=True)
        pickup = rng.choice((f"别拿{prior}，", f"刚才说拿{prior}，改一下，", f"不是{prior}，")) + pickup
    key, path, route = pick_route(rng, locations, source)
    if rng.random() < 0.06:
        path = ["east"] if source == "east" else []
        route = rng.choice(("", "原地等着", "不要过台阶，就停在取物的地方", "别走了，留在原地"))
        key = "local"
    ending = rng.choice(("hold", "place")) if key != "local" else "hold"
    finish = rng.choice(ENDINGS[ending]).format(dest=locations[path[-1] if path else "start"])
    text = join(rng, pickup, route, finish)
    label = plan(path, {"color": color, "source": source}, ending == "place")
    return text, label, f"transport/{template}/{key}/{ending}"


def navigate(rng, split, locations):
    key, path, route = pick_route(rng, locations, "start")
    opening = rng.choice(NAV_STARTS[split])
    if key == "east" and "{east}" in opening:
        opening = NAV_STARTS[split][0]
    if key == "east" and "取物区后" in opening:
        opening = NAV_STARTS[split][1]
    if key == "east" and "东端以后" in opening:
        opening = NAV_STARTS[split][1]
    finish = rng.choice(NAV_ENDS).format(dest=locations[path[-1]])
    family = opening or "直接导航"
    if split == "train" and rng.random() < 0.08:
        source, color = rng.choice(list(OBJECTS))
        obj = target_text(rng, source, color, locations, explicit=True)
        opening = rng.choice((f"别取{obj}，直接", f"不要拿{obj}，只要", f"{obj}先别动，"))
        family = "否定抓取"
    text = opening.format(**locations) + join(rng, route, finish)
    return text, plan(path), f"navigate/{family}/{key}"


HELD_OUT_ISSUES = {
    "source": ("先{take}一颗红球再出发，{route}", "想带颗红球去{dest}，到了{finish}"),
    "color": ("从{start}带颗球去{dest}，{finish}", "去{east}取一件物品，然后{route}"),
    "destination": ("{obj}拿起来送去刚才那个点", "把{obj}运到我手指的地方"),
    "route": ("取了{obj}以后按刚才指定的路线去{goal}", "带{obj}按我选的那条路线到{west}"),
    "unsupported_object": ("把{bad}搬去{dest}，{finish}", "让{bad}跟你一起去{dest}"),
    "unsupported_location": ("把{obj}运到{outside}放好", "给我把{obj}带到{outside}去"),
    "invalid_order": ("{obj}要先在{dest}松爪放下，最后才抓取", "等你先在{dest}放下{obj}之后再去取它"),
    "contradiction": ("{obj}到{dest}既要松手也要始终抓牢", "到{dest}时把{obj}放下和一直夹住两件事同时做"),
    "unsupported_task": ("把{obj}拿去{dest}再把它{task}", "拿着{obj}从墙上跳过去，到{dest}"),
}


def nonexecution(rng, split, locations, issue):
    intent = "clarify" if issue in ("source", "color", "destination", "route") else "reject"
    source, color = rng.choice(list(OBJECTS))
    obj = target_text(rng, source, color, locations, explicit=True)
    dest = locations[rng.choice(("goal", "west", "turn"))]
    bad = rng.choice((locations["start"] + "的蓝方块", locations["start"] + "的绿圆柱",
                      locations["east"] + "的蓝球", locations["east"] + "的绿球",
                      "红色方块", "蓝色圆柱", "绿色方块", "红圆柱", "黄色小球", "黑色方块"))
    route = rng.choice(("走楼梯去对面", "去{goal}", "绕开台阶去{west}", "走南路去{goal}",
                        "到{turn}", "过台阶", "经楼梯走中路去{goal}", "去{east}")).format(**locations)
    values = dict(locations, obj=obj, dest=dest, bad=bad, route=route,
                  take=rng.choice(("拿起", "取", "夹起", "捡起", "带上", "抓住", "拿上", "抓取", "夹住")),
                  finish=rng.choice(("放下", "别松手", "放到地上", "继续拿着", "不要放下", "别放", "松爪放下")),
                  outside=rng.choice(("二楼", "充电桩", "实验台上", "电梯口", "传送带上", "停车场", "三号仓库", "桌子旁", "货架顶层")),
                  task=rng.choice(("切成两半", "涂成黄色", "扔出迷宫", "变成两个", "粘在天花板上", "拆成零件", "称一下重量")),
                  other=rng.choice(("打开窗户", "给我倒杯水", "搭一座桥", "挖个坑", "移动墙壁", "把楼梯拆掉")))
    if split == "train":
        template = rng.choice(ISSUE_TEXT[issue])
    else:
        template = HELD_OUT_ISSUES[issue][0 if split == "validation" else 1]
    text = rng.choice(QUESTION_STEMS[split]) + template.format(**values)
    return text, {"intent": intent, "target": None, "actions": [], "issue": issue}, f"{intent}/{issue}/{template}"


def review_row(item, split):
    label = item.label
    target = label["target"]
    obj = None
    steps = []
    if target:
        obj, shape, _ = OBJECTS[target["source"], target["color"]]
        description = NAMES[target["source"]] + "的" + COLORS[target["color"]] + "色" + SHAPES[shape]
    for action in label["actions"]:
        if action["action"] == "pick":
            steps.append("抓取" + description)
        elif action["action"] == "move":
            steps.append(VIA_NAMES[action["via"]] + "到" + NAMES[action["to"]])
        else:
            steps.append("在" + NAMES[action["at"]] + "放下")
    if target and label["actions"][-1]["action"] != "place":
        steps.append("保持夹持")
    return {"编号": item.identifier, "控制文本": item.text, "用途": split, "预期意图": INTENTS[item.intent],
            "目标模型": obj, "动作顺序": steps, "原因": ISSUES.get(label["issue"]), "预期JSON": label, "样本组": item.family}


def main():
    scene = check_scene()
    prior = set()
    for path in sorted(DATA.glob("speech_commands_*_review.tsv")):
        with path.open(encoding="utf-8-sig") as stream:
            prior.update(normalized(row["控制文本"]) for row in csv.DictReader(stream, delimiter="\t"))
    rng = Random(SEED)
    seen = set(prior)
    splits = {}
    # Reserve structurally distinct phrasings before filling the training set.
    for split, factor in (("test", 1), ("validation", 1), ("train", 18)):
        items = []
        def add(amount, factory, *args):
            total = amount * factor
            for _ in range(total * 100):
                locations = {node: rng.choice(words) for node, words in LOCATIONS.items()}
                text, label, family = factory(rng, split, locations, *args)
                if factory != nonexecution:
                    intro = ("", "这次，", "听好，", "小狗，") if text.startswith(("刚才", "不是", "别", "不", "先", "这", "我")) else PREFIX
                    text = rng.choice(intro) + text
                text = text + rng.choice(("", "。", "。", ""))
                if rng.random() < 0.22:
                    text = normalized(text)
                if any(part in text for part in ("先先", "去去", "再再", "取取物区", "过台阶过台阶", "然后然后", "到到", "从从")):
                    continue
                key = normalized(text)
                if key in seen:
                    continue
                seen.add(key)
                items.append(Example(f"STD-{len(seen)-len(prior):05d}", family, text, label))
                total -= 1
                if not total:
                    return
            raise ValueError(f"Too few phrasings for {split} {args}: {total} missing")

        for source, color in OBJECTS:
            add(130, transport, source, color)
        add(360, navigate)
        for issue in ISSUES:
            add(45 if issue in ("source", "color", "route", "destination") else 36, nonexecution, issue)
        rng.shuffle(items)
        splits[split] = items
    all_items = [item for items in splits.values() for item in items]
    validate_splits(splits, all_items, prior)
    if len(all_items) != 30000:
        raise ValueError("Unexpected sample count")
    from evaluate_combined_speech_sft import STANDARD, schema_matches, label_violations
    for item in all_items:
        if not schema_matches(item.label, STANDARD) or label_violations(item.label, STANDARD):
            raise ValueError(f"Invalid action sequence: {item}")
    with REVIEW.with_suffix(".tmp").open("w", encoding="utf-8") as handle:
        for split, items in splits.items():
            for item in items:
                handle.write(compact(review_row(item, split)) + "\n")
    REVIEW.with_suffix(".tmp").replace(REVIEW)
    with REVIEW.with_suffix(".txt").open("w", encoding="utf-8") as text_file:
        for item in all_items:
            text_file.write(item.text + "\n")
    manifest = {
        "format": "chat_sft_v1", "scene": scene, "seed": SEED,
        "source": {"path": artifact_path(REVIEW), "sha256": sha256(REVIEW.read_bytes()).hexdigest(), "rows": len(all_items)},
        "target_ratios": RATIOS, "group_by": "按主句式分组，词汇、路线子句及语义计划可跨集合复用",
        "intent_counts": dict(Counter(item.intent for item in all_items)),
        "object_counts": dict(Counter(item.stratum for item in all_items if item.intent == "transport")),
        "checks": {"normalized_duplicates": 0, "prior_review_transcript_overlap": 0, "invalid_plans": 0},
        "splits": {},
    }
    write_dataset(DATASET, splits, manifest, system_prompt=PROMPT)
    for split, items in splits.items():
        print(split, len(items), Counter(item.intent for item in items))


if __name__ == "__main__":
    main()
