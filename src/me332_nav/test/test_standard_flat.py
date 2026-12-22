from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from me332_nav.standard_flat import read_course


def test_backtrack_world_keeps_start_finish_and_has_a_longer_blind_branch():
    root = Path(__file__).resolve().parents[3]
    standard = root / "标准迷宫仿真/标准迷宫仿真.sdf"
    path = root / "src/me332_nav/worlds/me332_backtrack.sdf"
    original, second = (ET.parse(f).find("world") for f in (standard, path))
    for model in ("start_marker", "goal_marker", "start_red_ball", "start_green_ball",
                  "start_blue_ball", "wall_simple"):
        key = f"model[@name='{model}']"
        assert ET.tostring(second.find(key)) == ET.tostring(original.find(key))
    assert second.find("model[@name='standard_maze_double_sided_stairs']") is None
    maze, _ = read_course(path)
    # Keep the two marker rooms open across both axes so tall interior
    # walls cannot hide the discs in the overview camera.
    for x, y in ((0, 0), (4, 4)):
        room = [(x, y), (x+1, y), (x+1, y+1), (x, y+1)]
        for a, b in zip(room, room[1:] + room[:1]):
            assert frozenset((a, b)) in maze.passages
    for x in range(maze.columns):
        for y in range(maze.rows):
            assert maze.plan(maze.start_cell, (x, y))
    route = maze.plan(maze.start_cell, maze.goal_cell)
    fork = (3, 3)
    assert route[route.index(fork)+1] == (3, 4)
    assert maze.plan(fork, (3, 1)) == [fork, (3, 2), (3, 1)]
    assert sum((3, 1) in edge for edge in maze.passages) == 1
    assert frozenset(((3, 4), (3, 5))) not in maze.passages


def test_standard_course_preserves_traps_and_reaches_marker():
    root = Path(__file__).resolve().parents[3]
    maze, dock = read_course(root / "标准迷宫仿真/标准迷宫仿真.sdf")
    assert dock == pytest.approx((.37, .28))
    assert maze.center(maze.start_cell) == pytest.approx((0, 0))
    assert maze.center(maze.goal_cell) == pytest.approx((-6, -6))
    for x, y in [(5, 5), (2, 1), (2, 2)]:
        assert frozenset(((x, y), (x-1, y))) not in maze.passages
    route = maze.plan(maze.start_cell, maze.goal_cell)
    assert route[1] == (5, 4)
    assert len(route) >= 11
    with pytest.raises(ValueError):
        read_course(root / "标准迷宫台阶仿真/标准迷宫台阶仿真.sdf")
