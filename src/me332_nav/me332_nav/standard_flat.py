"""Read the TA flat SDF as a 6 x 6 planning grid, preserving physical gaps."""
from math import atan2
from xml.etree import ElementTree as ET

from me332_nav.maze import Maze


def read_course(path):
    world = ET.parse(path).find("world")
    if world.get("name") != "standard_maze_flat":
        raise ValueError("Expected the flat standard maze")

    def point(name):
        model = world.find(f"model[@name='{name}']")
        return tuple(map(float, model.findtext("pose").split()[:2]))

    walls = []
    for name in ("maze_walls", "wall_simple"):
        for link in world.find(f"model[@name='{name}']").findall("link"):
            x, y, _, _, _, yaw = map(float, link.findtext("pose").split())
            if yaw:
                raise ValueError("Grid walls must be axis aligned")
            dx, dy, _ = map(float, link.findtext("collision/geometry/box/size").split())
            walls.append((x, y, dx / 2, dy / 2))

    # A 0.32 m slit passes a ray but not a walking Go2. Check the full
    # center-to-center segment with a 0.25 m lateral margin on both sides.
    def clear(a, b):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        return not any(x0 - .25 < x + w and x1 + .25 > x - w
                       and y0 - .25 < y + h and y1 + .25 > y - h
                       for x, y, w, h in walls)

    grid = Maze(6, 6, 1.2, (-6.6, -6.6), .2, 1.5, (5, 5), (0, 0), 0., frozenset(), ())
    edges = set()
    for x in range(grid.columns):
        for y in range(grid.rows):
            a = (x, y)
            for b in ((x+1, y), (x, y+1)):
                if grid.contains(b) and clear(grid.center(a), grid.center(b)):
                    edges.add(frozenset((a, b)))

    from dataclasses import replace
    grid = replace(grid, passages=frozenset(edges),
                   start_cell=grid.cell_at(*point("start_marker")),
                   goal_cell=grid.cell_at(*point("goal_marker")))
    route = grid.plan(grid.start_cell, grid.goal_cell)
    dx, dy = (b-a for a, b in zip(route[-2], route[-1]))
    x, y = point("start_red_ball")
    dock = (x - .57, y)
    if grid.cell_at(*dock) != grid.start_cell or not clear(point("start_marker"), dock):
        raise ValueError("Pickup dock outside the clear start area")
    return replace(grid, goal_yaw=atan2(dy, dx)), dock
