"""Course-maze geometry and cardinal A* search."""

from dataclasses import dataclass
import heapq
import json
import math


@dataclass(frozen=True)
class Wall:
    name: str
    x: float
    y: float
    dx: float
    dy: float


@dataclass(frozen=True)
class Maze:
    columns: int
    rows: int
    cell_size: float
    origin: tuple
    wall_thickness: float
    wall_height: float
    start_cell: tuple
    goal_cell: tuple
    goal_yaw: float
    passages: frozenset
    cubes: tuple

    def contains(self, cell):
        col, row = cell
        return 0 <= col < self.columns and 0 <= row < self.rows

    def center(self, cell):
        col, row = cell
        origin_x, origin_y = self.origin
        return (
            origin_x + (col + 0.5) * self.cell_size,
            origin_y + (row + 0.5) * self.cell_size,
        )

    def cell_at(self, x, y):
        origin_x, origin_y = self.origin
        cell = (
            math.floor((x - origin_x) / self.cell_size),
            math.floor((y - origin_y) / self.cell_size),
        )
        if not self.contains(cell):
            raise ValueError("robot odometry is outside the maze footprint")
        return cell

    def plan(self, start, goal):
        if not self.contains(start) or not self.contains(goal):
            raise ValueError("start and goal must be inside the maze")

        frontier = [(0, 0, start)]
        predecessors = {}
        costs = {start: 0}
        while frontier:
            _, cost, cell = heapq.heappop(frontier)
            if cell == goal:
                route = [goal]
                while route[-1] != start:
                    route.append(predecessors[route[-1]])
                return list(reversed(route))
            if cost != costs[cell]:
                continue
            col, row = cell
            for neighbor in ((col+1, row), (col, row+1), (col-1, row), (col, row-1)):
                if frozenset((cell, neighbor)) not in self.passages:
                    continue
                new_cost = cost + 1
                if new_cost >= costs.get(neighbor, math.inf):
                    continue
                predecessors[neighbor] = cell
                costs[neighbor] = new_cost
                heuristic = abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1])
                heapq.heappush(frontier, (new_cost + heuristic, new_cost, neighbor))
        raise ValueError("no open route from this cell to the goal")

    def walls(self):
        origin_x, origin_y = self.origin
        span = self.cell_size + self.wall_thickness
        for col in range(self.columns + 1):
            for row in range(self.rows):
                if frozenset(((col-1, row), (col, row))) not in self.passages:
                    yield Wall(
                        f"wall_ns_{col}_{row}",
                        origin_x + col * self.cell_size,
                        origin_y + (row + 0.5) * self.cell_size,
                        self.wall_thickness,
                        span,
                    )
        for row in range(self.rows + 1):
            for col in range(self.columns):
                if frozenset(((col, row-1), (col, row))) not in self.passages:
                    yield Wall(
                        f"wall_ew_{col}_{row}",
                        origin_x + (col + 0.5) * self.cell_size,
                        origin_y + row * self.cell_size,
                        span,
                        self.wall_thickness,
                    )


def load_maze(path):
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    maze = Maze(
        columns=data["columns"],
        rows=data["rows"],
        cell_size=data["cell_size"],
        origin=tuple(data["origin"]),
        wall_thickness=data["wall_thickness"],
        wall_height=data["wall_height"],
        start_cell=tuple(data["start_cell"]),
        goal_cell=tuple(data["goal_cell"]),
        goal_yaw=data["goal_yaw"],
        passages=frozenset(
            frozenset((tuple(left), tuple(right))) for left, right in data["passages"]
        ),
        cubes=tuple(tuple(cube) for cube in data["cubes"]),
    )
    if not 0 < maze.wall_thickness < maze.cell_size or maze.wall_height <= 0:
        raise ValueError("maze wall dimensions must be positive with a nonzero corridor width")
    if not maze.contains(maze.start_cell) or not maze.contains(maze.goal_cell):
        raise ValueError("configured start and goal must be inside the maze")
    for passage in maze.passages:
        if len(passage) != 2:
            raise ValueError("a passage must join two distinct cells")
        left, right = passage
        distance = abs(left[0] - right[0]) + abs(left[1] - right[1])
        if not maze.contains(left) or not maze.contains(right) or distance != 1:
            raise ValueError("a passage must join adjacent cells inside the maze")
    return maze
