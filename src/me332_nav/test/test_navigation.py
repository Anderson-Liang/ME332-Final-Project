import math
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from me332_nav.controller import Pose, TiltGuard, WaypointFollower, angular_error
from me332_nav.maze import load_maze
from me332_nav.worlds import maze_world, steps_world


PACKAGE = Path(__file__).resolve().parents[1]


class CourseNavigationTest(unittest.TestCase):
    def setUp(self):
        self.maze = load_maze(PACKAGE / "config" / "maze.json")

    def test_astar_uses_connected_cardinal_cells(self):
        self.assertEqual(self.maze.plan(self.maze.start_cell, self.maze.goal_cell), [(0, 0), (1, 0)])
        route = self.maze.plan((0, 0), (2, 2))
        self.assertEqual(route[0], (0, 0))
        self.assertEqual(route[-1], (2, 2))
        self.assertEqual(len(route), 5)
        self.assertEqual(len(set(route)), len(route))
        for left, right in zip(route, route[1:]):
            self.assertIn(frozenset((left, right)), self.maze.passages)
        for col in range(self.maze.columns):
            for row in range(self.maze.rows):
                goal = (col, row)
                self.assertEqual(self.maze.plan((0, 0), goal)[-1], goal)
        self.assertEqual(len(self.maze.plan((0, 0), (0, 0))), 1)
        with self.assertRaises(ValueError):
            self.maze.plan((4, 4), self.maze.goal_cell)

    def test_heading_wrap_uses_shorter_rotation(self):
        self.assertAlmostEqual(angular_error(-math.pi + 0.1, math.pi - 0.1), 0.2)

    def test_excessive_tilt_halts_until_recovery_or_sustained_failure(self):
        guard = TiltGuard(math.radians(25), 0.25)
        upright = math.radians(1.33)
        falling = math.radians(64.24)
        self.assertEqual(guard.check(upright, 1.0), (False, False))
        self.assertEqual(guard.check(falling, 1.25), (True, False))
        self.assertEqual(guard.check(falling, 1.25), (True, False))  # no new odometry
        self.assertEqual(guard.check(upright, 1.49), (False, False))
        self.assertEqual(guard.check(falling, 2.0), (True, False))
        self.assertEqual(guard.check(falling, 2.25), (True, True))

    def test_pure_rotation_stays_above_go2_step_threshold(self):
        follower = WaypointFollower([(0.8, 0.8)], 0.1)
        command = follower.step(Pose(0.8, 0.8, 0.0))
        self.assertEqual(command.linear, 0.0)
        self.assertGreater(command.angular, 0.20)

    def test_corner_turn_corrects_drift_in_body_frame(self):
        follower = WaypointFollower([(1.7, 0.8), (1.7, 1.7)], math.pi / 2)
        follower.step(Pose(1.7, 0.8, 0.0))
        pose = Pose(1.58, 0.87, 0.84)
        command = follower.step(pose)
        cos_yaw, sin_yaw = math.cos(pose.yaw), math.sin(pose.yaw)
        correction_x = command.linear * cos_yaw - command.lateral * sin_yaw
        correction_y = command.linear * sin_yaw + command.lateral * cos_yaw
        self.assertGreater(command.angular, 0.20)
        self.assertGreater(correction_x, 0.0)
        self.assertLess(correction_y, 0.0)

    def test_corner_turn_converges_with_observed_yaw_and_repeated_side_slip(self):
        follower = WaypointFollower([(1.7, 0.8), (1.7, 1.7)], math.pi / 2)
        follower.step(Pose(1.7, 0.8, 0.0))
        pose = Pose(1.64, 0.89, 0.84)
        dt = 0.05
        for _ in range(500):
            command = follower.step(pose)
            if command.done:
                break
            cos_yaw, sin_yaw = math.cos(pose.yaw), math.sin(pose.yaw)
            rotating = abs(command.angular) > 0.20
            # Lateral drift of the scale seen in the simulator while turning.
            wx = command.linear * cos_yaw - command.lateral * sin_yaw - 0.11 * rotating
            wy = command.linear * sin_yaw + command.lateral * cos_yaw + 0.04 * rotating
            pose = Pose(pose.x + wx * dt, pose.y + wy * dt, pose.yaw + command.angular * dt)
            self.assertLess(abs(pose.x - 1.7), 0.18)
        self.assertTrue(command.done)
        self.assertLessEqual(math.dist((pose.x, pose.y), (1.7, 1.7)), 0.035)

    def test_closed_loop_follows_route_and_aligns_at_dock(self):
        route = self.maze.plan((0, 0), (2, 2))
        follower = WaypointFollower(
            [self.maze.center(cell) for cell in route], self.maze.goal_yaw
        )
        pose = Pose(0.8, 0.8, 0.0)
        dt = 0.05
        for _ in range(1600):
            command = follower.step(pose)
            if command.done:
                break
            self.assertLessEqual(abs(command.linear), 0.2)
            self.assertLessEqual(abs(command.lateral), 0.15)
            self.assertLessEqual(abs(command.angular), 0.45)
            self.assertFalse(
                any(
                    abs(pose.x - wall.x) < wall.dx / 2 + 0.23
                    and abs(pose.y - wall.y) < wall.dy / 2 + 0.23
                    for wall in self.maze.walls()
                )
            )
            pose = Pose(
                pose.x + (command.linear * math.cos(pose.yaw) - command.lateral * math.sin(pose.yaw)) * dt,
                pose.y + (command.linear * math.sin(pose.yaw) + command.lateral * math.cos(pose.yaw)) * dt,
                pose.yaw + command.angular * dt,
            )
        self.assertTrue(command.done)
        self.assertLessEqual(math.dist((pose.x, pose.y), (2.6, 2.6)), 0.04)
        self.assertLessEqual(abs(angular_error(0.0, pose.yaw)), 0.08)
        self.assertEqual((command.linear, command.angular), (0.0, 0.0))

    def test_generated_maze_matches_installed_world(self):
        recorded = (PACKAGE / "worlds" / "me332_maze.sdf").read_text()
        self.assertEqual(maze_world(self.maze), recorded)
        world = ET.fromstring(recorded).find("./world")
        self.assertEqual(world.attrib["name"], "me332_maze")
        self.assertEqual((self.maze.columns, self.maze.rows), (4, 4))
        self.assertAlmostEqual(self.maze.cell_size - self.maze.wall_thickness, 0.82)
        self.assertEqual(
            {m.attrib["name"] for m in world.findall("model") if m.attrib["name"].endswith("_cube")},
            {"me332_red_cube", "me332_green_cube", "me332_blue_cube"},
        )
        for wall in self.maze.walls():
            element = world.find(f"./model[@name='{wall.name}']")
            self.assertIsNotNone(element.find("./link/collision/geometry/box"))

    def test_long_maze_preserves_walls_and_restores_five_waypoints(self):
        maze = load_maze(PACKAGE / "config" / "maze_long.json")
        self.assertEqual(list(maze.walls()), list(self.maze.walls()))
        self.assertEqual(
            maze.plan(maze.start_cell, maze.goal_cell),
            [(0, 0), (1, 0), (1, 1), (1, 2), (2, 2)],
        )
        recorded = (PACKAGE / "worlds" / "me332_maze_long.sdf").read_text(encoding="utf-8")
        self.assertEqual(maze_world(maze), recorded)

    def test_generated_stair_world_meets_course_dimensions(self):
        recorded = (PACKAGE / "worlds" / "me332_steps.sdf").read_text()
        self.assertEqual(steps_world(), recorded)
        world = ET.fromstring(recorded).find("./world")
        stages = []
        for model in world.findall("model"):
            if not model.attrib["name"].startswith("stair_"):
                continue
            x, _, z, *_ = map(float, model.findtext("pose").split())
            dx, _, dz = map(float, model.findtext("./link/collision/geometry/box/size").split())
            self.assertGreaterEqual(dx, 0.15)
            stages.append((x, x - dx / 2, z + dz / 2))
        stages.sort()
        heights = [0, *(stage[2] for stage in stages), 0]
        rises = [round(right - left, 6) for left, right in zip(heights, heights[1:])]
        self.assertGreaterEqual(sum(rise >= 0.10 for rise in rises), 3)
        self.assertGreaterEqual(sum(rise <= -0.10 for rise in rises), 3)
        cubes = [model for model in world.findall("model") if model.attrib["name"].endswith("_cube")]
        self.assertGreaterEqual(len(cubes), 3)
        self.assertEqual(len({cube.findtext("./link/visual/material/diffuse") for cube in cubes}), 3)
        for cube in cubes:
            self.assertLess(float(cube.findtext("pose").split()[0]), stages[0][1])


if __name__ == "__main__":
    unittest.main()
