from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from me332_go2.stairs import Crawl, FOOT_RADIUS, Point, Terrain


class StairSwingTest(unittest.TestCase):
    def setUp(self):
        self.lip = 4.09
        self.crawl = Crawl(Terrain((3.24, self.lip), (.30, .20)), lane_y=.80)
        self.start = Point(4.035, .658, .320)
        self.goal = Point(4.175, .658, .220)

    def test_lowering_speed_is_reduced_on_a_ten_centimeter_descent(self):
        trajectory = [self.crawl.swing_point(tick / 1000, self.start, self.goal)
                      for tick in range(751)]
        peak_lowering_speed = max((start.z - end.z) * 1000
                                  for start, end in zip(trajectory, trajectory[1:]))
        self.assertLess(peak_lowering_speed, .95)

    def test_horizontal_speed_and_lip_clearance_are_preserved(self):
        level_goal = Point(self.goal.x, self.goal.y, self.start.z)
        for tick in range(751):
            elapsed = tick / 1000
            descent = self.crawl.swing_point(elapsed, self.start, self.goal)
            level = self.crawl.swing_point(elapsed, self.start, level_goal)
            self.assertAlmostEqual(descent.x, level.x)
            self.assertAlmostEqual(descent.y, level.y)
            if abs(descent.x - self.lip) <= FOOT_RADIUS:
                self.assertGreaterEqual(descent.z, self.start.z + .055)

    def test_level_and_uphill_swings_finish_at_the_nominal_time(self):
        for goal_z in (.320, .420):
            with self.subTest(goal_z=goal_z):
                goal = Point(self.goal.x, self.goal.y, goal_z)
                self.assertEqual(self.crawl.swing_point(.65, self.start, goal), goal)

    def test_descent_stays_in_swing_until_the_extended_lowering_finishes(self):
        self.crawl.body = Point(3.94, .80, .56)
        self.crawl.anchors = [self.start, Point(4.035, .942, .320),
                              Point(3.75, .658, .320), Point(3.75, .942, .320)]
        self.crawl.phase = "swing"
        self.crawl.from_foot = self.start
        self.crawl.target = self.goal
        self.crawl.update(.65, self.crawl.body, self.crawl.anchors, True)
        self.assertEqual(self.crawl.status, "swing:FR")
        self.assertGreater(self.crawl.swing_point(.65).z, self.goal.z)
        self.crawl.update(.75, self.crawl.body, self.crawl.anchors, True)
        self.assertEqual(self.crawl.status, "land:FR")
        self.assertEqual(self.crawl.swing_point(.75), self.goal)


if __name__ == "__main__":
    unittest.main()
