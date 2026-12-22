import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain, feet_from_joints, inverse_leg, leg_points


class StairReanchorTest(unittest.TestCase):
    def setUp(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.0))
        self.crawl = Crawl(terrain, lane_y=.80, late_lateral_feedback=False)
        self.nominal = Point(5.353, .772, .356)
        self.body = Point(5.401, .642, .349)
        self.orientation = Quaternion(.0022083, .0068140, -.0065730, .99995274)
        self.anchors = [Point(5.635, .684, .020), Point(5.391, .940, .120),
                        Point(5.115, .657, .120), Point(5.150, .939, .120)]
        self.feet = (Point(5.67135, .55188, .020), Point(5.42714, .81563, .120),
                     Point(5.14640, .53090, .120), Point(5.18418, .81137, .120))
        self.loads = (57.24, 34.92, 40.13, 24.61)
        self.crawl.anchors = list(self.anchors)
        self.crawl.body = self.crawl.shift_from = self.crawl.shift_to = self.nominal
        self.crawl.phase = "shift"
        self.crawl.leg = 3
        self.crawl.transfer_duration = self.crawl.shift_progress = .85
        self.crawl.descent_transfer = self.crawl.late_transfer = True
        self.crawl.from_foot = self.feet[3]
        self.crawl.target = Point(5.305, .942, .120)

    def test_loaded_footprint_translation_recovers_before_swing(self):
        for tick in range(45, 72):
            now = tick * .025
            angles = self.crawl.update(now, self.body, self.feet, True, self.loads, self.orientation)
            self.assertEqual(self.crawl.status, "shift:RL")
            if self.crawl.retarget_at is not None:
                break
        self.assertIsNotNone(self.crawl.retarget_at)
        self.assertEqual(self.crawl.anchors, list(self.feet))
        self.assertEqual(self.crawl.from_foot, self.feet[3])
        self.assertTrue(self.crawl.prep_support_clear(self.crawl.shift_to, list(self.feet[:3])))
        self.assertLess(abs(self.crawl.shift_to.y - self.body.y), .025)
        for measured, commanded in zip(self.feet, feet_from_joints(angles)):
            error = self.body + self.orientation.rotate(commanded) - measured
            self.assertLess(math.hypot(error.x, error.y, error.z), .010)

        for tick in range(17):
            elapsed = self.crawl.swing_time(self.feet[3], self.crawl.target) * tick / 16
            toe = self.crawl.swing_point(elapsed)
            local = self.orientation.inverse().rotate(toe - self.crawl.shift_to)
            error = leg_points(3, inverse_leg(3, local))[1] - local
            self.assertLessEqual(math.hypot(error.x, error.y, error.z), .020)

        self.crawl.update(now + .20, self.body, self.feet, True, self.loads, self.orientation)
        self.assertEqual(self.crawl.status, "shift:RL")
        for tick in range(16, 25):
            self.crawl.update(now + tick * .025, self.body, self.feet, True, self.loads, self.orientation)
            if self.crawl.status == "swing:RL":
                break
        self.assertEqual(self.crawl.status, "swing:RL")

    def test_different_foot_drift_is_not_adopted(self):
        feet = (*self.feet[:3], self.feet[3] + Point(0., .065, 0.))
        self.assertIsNone(self.crawl.reanchor_mixed_shift(self.body, self.orientation, 0., feet, self.loads))
        self.assertEqual(self.crawl.anchors, self.anchors)

    def test_coherent_motion_cannot_adopt_a_foot_across_the_edge(self):
        self.crawl.anchors[1] = Point(5.515, .940, .120)
        feet = (self.feet[0], Point(5.567, .81563, .120), *self.feet[2:])
        self.assertIsNone(self.crawl.reanchor_mixed_shift(self.body, self.orientation, 0., feet, self.loads))

    def test_unloaded_or_invalid_contact_cannot_reanchor(self):
        for force in (0., math.nan, math.inf):
            with self.subTest(force=force):
                loads = (*self.loads[:3], force)
                self.assertIsNone(self.crawl.reanchor_mixed_shift(self.body, self.orientation, 0., self.feet, loads))


if __name__ == "__main__":
    unittest.main()
