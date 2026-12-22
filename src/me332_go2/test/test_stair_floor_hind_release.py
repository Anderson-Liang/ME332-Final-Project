import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain


class FloorHindReleaseTest(unittest.TestCase):
    # Two measured poses in the last second of the blocked far-floor transfer.
    samples = (
        (Point(5.71985, .77470, .31387), Quaternion(-.00560, .01397, -.02473, .99958),
         (Point(5.79040, .67864, .020), Point(5.78096, .99669, .020),
          Point(5.43635, .71795, .11998), Point(5.45675, .99709, .120)),
         (81.10, 36.48, 31.17, 7.52)),
        (Point(5.72311, .77456, .31372), Quaternion(-.00560, .01443, -.02445, .99958),
         (Point(5.79065, .67863, .020), Point(5.78119, .99668, .020),
          Point(5.43667, .71792, .120), Point(5.45701, .99707, .120)),
         (81.91, 36.85, 30.72, 7.37)),
    )

    def run_transfer(self, body, attitude, feet, loads, terrain=None):
        if terrain is None:
            terrain = Terrain((4.09, 4.81, 5.53), (.20, .10, 0.))
        crawl = Crawl(terrain, .8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.794, .661, .020), Point(5.776, .941, .020),
                         Point(5.439, .658, .120), Point(5.440, .942, .120)]
        crawl.leg, crawl.phase = 3, 'shift'
        crawl.late_transfer = crawl.descent_transfer = True
        crawl.hind_drop_lip = 5.53
        crawl.target, crawl.from_foot = Point(5.705, .917, .020), crawl.anchors[3]
        crawl.shift_from = crawl.body = Point(5.528, .823, .306)
        crawl.shift_to = Point(5.706, .730, .325)
        crawl.transfer_duration = 1.22
        for tick in range(100):
            crawl.update(.025 * tick, body, feet, True, loads, attitude)
            if crawl.status != 'shift:RL':
                break
        return crawl

    def test_floor_transfer_releases_with_clear_swing_from_each_measured_pose(self):
        for body, attitude, feet, loads in self.samples:
            with self.subTest(body=body):
                crawl = self.run_transfer(body, attitude, feet, loads)
                self.assertEqual(crawl.status, 'swing:RL')
                self.assertAlmostEqual(crawl.target.x, 5.755)
                self.assertTrue(crawl.hind_goal_and_probe_clear(body, crawl.target, attitude))
                self.assertTrue(crawl.hind_swing_clear(body, feet[3], crawl.target, attitude, reserve=.003))

    def test_floor_transfer_holds_when_support_or_calf_clearance_fails(self):
        body, attitude, feet, loads = self.samples[-1]
        for pose, forces in ((body, (0., *loads[1:])), (body - Point(0., 0., .06), loads)):
            with self.subTest(pose=pose, forces=forces):
                crawl = self.run_transfer(pose, attitude, feet, forces)
                self.assertEqual(crawl.status, 'shift:RL')
                self.assertFalse(crawl.hind_retargeted)

    def test_interior_level_ground_keeps_the_existing_search_limit(self):
        terrain = Terrain((4.09, 4.81, 5.53, 6.25), (.20, .10, 0., .10))
        crawl = self.run_transfer(*self.samples[-1], terrain=terrain)
        self.assertEqual(crawl.status, 'shift:RL')
        self.assertFalse(crawl.hind_retargeted)
