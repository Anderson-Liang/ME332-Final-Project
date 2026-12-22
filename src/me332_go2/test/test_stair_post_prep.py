import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain


class MeasuredRearRetryTest(unittest.TestCase):
    def setUp(self):
        terrain = Terrain((1.8, 2.52, 3.24, 4.09, 4.81, 5.53), (.1, .2, .3, .2, .1, 0.))
        self.crawl = Crawl(terrain, .8, late_lateral_feedback=False)
        # Measured state after the front-left preparatory step on the second descent.
        self.body = Point(4.82653604, .78137117, .40771314)
        self.q = Quaternion(-.02230119, .00185603, .01520076, .99963401)
        self.feet = [Point(5.0700397, .6634983, .1196922), Point(5.1476949, .9437087, .1193567),
                     Point(4.6568559, .6575142, .2199797), Point(4.7160787, .9513552, .2185023)]
        self.loads = [51.791, 20.158, 37.690, 50.678]
        self.crawl.body = self.body
        self.crawl.anchors = [Point(5.067, .660, .12), Point(5.149, .944, .12),
                              Point(4.657, .661, .22), Point(4.722, .946, .22)]
        self.crawl.order_index = self.crawl.order.index(3)
        self.crawl.late_prep_lip = 4.81
        self.crawl.late_prep_forward_reserve = True

    def test_measured_front_prep_enables_a_supported_rear_drop(self):
        self.crawl.start_step(150.144, self.body, self.feet, self.q, self.loads)
        self.assertEqual(self.crawl.status, 'shift:RL')
        pose, goal = self.crawl.shift_to, self.crawl.target
        self.assertTrue(self.crawl.prep_support_clear(pose + Point(.040, 0., 0.), self.feet[:3]))
        self.assertTrue(self.crawl.hind_goal_and_probe_clear(pose, goal, self.q))
        self.assertTrue(self.crawl.hind_swing_clear(pose, self.feet[3], goal, self.q, reserve=.003))
        self.assertTrue(self.crawl.prep_shift_clear(4.81, self.body, pose, self.feet, self.q))
        self.assertGreater(goal.x, 4.81)

    def test_unloaded_contact_cannot_authorize_the_retry(self):
        self.loads[0] = 0.
        self.crawl.start_step(150.144, self.body, self.feet, self.q, self.loads)
        self.assertEqual(self.crawl.status, 'blocked:reach:RL')
