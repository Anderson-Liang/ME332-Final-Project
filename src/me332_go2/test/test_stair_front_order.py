import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain


class MixedFrontOrderTest(unittest.TestCase):
    def setUp(self):
        # 143.004 s, before the failed same-tread FR stride of the live run.
        terrain = Terrain((1.8, 2.52, 3.24, 4.09, 4.81, 5.53), (.1, .2, .3, .2, .1, 0.))
        self.crawl = Crawl(terrain, .8, late_lateral_feedback=False)
        self.crawl.anchors = [Point(4.949, .717, .12), Point(4.759, .933, .22),
                              Point(4.336, .664, .22), Point(4.586, .941, .22)]
        self.body = Point(4.702447, .836478, .448099)
        self.crawl.body = self.body
        self.q = Quaternion(.000357, .004037, -.019672, .999798)
        self.feet = (Point(5.010753, .719414, .119935), Point(4.807062, .952293, .219763),
                     Point(4.412996, .705953, .219979), Point(4.650975, .965117, .219935))
        self.loads = (29.7, 62.4, 62.6, 22.0)

    def test_upper_front_descends_from_stable_tripod_before_overextended_lower_front(self):
        self.crawl.update(0., self.body, self.feet, True, self.loads, self.q)
        self.assertEqual(self.crawl.status, 'shift:FL')
        self.assertEqual(self.crawl.shift_to, self.body)
        self.assertGreater(self.crawl.target.x, 4.81)
        for tick in range(1, 62):
            self.crawl.update(tick * .025, self.body, self.feet, True, self.loads, self.q)
            if self.crawl.status == 'swing:FL':
                break
        self.assertEqual(self.crawl.status, 'swing:FL')
        for tick in range(tick + 1, tick + 75):
            feet = list(self.feet)
            if self.crawl.status in ('land:FL', 'settling', 'idle'):
                feet[1] = self.crawl.target
            self.crawl.update(tick * .025, self.body, feet, True, self.loads, self.q)
            if self.crawl.status == 'shift:RR':
                break
        self.assertEqual(self.crawl.status, 'shift:RR')
        self.assertAlmostEqual(self.crawl.anchors[1].z, .120)

    def test_keeps_order_if_support_is_missing_or_lift_foot_already_crossed(self):
        for feet, loads in ((self.feet, (29.7, 62.4, 1., 22.0)),
                            ((self.feet[0], Point(4.814, .952, .22), *self.feet[2:]), self.loads)):
            with self.subTest(feet=feet, loads=loads):
                self.crawl.start_step(0., self.body, feet, self.q, loads)
                self.assertEqual(self.crawl.status, 'shift:FR')

    def test_loss_of_tripod_during_shift_prevents_release(self):
        self.crawl.update(0., self.body, self.feet, True, self.loads, self.q)
        self.assertEqual(self.crawl.status, 'shift:FL')
        for tick in range(1, 80):
            self.crawl.update(tick * .025, self.body, self.feet, True, (0., 62., 62., 22.), self.q)
            self.assertNotEqual(self.crawl.status, 'swing:FL')
