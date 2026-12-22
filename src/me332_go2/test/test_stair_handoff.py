import math
import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain, feet_from_joints


class StanceHandoffTest(unittest.TestCase):
    def setUp(self):
        terrain = Terrain((1.8, 2.52, 3.24, 4.09, 4.81, 5.53), (.1, .2, .3, .2, .1, 0.))
        self.crawl = Crawl(terrain, .8, late_lateral_feedback=False)
        self.crawl.anchors = [Point(4.757, .657, .22), Point(4.920, .936, .12),
                              Point(4.354, .660, .22), Point(4.615, .937, .22)]
        # The right rear just completed a short step on the upper tread.
        self.crawl.order_index = self.crawl.order.index(2)
        self.crawl.leg = 2
        self.crawl.phase = "land"
        self.crawl.contact_since = 0.
        self.crawl.descent_transfer = self.crawl.late_transfer = True
        self.crawl.from_foot = self.crawl.anchors[2]
        self.crawl.target = Point(4.509, .658, .22)
        self.crawl.body = self.crawl.shift_to = Point(4.725, .831, .456)
        # Measured pose at 139.856 s in the second continuous trial.
        self.body = Point(4.72563, .805797, .43795)
        self.q = Quaternion(.00019537, -.02533877, .01972391, .99948431)
        self.feet = (Point(4.7740, .6206, .2200), Point(4.9419, .9259, .1200),
                     Point(4.5118, .6670, .2197), Point(4.6330, .9152, .2198))
        self.loads = (24., 41., 15.55, 32.)

    def command(self, now):
        angles = self.crawl.update(now, self.body, self.feet, True, self.loads, self.q)
        return [self.body + self.q.rotate(p) for p in feet_from_joints(angles)]

    def test_three_supports_keep_their_reference_on_the_first_rebased_tick(self):
        landed = self.command(.100)
        self.assertEqual(self.crawl.status, "idle")
        shifted = self.command(.125)
        self.assertEqual(self.crawl.status, "shift:FR")
        for leg in (0, 1, 3):
            difference = shifted[leg] - landed[leg]
            self.assertLess(math.hypot(difference.x, difference.y, difference.z), .001)
        previous = shifted[0]
        for tick in range(1, 10):
            current = self.command(.125 + tick * .025)[0]
            delta = current - previous
            self.assertLess(math.hypot(delta.x, delta.y, delta.z), .007)
            previous = current
        self.assertGreater(previous.y - landed[0].y, .015)

    def test_new_landing_receives_its_stance_reference_immediately(self):
        landed = self.command(.100)
        shifted = self.command(.125)
        self.assertGreater(shifted[2].x - landed[2].x, .010)
