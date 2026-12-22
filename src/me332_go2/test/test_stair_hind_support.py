import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain, leg_points


class HindDescentSupportTest(unittest.TestCase):
    def setUp(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.1, .2, .3, .2, .1, 0.))
        self.crawl = Crawl(terrain, .8, late_lateral_feedback=False)
        self.crawl.anchors = [Point(5.064, .661, .120), Point(5.071, .942, .120),
                              Point(4.673, .662, .220), Point(4.720, .942, .220)]
        self.crawl.order_index = self.crawl.order.index(3)

    def test_short_front_supports_are_advanced_before_the_rear_descends(self):
        # Front supports at the start of the failed left-rear transfer.
        body = Point(4.801744, .823407, .403749)
        feet = (Point(5.066173, .665492, .119639), Point(5.071773, .946483, .119927),
                Point(4.673064, .655882, .219443), Point(4.714889, .942327, .219999))
        q = Quaternion(.005677, .002786, .002649, .999976)
        self.crawl.body = body
        self.crawl.update(0., body, feet, True, (89.591, 59.129, 34.360, 31.788), q)
        self.assertEqual(self.crawl.status, 'shift:FL')
        self.assertGreater(self.crawl.target.x, feet[1].x + .045)
        self.assertTrue(self.crawl.terrain.same_tread(self.crawl.target.x, feet[1].x))

    def transfer(self, vx, elapsed):
        crawl = self.crawl
        crawl.leg = 3
        crawl.phase = 'shift'
        crawl.descent_transfer = crawl.late_transfer = True
        crawl.hind_drop_lip = 4.81
        crawl.target = Point(4.985, .942, .120)
        crawl.from_foot = crawl.anchors[3]
        crawl.shift_from = Point(4.802, .822, .408)
        crawl.shift_to = crawl.body = Point(5.016, .760, .427)
        crawl.transfer_duration = 1.29
        crawl.shift_progress = elapsed
        crawl.phase_start = 0.
        crawl.last_update = elapsed - .025
        crawl.support_since = elapsed - .20
        # At 150.144 s the body was inside the triangle, with ~15 mm remaining.
        body = Point(5.059551, .752608, .414869)
        feet = (Point(5.083928, .660934, .119877), Point(5.090638, .942336, .119876),
                Point(4.709957, .651786, .219845), Point(4.757411, .933386, .219910))
        q = Quaternion(.008050, .015364, .005444, .999835)
        return crawl.update(elapsed, body, feet, True, (88.552, 47.988, 11.569, 6.347), q,
                            measured_velocity=Point(vx, 0., 0.))

    def test_outward_motion_keeps_rear_loaded_through_release(self):
        self.transfer(.16, 1.40)
        self.assertEqual(self.crawl.status, 'shift:RL')
        self.assertIsNone(self.crawl.support_since)
        self.transfer(0., 1.40)
        self.assertEqual(self.crawl.status, 'swing:RL')

    def test_brakes_on_four_contacts_before_reaching_the_release_gate(self):
        stopped = self.transfer(0., 1.1)
        braking = self.transfer(.16, 1.1)
        # With the foot planted, a farther-forward toe command brakes body advance.
        foot_x = lambda angles: leg_points(0, angles[:3])[1].x
        self.assertGreater(foot_x(braking), foot_x(stopped) + .015)
