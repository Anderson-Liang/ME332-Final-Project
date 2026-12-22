import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain, feet_from_joints, inverse_leg


class RearDescentPreparationTest(unittest.TestCase):
    def setUp(self):
        self.terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53),
                               (.10, .20, .30, .20, .10, 0.))
        self.crawl = Crawl(self.terrain, lane_y=.8, late_lateral_feedback=False)
        self.crawl.anchors = [Point(4.916, .661, .120), Point(5.064, .939, .120),
                              Point(4.751, .659, .220), Point(4.746, .941, .220)]
        self.crawl.order_index = self.crawl.order.index(2)
        # Synchronized pose and forward kinematics from the focused RR failure.
        self.body = Point(4.799963, .768272, .421146)
        self.feet = (Point(4.924579, .659519, .119966), Point(5.066577, .939347, .119937),
                     Point(4.751607, .652128, .219790), Point(4.751422, .942352, .219999))
        self.attitude = Quaternion(-.0091454, -.0012163, .003186, .9999524)
        self.loads = (29.808, 54.922, 14.799, 15.197)
        self.crawl.body = self.body

    def test_prepares_same_side_front_then_replans_rear_from_reported_touchdown(self):
        crawl = self.crawl
        crawl.update(0., self.body, self.feet, True, self.loads, self.attitude)
        self.assertEqual(crawl.status, "shift:FR")
        self.assertTrue(self.terrain.same_tread(crawl.target.x, self.feet[0].x))
        self.assertGreater(crawl.target.x, self.feet[0].x + .045)
        for tick in range(1, 90):
            crawl.update(tick * .025, crawl.shift_to, self.feet, True, self.loads, self.attitude)
            if crawl.status == "land:FR":
                break
        self.assertEqual(crawl.status, "land:FR")

        # A small forward landing error must become the measured anchor of the retry.
        landed = crawl.target + Point(.004, 0., 0.)
        feet = (landed, *self.feet[1:])
        for tick in range(tick + 1, tick + 15):
            crawl.update(tick * .025, crawl.shift_to, feet, True, self.loads, self.attitude)
            if crawl.status == "shift:RR":
                break
        self.assertEqual(crawl.status, "shift:RR")
        self.assertEqual(crawl.anchors[0], landed)
        self.assertEqual(crawl.anchors[3].x, feet[3].x)
        self.assertTrue(self.terrain.same_tread(crawl.target.x, landed.x))

    def test_does_not_prepare_with_an_unloaded_support(self):
        self.crawl.update(0., self.body, self.feet, True, (29.808, 54.922, 14.799, 1.), self.attitude)
        self.assertEqual(self.crawl.status, "blocked:reach:RR")

    def test_missing_force_measurement_cannot_authorize_a_preparatory_step(self):
        self.crawl.update(0., self.body, self.feet, True, (29.808, 54.922, 14.799, float("nan")), self.attitude)
        self.assertEqual(self.crawl.status, "blocked:reach:RR")

    def test_stops_if_the_verified_front_contact_still_leaves_no_rear_plan(self):
        crawl = self.crawl
        crawl.update(0., self.body, self.feet, True, self.loads, self.attitude)
        self.assertEqual(crawl.status, "shift:FR")
        crawl.phase = "land"
        feet = (self.feet[0] + Point(.020, 0., 0.), *self.feet[1:])
        for now in (1.80, 1.90, 1.95, 2.00):
            crawl.update(now, crawl.shift_to, feet, True, self.loads, self.attitude)
        self.assertEqual(crawl.status, "blocked:reach:RR")


class RearDescentApproachTest(unittest.TestCase):
    def setUp(self):
        self.terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.))
        self.crawl = Crawl(self.terrain, lane_y=.8, late_lateral_feedback=False)
        self.crawl.anchors = [Point(4.911, .661, .120), Point(4.916, .937, .120),
                              Point(4.499, .659, .220), Point(4.612, .936, .220)]
        self.crawl.order_index = self.crawl.order.index(3)
        self.body = Point(4.724856, .787311, .417053)
        self.feet = (Point(4.919525, .648971, .119927), Point(4.935713, .922164, .119995),
                     Point(4.512450, .645120, .219891), Point(4.627294, .921331, .219031))
        self.attitude = Quaternion(-.006904, -.010221, -.003994, .999916)
        self.loads = (39.01, 41.73, 39.92, 35.71)
        self.crawl.body = self.body

    def test_upper_rear_target_leaves_room_for_the_recorded_forward_slip(self):
        crawl = self.crawl
        crawl.update(0., self.body, self.feet, True, self.loads, self.attitude)
        self.assertEqual(crawl.status, "shift:RL")
        self.assertGreater(crawl.target.x - self.feet[3].x, .045)
        self.assertTrue(self.terrain.safe_landing(crawl.target.x + .040, self.feet[3].x))
        self.assertGreater(crawl.target.x + crawl.stride, 4.81)

    def test_settling_does_not_command_a_loaded_rear_toe_toward_the_lip(self):
        crawl = self.crawl
        body = Point(4.765426, .817449, .418961)
        attitude = Quaternion(.000676, .004379, -.057182, .998354)
        feet = (Point(4.917929, .677203, .119986), Point(4.939879, .973662, .119957),
                Point(4.502001, .748441, .219614), Point(4.791563, .987194, .218025))
        crawl.phase, crawl.leg = "settling", 3
        crawl.late_transfer = crawl.descent_transfer = True
        crawl.anchors[3] = Point(4.761, .949, .220)
        crawl.settle_from = crawl.body = Point(4.753, .764, .427)
        crawl.settle_to = Point(4.706, .8015, .427)
        crawl.settle_lift = None
        crawl.last_update = .150
        crawl.last_angles = tuple(angle for leg, foot in enumerate(feet)
                                  for angle in inverse_leg(leg, attitude.inverse().rotate(foot - body)))
        angles = crawl.update(.175, body, feet, True, (39.92, 47.65, 55.84, 19.21), attitude)
        commanded = body + attitude.rotate(feet_from_joints(angles)[3])
        self.assertLess(commanded.x, feet[3].x)
        self.assertGreaterEqual(commanded.z, .219)
        self.assertEqual(crawl.status, "settling")
