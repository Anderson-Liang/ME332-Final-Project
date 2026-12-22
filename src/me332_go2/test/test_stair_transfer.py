import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain


class FrontStairTransferTest(unittest.TestCase):
    attitude = Quaternion(0., 0., 0., 1.)
    loads = (24., 32., 35., 28.)
    body = Point(2.48, .8, .45)
    anchors = (Point(2.60, .658, .22), Point(2.56, .942, .22),
               Point(2.235, .658, .12), Point(2.27, .942, .12))

    def start_transfer(self, anchors, feet, body, loads):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.))
        crawl = Crawl(terrain, .8)
        crawl.anchors = list(anchors)
        crawl.body = body
        crawl.start_step(0., body, feet, self.attitude, loads)
        self.assertEqual(crawl.status, "shift:FR")
        return crawl

    def test_loaded_same_tread_transfer_keeps_more_forward_progress(self):
        shifted = self.start_transfer(self.anchors, self.anchors, self.body, self.loads)
        nominal = self.start_transfer(self.anchors, self.anchors, self.body, None)
        self.assertEqual(shifted.target, nominal.target)
        self.assertEqual((shifted.shift_to.y, shifted.shift_to.z), (nominal.shift_to.y, nominal.shift_to.z))
        self.assertGreater(shifted.shift_to.x - nominal.shift_to.x, .020)
        self.assertLessEqual(shifted.shift_to.x - nominal.shift_to.x, .03001)
        self.assertLessEqual(shifted.shift_to.x, self.body.x)
        self.assertTrue(shifted.prep_support_clear(shifted.shift_to, list(self.anchors[1:])))

    def test_measured_triangle_reduces_correction_when_full_shift_would_leave_it(self):
        anchors = (Point(2.70, .658, .22), self.anchors[1], self.anchors[2], Point(2.25, .942, .12))
        feet = (anchors[0], Point(2.558, .980, .22), Point(2.195, .658, .12), anchors[3])
        shifted = self.start_transfer(anchors, feet, self.body, self.loads)
        nominal = self.start_transfer(anchors, feet, self.body, None)
        self.assertFalse(shifted.prep_support_clear(nominal.shift_to + Point(.030, 0., 0.), list(feet[1:])))
        self.assertGreater(shifted.shift_to.x, nominal.shift_to.x)
        self.assertTrue(shifted.prep_support_clear(shifted.shift_to, list(feet[1:])))

    def test_unreliable_support_keeps_the_nominal_shift(self):
        nominal = self.start_transfer(self.anchors, self.anchors, self.body, None)
        for load in (.5, float('nan')):
            with self.subTest(load=load):
                loads = (24., load, 35., 28.)
                shifted = self.start_transfer(self.anchors, self.anchors, self.body, loads)
                self.assertEqual(shifted.shift_to, nominal.shift_to)

    def test_reachable_support_limits_correction_inside_the_triangle(self):
        feet = (Point(2.723, .631, .22), Point(2.945, .979, .22),
                Point(2.056, .678, .12), Point(2.331, .940, .12))
        body = Point(2.50, .85, .40)
        shifted = self.start_transfer(feet, feet, body, self.loads)
        nominal = self.start_transfer(feet, feet, body, None)
        smallest_shift = nominal.shift_to + Point(.0075, 0., 0.)
        self.assertTrue(shifted.prep_support_clear(smallest_shift, list(feet[1:])))
        self.assertFalse(shifted.anchors_reachable(smallest_shift, 0., .012, include_moving=True))
        self.assertEqual(shifted.shift_to, nominal.shift_to)

    def test_same_tread_step_near_downhill_edge_uses_normal_transfer(self):
        feet = (Point(3.82, .658, .32), Point(3.80, .942, .32),
                Point(3.55, .658, .32), Point(3.42, .942, .32))
        body = Point(3.68, .8, .60)
        shifted = self.start_transfer(feet, feet, body, self.loads)
        nominal = self.start_transfer(feet, feet, body, None)
        self.assertTrue(shifted.descent_transfer)
        self.assertEqual(shifted.shift_to, nominal.shift_to)
