import math
import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain


class FinalRearContactTest(unittest.TestCase):
    # Default flat start, settled run 2. Ankle and trunk measurements at
    # 194.004 s before lift and 197.268 s with the rear-left foot loaded.
    release = (Point(5.72656, .76209, .30937), Quaternion(.007209, -.002219, -.014759, .999863),
               (Point(5.7878, .6827, .0193), Point(5.8013, .9897, .0196),
                Point(5.4466, .7135, .1197), Point(5.4671, .9822, .1193)),
               (111.34, 47.80, 23.11, 189.27))
    landing = (Point(5.72025, .78211, .31830), Quaternion(.007581, .010055, -.037458, .999219),
               (Point(5.78704, .69455, .020), Point(5.80240, 1.00117, .020),
                Point(5.44244, .74289, .120), Point(5.77514, .91404, .020)),
               (64.93, 17.42, 31.41, 55.03))

    def run_step(self, *, lost_load=False, crossed=False, excessive_motion=False, sliding=False, far_anchor=False):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.))
        c = Crawl(terrain, .80, late_lateral_feedback=False)
        c.anchors = [Point(5.793, .661, .020), Point(5.779, .941, .020),
                     Point(5.440, .659, .120), Point(5.440, .941, .120)]
        c.leg, c.phase, c.order_index = 3, 'shift', 1
        c.late_transfer = c.descent_transfer = True
        c.hind_drop_lip = 5.53
        c.target, c.from_foot = Point(5.705, .917, .020), c.anchors[3]
        c.shift_from = c.body = Point(5.537, .836, .308)
        c.shift_to = Point(5.707, .731, .325)
        c.transfer_duration = 1.22
        body, attitude, feet, forces = self.release
        for tick in range(100):
            c.update(tick*.025, body, feet, True, forces, attitude)
            if c.phase == 'swing':
                break
        self.assertEqual(c.status, 'swing:RL')
        self.assertAlmostEqual(c.target.x, 5.760)
        start = tick*.025
        for tick in range(1, 32):
            observed = list(feet)
            if tick == 12:
                if crossed:
                    observed[2] = Point(5.560, .714, .120)
                elif excessive_motion:
                    observed[2] += Point(0., .079, 0.)
                else:
                    # Mid-swing RR lateral excursion seen around 194.62 s.
                    observed[2] = Point(5.435, .766, .120)
            c.update(start+tick*.025, body, observed, True, forces, attitude)
        if crossed and c.phase.startswith('blocked:'):
            return c, c.last_angles, c.last_angles
        self.assertEqual(c.status, 'land:RL')
        body, attitude, feet, forces = self.landing
        feet = list(feet)
        if far_anchor:
            feet[2] += Point(0., .011, 0.)
        if lost_load:
            forces = (*forces[:2], .7, forces[3])
        velocity = Point(0., .09 if sliding else 0., 0.)
        for tick in range(32, 133):
            previous = c.last_angles
            current = c.update(start+tick*.025, body, feet, True, forces, attitude, measured_velocity=velocity)
            if c.phase == 'settling' or c.phase.startswith('blocked:'):
                break
        return c, previous, current

    def test_confirmed_floor_contact_preserves_joint_command_through_reanchoring(self):
        crawl, before, after = self.run_step()
        self.assertEqual(crawl.status, 'settling')
        self.assertEqual(after, before)
        for foot, anchor in zip(self.landing[2], crawl.anchors):
            self.assertLess(math.hypot(foot.x-anchor.x, foot.y-anchor.y), .001)
        self.assertEqual(crawl.last_touchdown.leg, 3)

    def test_refuse_unloaded_crossing_sliding_and_overlimit_support(self):
        for condition in ('lost_load', 'crossed', 'sliding', 'excessive_motion', 'far_anchor'):
            with self.subTest(condition=condition):
                crawl, _, _ = self.run_step(**{condition: True})
                self.assertIn(crawl.status, ('blocked:touchdown:RL', 'blocked:support_tread:RR'))
                self.assertEqual(crawl.anchors[2], Point(5.440,.659,.120))


if __name__ == '__main__':
    unittest.main()
