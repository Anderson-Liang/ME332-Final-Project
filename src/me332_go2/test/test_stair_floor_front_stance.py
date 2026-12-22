import unittest

from me332_go2.stairs import Crawl, Point, Quaternion, Terrain


class FloorFrontStanceTest(unittest.TestCase):
    # Flat-start trial at 182.376 and 183.192 s while the second front foot
    # waited above the far floor. The rear-left toe had advanced 82 mm.
    samples = (
        (Point(5.455949, .841234, .337086), Quaternion(-.030674, -.030215, .008742, .999034),
         (Point(5.380076, .654882, .119999), Point(5.638729, .921786, .019998),
          Point(5.308895, .658557, .119999), Point(5.377753, .937753, .119999)),
         (24.63, 73.76, 42.10, 14.56)),
        (Point(5.456364, .841118, .337040), Quaternion(-.030636, -.030193, .008176, .999041),
         (Point(5.380093, .654882, .120000), Point(5.638758, .921767, .019999),
          Point(5.308908, .658556, .119999), Point(5.378334, .937753, .120000)),
         (24.06, 74.00, 42.59, 14.52)),
    )

    def run_stalled_transfer(self, condition=None):
        terrain = Terrain((1.8, 2.52, 3.24, 4.09, 4.81, 5.53), (.1, .2, .3, .2, .1, 0.))
        crawl = Crawl(terrain, .8, late_lateral_feedback=False)
        crawl.leg, crawl.phase = 0, 'shift'
        crawl.anchors = [Point(5.384, .659, .120), Point(5.620, .915, .020),
                         Point(5.298, .660, .120), Point(5.296, .940, .120)]
        crawl.body = Point(5.472, .824, .353)
        crawl.shift_from = Point(5.438, .785, .338)
        crawl.shift_to = Point(5.479, .832, .356)
        crawl.from_foot = crawl.anchors[0]
        crawl.target = Point(5.610, .658, .020)
        crawl.descent_transfer = crawl.late_transfer = crawl.front_drop_verified = True
        crawl.front_drop_lip = 5.53
        crawl.transfer_duration, crawl.shift_progress = .85, .63
        crawl.last_update = 1.20
        for tick in range(75):
            body, attitude, feet, loads = self.samples[min(1, tick // 32)]
            velocity = Point(.002, .002, -.001)
            if condition == 'unloaded':
                loads = (*loads[:3], .2)
            elif condition == 'unloaded moving foot':
                loads = (.2, *loads[1:])
            elif condition == 'sliding':
                velocity = Point(.060, .009, 0.)
            elif condition == 'overtravel':
                feet = (*feet[:3], feet[3] + Point(.015, 0., 0.))
            elif condition == 'shin interference':
                body -= Point(0., 0., .040)
            elif condition == 'different tread':
                feet = (feet[0], Point(5.49, feet[1].y, .12), *feet[2:])
            previous = crawl.last_angles
            before = crawl.front_correction
            next_command = crawl.update(1.225+tick*.025, body, feet, True, loads, attitude,
                                        measured_velocity=velocity)
            if before is None and crawl.front_correction is not None:
                self.assertEqual(previous, next_command)
            if crawl.phase != 'shift':
                break
        return crawl

    def test_stable_measured_stance_releases_the_front_foot(self):
        c = self.run_stalled_transfer()
        self.assertEqual(c.status, 'swing:FR')
        self.assertEqual(c.target, Point(5.610, .658, .020))
        self.assertIsNotNone(c.front_correction)

    def test_unsafe_contacts_or_motion_do_not_release_the_front_foot(self):
        for condition in ('unloaded', 'unloaded moving foot', 'sliding', 'overtravel',
                          'shin interference', 'different tread'):
            with self.subTest(condition=condition):
                c = self.run_stalled_transfer(condition)
                self.assertTrue(c.phase.startswith('blocked:'))
                self.assertIsNone(c.front_correction)
