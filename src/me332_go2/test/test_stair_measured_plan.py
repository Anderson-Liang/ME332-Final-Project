"""Offline final-descent regressions from stopped Gazebo trials; no physics integration."""
import math
import unittest

from me332_go2.relief import path_improves, safe_relief
from me332_go2.measured_plan import next_step, stance_clear, support_margin, swing_clear
from me332_go2.stairs import (Crawl, FOOT_RADIUS, Point, Quaternion, Terrain, TOUCHDOWN_EDGE_CLEARANCE,
                            descending_lip_clearance, interpolate, inverse_leg, leg_points)


# Each row contains a measured body pose, world foot centers, actual loads and the last accepted
# anchors. Both right-front and left-front transfer stalls involved a hind anchor displaced >75 mm.
CASES = {
    'diagonal-floor-1@180.336': (
        1, (5.38554,.81620,.34496), (-.00644,.00210,-.03816,.99925),
        ((5.67485,.68421,.020), (5.45058,.98684,.120), (5.11849,.72096,.120), (5.31415,.93895,.120)),
        (46.83,43.44,46.78,24.70),
        ((5.632,.685,.020), (5.393,.940,.120), (5.066,.660,.120), (5.314,.939,.120))),
    'contact-confirmed-settled-1@182.580': (
        0, (5.45615,.84117,.33706), (-.03066,-.03019,.00842,.99904),
        ((5.38008,.65488,.120), (5.63874,.92177,.020), (5.30890,.65856,.120), (5.37803,.93775,.120)),
        (23.35,74.65,44.03,14.03),
        ((5.384,.659,.120), (5.620,.915,.020), (5.298,.660,.120), (5.296,.940,.120))),
    'floor-verified-settled-2@197.268': (
        2, (5.72025,.78211,.31830), (.00758,.01006,-.03746,.99922),
        ((5.78704,.69455,.020), (5.80240,1.00117,.020), (5.44244,.74289,.120), (5.77514,.91404,.020)),
        (64.93,17.42,31.41,55.03),
        ((5.793,.661,.020), (5.779,.941,.020), (5.440,.659,.120), (5.440,.941,.120))),
}


def fixture(row):
    preferred, xyz, attitude, contacts, forces, nominal = row
    terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.))
    crawl = Crawl(terrain, .8, late_lateral_feedback=False)
    crawl.anchors = [Point(*p) for p in nominal]
    crawl.body = Point(*xyz)
    crawl.order_index = crawl.order.index(preferred)
    return crawl, crawl.body, [Point(*p) for p in contacts], Quaternion(*attitude), forces, preferred


class MeasuredPlanTest(unittest.TestCase):
    def release_body(self, crawl, body, feet, attitude, loads):
        if stance_clear(crawl, body, feet, attitude):
            return body
        goal = safe_relief(crawl, body, feet, attitude, loads)
        self.assertIsNotNone(goal)
        self.assertTrue(stance_clear(crawl, goal, feet, attitude))
        return goal

    def test_small_loaded_calf_deficit_is_relieved_before_swing(self):
        c,b,f,q,loads,leg=fixture(CASES['diagonal-floor-1@180.336'])
        self.assertIsNone(next_step(c,b,f,q,loads,leg))
        self.assertFalse(stance_clear(c,b,f,q))
        self.assertGreater(support_margin(b,f),.10)
        self.assertLess(descending_lip_clearance(0,b,f[0],5.532,.102,q),-.010)
        goal=safe_relief(c,b,f,q,loads)
        self.assertIsNotNone(goal)
        self.assertEqual((b.x,b.y),(goal.x,goal.y))
        self.assertGreater(goal.z,b.z)
        self.assertLessEqual(goal.z-b.z,.035001)
        self.assertTrue(path_improves(c,b,goal,f,q))
        self.assertTrue(path_improves(c,b,interpolate(b,goal,.001),f,q))
        self.assertFalse(path_improves(c,goal,b,f,q))
        gaps=[]
        for j in range(33):
            pose=interpolate(b,goal,j/32)
            gaps.append(descending_lip_clearance(0,pose,f[0],5.532,.102,q))
            for i,toe in enumerate(f):
                local=q.inverse().rotate(toe-pose)
                achieved=leg_points(i,inverse_leg(i,local))[1]
                self.assertLessEqual(math.dist(tuple(vars(achieved).values()),tuple(vars(local).values())),.008)
        self.assertTrue(all(after >= before-1e-7 for before,after in zip(gaps,gaps[1:])))
        self.assertGreaterEqual(gaps[-1],.005)
        self.assertIsNone(safe_relief(c,b,f,q,(loads[0],.3,*loads[2:])))
        self.assertIsNone(safe_relief(c,b-Point(0.,0.,.045),f,q,loads))
        self.assertIsNone(safe_relief(c,goal,f,q,loads))
        # This posture has a similar calf deficit and a reachable clear lift,
        # but the trunk is only 24 mm inside the actual four-foot boundary.
        edge_body=b+Point(0.,-.090,.010)
        self.assertLess(support_margin(edge_body,f),.040)
        self.assertTrue(stance_clear(c,edge_body+Point(0.,0.,.020),f,q))
        self.assertIsNone(safe_relief(c,edge_body,f,q,loads))

    def check_step(self, crawl, body, feet, attitude, loads, preferred):
        result = next_step(crawl, body, feet, attitude, loads, preferred)
        self.assertIsNotNone(result, f'No valid plan from body {body} and feet {feet}')
        leg, target, pose = result
        self.assertIn(leg, range(4))
        support = [f for index, f in enumerate(feet) if index != leg]
        self.assertGreater(support_margin(pose, support), 0.)
        self.assertTrue(crawl.prep_support_clear(pose, support, forward_bias=0., margin=0.))
        self.assertTrue(stance_clear(crawl, pose, feet, attitude))
        self.assertTrue(swing_clear(crawl, leg, feet[leg], target, pose, attitude))
        self.assertTrue(crawl.terrain.safe_landing(target.x, target.x))
        self.assertAlmostEqual(target.z, crawl.terrain.height(target.x) + FOOT_RADIUS, places=3)
        return leg, target, pose

    def test_stopped_measurements_admit_a_safe_progressing_step(self):
        for name, sample in CASES.items():
            with self.subTest(name=name):
                crawl, body, feet, q, loads, preferred = fixture(sample)
                body = self.release_body(crawl, body, feet, q, loads)
                leg, target, _ = self.check_step(crawl, body, feet, q, loads, preferred)
                self.assertGreater(target.x, feet[leg].x + .001)

    def test_unavailable_tripod_cannot_start_a_step(self):
        for name, sample in CASES.items():
            with self.subTest(name=name):
                crawl, body, feet, q, _, leg = fixture(sample)
                for loads in ((40., 0., 0., 40.), (float('nan'), 30., 0., 30.)):
                    self.assertIsNone(next_step(crawl, body, feet, q, loads, leg))

    def test_successive_ideal_touchdowns_reach_the_far_floor(self):
        # Every resolved step represents an ideal measured touchdown. The Gazebo
        # mission separately checks force, drift, trunk settling and the six surfaces.
        for name, sample in CASES.items():
            with self.subTest(name=name):
                crawl, body, feet, q, loads, preferred = fixture(sample)
                limit = crawl.terrain.edges[-1] + TOUCHDOWN_EDGE_CLEARANCE
                steps = []
                for _ in range(24):
                    if all(f.x >= limit and abs(f.z - FOOT_RADIUS) < .01 for f in feet):
                        break
                    body = self.release_body(crawl, body, feet, q, loads)
                    leg, target, body = self.check_step(crawl, body, feet, q, loads, preferred)
                    steps.append(leg)
                    feet[leg] = target
                    crawl.anchors = list(feet)
                    crawl.body = body
                    crawl.order_index = (crawl.order.index(leg) + 1) % 4
                    preferred = crawl.order[crawl.order_index]
                self.assertTrue(all(f.x >= limit and abs(f.z - FOOT_RADIUS) < .01 for f in feet),
                                f'Unfinished footprint {feet} after selected legs {steps}')


if __name__ == '__main__':
    unittest.main()
