import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from me332_go2.stairs import (
    Crawl, FOOT_RADIUS, Point, Quaternion, Terrain, clears_descending_lip, feet_from_joints,
    inverse_leg, stance_frame,
)


class StairGaitTest(unittest.TestCase):
    def test_lip_detection_uses_crossed_terrain_despite_measured_toe_compression(self):
        terrain = Terrain((4.81, 5.53), (.10, 0.))
        measured = Point(5.071, .94, .12037)
        self.assertIsNone(terrain.descending_lip(measured, Point(5.208, .94, .120)))
        self.assertEqual(terrain.descending_lip(measured, Point(5.64, .94, .020)), 5.53)
        self.assertIsNone(terrain.descending_lip(Point(5.71, .94, .02037), Point(5.84, .94, .020)))

    def test_last_front_transfer_finds_supported_pose_between_nominal_and_short_shift(self):
        # Simultaneous trunk, toes and loads from the final FL stop in combined-3.
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.634, .684, .020), Point(5.395, .942, .120),
                         Point(5.093, .659, .120), Point(5.318, .940, .120)]
        crawl.leg = 1
        crawl.order_index = crawl.order.index(1)
        body = crawl.body = Point(5.391119, .749022, .344243)
        feet = (Point(5.686723, .637174, .019999), Point(5.435404, .927314, .119999),
                Point(5.137426, .635371, .119999), Point(5.318485, .939354, .119999))
        orientation = Quaternion(-.003684, .007362, -.012104, .999893)
        loads = (42.81, 42.43, 49.25, 20.76)
        crawl.update(0., body, feet, True, loads, orientation)
        for tick in range(1, 80):
            # The ground-truth response of the trunk is covered by the Gazebo trial.
            crawl.update(tick * .025, crawl.body, feet, True, loads, orientation)
            if crawl.status == "swing:FL":
                break
        self.assertEqual(crawl.status, "swing:FL")
        support = [feet[0], feet[2], feet[3]]
        self.assertTrue(crawl.prep_support_clear(crawl.shift_to + Point(.025, 0., 0.), support))
        self.assertTrue(clears_descending_lip(1, crawl.shift_to - Point(.025, 0., .008),
                                              crawl.target, 5.53, .10, orientation))

    def test_trial25_guards_trailing_rear_before_edge_and_refuses_cross_riser_probe(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        anchors = (Point(4.909, .660, .120), Point(5.070, .940, .120),
                   Point(4.500, .661, .220), Point(4.754, .940, .220))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = list(anchors)
        crawl.leg = 2
        crawl.phase = "shift"
        crawl.late_transfer = crawl.descent_transfer = True
        crawl.shift_from = crawl.shift_to = crawl.body = Point(4.872, .835, .427)
        crawl.target = Point(4.655, .658, .220)
        crawl.transfer_duration = 1.07
        crawl.last_update = .8
        attitude = Quaternion(0., 0., 0., 1.)
        body = Point(4.932, .879, .421)
        on_tread = (*anchors[:3], Point(4.764, .977, .219))
        angles = crawl.update(.825, body, on_tread, True, (29., 31., 21., 45.), attitude)
        held = body + feet_from_joints(angles)[3]
        self.assertEqual(crawl.status, "shift:RR")
        self.assertLess(held.x, on_tread[3].x)
        self.assertGreaterEqual(held.x, anchors[3].x - .001)
        self.assertGreaterEqual(held.z, .220 - 1e-6)

        body = Point(4.946, .886, .420)
        across = (*anchors[:3], Point(4.847, .995, .206))
        crawl.support_preload[3] = .018
        crawl.rebalance_leg = 3
        angles = crawl.update(1.6, body, across, True, (29., 31., 21., 0.9), attitude)
        self.assertEqual(crawl.status, "blocked:support_tread:RL")
        self.assertEqual(crawl.support_preload[3], 0.0)
        frozen = body + feet_from_joints(angles)[3]
        self.assertAlmostEqual(frozen.x, across[3].x)
        self.assertAlmostEqual(frozen.z, across[3].z)
        self.assertEqual(crawl.update(1.625, body, across, True), angles)
    def test_red11_first_hind_drop_prepares_opposite_rear_once_then_retries(self):
        terrain = Terrain((3.24, 4.09, 4.81), (.30, .20, .10))
        anchors = (Point(4.345, .661, .220), Point(4.208, .940, .220),
                   Point(3.887, .664, .320), Point(4.037, .940, .320))
        feet = (Point(4.3709, .6776, .220), Point(4.2207, .9541, .220),
                Point(3.9090, .6756, .320), Point(4.0564, .9609, .320))
        measured = Point(4.0634, .8452, .5256)
        q = Quaternion(.011999258, .011530104, .011692807, .999767421)
        for genuine in (False, True):
            crawl = Crawl(terrain, lane_y=.8)
            crawl.anchors = list(anchors)
            crawl.body = Point(4.042, .836, .527)
            crawl.order_index = 1
            forces = (48.96, 30.09, 6.59, 78.04) if genuine else (48.96, 0.2, 6.59, 78.04)
            crawl.update(0.0, measured, feet, True, forces, q)
            if not genuine:
                self.assertEqual(crawl.status, "blocked:reach:RL")
                continue
            self.assertEqual(crawl.status, "shift:RR")
            self.assertEqual(crawl.target, Point(4.035, .658, .320))
            self.assertEqual(crawl.order_index, 1)
            prepared_goal = crawl.shift_to
            for tick in range(1, 88):
                crawl.update(tick * .025, prepared_goal, feet, True, forces, q)
                if crawl.status == "swing:RR":
                    break
            self.assertEqual(crawl.status, "swing:RR")
            crawl.phase = "land"
            landed = (*feet[:2], crawl.target, feet[3])
            for now in (2.23, 2.33, 2.36):
                crawl.update(now, prepared_goal, landed, True, (33., 30., 18., 29.), q)
            self.assertEqual(crawl.status, "shift:RL")
            self.assertTrue(clears_descending_lip(3, crawl.shift_to, crawl.target, 4.09, .30, q))
            self.assertTrue(crawl.first_descent_prepared)
            crawl.phase = "idle"
            crawl.anchors[2] = anchors[2]
            crawl.update(2.4, measured, feet, True, forces, q)
            self.assertEqual(crawl.status, "blocked:reach:RL")
    def test_trial24_replans_from_measured_tread_contacts_once(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        stored = (Point(5.071, .660, .120), Point(5.072, .942, .120),
                  Point(4.497, .669, .220), Point(4.754, .942, .220))
        measured = (Point(5.0762, .5925, .1200), Point(5.0321, .8738, .1200),
                    Point(4.4972, .5373, .2200), Point(4.7225, .8364, .2200))
        body = Point(4.9018, .7533, .4206)
        nominal = Point(4.923, .836, .427)
        attitude = Quaternion(-.00387515, .00247792, .05119859, .99867790)
        goal = Point(4.652, .658, .220)
        forces = (40.56, 61.38, 24.82, 32.84)
        for label, feet, loads, candidate in (
            ("validated", measured, forces, goal),
            ("false contact height", (*measured[:3], Point(4.7225, .8364, .166)), forces, goal),
            ("moving foot unweighted", measured, (*forces[:2], .3, forces[3]), goal),
            ("unreachable swing", measured, forces, Point(4.35, 1.25, .220)),
        ):
            with self.subTest(label=label):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = list(stored)
                crawl.body = crawl.shift_from = crawl.shift_to = nominal
                crawl.leg = 2
                crawl.phase = "shift"
                crawl.transfer_duration = crawl.shift_progress = 1.02
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.target = candidate
                crawl.from_foot = stored[2]
                for tick in range(41, 97):
                    crawl.update(tick * .025, body, feet, True, loads, attitude)
                    if crawl.status == "swing:RR":
                        break
                self.assertEqual(crawl.target, candidate)
                if label == "validated":
                    self.assertEqual(crawl.status, "swing:RR")
                    self.assertEqual(crawl.anchors, list(measured))
                    self.assertEqual(crawl.from_foot, measured[2])
                    self.assertLess(abs(crawl.shift_to.y - body.y), .03)
                else:
                    self.assertEqual(crawl.status, "shift:RR")
                    self.assertEqual(crawl.anchors, list(stored))
                    self.assertEqual(crawl.shift_to, nominal)
    def test_grounded_rear_drop_handoff_uses_measured_contacts_from_red12_and_trial23(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        for name, anchors, body, planned, orientation, joints, loads in (
            ("Red12", (Point(5.068, .662, .120), Point(5.069, .940, .120),
                       Point(4.659, .661, .220), Point(4.755, .941, .220)),
             Point(5.092893, .781161, .403343), Point(5.015, .759, .427),
             Quaternion(.00283717, .03500644, -.00730758, .99935634),
             (.071095, 1.261311, -1.388544, .213041, 1.088534, -1.213953,
              .237687, 1.643214, -1.872951, .040876, .415415, -1.493128),
             (70.44, 74.14, 96.85, 11.72)),
            ("Trial23", (Point(5.057, .659, .120), Point(5.064, .940, .120),
                         Point(4.657, .662, .220), Point(4.755, .941, .220)),
             Point(5.077184, .776914, .407998), Point(5.007, .758, .427),
             Quaternion(.00597227, .04766634, .00610664, .99882679),
             (.066556, 1.239626, -1.39645, .206126, 1.056914, -1.228716,
              .27224, 1.61325, -1.912938, .068581, .240489, -1.332041),
             (86.20, 13.44, 95.95, 79.00)),
        ):
            with self.subTest(name=name):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = list(anchors)
                crawl.phase = "land"
                crawl.leg = 3
                crawl.order_index = 1
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.body = planned
                crawl.target = Point(4.985, .942, .120)
                feet = tuple(body + orientation.rotate(foot) for foot in feet_from_joints(joints))
                self.assertTrue(clears_descending_lip(3, body, feet[3], 4.81, .20, orientation))
                sent = crawl.update(.70, body, feet, True, loads, orientation)
                self.assertEqual(crawl.update(.78, body, feet, True, loads, orientation), sent)
                self.assertEqual(crawl.status, "settling")
                self.assertEqual(crawl.body, body)
                self.assertIsNone(crawl.settle_lift)
                for now in (.82, .98):
                    self.assertEqual(crawl.update(now, body, feet, True, loads, orientation,
                                                  measured_velocity=Point(.06, 0., 0.)), sent)
                    self.assertEqual(crawl.status, "settling")
                for now in (1., 1.15):
                    self.assertEqual(crawl.update(now, body, feet, True, (*loads[:2], .8, loads[3]),
                                                  orientation), sent)
                    self.assertEqual(crawl.status, "settling")
                for now in (1.175, 1.275, 1.325):
                    self.assertEqual(crawl.update(now, body, feet, False, loads, orientation), sent)
                self.assertEqual(crawl.status, "idle")
                self.assertEqual(crawl.update(1.35, body, feet, False, loads, orientation), sent)
                observed = [Point(foot.x, foot.y, terrain.height(foot.x) + FOOT_RADIUS) for foot in feet]
                for actual, expected in zip(crawl.anchors, observed):
                    self.assertAlmostEqual(actual.x, expected.x)
                    self.assertAlmostEqual(actual.y, expected.y)
                    self.assertAlmostEqual(actual.z, expected.z)

                self.assertEqual(crawl.update(1.375, body, feet, True, loads, orientation), sent)
                self.assertEqual(crawl.status, "shift:FL")
                self.assertEqual(crawl.shift_from, body)
                stressed = crawl.shift_to - Point(.010, 0.0, .008)
                self.assertTrue(clears_descending_lip(3, stressed, observed[3], 4.81, .20, orientation))
                self.assertTrue(crawl.anchors_reachable(crawl.shift_to, 0., .022, True))
                if name == "Trial23":
                    self.assertAlmostEqual(crawl.shift_to.x, 4.992, delta=.006)
                    self.assertAlmostEqual(crawl.shift_to.y, .762, delta=.006)
                    for tick in range(1, 60):
                        crawl.update(1.375 + tick * .025, crawl.body, feet, True, loads, orientation)
                        if crawl.status == "swing:FL":
                            break
                    self.assertEqual(crawl.status, "swing:FL")
                    self.assertIsNone(crawl.grounded_angles)
                else:
                    wrong_tread = (*feet[:3], Point(4.79, feet[3].y, feet[3].z))
                    self.assertEqual(crawl.update(1.45, body, wrong_tread, True, loads, orientation), sent)
                    self.assertEqual(crawl.status, "shift:FL")
                    self.assertEqual(crawl.update(5., body, wrong_tread, True, loads, orientation), sent)
                    self.assertEqual(crawl.status, "blocked:transfer:FL")
    def test_trial40_recenter_requests_a_measured_four_foot_recovery(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.0))
        # Native trajectory at 143.004 s and the four preceding touchdown records.
        body = Point(5.094960589804738, .775111671247774, .401568523702647)
        orientation = Quaternion(.004539627325311556, .03845399722599405,
                                 -.00873629259528563, .9992118689611227)
        joints = (.07054884550458672, 1.2716724450138748, -1.3854768248800147,
                  .20700228825286116, 1.0961068877936946, -1.2048990293125847,
                  .28134282407838153, 1.6353408310444075, -1.9129441703656173,
                  .06649044064663348, .4065845083681699, -1.4737880373349306)
        feet = tuple(body + orientation.rotate(foot) for foot in feet_from_joints(joints))
        loads = (76.16, 71.71, 95.86, 13.61)
        velocity = Point(.006, -.002, -.001)
        for case in ("measured recovery", "moving base", "attitude changing", "outside footprint",
                     "unloaded", "wrong tread", "no measured body motion"):
            with self.subTest(case=case):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = [Point(5.067, .659, .120), Point(5.065, .938, .120),
                                 Point(4.661, .664, .220), Point(4.754, .940, .220)]
                crawl.leg, crawl.order_index, crawl.phase = 3, 1, "land"
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.body = Point(5.014, .757, .427)
                crawl.target = Point(4.985, .942, .120)
                crawl.last_angles = joints
                measured = body + Point(.010, 0., 0.) if case == "outside footprint" else body
                speed = Point(.040, 0., 0.) if case == "moving base" else velocity
                forces = (*loads[:2], 0., loads[3]) if case == "unloaded" else loads
                contacts = (*feet[:2], Point(4.84, feet[2].y, .120), feet[3]) if case == "wrong tread" else feet
                crawl.update(.70, measured, contacts, True, forces, orientation,
                             measured_velocity=speed)
                drifted = Quaternion(0., 0., 0., 1.) if case == "attitude changing" else orientation
                crawl.update(.78, measured, contacts, True, forces, drifted,
                             measured_velocity=speed)
                recovery = crawl.rear_handoff
                if case not in ("measured recovery", "no measured body motion"):
                    self.assertIsNone(recovery)
                    continue

                self.assertEqual(crawl.status, "settling")
                self.assertAlmostEqual(recovery.goal.x, body.x - .025)
                self.assertGreater(recovery.goal.z, body.z)
                self.assertLessEqual(recovery.goal.z - body.z, .015)
                for now in (.85, .95, 1.05, 1.20):
                    crawl.update(now, body, feet, True, loads, orientation)
                    self.assertEqual(crawl.status, "settling")

                if case == "no measured body motion":
                    crawl.update(2.5, body, feet, True, loads, orientation)
                    self.assertEqual(crawl.status, "blocked:settling:RL")
                    continue

                for now in (1.30, 1.40, 1.46):
                    crawl.update(now, recovery.goal, feet, True, loads, orientation)
                self.assertEqual(crawl.status, "idle")
                self.assertIsNone(crawl.rear_handoff)
                crawl.update(1.49, recovery.goal, feet, True, loads, orientation)
                self.assertEqual(crawl.status, "shift:FL")

    def test_trial37_grounded_transfer_checks_actual_vertical_release_and_calf_clearance(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.0))
        body = Point(4.969956, .784744, .421085)
        orientation = Quaternion(-.0040186, -.0154120, -.0059783, .9998553)
        anchors = (Point(5.088455, .658736, .120), Point(5.101998, .988411, .120),
                   Point(4.713814, .694932, .220), Point(4.983350, .940772, .120))
        feet = (Point(5.082701, .659038, .119984), Point(5.099053, 1.016725, .119876),
                Point(4.713564, .713583, .219864), Point(5.006225, .950896, .125879))
        loads = (68., 53., 41., 95.)
        self.assertFalse(clears_descending_lip(3, body, feet[3], 4.81, .20, orientation))
        for label in ("native rise", "no observed rise", "wrong support tread"):
            with self.subTest(label=label):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = list(anchors)
                crawl.phase = "shift"
                crawl.leg = 1
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.body = crawl.shift_to = Point(4.973, .767, .437)
                crawl.shift_from = Point(5.087, .780, .405)
                crawl.transfer_duration, crawl.shift_progress = .93, .92
                crawl.target = Point(5.257, .942, .120)
                crawl.from_foot = feet[1]
                frame = orientation.inverse()
                held = tuple(angle for index, foot in enumerate(feet)
                             for angle in inverse_leg(index, frame.rotate(foot - body)))
                crawl.last_angles = crawl.grounded_angles = held
                actual = (*feet[:3], Point(4.795, .950896, .220)) if label == "wrong support tread" else feet
                for tick in range(54, 68):
                    crawl.update(tick * .025, body, actual, True, loads, orientation)
                    self.assertEqual(crawl.status, "shift:FL")
                if label == "wrong support tread":
                    self.assertEqual(crawl.anchors, list(anchors))
                    self.assertEqual(crawl.update(3., body, actual, True, loads, orientation), held)
                    self.assertEqual(crawl.status, "blocked:transfer:FL")
                    continue
                goal = crawl.shift_to
                self.assertEqual(goal, body + Point(0., 0., .012))
                self.assertEqual(crawl.target, Point(5.257, .942, .120))
                self.assertTrue(clears_descending_lip(3, goal, feet[3], 4.81, .20, orientation))
                if label == "no observed rise":
                    for tick in range(68, 147):
                        crawl.update(tick * .025, body, feet, True, loads, orientation)
                        if crawl.status.startswith("blocked:"):
                            break
                    self.assertEqual(crawl.status, "blocked:transfer:FL")
                    continue
                grounded = (*feet[:3], Point(feet[3].x, feet[3].y, .120))
                for tick in range(68, 118):
                    crawl.update(tick * .025, goal, grounded, True, loads, orientation)
                    if crawl.status == "swing:FL":
                        break
                self.assertEqual(crawl.status, "swing:FL")

    def test_grounded_release_refreshes_drifted_same_tread_contacts(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.071, .661, .120), Point(5.068, .940, .120),
                         Point(4.661, .664, .220), Point(4.985, .942, .120)]
        body = Point(4.965077, .785020, .433698)
        orientation = Quaternion(.021940, -.016301, -.111910, .993342)
        feet = (Point(5.080469, .656984, .120), Point(5.110847, 1.014035, .120),
                Point(4.717978, .716735, .220), Point(4.984819, .954212, .120))
        loads = (51.1, 48.4, 41.1, 23.6)
        crawl.phase, crawl.leg = "shift", 1
        crawl.target = Point(5.258, .942, .120)
        crawl.shift_to = Point(4.968, .784, .440)
        crawl.transfer_duration, crawl.shift_progress = .93, .70
        self.assertIsNone(crawl.loaded_support(feet, loads, include_moving=True))
        for now in (1.30, 1.40):
            crawl.consider_grounded_release(now, body, feet, orientation, loads, 0., Point(0., 0., 0.))
        self.assertIsNotNone(crawl.grounded_release)
        self.assertEqual(crawl.anchors, list(feet))
        self.assertEqual(crawl.shift_to, body + Point(0., 0., .012))
        self.assertTrue(clears_descending_lip(3, crawl.shift_to, feet[3], 4.81, .20, orientation))

    def test_trial34_and_red16_plan_more_lip_room_on_first_elevated_tread(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.0))
        for name, anchors, body, orientation, feet, edge_foot in (
            ("Trial34", (Point(2.573, .660, .220), Point(2.364, .940, .120),
                         Point(2.043, .662, .120), Point(2.229, .938, .120)),
             Point(2.401800, .767383, .443187), Quaternion(-.005334, .010469, .021002, .999710),
             (Point(2.67866, .66831, .21963), Point(2.42249, .94285, .11976),
              Point(2.15034, .64879, .11969), Point(2.09776, .93735, .17053)),
             Point(2.49612, .93428, .120)),
            ("Red16", (Point(2.572, .660, .220), Point(2.364, .941, .120),
                       Point(2.064, .659, .120), Point(2.226, .937, .120)),
             Point(2.387642, .763117, .446939), Quaternion(-.000639, .009773, .005986, .999934),
             (Point(2.65339, .66413, .21915), Point(2.42165, .93925, .11980),
              Point(2.13096, .64981, .11946), Point(2.10949, .93479, .15233)),
             Point(2.49987, .93654, .120)),
        ):
            with self.subTest(name=name):
                crawl = Crawl(terrain, lane_y=.8)
                crawl.anchors = list(anchors)
                crawl.body = body
                crawl.order_index = 2
                original = terrain.foothold(anchors[1], crawl.stride, .942)
                self.assertEqual(original.x, 2.465)
                self.assertTrue(terrain.same_tread(original.x, anchors[1].x))
                self.assertFalse(terrain.safe_landing(edge_foot.x, original.x))
                crawl.start_step(0., body, feet, orientation)
                self.assertEqual(crawl.status, "shift:FL")
                self.assertAlmostEqual(crawl.target.x, 2.445)
                self.assertGreater(crawl.target.x - anchors[1].x, .045)
                self.assertGreater(crawl.target.x, feet[1].x)
                probe = crawl.target - Point(0., 0., .018)
                for pose in (body, crawl.shift_to):
                    local = orientation.inverse().rotate(probe - pose)
                    realized = feet_from_joints(inverse_leg(1, local) * 4)[1]
                    self.assertLess(math.hypot(*(vars(realized - local).values())), .008)
                    self.assertTrue(crawl.prep_swing_reachable(1, feet[1], crawl.target, pose, orientation))
                self.assertFalse(terrain.safe_landing(edge_foot.x, crawl.target.x))
                landed = edge_foot - Point(original.x - crawl.target.x, 0., 0.)
                self.assertTrue(terrain.safe_landing(landed.x, crawl.target.x))
                self.assertGreater(terrain.foothold(landed, crawl.stride, .942).z, crawl.target.z)

                crawl.anchors[0] = Point(2.410, .660, .120)
                crawl.start_step(0., body, feet, orientation)
                self.assertEqual(crawl.target.x, original.x)

    def test_red19_floor_hind_brakes_until_true_support_and_rejects_collapsed_landing(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.0))
        anchors = (Point(5.791, .659, .020), Point(5.775, .942, .020),
                   Point(5.449, .660, .120), Point(5.450, .941, .120))
        feet = (Point(5.809211, .656855, .019839), Point(5.791762, .957009, .019961),
                Point(5.473309, .668966, .121999), Point(5.462342, .942120, .119859))
        attitude = Quaternion(.010742506, -.007358175, .008161820, .999881913)
        loads = (80.73, 44.65, 95.60, 42.50)
        goal = Point(5.705, .942, .020)
        nominal = Point(5.739, .758, .327)
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = list(anchors)
        crawl.leg = 3
        crawl.phase = "shift"
        crawl.descent_transfer = crawl.late_transfer = True
        crawl.hind_drop_lip = 5.53
        crawl.target, crawl.from_foot = goal, feet[3]
        crawl.body = crawl.shift_to = nominal
        crawl.shift_from = Point(5.540, .823, .308)
        crawl.transfer_duration, crawl.shift_progress = 1.25, 1.23
        crawl.reserve_floor_hind_height(feet, attitude)
        self.assertGreater(crawl.shift_to.z, nominal.z)
        self.assertLessEqual(crawl.shift_to.z - nominal.z, .012001)
        fast = Point(5.739452, .759619, .316988)
        velocity = Point(.214, -.049, .014)
        self.assertTrue(crawl.prep_support_clear(fast, list(feet[:3])))
        for tick in range(47, 57):
            angles = crawl.update(tick * .025, fast, feet, True, loads, attitude, measured_velocity=velocity)
            self.assertEqual(crawl.status, "shift:RL")
            self.assertEqual(crawl.shift_progress, 1.23)
        virtual, yaw = stance_frame(crawl.body, fast, attitude.yaw(), 0., 0., velocity.y,
                                    -.030, planned_lateral=True)
        frame = Quaternion(0., 0., -math.sin(yaw / 2), math.cos(yaw / 2))
        self.assertEqual(angles[:3], inverse_leg(0, frame.rotate(anchors[0] - virtual)))

        stable_body = Point(nominal.x, nominal.y, .335)
        for tick in range(57, 62):
            crawl.update(tick * .025, stable_body, feet, True, loads, attitude)
            self.assertEqual(crawl.status, "shift:RL")
        for tick in range(62, 74):
            crawl.update(tick * .025, stable_body, feet, True, loads, attitude)
            if crawl.status == "swing:RL":
                break
        self.assertEqual(crawl.status, "swing:RL")
        self.assertEqual(crawl.from_foot, feet[3])
        crawl.phase, crawl.phase_start = "land", 2.
        lower = (*feet[:3], Point(5.719, .939, .020))
        bad_body = Point(5.891, .772, .293)
        for now in (2.10, 2.20, 2.30):
            crawl.update(now, bad_body, lower, True, loads, attitude)
            self.assertEqual(crawl.status, "land:RL")
            self.assertIsNone(crawl.last_touchdown)
        for now in (2.40, 2.50):
            crawl.update(now, stable_body, lower, True, loads, attitude)
        self.assertIsNotNone(crawl.last_touchdown)
        self.assertEqual(crawl.last_touchdown.goal, goal)

    def test_last_front_recovers_support_before_completing_the_shift(self):
        terrain = Terrain((4.81, 5.53), (.10, 0.0))
        # Measured final-drop stance from the continuous run, with RL still
        # planted on its tread but 93 mm ahead of its last touchdown anchor.
        feet = (Point(5.674819, .626107, .019998), Point(5.473299, .932999, .119422),
                Point(5.189545, .679027, .119968), Point(5.392581, .942987, .119820))
        body = Point(5.514564, .768352, .345558)
        attitude = Quaternion(-.011531, .008670, -.043270, .998959)
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.636, .660, .020), Point(5.394, .939, .120),
                         Point(5.121, .658, .120), Point(5.300, .942, .120)]
        crawl.phase, crawl.leg = "shift", 1
        crawl.late_transfer = crawl.descent_transfer = crawl.front_drop_verified = True
        crawl.front_drop_lip = 5.53
        crawl.shift_from = Point(5.387, .803, .346)
        crawl.shift_to = crawl.body = Point(5.441, .774, .352)
        crawl.transfer_duration, crawl.shift_progress = .89, .50
        crawl.target, crawl.from_foot = Point(5.610, .942, .020), feet[1]
        self.assertEqual(crawl.status, "shift:FL")
        for tick in range(1, 48):
            angles = crawl.update(tick * .025, body, feet, True, (99., 16., 0.92, 34.), attitude)
            self.assertEqual(crawl.status, "shift:FL")
        self.assertGreater(crawl.support_preload[2], 0.)
        self.assertEqual(crawl.shift_progress, .50)
        probing_foot = body + attitude.rotate(feet_from_joints(angles)[2])
        self.assertAlmostEqual(probing_foot.x, feet[2].x)
        self.assertAlmostEqual(probing_foot.y, feet[2].y)
        self.assertAlmostEqual(probing_foot.z, crawl.anchors[2].z - crawl.support_preload[2])

        loads = (54., 52., 42., 24.)
        for tick in range(48, 85):
            crawl.update(tick * .025, body, feet, True, loads, attitude)
            self.assertEqual(crawl.status, "shift:FL")
            if crawl.front_correction is not None:
                break
        self.assertIsNotNone(crawl.front_correction)
        goal = crawl.shift_to
        for tick in range(tick + 1, tick + 35):
            crawl.update(tick * .025, goal, feet, True, loads, attitude)
            if crawl.support_since is not None:
                break
        self.assertIsNotNone(crawl.support_since)
        for tick in range(tick + 1, tick + 7):
            crawl.update(tick * .025, body, feet, True, loads, attitude,
                         measured_velocity=Point(.060, 0., 0.))
            self.assertEqual(crawl.status, "shift:FL")
        crawl.update((tick + 1) * .025, goal, feet, True, loads, attitude)
        self.assertEqual(crawl.status, "shift:FL")
        for tick in range(tick + 2, tick + 12):
            crawl.update(tick * .025, goal, feet, True, loads, attitude)
            if crawl.status == "swing:FL":
                break
        self.assertEqual(crawl.status, "swing:FL")

    def test_red18_last_front_can_begin_in_four_foot_hull_outside_swing_triangle(self):
        terrain = Terrain((1.80, 2.52, 3.24, 4.09, 4.81, 5.53), (.10, .20, .30, .20, .10, 0.0))
        anchors = (Point(5.642, .688, .020), Point(5.382, .940, .120),
                   Point(5.117, .660, .120), Point(5.308, .941, .120))
        feet = (Point(5.671519, .645303, .019995), Point(5.442614, .914853, .121954),
                Point(5.177321, .675197, .120043), Point(5.377327, .935775, .119894))
        native = Point(5.544982, .758564, .346881)
        attitude = Quaternion(-.019306439, .018107603, -.028660372, .999238690)
        loads = (88.01, 112.47, 101.23, 44.64)
        target = Point(5.610, .942, .020)
        for label, body, forces in (
            ("loaded inside four", native, loads),
            ("outside full footprint", native + Point(.040, 0., 0.), loads),
            ("fourth contact missing", native, (loads[0], .3, *loads[2:])),
        ):
            with self.subTest(label=label):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = list(anchors)
                crawl.phase = "shift"
                crawl.leg = 1
                crawl.late_transfer = crawl.descent_transfer = crawl.front_drop_verified = True
                crawl.front_drop_lip = 5.53
                crawl.body = crawl.shift_to = Point(5.484, .771, .356)
                crawl.shift_from = Point(5.377, .798, .345)
                crawl.transfer_duration, crawl.shift_progress = .92, .95
                crawl.target, crawl.from_foot = target, feet[1]
                support = [feet[i] for i in (0, 2, 3)]
                self.assertFalse(crawl.prep_support_clear(body, support))
                self.assertEqual(crawl.prep_support_clear(body, [feet[i] for i in (0, 1, 3, 2)]),
                                 label != "outside full footprint")
                for tick in range(54, 84):
                    crawl.update(tick * .025, body, feet, True, forces, attitude)
                    self.assertEqual(crawl.status, "shift:FL")
                if label != "loaded inside four":
                    self.assertIsNone(crawl.front_correction)
                    self.assertEqual(crawl.anchors, list(anchors))
                    continue
                self.assertIsNotNone(crawl.front_correction)
                self.assertAlmostEqual(crawl.shift_to.x, native.x - .018)
                self.assertEqual(crawl.target, target)
                self.assertTrue(crawl.prep_support_clear(crawl.shift_to, support))
                for tick in range(84, 105):
                    crawl.update(tick * .025, crawl.shift_to, feet, True, loads, attitude)
                    if crawl.status == "swing:FL":
                        break
                self.assertEqual(crawl.status, "swing:FL")

    def test_red15_last_front_uses_once_measured_reanchor_and_needs_real_rearward_motion(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        anchors = (Point(5.640, .687, .020), Point(5.391, .941, .120),
                   Point(5.090, .659, .120), Point(5.307, .941, .120))
        feet = (Point(5.6735, .6400, .020), Point(5.4599, .9133, .1196),
                Point(5.1507, .6744, .1199), Point(5.3836, .9335, .120))
        body = Point(5.54659, .75301, .34614)
        orientation = Quaternion(-.017483, .015614, -.036315, .999065)
        loads = (111.2, 208.1, 23.9, 48.4)
        target = Point(5.610, .942, .020)
        for label in ("actual correction", "no actual motion", "missing load", "out of intake bounds"):
            with self.subTest(label=label):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = list(anchors)
                crawl.phase = "shift"
                crawl.leg = 1
                crawl.front_drop_lip = 5.53
                crawl.front_drop_verified = True
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.body = crawl.shift_to = Point(5.480, .770, .356)
                crawl.shift_from = Point(5.372, .795, .346)
                crawl.transfer_duration = .92
                crawl.shift_progress = .90
                crawl.target = target
                crawl.from_foot = feet[1]
                actual = (*feet[:3], Point(5.415, .9335, .120)) if label == "out of intake bounds" else feet
                forces = (*loads[:2], .4, loads[3]) if label == "missing load" else loads
                actual_support = [feet[index] for index in (0, 2, 3)]
                self.assertFalse(crawl.prep_support_clear(body, actual_support))
                for tick in range(48, 59):
                    crawl.update(tick * .025, body, actual, True, forces, orientation)
                    self.assertEqual(crawl.status, "shift:FL")
                if label in ("missing load", "out of intake bounds"):
                    self.assertEqual(crawl.anchors, list(anchors))
                    continue

                goal = crawl.shift_to
                self.assertEqual(crawl.target, target)
                self.assertAlmostEqual(goal.x, body.x - .018, delta=.001)
                self.assertTrue(crawl.prep_support_clear(goal, actual_support))
                self.assertEqual(crawl.anchors, [Point(foot.x, foot.y, anchor.z)
                                                 for foot, anchor in zip(feet, anchors)])
                if label == "no actual motion":
                    for tick in range(59, 152):
                        crawl.update(tick * .025, body, feet, True, loads, orientation)
                        if crawl.status.startswith("blocked:"):
                            break
                    self.assertEqual(crawl.status, "blocked:transfer:FL")
                    continue
                for tick in range(59, 94):
                    crawl.update(tick * .025, goal, feet, True, loads, orientation)
                    if crawl.status == "swing:FL":
                        break
                self.assertEqual(crawl.status, "swing:FL")
                self.assertEqual(crawl.target, target)

    def test_red13_last_front_descent_brakes_before_release_and_rejects_fallen_touchdown(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        anchors = (Point(5.625, .660, .020), Point(5.450, .939, .120),
                   Point(5.285, .658, .120), Point(5.460, .938, .120))
        initial_feet = (Point(5.6284, .6437, .0193), Point(5.4729, .9448, .1195),
                        Point(5.2878, .6616, .1188), Point(5.4835, .9338, .1189))
        body = Point(5.450224, .797174, .340494)
        attitude = Quaternion(-.00197489, -.00992155, -.02957707, .99951131)
        loads = (52.5, 69., 42.4, 23.5)
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = list(anchors)
        crawl.order_index = 2
        crawl.body = Point(5.447, .797, .346)
        crawl.start_step(0., body, initial_feet, attitude, loads)
        nominal = crawl.shift_to
        self.assertAlmostEqual(nominal.x, 5.535, delta=.002)
        self.assertEqual(crawl.status, "shift:FL")
        wider_support = [initial_feet[0] + Point(.060, 0., 0.), *initial_feet[2:]]
        self.assertEqual(crawl.front_drop_goal(body, initial_feet, attitude, wider_support), nominal)
        crawl.update(0., body, initial_feet, True, loads, attitude)
        chosen = crawl.shift_to
        self.assertAlmostEqual(chosen.x, 5.485, delta=.004)
        self.assertEqual((chosen.y, chosen.z), (nominal.y, nominal.z))
        self.assertTrue(crawl.anchors_reachable(chosen, 0., .022, True))
        self.assertTrue(clears_descending_lip(1, chosen - Point(.025, 0., .008),
                                             crawl.target, 5.53, .10, attitude))
        for tick in range(1, 12):
            crawl.update(tick * .025, body, initial_feet, True, loads, attitude)
        progress = crawl.shift_progress
        slide_body = Point(5.500191, .778041, .341561)
        slide_attitude = Quaternion(-.01144992, -.00535171, -.03610682, .99926801)
        slide_feet = (Point(5.631, .6425, .020), Point(5.4768, .9426, .1195),
                      Point(5.2914, .6642, .1197), Point(5.4755, .9333, .1201))
        slide_loads = (57.1, 72., 29., 14.)
        velocity = Point(.181, -.074, .022)
        self.assertTrue(crawl.prep_support_clear(slide_body, [slide_feet[i] for i in (0, 2, 3)]))
        for now in (.30, .35, .40):
            angles = crawl.update(now, slide_body, slide_feet, True, slide_loads, slide_attitude,
                                  measured_velocity=velocity)
            self.assertEqual(crawl.shift_progress, progress)
            self.assertEqual(crawl.status, "shift:FL")
        virtual, yaw = stance_frame(crawl.body, slide_body, slide_attitude.yaw(), 0., 0., velocity.y,
                                    -.030, planned_lateral=True)
        world_to_stance = Quaternion(0., 0., -math.sin(yaw / 2), math.cos(yaw / 2))
        self.assertEqual(angles[:3], inverse_leg(0, world_to_stance.rotate(anchors[0] - virtual)))
        near_boundary = Point(5.535, .778, .342)
        self.assertTrue(crawl.prep_support_clear(near_boundary, [slide_feet[i] for i in (0, 2, 3)]))
        crawl.update(.425, near_boundary, slide_feet, True, slide_loads, slide_attitude,
                     measured_velocity=Point(.060, 0., 0.))
        self.assertEqual(crawl.shift_progress, progress)

        for tick in range(18, 67):
            crawl.update(tick * .025, chosen, initial_feet, True, loads, attitude)
            if crawl.status == "swing:FL":
                break
        self.assertEqual(crawl.status, "swing:FL")

        crawl.phase, crawl.phase_start = "land", 2.
        fallen = Point(5.843, .798, .117)
        floor_feet = (initial_feet[0], Point(5.654, .924, .012), *initial_feet[2:])
        for now in (2.20, 2.32, 2.44):
            crawl.update(now, fallen, floor_feet, True, (102., 136.6, 35., 90.), attitude)
            self.assertEqual(crawl.status, "land:FL")
            self.assertIsNone(crawl.last_touchdown)
        for now in (2.55, 2.66):
            crawl.update(now, chosen, floor_feet, True, (53., 23., 43., 45.), attitude)
        self.assertIsNotNone(crawl.last_touchdown)
        self.assertEqual(crawl.anchors[1].z, .020)

        # The same support geometry one tread higher uses the normal mixed-tread transfer.
        offset = Point(-.72, 0., .10)
        earlier = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        earlier.anchors = [foot + offset for foot in anchors]
        earlier.order_index = 2
        earlier.body = body + offset
        earlier.start_step(0., body + offset, [foot + offset for foot in initial_feet], attitude, loads)
        self.assertEqual(earlier.status, "shift:FL")
        self.assertAlmostEqual(earlier.target.z, .120)
        self.assertIsNone(earlier.front_drop_lip)

    def test_trial30_uses_stationary_support_to_retarget_rear_calfs_lip_clearance_once(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        anchors = (Point(5.238, .661, .120), Point(5.082, .939, .120),
                   Point(4.663, .666, .220), Point(4.756, .944, .220))
        feet = (Point(5.24142, .65051, .120), Point(5.09754, .92913, .120),
                Point(4.67028, .66225, .220), Point(4.77176, .94357, .220))
        body = Point(5.006547, .749067, .420877)
        attitude = Quaternion(.00499327, .00125120, -.01240370, .99990982)
        loads = (63.1, 43.3, 38.7, 13.8)
        original = Point(4.985, .942, .120)
        self.assertFalse(clears_descending_lip(3, body, original, 4.81, .20, attitude))
        for label, contacts, forces in (
            ("native", feet, loads),
            ("unloaded rear", feet, (*loads[:3], .3)),
            ("rear crossed early", (*feet[:3], Point(4.865, .944, .120)), loads),
        ):
            with self.subTest(label=label):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = list(anchors)
                crawl.leg = 3
                crawl.phase = "shift"
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.hind_drop_lip = 4.81
                crawl.target = original
                crawl.from_foot = anchors[3]
                crawl.shift_from = Point(4.928, .800, .420)
                crawl.shift_to = Point(4.999, .760, .427)
                crawl.body = crawl.shift_from
                crawl.transfer_duration = .85
                for tick in range(56):
                    crawl.update(tick * .025, body, contacts, True, forces, attitude)
                    if crawl.target != original:
                        break
                if label != "native":
                    self.assertEqual(crawl.status, "shift:RL")
                    self.assertEqual(crawl.target, original)
                    continue
                self.assertEqual(crawl.status, "shift:RL")
                self.assertEqual(crawl.target, Point(5.000, .942, .120))
                self.assertEqual(crawl.from_foot, feet[3])
                self.assertEqual(crawl.anchors, list(anchors))
                self.assertTrue(clears_descending_lip(3, body, crawl.target - Point(0., 0., .018),
                                                       4.813, .203, attitude))
                for later in range(tick + 1, tick + 8):
                    crawl.update(later * .025, body, contacts, True, (*forces[:3], .3), attitude)
                    self.assertEqual(crawl.status, "shift:RL")
                for later in range(tick + 8, tick + 16):
                    crawl.update(later * .025, body, contacts, True, forces, attitude)
                    if crawl.status == "swing:RL":
                        break
                self.assertEqual(crawl.status, "swing:RL")
                self.assertEqual(crawl.target, Point(5.000, .942, .120))

    def test_second_drop_rear_retargets_a_stalled_supported_pose(self):
        terrain = Terrain((4.09, 4.81, 5.53), (.20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.260, .661, .120), Point(5.084, .938, .120),
                         Point(4.654, .670, .220), Point(4.755, .942, .220)]
        feet = (Point(5.259561, .661948, .120), Point(5.090395, .965165, .120),
                Point(4.651993, .706296, .220), Point(4.762796, .971647, .220))
        body = Point(5.015102, .763686, .417793)
        attitude = Quaternion(.006370, .008170, -.020412, .999738)
        loads = (67.1, 31.9, 39.1, 17.5)
        target = Point(4.985, .942, .120)
        crawl.phase, crawl.leg = "shift", 3
        crawl.late_transfer = crawl.descent_transfer = True
        crawl.hind_drop_lip = 4.81
        crawl.target, crawl.from_foot = target, feet[3]
        crawl.shift_from = crawl.shift_to = crawl.body = Point(5.014, .747, .427)
        crawl.transfer_duration, crawl.shift_progress = .92, .92
        crawl.update(1.20, body, feet, True, loads, attitude)
        self.assertEqual(crawl.status, "shift:RL")
        self.assertGreater(crawl.target.x, target.x + .020)
        self.assertLessEqual(crawl.target.x, target.x + .045)
        self.assertTrue(crawl.hind_goal_and_probe_clear(body, crawl.target, attitude))
        self.assertTrue(crawl.hind_swing_clear(body, feet[3], crawl.target, attitude, reserve=.003))
        settled = (*feet[:3], feet[3] + Point(.001, .001, 0.))
        for tick in range(49, 60):
            crawl.update(tick * .025, body, settled, True, loads, attitude)
            if crawl.status == "swing:RL":
                break
        self.assertEqual(crawl.status, "swing:RL")
        self.assertEqual(crawl.from_foot, settled[3])

    def test_floor_rear_transfer_holds_the_swing_foot_back_from_the_lip(self):
        terrain = Terrain((4.81, 5.53), (.10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.981, .661, .020), Point(5.765, .938, .020),
                         Point(5.469, .661, .120), Point(5.475, .943, .120)]
        feet = (Point(5.994154, .606333, .019984), Point(5.821122, .906805, .019884),
                Point(5.478136, .656750, .119992), Point(5.522063, .935124, .119908))
        body = Point(5.749447, .713180, .326108)
        attitude = Quaternion(.028439, -.017711, -.045418, .998406)
        loads = (81.1, 26.6, 24.4, 38.3)
        crawl.phase, crawl.leg = "shift", 3
        crawl.late_transfer = crawl.descent_transfer = True
        crawl.hind_drop_lip = 5.53
        crawl.target, crawl.from_foot = Point(5.705, .942, .020), feet[3]
        crawl.shift_from = Point(5.655, .790, .317)
        crawl.shift_to = crawl.body = Point(5.740, .758, .339)
        crawl.transfer_duration, crawl.shift_progress = .85, .74
        self.assertIsNone(crawl.loaded_support(feet, loads, include_moving=True))
        crawl.update(1.50, body, feet, True, loads, attitude)
        angles = crawl.update(1.525, body, feet, True, loads, attitude)
        commanded = body + attitude.rotate(feet_from_joints(angles)[3])
        self.assertLessEqual(commanded.x, 5.495)
        self.assertGreaterEqual(commanded.z, .119)
        self.assertEqual(crawl.status, "shift:RL")
        self.assertEqual(crawl.shift_progress, .74)

    def test_floor_rear_replans_after_measured_clearance_changes(self):
        terrain = Terrain((4.81, 5.53), (.10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.anchors = [Point(5.794, .658, .020), Point(5.774, .942, .020),
                         Point(5.450, .658, .120), Point(5.457, .942, .120)]
        feet = (Point(5.806637, .658629, .019552), Point(5.789480, .957749, .020),
                Point(5.460373, .675470, .120071), Point(5.478676, .941051, .119962))
        body = Point(5.731491, .731137, .313602)
        attitude = Quaternion(.007964, .004179, .007295, .999933)
        loads = (51.555, 40.497, 95.253, 40.608)
        target = Point(5.705, .917, .020)
        crawl.phase, crawl.leg = "shift", 3
        crawl.late_transfer = crawl.descent_transfer = True
        crawl.hind_drop_lip = 5.53
        crawl.target, crawl.from_foot = target, feet[3]
        crawl.shift_from = crawl.shift_to = crawl.body = Point(5.708, .731, .325)
        crawl.transfer_duration, crawl.shift_progress = 1.18, 1.18
        self.assertFalse(crawl.hind_release_clear(body, feet[3], attitude))

        crawl.update(1.50, body - Point(0., 0., .025), feet, True, loads, attitude)
        self.assertEqual(crawl.target, target)
        self.assertEqual(crawl.status, "shift:RL")
        earlier_body = Point(5.720438, .720287, .313963)
        earlier_attitude = Quaternion(.016439, -.003983, .003398, .999851)
        earlier_feet = (Point(5.803545, .659231, .019991), Point(5.787763, .943165, .020),
                        Point(5.458690, .653491, .119997), Point(5.467718, .939104, .119995))
        crawl.update(1.525, earlier_body, earlier_feet, True, loads, earlier_attitude)
        self.assertEqual(crawl.status, "shift:RL")
        self.assertGreater(crawl.target.x, target.x + .020)
        first_target = crawl.target
        self.assertFalse(crawl.hind_swing_clear(body, feet[3], first_target, attitude, reserve=.003))

        crawl.update(1.55, body, feet, True, loads, attitude)
        self.assertEqual(crawl.status, "shift:RL")
        self.assertGreater(crawl.target.x, first_target.x)
        self.assertLessEqual(crawl.target.x, target.x + .045)
        self.assertTrue(crawl.hind_goal_and_probe_clear(body, crawl.target, attitude))
        self.assertTrue(crawl.hind_swing_clear(body, feet[3], crawl.target, attitude, reserve=.003))
        for tick in range(63, 76):
            crawl.update(tick * .025, body, feet, True, loads, attitude)
            if crawl.status == "swing:RL":
                break
        self.assertEqual(crawl.status, "swing:RL")

    def test_trial29_shortens_saturated_front_landing_once_and_verifies_new_contact(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        anchors = (Point(4.951, .714, .120), Point(4.759, .933, .220),
                   Point(4.499, .667, .220), Point(4.601, .940, .220))
        feet = (Point(5.05167, .66522, .14377), Point(4.76413, .94166, .220),
                Point(4.49994, .67635, .220), Point(4.61539, .95232, .220))
        measured = Point(4.623313, .841993, .437667)
        orientation = Quaternion(.01025468, -.00735707, -.02433773, .99962412)
        goal = Point(5.106, .658, .120)
        loads = (95.37, 75.40, 49.25, 26.68)
        for name, source, forces, velocity in (
            ("native", anchors[0], loads, Point(0., 0., 0.)),
            ("no new contact", anchors[0], loads, Point(0., 0., 0.)),
            ("missing support", anchors[0], (95.37, 75.40, .8, 26.68), Point(0., 0., 0.)),
            ("still moving", anchors[0], loads, Point(.06, 0., 0.)),
            ("across a riser", Point(4.755, .658, .220), loads, Point(0., 0., 0.)),
        ):
            with self.subTest(name=name):
                crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
                crawl.anchors = [source, *anchors[1:]]
                crawl.phase = "land"
                crawl.leg = 0
                crawl.descent_transfer = crawl.late_transfer = True
                crawl.body = Point(4.629, .838, .456)
                crawl.from_foot = source
                crawl.target = goal
                crawl.update(.8, measured, feet, True, forces, orientation, measured_velocity=velocity)
                if name not in ("native", "no new contact"):
                    self.assertEqual(crawl.status, "land:FR")
                    self.assertEqual(crawl.target, goal)
                    continue
                retry = crawl.target
                self.assertEqual(crawl.status, "swing:FR")
                self.assertEqual(crawl.from_foot, feet[0])
                self.assertGreaterEqual(retry.x - source.x, .030)
                self.assertLess(retry.x, 5.04)
                self.assertTrue(terrain.safe_landing(retry.x, goal.x))
                probe = orientation.inverse().rotate(retry - Point(0., 0., .018) - measured)
                realized = feet_from_joints(inverse_leg(0, probe) * 4)[0]
                self.assertLessEqual(math.hypot(*(vars(realized - probe).values())), .008)

                crawl.update(1.50, measured, feet, True, loads, orientation)
                self.assertEqual(crawl.status, "land:FR")
                for now in (1.6, 1.7, 1.8):
                    crawl.update(now, measured, feet, True, loads, orientation)
                    self.assertEqual(crawl.status, "land:FR")
                    self.assertEqual(crawl.target, retry)
                    self.assertEqual(crawl.anchors[0], source)
                if name == "no new contact":
                    crawl.update(2.9, measured, feet, True, loads, orientation)
                    self.assertEqual(crawl.status, "blocked:touchdown:FR")
                    self.assertEqual(crawl.anchors[0], source)
                    continue
                reached = (retry, *feet[1:])
                crawl.update(1.9, measured, reached, True, (.8, *loads[1:]), orientation)
                self.assertEqual(crawl.status, "land:FR")
                for now in (1.95, 2.05):
                    crawl.update(now, measured, reached, True, (35., *loads[1:]), orientation)
                self.assertEqual(crawl.status, "idle")
                self.assertEqual(crawl.anchors[0], retry)
                self.assertEqual(crawl.last_touchdown.goal, retry)

    def test_unloaded_support_leg_uses_measured_frame_until_touchdown(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        feet = (Point(5.101, .662, .120), Point(5.016, .942, .120),
                Point(4.634, .658, .220), Point(4.701, .942, .220))
        measured = Point(4.909, .908, .422)
        attitude = Quaternion(.025, -.017, -.044, math.sqrt(1 - .025**2 - .017**2 - .044**2))
        crawl.anchors = list(feet)
        crawl.body = crawl.shift_to = crawl.shift_from = Point(4.842, .864, .427)
        crawl.leg = 2
        crawl.phase = "shift"
        crawl.descent_transfer = True
        crawl.transfer_duration = .64
        crawl.support_preload[3] = .018
        crawl.from_foot = feet[2]
        crawl.target = Point(4.755, .658, .220)

        for now, phase, forces in (
            (.70, "shift", (35.5, 60.1, 13.98, .588)),
            (.85, "swing", (35.5, 60.1, .1, 20.0)),
            (1.0, "land", (35.5, 60.1, .1, 20.0)),
        ):
            crawl.phase = phase
            crawl.phase_start = .70 if phase != "shift" else 0.0
            angles = crawl.update(now, measured, feet, True, forces, attitude)
            self.assertEqual(crawl.rebalance_leg, 3)
            anchor = feet[3] - Point(0.0, 0.0, .018)
            expected = inverse_leg(3, attitude.inverse().rotate(anchor - measured))
            self.assertEqual(angles[9:12], expected)
            virtual_body, yaw = stance_frame(crawl.body, measured, attitude.yaw(), 0.0, 0.0,
                                            0.0, planned_lateral=True)
            virtual_frame = Quaternion(0.0, 0.0, -math.sin(yaw / 2), math.cos(yaw / 2))
            self.assertEqual(angles[:3], inverse_leg(0, virtual_frame.rotate(feet[0] - virtual_body)))
    def test_stationary_mixed_support_can_retarget_trial21_without_changing_anchors(self):
        terrain = Terrain((3.24, 4.09, 4.81), (.30, .20, .10))
        nominal = Point(4.164, .765, .527)
        body = Point(4.210, .722, .521)
        anchors = (Point(4.345, .661, .220), Point(4.205, .939, .220),
                   Point(3.911, .665, .320), Point(4.268, .934, .220))
        measured = (Point(4.3684, .5980, .220), Point(4.2733, .8874, .220),
                    Point(3.9523, .6532, .320), Point(4.2900, .8755, .240))
        posture = Quaternion(0., 0., math.sin(-.059), math.cos(-.059))
        yaw_rate, yaw_trim = -.005, .177
        stance, heading = stance_frame(nominal, body, posture.yaw(), yaw_rate, yaw_trim)
        loads = (59.46, 60.42, 35.55, 93.71)
        for label, forces, feet in (
            ("valid", loads, measured),
            ("missing load", (*loads[:3], 0.1), measured),
            ("wrong tread", loads, (*measured[:3], Point(4.05, .8755, .240))),
        ):
            with self.subTest(label=label):
                crawl = Crawl(terrain, lane_y=.8)
                crawl.anchors = list(anchors)
                crawl.body = crawl.shift_to = crawl.shift_from = nominal
                crawl.target = Point(4.360, .942, .220)
                crawl.from_foot = measured[1]
                crawl.leg = 1
                crawl.phase = "shift"
                crawl.transfer_duration = .64
                crawl.descent_transfer = True
                self.assertFalse(crawl.anchors_reachable(stance, heading, .025))
                for tick in range(27, 63):
                    crawl.update(tick * .025, body, feet, True, forces, posture,
                                 yaw_rate, yaw_trim, Point(-.004, 0., 0.))
                    if crawl.status == "swing:FL":
                        break
                self.assertEqual(crawl.anchors, list(anchors))
                if label == "valid":
                    self.assertEqual(crawl.status, "swing:FL")
                    self.assertNotEqual(crawl.shift_to, nominal)
                else:
                    self.assertEqual(crawl.status, "shift:FL")
                    self.assertEqual(crawl.shift_to, nominal)

    def test_nominal_lateral_mode_retargets_static_cargo_stance_after_second_drop(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        nominal = Point(4.901, .766, .427)
        body = Point(4.9389, .7594, .4172)
        feet = (Point(5.1144, .6532, .120), Point(5.1083, .9326, .120),
                Point(4.7154, .6517, .220), Point(4.9929, .9252, .125))
        loads = (38.39, 63.08, 52.98, 94.80)
        posture = Quaternion(-.004767, -.011274, .001419, .999924)
        anchors = [Point(5.066, .660, .120), Point(5.070, .941, .120),
                   Point(4.659, .664, .220), Point(4.983, .938, .120)]
        crawl.anchors = list(anchors)
        crawl.shift_to = crawl.body = nominal
        crawl.shift_from = body
        crawl.target = Point(5.225, .942, .120)
        crawl.from_foot = feet[1]
        crawl.leg = 1
        crawl.phase = "shift"
        crawl.transfer_duration = .85
        crawl.descent_transfer = crawl.late_transfer = True
        self.assertFalse(crawl.anchors_reachable(nominal, 0.0, .025))
        for tick in range(114):
            crawl.update(.025 * tick, body, feet, True, loads, posture,
                         .001, 0.0, Point(.001, -.001, .001))
            if crawl.status == "swing:FL":
                break
        self.assertEqual(crawl.status, "swing:FL")
        self.assertNotEqual(crawl.shift_to, nominal)
        self.assertEqual(crawl.anchors, anchors)

    def test_hind_drop_checks_geometry_when_the_trunk_is_ahead(self):
        terrain = Terrain((4.09, 4.81, 5.53), (.20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.leg = 3
        crawl.anchors = [Point(5.063, .660, .120), Point(5.068, .940, .120),
                         Point(4.661, .663, .220), Point(4.755, .941, .220)]
        crawl.shift_to = crawl.body = Point(5.012, .758, .427)
        crawl.target = Point(4.985, .942, .120)
        crawl.hind_drop_lip = 4.81
        level = Quaternion(0.0, 0.0, 0.0, 1.0)
        self.assertTrue(crawl.hind_drop_ready(Point(5.073, .750, .411), level, .025))
        self.assertFalse(crawl.hind_drop_ready(Point(4.940, .750, .411), level, .025))
        self.assertFalse(crawl.hind_drop_ready(Point(5.110, .750, .411), level, .025))

    def test_nominal_lateral_mode_admits_stationary_loaded_sixty_mm_offset(self):
        terrain = Terrain((4.09, 4.81, 5.53), (.20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=False)
        crawl.body = Point(5.466, .766, .327)
        crawl.leg = 1
        crawl.anchors = [Point(5.783, .660, .020), Point(5.624, .941, .020),
                         Point(5.231, .661, .120), Point(5.382, .939, .120)]
        measured = Point(5.464, .826, .318)
        loads = (23.82, 55.31, 65.99, 7.12)
        self.assertTrue(crawl.support_ready(crawl.body, -.09, loads, .99, 0.0, measured, 0.0))
        self.assertFalse(crawl.support_ready(crawl.body, -.09, loads, .99, 0.0, measured, .04))
        self.assertFalse(crawl.support_ready(crawl.body, -.09, (23.82, 55.31, 65.99, .6),
                                             .99, 0.0, measured, 0.0))

    def test_planned_lateral_diagnostic_preserves_actual_y_admission(self):
        terrain = Terrain((4.09, 4.81, 5.53), (.20, .10, 0.0))
        body = Point(5.458, .835, .327)
        measured = Point(5.449, .994, .321)
        feet = (Point(5.61, .658, .020), Point(5.61, .942, .020),
                Point(5.29, .658, .120), Point(5.36, .942, .120))
        loads = (28.8, 40.7, 5.27, 51.4)
        outputs = []
        for feedback in (True, False):
            crawl = Crawl(terrain, lane_y=.8, late_lateral_feedback=feedback)
            crawl.anchors = list(feet)
            crawl.body = crawl.shift_to = crawl.shift_from = body
            crawl.leg = 2
            crawl.phase = "shift"
            crawl.transfer_duration = .64
            crawl.descent_transfer = True
            motion = Point(.009, .100, .004)
            angles = crawl.update(.70, measured, feet, True, loads, measured_velocity=motion)
            crawl.update(.80, measured, feet, True, loads, measured_velocity=motion)
            self.assertEqual(crawl.status, "shift:RR")
            outputs.append(angles)
            if not feedback:
                capped, _ = stance_frame(body, measured, 0.0, 0.0, 0.0)
                nominal = Point(capped.x, body.y, capped.z)
                self.assertEqual(angles, tuple(angle for index, foot in enumerate(feet)
                                               for angle in inverse_leg(index, foot - nominal)))
                for now in (.9, 1.0):
                    crawl.update(now, body, feet, True, loads, measured_velocity=Point(0.0, .2, 0.0))
                    self.assertEqual(crawl.status, "shift:RR")
                crawl.update(1.1, body, feet, True, loads)
                crawl.update(1.2, body, feet, True, loads)
                self.assertEqual(crawl.status, "swing:RR")
        self.assertNotEqual(*outputs)

    def test_late_same_tread_transfer_stays_legacy_either_side_of_second_drop(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        for trunk, observed, feet in (
            (Point(4.430, .761, .506), Point(4.474, .747, .504),
             (Point(4.650, .660, .220), Point(4.511, .939, .220),
              Point(4.197, .660, .220), Point(4.465, .926, .220))),
            (Point(5.12, .768, .424), Point(5.128, .809, .412),
             (Point(5.379, .658, .120), Point(5.309, .942, .120),
              Point(4.979, .658, .120), Point(5.018, .942, .120))),
        ):
            with self.subTest(trunk=trunk):
                crawl = Crawl(terrain, lane_y=.8)
                crawl.anchors = list(feet)
                crawl.body = trunk
                crawl.order_index = 2
                crawl.support_preload[0] = .018
                loads = (30.0,) * 4
                crawl.update(0.0, observed, feet, True, loads)
                high = max(crawl.target.x, max(foot.x for foot in feet))
                self.assertTrue(terrain.near_descent(min(foot.x for foot in feet), high + .18))
                self.assertTrue(all(terrain.same_tread(foot.x, crawl.target.x) for foot in feet))
                self.assertFalse(crawl.descent_transfer)
                self.assertFalse(crawl.late_transfer)
                self.assertEqual(crawl.transfer_duration, .38)
                self.assertEqual(crawl.shift_from, trunk)
                self.assertEqual(crawl.support_preload, [0.0] * 4)
                tilted = Quaternion(0.0, 0.0, math.sin(.05), math.cos(.05))
                goals = crawl.update(.38, observed, feet, True, loads, tilted, .15, .1,
                                     measured_velocity=Point(0.0, .20, 0.0))
                self.assertEqual(crawl.status, "swing:FL")
                self.assertEqual(goals, tuple(angle for index, foot in enumerate(feet)
                                              for angle in inverse_leg(index, foot - crawl.body)))

    def test_late_hind_drop_has_clearance_under_lag_and_waits_for_trunk_x(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8)
        feet = (Point(5.226, .661, .120), Point(5.075, .941, .120),
                Point(4.695, .662, .220), Point(4.755, .942, .220))
        crawl.anchors = list(feet)
        crawl.body = Point(4.883, .833, .418)
        crawl.order_index = 1
        loads = (30.0,) * 4

        old_body, old_foot = Point(4.964, .731, .423), Point(4.985, .917, .120)
        self.assertFalse(clears_descending_lip(3, Point(4.924, .731, .423), old_foot, 4.81, .20))
        crawl.update(0.0, crawl.body, feet, True, loads)
        planned = crawl.shift_to
        self.assertGreater(planned.x, old_body.x)
        self.assertGreater(crawl.target.x, 4.81)
        self.assertTrue(clears_descending_lip(3, planned, crawl.target, 4.81, .20))
        lagged = Point(planned.x - .040, planned.y, planned.z)
        self.assertTrue(clears_descending_lip(3, lagged, crawl.target, 4.81, .20))
        stalled = Point(planned.x - .062, planned.y, planned.z)
        for tick in range(1, 89):
            crawl.update(tick * .025, stalled, feet, True, loads)
            self.assertEqual(crawl.status, "shift:RL")
        self.assertGreater(crawl.forward_lead, 0.0)
        self.assertLessEqual(crawl.forward_lead, .024)
        for tick in range(89, 98):
            crawl.update(tick * .025, planned, feet, True, loads)
        self.assertEqual(crawl.status, "swing:RL")

    def test_late_transfer_starts_at_measured_pose_and_pauses_while_sliding(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8)
        feet = (Point(5.068, .658, .120), Point(4.720, .942, .220),
                Point(4.510, .658, .220), Point(4.675, .942, .220))
        crawl.anchors = list(feet)
        crawl.body = Point(4.836, .805, .427)
        crawl.order_index = 1
        measured = Point(4.774, .883, .407)
        loads = (35., 33., 44., 24.)

        crawl.update(0.0, measured, feet, True, loads)
        self.assertEqual(crawl.status, "shift:RL")
        self.assertEqual(crawl.shift_from, measured)
        self.assertEqual(crawl.body, measured)
        self.assertGreaterEqual(crawl.transfer_duration, .85)
        self.assertLessEqual(crawl.transfer_duration, 1.45)
        for tick in range(1, 15):
            crawl.update(tick * .025, crawl.body, feet, True, loads)
        planned = crawl.body
        for tick in range(15, 53):
            crawl.update(tick * .025, measured, feet, True, loads,
                         measured_velocity=Point(0.0, .20, 0.0))
            self.assertEqual(crawl.status, "shift:RL")
            self.assertEqual(crawl.body, planned)
        crawl.update(1.325, crawl.body, feet, True, loads)
        self.assertNotEqual(crawl.body, planned)

    def test_descent_transfer_waits_for_position_and_velocity_with_full_contact(self):
        crawl = Crawl(Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0)), lane_y=.8)
        body = Point(4.962, .768, .427)
        feet = (
            Point(5.22, .658, .120), Point(5.16, .942, .120),
            Point(4.78, .658, .220), Point(4.98, .942, .120),
        )
        crawl.anchors = list(feet)
        crawl.body = crawl.shift_to = crawl.shift_from = body
        crawl.leg = 1
        crawl.phase = "shift"
        crawl.transfer_duration = .64
        crawl.descent_transfer = True
        loads = (40., 30., 20., 85.)
        for now in (.7, .8):
            crawl.update(now, body, feet, True, loads, measured_velocity=Point(-.072, .255, .002))
            self.assertEqual(crawl.status, "shift:FL")
        for now in (.9, 1.0):
            start = Point(4.962, .828, .427)
            crawl.update(now, start, feet, True, loads, measured_velocity=Point(0, 0, 0))
            self.assertEqual(crawl.status, "shift:FL")
        crawl.update(1.1, body, feet, True, loads, measured_velocity=Point(.20, 0.0, -.20))
        crawl.update(1.2, body, feet, True, loads, measured_velocity=Point(.20, 0.0, -.20))
        self.assertEqual(crawl.status, "swing:FL")

    def test_crest_and_mixed_descent_keep_original_stance_until_all_four_anchors_cross(self):
        terrain = Terrain((3.24, 4.09, 4.81), (.30, .20, .10))
        for body, feet in (
            (Point(3.97, .80, .550),
             (Point(4.04, .658, .320), Point(4.04, .942, .320),
              Point(3.80, .658, .320), Point(3.80, .942, .320))),
            (Point(4.15, .80, .550),
             (Point(4.31, .658, .220), Point(4.31, .942, .220),
              Point(4.16, .658, .220), Point(4.04, .942, .320))),
        ):
            crawl = Crawl(terrain, lane_y=.8)
            crawl.anchors = list(feet)
            crawl.body = crawl.shift_to = crawl.shift_from = body
            crawl.phase = "shift"
            crawl.transfer_duration = .64
            crawl.descent_transfer = True
            loads = (10.0,) * 4
            measured = Point(body.x, body.y + .06, body.z)
            goals = crawl.update(.70, measured, feet, True, loads,
                                 measured_velocity=Point(.20, .25, -.20))
            self.assertEqual(goals, tuple(angle for index, foot in enumerate(feet)
                                          for angle in inverse_leg(index, foot - body)))
            crawl.update(.80, measured, feet, True, loads,
                         measured_velocity=Point(.20, .25, -.20))
            self.assertEqual(crawl.status, "swing:FR")

    def test_late_stance_changes_only_y_and_opposes_measured_lateral_speed(self):
        measured = Point(4.99, .80, .427)
        planned = Point(4.96, .77, .427)
        original, _ = stance_frame(planned, measured, 0.0, 0.0, 0.0)
        still, _ = stance_frame(planned, measured, 0.0, 0.0, 0.0, 0.0)
        moving, _ = stance_frame(planned, measured, 0.0, 0.0, 0.0, .19)
        self.assertEqual(original, planned)
        self.assertLess(still.y, planned.y)
        self.assertLess(moving.y, still.y)
        self.assertEqual((moving.x, moving.z), (original.x, original.z))
        self.assertLessEqual(math.hypot(moving.x - measured.x, moving.y - measured.y), .095)

    def test_unloaded_support_probes_down_without_moving_anchor_or_other_feet(self):
        crawl = Crawl(Terrain((3.24, 4.09), (.30, .20)), lane_y=.8)
        body = Point(4.02, .81, .527)
        feet = (
            Point(4.22, .658, .220), Point(4.19, .942, .220),
            Point(3.825, .658, .320), Point(3.825, .942, .320),
        )
        crawl.anchors = list(feet)
        crawl.body = crawl.shift_to = crawl.shift_from = body
        crawl.phase = "shift"
        crawl.transfer_duration = .64
        crawl.descent_transfer = True
        crawl.from_foot = feet[0]
        crawl.target = Point(4.375, .658, .220)
        loads = (48.865, 35.981, 11.002, .588)
        before = crawl.update(.65, body, feet, True, loads)
        for tick in range(27, 46):
            after = crawl.update(tick * .025, body, feet, True, loads)
        self.assertEqual(crawl.status, "shift:FR")
        self.assertEqual(crawl.anchors, list(feet))
        self.assertEqual(crawl.support_preload[:3], [0., 0., 0.])
        self.assertAlmostEqual(crawl.support_preload[3], .018)
        self.assertEqual(crawl.body, body)
        self.assertEqual(before[:9], after[:9])
        self.assertLess(feet_from_joints(after)[3].z, feet_from_joints(before)[3].z)
        loads = (*loads[:3], 6.5)
        for tick in range(46, 52):
            crawl.update(tick * .025, body, feet, True, loads)
        self.assertEqual(crawl.status, "swing:FR")
        self.assertAlmostEqual(crawl.support_preload[3], .018)

    def test_late_unloaded_support_rebalances_and_holds_body_through_swing(self):
        crawl = Crawl(Terrain((3.24, 4.09, 4.81), (.30, .20, .10)), lane_y=.8)
        feet = (Point(4.532, .658, .220), Point(4.512, .940, .220),
                Point(4.193, .660, .220), Point(4.190, .940, .220))
        body = Point(4.331, .833, .506)
        crawl.anchors = list(feet)
        crawl.body = crawl.shift_to = crawl.shift_from = body
        crawl.phase = "shift"
        crawl.transfer_duration = .64
        crawl.descent_transfer = True
        crawl.from_foot = feet[0]
        crawl.target = Point(4.685, .658, .220)
        unloaded = (9.08, 84.23, .590, 8.09)
        for tick in range(25):
            crawl.update(tick * .05, crawl.body, feet, True, unloaded)
            self.assertEqual(crawl.status, "shift:FR")
        self.assertAlmostEqual(crawl.support_preload[2], .018)
        self.assertLess(crawl.body.x, body.x)
        self.assertLess(crawl.body.y, body.y)
        self.assertEqual(crawl.body.z, body.z)
        for tick in range(25, 43):
            before = crawl.body
            crawl.update(tick * .05, crawl.body, feet, True, unloaded)
            self.assertEqual(crawl.status, "shift:FR")
            self.assertLessEqual(math.hypot(crawl.body.x - before.x, crawl.body.y - before.y), .00301)
        recovered = (*unloaded[:2], 8.0, unloaded[3])
        corrected = crawl.body
        self.assertGreater(math.hypot(corrected.x - body.x, corrected.y - body.y), .030)
        self.assertLessEqual(math.hypot(corrected.x - body.x, corrected.y - body.y), .045)
        for time in (2.15, 2.20, 2.25):
            crawl.update(time, crawl.body, feet, True, recovered)
        self.assertEqual(crawl.status, "swing:FR")
        crawl.update(2.30, crawl.body, feet, True, recovered)
        self.assertEqual(crawl.body, corrected)

    def test_both_lower_front_contacts_reduce_mixed_descent_body_height(self):
        crawl = Crawl(Terrain((3.24, 4.09), (.30, .20)), lane_y=.8)
        crawl.anchors = [
            Point(4.517, .662, .220), Point(4.035, .942, .320),
            Point(3.982, .662, .320), Point(4.201, .931, .320),
        ]
        self.assertAlmostEqual(crawl.center().z, .556)
        crawl.anchors[1] = Point(4.440, .942, .220)
        self.assertAlmostEqual(crawl.center().z, .527)

    def test_downhill_touchdown_waits_for_four_loaded_feet_before_next_step(self):
        crawl = Crawl(Terrain((3.24, 4.09), (.30, .20)), lane_y=.8)
        crawl.anchors = [
            Point(4.00, .658, .320), Point(4.11, .942, .220),
            Point(3.81, .658, .320), Point(4.00, .942, .320),
        ]
        body = Point(4.00, .80, .55)
        crawl.body = body
        crawl.phase = "land"
        crawl.descent_transfer = True
        crawl.target = Point(4.18, .658, .220)
        measured = (crawl.target, *crawl.anchors[1:])
        loads = (40.0, 20.0, 20.0, 20.0)
        crawl.update(1.0, body, measured, True, loads)
        crawl.update(1.1, body, measured, True, loads)
        self.assertEqual(crawl.status, "settling")
        crawl.update(1.55, body, measured, True, (40.0, 1.0, 20.0, 20.0))
        self.assertEqual(crawl.status, "settling")
        crawl.update(1.60, body, measured, True, loads)
        crawl.update(1.70, body, measured, True, loads)
        self.assertEqual(crawl.status, "idle")
    def test_ascent_keeps_original_stance_ik_under_nonzero_measured_yaw(self):
        crawl = Crawl(Terrain((1.8, 2.52), (.10, 0.0)), lane_y=.8)
        initial = Point(1.50,.80,.34)
        orientation = Quaternion(0.0, 0.0, math.sin(.18), math.cos(.18))
        joints = (0.0, 0.67, -1.30) * 4
        feet = tuple(initial + foot for foot in feet_from_joints(joints))
        crawl.update(0.0, initial, feet, True, (20.0,) * 4)
        displaced_body = Point(1.64,.74,.33)
        crawl.update(.38, displaced_body, feet, True, (20.0,) * 4, orientation, .25, -.22)
        goals = crawl.update(.70, displaced_body, feet, True, (20.0,) * 4, orientation, .25, -.22)
        self.assertAlmostEqual(crawl.target.z, .12)
        self.assertEqual(crawl.status, "swing:FR")
        for index in (1, 2, 3):
            expected = inverse_leg(index, crawl.anchors[index] - crawl.body)
            self.assertEqual(goals[3*index:3*index+3], expected)

    def test_stance_frame_bounds_correction_during_real_world_heading_loss(self):
        measured = Point(4.171, .927, .468)
        scheduled = Point(3.941, .772, .556)
        yaw = .70
        stance, heading = stance_frame(scheduled, measured, yaw, .50, -.22)
        correction = stance - measured
        self.assertAlmostEqual(math.hypot(correction.x, correction.y), .095)
        self.assertAlmostEqual(correction.z, .065)
        self.assertAlmostEqual(yaw - heading, .145)
        self.assertLess(stance.x, measured.x)
        self.assertLess(stance.y, measured.y)
        self.assertLess(stance_frame(scheduled, measured, .05, .30, -.18)[1],
                        stance_frame(scheduled, measured, .05, -.30, 0.0)[1])

    def test_front_ankle_clearance_does_not_imply_shank_clearance(self):
        body = Point(3.817, .893, .569)
        near_ankle = Point(4.145, .658, .22)
        self.assertFalse(clears_descending_lip(0, body, near_ankle, 4.09, .30))

    def test_replans_descent_from_measured_crest_stance(self):
        terrain = Terrain((3.24, 4.09, 4.81, 5.53), (.30, .20, .10, 0.0))
        crawl = Crawl(terrain, lane_y=.8)
        body = Point(3.773, .808, .572)
        feet = (
            Point(3.965, .660, .320), Point(3.920, .940, .319),
            Point(3.517, .663, .318), Point(3.670, .940, .322),
        )
        loads = (20.0,) * 4
        crawl.update(0.0, body, feet, True, loads)
        self.assertAlmostEqual(crawl.target.x, 4.035)
        self.assertAlmostEqual(crawl.target.z, .320)
        # Ideal position transmission checks the replanning sequence, while
        # Gazebo independently verifies the physical contacts and stability.
        for tick in range(1, 1400):
            loads = tuple(
                20.0 if abs(foot.z - terrain.height(foot.x) - FOOT_RADIUS) <= .025 else 0.0
                for foot in feet
            )
            angles = crawl.update(tick * .025, body, feet, True, loads)
            self.assertFalse(crawl.status.startswith("blocked"))
            body = crawl.body
            feet = tuple(body + foot for foot in feet_from_joints(angles))
            if all(4.125 <= point.x < 4.775 and abs(point.z - .220) < .001
                   for point in crawl.anchors):
                break
        else:
            self.fail("The four legs did not re-anchor on the first downhill tread")

    def test_loaded_same_tread_forward_slip_uses_measured_anchor(self):
        terrain = Terrain((3.24, 4.09, 4.81), (.30, .20, .10))
        crawl = Crawl(terrain, lane_y=.8)
        crawl.leg = 3
        crawl.phase = "land"
        crawl.body = Point(4.431, .80, .51)
        body = Point(4.733, .80, .50)
        crawl.target = Point(4.323, .942, .220)
        measured = Point(4.417, .933, .227)
        feet = (Point(4.60, .658, .22), Point(4.60, .942, .22),
                Point(4.193, .658, .22), measured)
        crawl.anchors = [*feet[:3], Point(4.168, .942, .220)]
        crawl.update(1.0, body, feet, False, (20., 20., 20., 94.06))
        self.assertEqual(crawl.status, "land:RL")
        crawl.update(1.1, body, feet, False, (20., 20., 20., 94.06))
        self.assertEqual(crawl.status, "idle")
        self.assertEqual(crawl.anchors[3].x, measured.x)

    def test_descending_touchdown_does_not_use_same_tread_slip_allowance(self):
        terrain = Terrain((3.24, 4.09, 4.81), (.30, .20, .10))
        crawl = Crawl(terrain, lane_y=.8)
        crawl.leg = 3
        crawl.phase = "land"
        crawl.body = Point(4.431, .80, .51)
        crawl.target = Point(4.145, .942, .220)
        feet = (Point(4.60, .658, .22), Point(4.60, .942, .22),
                Point(4.193, .658, .22), Point(4.239, .933, .227))
        crawl.anchors = [*feet[:3], Point(4.00, .942, .32)]
        crawl.update(1.0, crawl.body, feet, False, (20., 20., 20., 94.06))
        crawl.update(1.1, crawl.body, feet, False, (20., 20., 20., 94.06))
        self.assertEqual(crawl.status, "land:RL")

    def test_front_descent_transfers_forward_and_preserves_upper_clearance(self):
        feet = (
            Point(4.0, .658, .32), Point(3.97, .942, .32),
            Point(3.59, .658, .32), Point(3.60, .942, .32),
        )
        crawl = Crawl(Terrain((3.24, 4.09), (.30, .20)), lane_y=.8)
        crawl.update(0.0, Point(3.77, .81, .57), feet, True, (20.0,) * 4)
        self.assertLess(crawl.target.z, feet[0].z)
        self.assertGreaterEqual(crawl.shift_to.z, .55)
        self.assertGreater(crawl.shift_to.x, 3.82)
        self.assertLessEqual(crawl.target.x - crawl.shift_to.x - .1934, .160)
        self.assertTrue(clears_descending_lip(0, crawl.shift_to, crawl.target, 4.09, .30))

    def test_front_descent_uses_upper_intermediate_if_support_cannot_reach(self):
        feet = (
            Point(3.995, .658, .32), Point(3.80, .942, .32),
            Point(3.54, .658, .32), Point(3.53, .942, .32),
        )
        crawl = Crawl(Terrain((3.24, 4.09), (.30, .20)), lane_y=.8)
        crawl.update(0.0, Point(3.71, .8, .57), feet, True, (20.0,) * 4)
        self.assertEqual(crawl.status, "shift:FR")
        self.assertAlmostEqual(crawl.target.x, 4.035)
        self.assertAlmostEqual(crawl.target.z, .32)

    def test_swing_ik_tracks_world_target_with_shifted_and_rolled_body(self):
        q = (0.0, 0.67, -1.30) * 4
        nominal = Point(1.4, .8, .34)
        measured = Point(1.46, .78, .33)
        rolled = Quaternion(math.sin(.07), 0.0, 0.0, math.cos(.07))
        feet = tuple(measured + rolled.rotate(p) for p in feet_from_joints(q))
        crawl = Crawl(Terrain((1.8,), (.10,)), lane_y=.8)
        crawl.update(0.0, nominal, feet, True, (20.0,) * 4)
        crawl.update(.38, measured, feet, True, (20.0,) * 4)
        goals = crawl.update(.91, measured, feet, True, (20.0,) * 4, rolled)
        actual = measured + rolled.rotate(feet_from_joints(goals)[crawl.leg])
        desired = crawl.swing_point(.91 - .38)
        for axis in ("x", "y", "z"):
            self.assertAlmostEqual(getattr(actual, axis), getattr(desired, axis), places=5)

    def test_loaded_foot_must_land_on_same_tread_away_from_lip(self):
        terrain = Terrain((1.8, 2.52), (.10, 0.0))
        self.assertTrue(terrain.safe_landing(1.85, 1.855))
        self.assertTrue(terrain.safe_landing(2.490, 2.465))
        self.assertFalse(terrain.safe_landing(1.823, 1.855))
        self.assertFalse(terrain.safe_landing(1.78, 1.855))

    def test_vendor_standing_pose_round_trips_four_legs(self):
        pose = (0.0, 0.67, -1.30)
        feet = feet_from_joints(pose * 4)
        self.assertAlmostEqual(feet[0].y, -0.142)
        self.assertAlmostEqual(feet[1].y, 0.142)
        for index, foot in enumerate(feet):
            for returned, expected in zip(inverse_leg(index, foot), pose):
                self.assertAlmostEqual(returned, expected)

    def test_riser_leaves_clearance_on_both_surfaces(self):
        terrain = Terrain((1.8, 2.52), (0.10, 0.0))
        before = terrain.foothold(Point(1.58, 0.66, 0.02), 0.18, 0.66)
        self.assertAlmostEqual(before.x, 1.745)
        self.assertAlmostEqual(before.z, 0.02)
        higher = terrain.foothold(before, 0.12, 0.66)
        self.assertGreaterEqual(higher.x, 1.855)
        self.assertAlmostEqual(higher.z, 0.12)
        lower = terrain.foothold(Point(2.46, 0.66, .12), 0.12, 0.66)
        self.assertAlmostEqual(lower.z, 0.02)
        self.assertGreaterEqual(lower.x, 2.575)

    def test_landing_waits_for_measured_load(self):
        q = (0.0, 0.67, -1.30) * 4
        start = Point(1.4, .8, .34)
        feet = tuple(start + p for p in feet_from_joints(q))
        crawl = Crawl(Terrain((1.8,), (.10,)), lane_y=.8)
        crawl.update(0.0, start, feet, True, (20.0,) * 4)
        for tick in range(1, 12):
            crawl.update(tick * .1, start, feet, True, (20.0,) * 4)
        self.assertTrue(crawl.status.startswith("land:"))
        swing = crawl.leg
        measured = list(feet)
        measured[swing] = crawl.target
        loads = list((20.0,) * 4)
        loads[swing] = 0.0
        hold = crawl.update(1.2, start, measured, True, loads)
        self.assertTrue(crawl.status.startswith("land:"))
        self.assertTrue(all(math.isfinite(q) for q in hold))
        loads[swing] = 10.0
        crawl.update(1.3, start, measured, False, loads)
        crawl.update(1.4, start, measured, False, loads)
        self.assertEqual(crawl.status, "idle")
        self.assertEqual(crawl.last_touchdown.leg, swing)
        self.assertEqual(crawl.last_touchdown.foot, crawl.target)
        self.assertEqual(crawl.last_touchdown.force, 10.0)


if __name__ == "__main__":
    unittest.main()
