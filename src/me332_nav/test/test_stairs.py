import math
import unittest

from me332_nav.stairs import FINISH_X, HeadingRecovery, LANE_Y, STAIR_COURSES, SURFACES, StairSample, StairWitness


class StairWitnessTest(unittest.TestCase):
    def sample(self, witness, seconds, x, height):
        return witness.observe(StairSample(seconds, x, LANE_Y, height, 0.0))

    def test_records_all_three_rises_and_drops_in_order(self):
        baseline = 0.34
        witness = StairWitness(baseline)
        events = []
        for index, surface in enumerate(SURFACES):
            x = FINISH_X + 0.04 if index == len(SURFACES) - 1 else (surface.left + surface.right) / 2
            for offset in (0.0, 0.15, 0.33):
                event = self.sample(witness, 2.0 + 4 * index + offset, x, baseline + surface.height)
                if event:
                    events.append(event)
        self.assertTrue(witness.done)
        self.assertEqual([event.surface for event in events], [
            "ascending_1", "ascending_2", "ascending_3", "descending_1", "descending_2", "descending_3"
        ])
        for event, direction in zip(events, [1, 1, 1, -1, -1, -1]):
            self.assertGreater(direction * event.measured_delta, 0.05)

    def test_flat_ground_travel_cannot_certify_stairs(self):
        witness = StairWitness(0.34)
        surface = SURFACES[0]
        self.assertIsNone(self.sample(witness, 2.0, (surface.left + surface.right) / 2, 0.34))
        with self.assertRaisesRegex(ValueError, "ascending_1"):
            self.sample(witness, 4.0, surface.right + 0.05, 0.34)

    def test_small_control_period_overshoot_can_still_certify_the_rise(self):
        witness = StairWitness(0.34)
        surface = SURFACES[0]
        x = surface.window[1] + 0.007
        self.assertIsNone(self.sample(witness, 2.0, x, 0.44))
        self.assertIsNone(self.sample(witness, 2.15, x, 0.44))
        self.assertIsNotNone(self.sample(witness, 2.35, x, 0.44))

    def test_single_high_sample_cannot_certify_a_rise(self):
        witness = StairWitness(0.34)
        surface = SURFACES[0]
        x = (surface.left + surface.right) / 2
        self.assertIsNone(self.sample(witness, 2.0, x, 0.44))
        self.assertIsNone(self.sample(witness, 2.2, x, 0.34))
        self.assertIsNone(self.sample(witness, 2.4, x, 0.44))
        self.assertFalse(witness.done)

    def test_cannot_certify_stage_without_required_height_direction(self):
        witness = StairWitness(0.34)
        first, second, *_ = SURFACES
        midpoint = (first.left + first.right) / 2
        self.assertIsNone(self.sample(witness, 2.0, midpoint, 0.49))
        self.assertIsNone(self.sample(witness, 2.15, midpoint, 0.49))
        self.assertIsNotNone(self.sample(witness, 2.31, midpoint, 0.49))
        midpoint = (second.left + second.right) / 2
        self.assertIsNone(self.sample(witness, 5.0, midpoint, 0.51))
        self.assertIsNone(self.sample(witness, 5.4, midpoint, 0.51))
        with self.assertRaisesRegex(ValueError, "ascending_2"):
            self.sample(witness, 6.0, second.right + 0.05, 0.51)

    def test_crest_reference_uses_footprint_inside_high_tread(self):
        witness = StairWitness(0.297)

        def settled(seconds, x, height):
            result = None
            for offset in (0.0, 0.15, 0.33):
                result = self.sample(witness, seconds + offset, x, height)
            return result

        self.assertIsNotNone(settled(44, 2.00, 0.345))
        self.assertIsNotNone(settled(66, 2.80, 0.448))
        self.assertIsNone(settled(87, 3.43, 0.542))
        crest = settled(96, 3.68, 0.591)
        self.assertEqual(crest.surface, 'ascending_3')
        first_drop = settled(133, 4.38, 0.511)
        self.assertEqual(first_drop.surface, 'descending_1')
        self.assertAlmostEqual(first_drop.measured_delta, -0.080)


class HeadingRecoveryTest(unittest.TestCase):
    def test_waits_for_ongoing_swing_then_resumes_with_recovered_heading(self):
        recovery = HeadingRecovery()
        self.assertEqual(recovery.update(110.0, 0.24, False), 'advance')
        self.assertEqual(recovery.update(110.1, 0.61, False), 'hold')
        self.assertEqual(recovery.update(110.4, 0.21, False), 'hold')
        self.assertEqual(recovery.update(110.6, 0.22, True), 'advance')

    def test_excessive_or_unrecovered_heading_fails(self):
        recovery = HeadingRecovery()
        self.assertEqual(recovery.update(120.0, -0.96, True), 'failed')
        self.assertEqual(recovery.update(121.0, -0.58, True), 'hold')
        self.assertEqual(recovery.update(124.1, -0.35, True), 'failed')


class IsolatedStairCourseTest(unittest.TestCase):
    def test_both_headings_use_forward_progress_and_body_lateral_sign(self):
        for name in ("isolated_east", "isolated_west"):
            with self.subTest(course=name):
                course = STAIR_COURSES[name]
                x, y = course.origin
                direction = course.direction
                heading = -math.pi if direction == -1 else 0.0
                pose = course.project(StairSample(
                    2.0, x + direction * .6, y + direction * .04, .6, heading + .07,
                ))
                self.assertAlmostEqual(pose.x, .6)
                self.assertAlmostEqual(pose.y, .04)
                self.assertAlmostEqual(pose.yaw, .07)
                self.assertGreater(course.rl_brake, course.finish)

    def test_short_course_cannot_use_body_height_without_foot_contact_evidence(self):
        course = STAIR_COURSES["isolated_east"]
        witness = StairWitness(.34, course=course)
        for index, surface in enumerate(course.surfaces):
            x = sum(surface.window) / 2
            for offset in (0.0, .15, .31):
                self.assertIsNone(witness.observe(StairSample(
                    4.0 * index + offset, x, 0.0, .34 + surface.height, 0.0)))
        self.assertFalse(witness.done)
        self.assertEqual(witness.index, 0)


if __name__ == "__main__":
    unittest.main()
