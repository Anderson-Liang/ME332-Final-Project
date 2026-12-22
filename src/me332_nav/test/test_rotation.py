import math
import unittest

from me332_nav.rotation import RelativeRotation, RotationCommand, position_hold_velocity


class RelativeRotationTests(unittest.TestCase):
    def test_position_hold_is_bounded_and_uses_body_frame(self):
        self.assertEqual(position_hold_velocity((0.004, 0.), (0., 0.), 0.), (0., 0.))
        linear, lateral = position_hold_velocity((1., 0.), (0., 0.), 0.)
        self.assertAlmostEqual(linear, 0.06)
        self.assertEqual(lateral, 0.)
        linear, lateral = position_hold_velocity((1., 0.), (0., 0.), math.pi/2)
        self.assertAlmostEqual(linear, 0., delta=1.e-12)
        self.assertAlmostEqual(lateral, -0.06)
        for anchor, current, yaw in (((math.nan, 0.), (0., 0.), 0.),
                                     ((1.,), (0., 0.), 0.),
                                     ((1., 0.), (0., 0.), math.inf)):
            with self.subTest(anchor=anchor, current=current, yaw=yaw):
                with self.assertRaises(ValueError):
                    position_hold_velocity(anchor, current, yaw)

    def test_closed_loop_preserves_direction_across_wrap_and_full_turns(self):
        for direction, sign in (("left", 1), ("right", -1)):
            for angle in (1, 1.25, 45.5, 90, 270, 360):
                with self.subTest(direction=direction, angle=angle):
                    yaw = sign * math.radians(179.5)
                    controller = RelativeRotation(direction, angle, yaw)
                    for _ in range(3000):
                        command = controller.step(yaw)
                        if command.done:
                            break
                        self.assertEqual((command.linear, command.lateral), (0.0, 0.0))
                        self.assertGreaterEqual(sign * command.angular, 0.24)
                        self.assertLessEqual(sign * command.angular, 0.35)
                        yaw = math.remainder(yaw + 0.01 * command.angular, math.tau)
                    self.assertEqual(command, RotationCommand(0.0, done=True))
                    self.assertTrue(controller.settled(yaw))
                    self.assertAlmostEqual(controller.turned_degrees, sign * angle,
                                           delta=min(3.0, angle * 0.2))

    def test_check_settled_angle_after_rebound_and_compensate_next_stop(self):
        for sign, direction in ((1, "left"), (-1, "right")):
            with self.subTest(direction=direction):
                controller = RelativeRotation(direction, 90, 0.0)
                self.assertTrue(controller.step(math.radians(sign * 90)).done)
                controller.observe(math.radians(sign * 88))
                self.assertFalse(controller.settled(math.radians(sign * 84)))
                self.assertAlmostEqual(controller.turned_degrees, sign * 84)
                self.assertGreater(sign * controller.step(math.radians(sign * 90)).angular, 0.0)
                self.assertTrue(controller.step(math.radians(sign * 96)).done)
                self.assertTrue(controller.settled(math.radians(sign * 90)))

    def test_overshoot_stops_before_any_reverse_and_brakes_earlier_on_correction(self):
        controller = RelativeRotation("left", 45, 0.0)
        self.assertTrue(controller.step(math.radians(47)).done)
        self.assertFalse(controller.settled(math.radians(51)))
        self.assertLess(controller.step(math.radians(51)).angular, 0.0)
        self.assertTrue(controller.step(math.radians(48)).done)
        self.assertTrue(controller.settled(math.radians(44)))

    def test_large_stance_rebound_is_compensated_in_one_bounded_correction(self):
        controller = RelativeRotation("right", 270, 0.0)
        for angle in range(-30, -271, -30):
            command = controller.step(math.radians(angle))
        self.assertTrue(command.done)

        # The Gazebo trace showed up to roughly 28 degrees of yaw change while
        # the gait controller transitioned from walking to its standing pose.
        self.assertFalse(controller.settled(math.radians(-242)))
        stop_angle = None
        for angle in range(-243, -310, -1):
            command = controller.step(math.radians(angle))
            if command.done:
                stop_angle = angle
                break
            self.assertLess(command.angular, 0.0)
        self.assertIsNotNone(stop_angle)
        self.assertLessEqual(stop_angle, -296)
        self.assertTrue(controller.settled(math.radians(stop_angle + 28)))
        self.assertAlmostEqual(controller.turned_degrees, -270.0, delta=3.0)

    def test_repeated_slip_gives_up_with_latest_measurement(self):
        controller = RelativeRotation("right", 270, 0.0)
        for yaw in (-90, -179, 135):
            self.assertLess(controller.step(math.radians(yaw)).angular, 0.0)
        self.assertTrue(controller.step(math.radians(90)).done)
        for _ in range(3):
            self.assertFalse(controller.settled(math.radians(controller.turned_degrees + 40)))
            start = controller.turned_degrees
            for offset in range(1, 100):
                command = controller.step(math.radians(start - offset))
                if command.done:
                    break
                self.assertLess(command.angular, 0.0)
            self.assertTrue(command.done)
        with self.assertRaises(RuntimeError):
            controller.settled(math.radians(controller.turned_degrees + 40))
        self.assertAlmostEqual(controller.turned_degrees, -264.0)

    def test_bad_inputs_do_not_produce_motion(self):
        for angle in (None, False, True, "90", -90, 0, 0.99, 361, 10**400, math.nan, math.inf):
            with self.subTest(angle=angle), self.assertRaises(ValueError):
                RelativeRotation("right", angle, 0.0)
        with self.assertRaises(ValueError):
            RelativeRotation("up", 90, 0.0)
        for yaw in (math.nan, math.inf, -math.inf, None, 10**400):
            with self.subTest(yaw=yaw):
                with self.assertRaises(ValueError):
                    RelativeRotation("left", 90, yaw)
                controller = RelativeRotation("left", 90, 0.0)
                with self.assertRaises(ValueError):
                    controller.step(yaw)
                self.assertTrue(controller.step(math.pi / 2).done)
                with self.assertRaises(ValueError):
                    controller.settled(yaw)
                self.assertTrue(controller.settled(math.pi / 2))
