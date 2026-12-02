import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from me332_go2.drive import GaitInput


class GaitInputTest(unittest.TestCase):
    def test_pose_service_waits_for_measured_crouch_and_rise(self):
        gait = GaitInput()
        gait.sample(0.0)
        gait.set_height(3.0, .33)
        self.assertTrue(gait.request_stand(3.0, False)[0])
        self.assertEqual(gait.sample(3.0), (2, 0.0, 0.0, 0.0))
        self.assertFalse(gait.request_stand(3.1, True)[0])
        gait.set_height(5.1, .21)
        self.assertEqual(gait.sample(5.1), (0, 0.0, 0.0, 0.0))
        gait.set_twist(5.15, .08, 0.0, 0.0)
        self.assertEqual(gait.sample(5.15), (0, 0.0, 0.0, 0.0))
        self.assertTrue(gait.request_stand(5.2, True)[0])
        self.assertEqual(gait.sample(5.2), (2, 0.0, 0.0, 0.0))
        gait.set_twist(6.95, .08, 0.0, 0.0)
        gait.set_height(7.0, .30)
        self.assertEqual(gait.sample(7.0), (4, 0.0, 0.0, 0.0))
        gait.set_twist(7.05, .08, 0.0, 0.0)
        self.assertAlmostEqual(gait.sample(7.05)[2], .20)

    def test_pose_service_rejects_no_fresh_odom_and_stops_toggle_on_timeout(self):
        gait = GaitInput()
        gait.sample(0.0)
        self.assertFalse(gait.request_stand(1.0, False)[0])
        gait.set_height(2.9, math.nan)
        self.assertFalse(gait.request_stand(3.0, False)[0])
        gait.set_height(3.9, .33)
        self.assertFalse(gait.request_stand(4.3, False)[0])
        self.assertTrue(gait.request_stand(4.0, False)[0])
        gait.set_height(7.2, .33)
        self.assertEqual(gait.sample(7.2), (0, 0.0, 0.0, 0.0))

    def test_stand_and_trot_sequence_limits_body_frame_speeds(self):
        gait = GaitInput()
        self.assertEqual(gait.sample(1.0), (4, 0.0, 0.0, 0.0))
        gait.set_twist(1.3, 9.0, 9.0, 9.0)
        self.assertEqual(gait.sample(1.3), (4, 0.0, 0.0, 0.0))
        self.assertEqual(gait.sample(1.8), (4, 0.0, 0.0, 0.0))
        gait.set_twist(3.19, 0.4, 0.15, -1.0)
        self.assertEqual(gait.sample(3.2), (4, -0.5, 0.5, 0.9))

    def test_times_out_and_resets_after_simulator_time_jumps(self):
        gait = GaitInput()
        gait.sample(1.0)
        gait.set_twist(5.0, 0.12, 0.0, 0.0)
        self.assertAlmostEqual(gait.sample(5.1)[2], 0.3)
        self.assertEqual(gait.sample(5.8), (4, 0.0, 0.0, 0.0))
        self.assertEqual(gait.sample(0.5), (4, 0.0, 0.0, 0.0))

    def test_rejects_nonfinite_command(self):
        gait = GaitInput()
        gait.sample(0.0)
        gait.set_twist(2.2, float("nan"), 0.1, 0.1)
        self.assertEqual(gait.sample(2.25), (4, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
