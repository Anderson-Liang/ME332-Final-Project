import math
import unittest

from run_probe import standing_limits, standing_window


SPAWN = (0.0, 0.0, 0.247, 0.0)
LIMITS = standing_limits(SPAWN[2])


def stand_sample(time, *, x=0.0, z=0.241, roll=0.0, yaw=0.0, speed=0.0):
    return [time, x, 0.0, z, roll, 0.0, yaw, speed, 0.0]


class StandWindowTest(unittest.TestCase):
    def test_stable_one_second_at_spawn_unlocks(self):
        data = [stand_sample(i / 50) for i in range(51)]
        self.assertEqual(standing_window(data, SPAWN, LIMITS), 0.0)

    def test_a_brief_bounce_restarts_the_window(self):
        data = [stand_sample(i / 50) for i in range(51)]
        data[30] = stand_sample(0.6, roll=math.radians(20))
        self.assertIsNone(standing_window(data, SPAWN, LIMITS))

    def test_a_new_but_shifted_standing_pose_cannot_unlock(self):
        data = [stand_sample(i / 50, x=0.05, yaw=0.1) for i in range(51)]
        self.assertIsNone(standing_window(data, SPAWN, LIMITS))

    def test_gaps_and_motion_between_slow_samples_cannot_unlock(self):
        data = [stand_sample(i / 50) for i in range(51)]
        self.assertIsNone(standing_window(data[:30] + data[40:], SPAWN, LIMITS))
        data[30] = stand_sample(0.6, x=0.012)
        self.assertIsNone(standing_window(data, SPAWN, LIMITS))

    def test_stale_or_nonfinite_state_cannot_unlock(self):
        data = [stand_sample(i / 50) for i in range(51)]
        self.assertIsNone(standing_window(data + data[-1:], SPAWN, LIMITS))
        data[-1] = stand_sample(1.0, speed=float("nan"))
        self.assertIsNone(standing_window(data, SPAWN, LIMITS))
