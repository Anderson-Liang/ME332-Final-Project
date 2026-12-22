from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[3]

from me332_arm.controller import target_model


class TargetConfigurationTests(unittest.TestCase):
    def test_original_target_remains_default(self):
        self.assertEqual(target_model('red', ''), 'me332_red_cube')

    def test_scene_model_is_used(self):
        self.assertEqual(target_model('blue', 'target_blue_cube'), 'target_blue_cube')

    def test_isolated_stair_model_names_are_valid_overrides(self):
        for color in ('red', 'green', 'blue'):
            for side in ('east', 'west'):
                name = f'me332_{color}_cube_{side}'
                self.assertEqual(target_model(color, name), name)

    def test_invalid_color_or_model_is_rejected(self):
        for color, name in [('yellow', ''), ('red', 'x y'), ('blue', 'hold:anything')]:
            with self.assertRaises(ValueError):
                target_model(color, name)

    def test_gripper_goal_tolerance_accepts_object_contact_stop(self):
        config = (ROOT / 'src/me332_arm/config/controllers.yaml').read_text()
        for joint in ('gripper_left_joint', 'gripper_right_joint'):
            match = re.search(rf'{joint}: \{{goal: ([0-9.]+)\}}', config)
            self.assertIsNotNone(match, f'missing tolerance for {joint}')
            self.assertGreaterEqual(float(match.group(1)), 0.030)
