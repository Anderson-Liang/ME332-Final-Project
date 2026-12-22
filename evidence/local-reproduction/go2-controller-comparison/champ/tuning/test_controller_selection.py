"""Keep the project default and the historical comparison independently selectable."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_probe


CHAMP = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("champ_launch", CHAMP / "champ_test.launch.py")
champ_launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(champ_launch)


class ControllerSelectionTest(unittest.TestCase):
    def resolved(self, variant, gait=None, stable=True):
        default = champ_launch.UNSPECIFIED_PROFILE
        return champ_launch.controller_settings(variant, gait or default, default, stable)

    def test_stable_defaults_are_the_locked_profiles(self):
        variant, gait, tracker, _ = self.resolved("auto")
        self.assertEqual(variant, "project")
        lock = CHAMP / "tuning" / "per-foot-accuracy-dec10"
        self.assertEqual(Path(gait).read_bytes(), (lock / "profiles/swing018.yaml").read_bytes())
        self.assertEqual(Path(tracker).read_bytes(), (lock / "locked-a/tracking.yaml").read_bytes())

    def test_original_controller_and_experimental_profiles_remain_selectable(self):
        _, gait, tracker, node = self.resolved("per-foot")
        original = CHAMP / "tuning/reverse-stop-three-way/profiles"
        self.assertEqual((Path(gait), Path(tracker)), (original / "candidate.yaml", original / "tracking.yaml"))
        self.assertEqual(node, self.resolved("project")[3])
        self.assertEqual(self.resolved("auto", gait="custom.yaml")[:3], ("environment", "custom.yaml", ""))
        self.assertEqual(self.resolved("auto", stable=False)[0], "environment")

    def test_cli_and_direct_launch_agree_on_default_and_historical_selections(self):
        with tempfile.TemporaryDirectory() as out:
            for args, expected in (([], "project"), (["--controller-variant", "per-foot"], "per-foot"),
                                   (["--legacy-startup"], "environment")):
                with (self.subTest(args=args), patch("sys.argv", ["run_probe", "--output", out, *args, "left"]),
                      patch.object(run_probe.rclpy, "init"), patch.object(run_probe.rclpy, "try_shutdown"),
                      patch.object(run_probe, "measure", return_value={}) as measure):
                    run_probe.main()
                    self.assertEqual(measure.call_args.args[6], expected)
