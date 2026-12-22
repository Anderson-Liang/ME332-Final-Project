import unittest

from me332_arm.diagnostics import grasp_failure_diagnostics
from me332_arm.kinematics import Pose


class GraspDiagnosticsTests(unittest.TestCase):
    def test_snapshot_contains_world_and_palm_frame_errors_and_joint_readback(self):
        palm = Pose((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
        snapshot = grasp_failure_diagnostics(
            cube_position=(1.10, 2.02, 3.01),
            palm=palm,
            command=(1.0, 2.0, 3.0),
            joint_state={
                "joint_names": ("joint_a",),
                "reference": (0.5,),
                "feedback": (0.4,),
                "error": (0.1,),
            },
        )

        self.assertEqual(snapshot["cube_world_m"], [1.1, 2.02, 3.01])
        self.assertAlmostEqual(snapshot["tool_world_m"][0], 1.096)
        self.assertAlmostEqual(snapshot["cube_to_tool_world_m"][0], 0.004)
        self.assertAlmostEqual(snapshot["cube_in_palm_m"][0], 0.1)
        self.assertEqual(snapshot["command_world_m"], [1.0, 2.0, 3.0])
        self.assertEqual(snapshot["joint_state"], {
            "joint_names": ["joint_a"],
            "reference": [0.5],
            "feedback": [0.4],
            "error": [0.1],
        })


if __name__ == "__main__":
    unittest.main()
