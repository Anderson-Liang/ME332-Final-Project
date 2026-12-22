import unittest
from itertools import product
from math import cos, dist, pi, sin
from pathlib import Path
from xml.etree import ElementTree as ET

import xacro

from me332_arm.kinematics import Pose, forward, limits, solve, stow, target_from_world, tool_offset


class TestKinematics(unittest.TestCase):
    def test_pickup_lift_and_deposit_workspace(self):
        for torso_z in (0.30, 0.33, 0.37, 0.40):
            for xy in ((0.45, 0.0), (0.49, 0.15), (0.49, -0.15), (0.39, 0.25)):
                for ground_height in (0.025, 0.17):
                    target = (*xy, ground_height - torso_z)
                    with self.subTest(target=target):
                        position, pitch = forward(solve(target))
                        self.assertLess(dist(position, target), 1e-9)
                        self.assertAlmostEqual(pitch, pi / 2)

    def test_unreachable_target(self):
        with self.assertRaisesRegex(ValueError, "unreachable"):
            solve((0.95, 0.0, -0.32))

    def test_low_targets_behind_the_forward_work_sector_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "limit"):
            solve((0.1, 0.2, -0.1))

    def test_spawn_and_recovery_share_a_rear_pose_clear_of_the_trunk(self):
        arm = Path(__file__).resolve().parents[1] / 'urdf/arm.xacro'
        document = xacro.parse(f'''<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
            <xacro:include filename="{arm}"/><xacro:me332_arm parent="base_link"/>
            <control><xacro:me332_arm_control/></control></robot>''')
        xacro.process_doc(document)
        robot = ET.fromstring(document.toxml())
        for i, axis in enumerate(('yaw', 'shoulder', 'elbow', 'wrist')):
            joint = f"joint[@name='arm_{axis}_joint']"
            limit = robot.find(f"{joint}/limit")
            self.assertEqual(tuple(float(limit.get(k)) for k in ('lower', 'upper')), limits[i])
            initial = robot.findtext(f"control/{joint}/state_interface[@name='position']/param")
            self.assertAlmostEqual(float(initial), stow[i])
            self.assertTrue(limits[i][0] <= stow[i] <= limits[i][1])
        self.assertEqual(limits[0], (-pi, pi))
        self.assertEqual(stow[0], pi)
        (x, y, z), pitch = forward(stow)
        self.assertTrue(-.15 < x < 0.)
        self.assertAlmostEqual(y, 0.)
        self.assertAlmostEqual(pitch, pi/2)
        # Clearance above the 114 mm trunk with a 90 mm cube in any orientation.
        self.assertGreater(z - .045*3**.5 - .057, .04)

    def test_pose_round_trip_and_tool_tip(self):
        pose = Pose((1, 2, 3), (0, 0, 2 ** -0.5, 2 ** -0.5))
        transformed = pose.transform((tool_offset, 0, 0))
        self.assertLess(dist(transformed, (1, 2 + tool_offset, 3)), 1e-9)
        self.assertLess(dist(pose.inverse_transform(transformed), (tool_offset, 0, 0)), 1e-9)

    def test_side_cubes_with_docking_error_and_body_tilt(self):
        # Navigation permits 3.5 cm XY and 0.08 rad yaw error at the dock.
        for dx, dy, yaw, roll, pitch in product(
            (-0.035, 0.035), (-0.035, 0.035), (-0.08, 0.08),
            (-0.05, 0.05), (-0.05, 0.05),
        ):
            cr, sr = cos(roll / 2), sin(roll / 2)
            cp, sp = cos(pitch / 2), sin(pitch / 2)
            cy, sy = cos(yaw / 2), sin(yaw / 2)
            base = Pose((dx, dy, 0.39), (
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            ))
            for target in ((0.49, 0.15, 0.025), (0.49, -0.15, 0.025)):
                joints = solve(*target_from_world(base, target))
                solved, _ = forward(joints)
                self.assertLess(dist(base.transform(solved), target), 1e-9)
