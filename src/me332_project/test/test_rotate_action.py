"""Exercise the ROS action transport with a local, simulated velocity sink."""
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from action_msgs.msg import GoalStatus
import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time

from me332_interfaces.action import Rotate
from me332_project.semantic_robot import make_robot


class RotateActionTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        domain = 20 + os.getpid() % 70
        self.enterContext(patch.dict(os.environ, {
            'ROS_DOMAIN_ID': str(domain),
            'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST',
            'ROS_LOG_DIR': directory,
            'GZ_PARTITION': f'me332_rotate_test_{os.getpid()}',
        }))
        rclpy.init(args=[], domain_id=domain)
        self.addCleanup(rclpy.try_shutdown)
        self.robot = make_robot(Path(directory))
        self.addCleanup(self.robot.destroy_node)
        node = rclpy.create_node('test_me332_rotate')
        self.addCleanup(node.destroy_node)
        self.client = ActionClient(node, Rotate, '/me332/rotate')
        self.addCleanup(self.client.destroy)
        self.commands = []
        self.feedback = []
        self.enterContext(patch.object(self.robot.velocity, 'publish', self.drive))
        self.run_process = self.enterContext(patch('subprocess.run'))
        self.executor = MultiThreadedExecutor(num_threads=4)
        self.executor.add_node(self.robot)
        self.executor.add_node(node)
        self.addCleanup(self.executor.shutdown)
        self.addCleanup(self.robot.cancel.set)
        self.assertTrue(self.client.wait_for_server(timeout_sec=3.0))
        self.robot.pose = (0., 0., .35, 0., math.radians(-170))
        self.robot.gait, self.robot.held = 'idle', 'empty'
        self.robot.pose_at = self.robot.observation_at = monotonic()
        self.robot.get_clock().set_ros_time_override(Time(seconds=1))

    def drive(self, twist):
        # Advance a quarter-second of simulated motion for each command.
        speed = twist.angular.z
        self.commands.append((twist.linear.x, twist.linear.y, speed))
        clock = self.robot.get_clock()
        clock.set_ros_time_override(Time(nanoseconds=clock.now().nanoseconds + 250_000_000))
        x, y, z, tilt, old_yaw = self.robot.pose
        world_x = math.cos(old_yaw)*twist.linear.x - math.sin(old_yaw)*twist.linear.y
        world_y = math.sin(old_yaw)*twist.linear.x + math.cos(old_yaw)*twist.linear.y
        yaw = math.remainder(old_yaw + 0.25 * speed, math.tau)
        self.robot.pose = (x + 0.25*world_x, y + 0.25*world_y, z, tilt, yaw)
        self.robot.pose_at = self.robot.observation_at = monotonic()

    def wait(self, future):
        self.executor.spin_until_future_complete(future, timeout_sec=5.0)
        self.assertTrue(future.done(), 'Timed out waiting for the action server')
        return future.result()

    def send(self, direction, degrees):
        goal = Rotate.Goal(direction=direction, degrees=degrees)
        return self.wait(self.client.send_goal_async(
            goal, feedback_callback=lambda msg: self.feedback.append(msg.feedback)))

    def test_rotation_profile_restores_previous_height_after_failure(self):
        self.robot.hybrid_control = True
        with patch.object(self.robot, 'champ_swing_height', side_effect=[.04, .03, .04]) as height, patch.object(
                self.robot, '_rotate', side_effect=RuntimeError('motion failed')):
            with self.assertRaisesRegex(RuntimeError, 'motion failed'):
                self.robot.rotate('left', 90.)
        self.assertEqual(height.call_args_list[-1].args, (.04,))
        self.assertFalse(height.call_args_list[-1].kwargs['guard'])
        self.assertTrue(self.robot.status()['rotation_profile']['restored'])
        self.assertEqual(self.commands[-1], (0., 0., 0.))

    def test_profile_restoration_motion_is_rechecked_before_success(self):
        self.robot.hybrid_control = True
        anchor = self.robot.pose[:2]
        selected = False
        disturbed = False
        profiles = []

        def height(value=None, **_kwargs):
            nonlocal selected, disturbed
            if value is None:
                return .04
            profiles.append(value)
            if value == .03:
                selected = True
            elif selected and not disturbed:
                x, y, z, tilt, yaw = self.robot.pose
                self.robot.pose = (x + .07, y, z, tilt, math.remainder(
                    yaw + math.radians(4), math.tau))
                disturbed = True
            return value

        with patch.object(self.robot, 'champ_swing_height', side_effect=height):
            goal = self.send('right', 45.)
            response = self.wait(goal.get_result_async())
        self.assertTrue(response.result.success, response.result.message)
        self.assertTrue(disturbed)
        self.assertGreaterEqual(profiles.count(.03), 2)
        self.assertLessEqual(math.dist(anchor, self.robot.pose[:2]), .05)
        self.assertAlmostEqual(response.result.actual_degrees, -45., delta=2.)
        self.assertAlmostEqual(math.degrees(math.remainder(
            self.robot.pose[4] - math.radians(-170), math.tau)), -45., delta=2.)
        self.assertTrue(self.robot.status()['rotation_profile']['restored'])

    def test_rotation_profile_requires_matching_parameter_readback(self):
        from rclpy.parameter import Parameter
        from types import SimpleNamespace
        self.robot.champ_params = Mock()
        result = SimpleNamespace(results=[SimpleNamespace(successful=True)])
        observed = SimpleNamespace(values=[Parameter('gait.swing_height', value=.04).get_parameter_value()])
        with patch.object(self.robot, 'wait', side_effect=[result, observed]):
            with self.assertRaisesRegex(RuntimeError, '回读确认'):
                self.robot.champ_swing_height(.018)

    def test_invalid_goals_rejected_before_motion(self):
        for direction, degrees in [('up', 45.), ('left', 0.), ('right', 361.), ('left', math.nan)]:
            with self.subTest(direction=direction, degrees=degrees):
                self.assertFalse(self.send(direction, degrees).accepted)
        self.assertFalse(self.commands)

    def test_right_turn_has_signed_feedback_and_stops_on_success(self):
        goal = self.send('right', 90.)
        self.assertTrue(goal.accepted)
        response = self.wait(goal.get_result_async())
        self.assertEqual(response.status, GoalStatus.STATUS_SUCCEEDED)
        self.assertTrue(response.result.success, response.result.message)
        self.assertAlmostEqual(response.result.actual_degrees, -90., delta=3.)
        self.assertTrue(any(f.actual_degrees < 0 for f in self.feedback))
        for sample in self.feedback:
            self.assertAlmostEqual(sample.actual_degrees + sample.remaining_degrees, -90., delta=.02)
        self.assertTrue(all(x == y == 0 and -.35 <= z <= 0 for x, y, z in self.commands))
        self.assertEqual(self.commands[-1], (0., 0., 0.))
        self.run_process.assert_not_called()

    def test_large_turn_keeps_the_shared_three_degree_settling_tolerance(self):
        from me332_nav.rotation import RelativeRotation

        observed_tolerances = []
        original_settled = RelativeRotation.settled

        def record_tolerance(controller, yaw):
            observed_tolerances.append(math.degrees(controller.settled_tolerance))
            return original_settled(controller, yaw)

        with patch.object(RelativeRotation, 'settled', record_tolerance):
            goal = self.send('right', 270.)
            response = self.wait(goal.get_result_async())

        self.assertTrue(response.result.success, response.result.message)
        self.assertTrue(observed_tolerances)
        self.assertAlmostEqual(max(observed_tolerances), 3.0, delta=1.e-9)
        self.assertAlmostEqual(response.result.actual_degrees, -270., delta=3.)

    def test_right_turn_corrects_position_drift_before_settling(self):
        anchor = self.robot.pose[:2]
        injected = False

        def drift_once(twist):
            nonlocal injected
            self.drive(twist)
            if twist.angular.z and not injected:
                x, y, z, tilt, yaw = self.robot.pose
                self.robot.pose = (x + .07, y - .04, z, tilt, yaw)
                injected = True

        with patch.object(self.robot.velocity, 'publish', side_effect=drift_once):
            goal = self.send('right', 90.)
            self.assertTrue(goal.accepted)
            response = self.wait(goal.get_result_async())
        self.assertEqual(response.status, GoalStatus.STATUS_SUCCEEDED)
        self.assertTrue(response.result.success, response.result.message)
        self.assertLessEqual(math.dist(anchor, self.robot.pose[:2]), .05)
        self.assertTrue(any(abs(x) + abs(y) > .001 for x, y, _ in self.commands))
        self.assertEqual(self.commands[-1], (0., 0., 0.))


    def test_position_recovery_holds_target_heading(self):
        from me332_nav.rotation import RelativeRotation
        original_step = RelativeRotation.step
        injected = False
        recovering = False
        saw_heading_hold = False

        def mark_recovery(controller, yaw):
            nonlocal injected, recovering
            command = original_step(controller, yaw)
            recovering = command.done
            if command.done and not injected:
                x, y, z, tilt, yaw = self.robot.pose
                self.robot.pose = (x + .07, y - .04, z, tilt, yaw)
                injected = True
            return command

        def disturb_translation(twist):
            nonlocal saw_heading_hold
            self.drive(twist)
            # The real trot can yaw while translating back to the anchor.
            if recovering and abs(twist.linear.x) + abs(twist.linear.y) > .001:
                if twist.angular.z:
                    self.assertGreaterEqual(abs(twist.angular.z), .24)
                if twist.angular.z > 0:
                    saw_heading_hold = True
                self.robot.pose = (*self.robot.pose[:4], math.remainder(
                    self.robot.pose[4] - .015, math.tau))

        with patch.object(RelativeRotation, 'step', mark_recovery), patch.object(
                self.robot.velocity, 'publish', side_effect=disturb_translation):
            goal = self.send('right', 45.)
            self.assertTrue(goal.accepted)
            response = self.wait(goal.get_result_async())
        self.assertTrue(response.result.success, response.result.message)
        self.assertTrue(saw_heading_hold, 'Position recovery must correct yaw drift')
        self.assertAlmostEqual(response.result.actual_degrees, -45., delta=3.)

    def test_rechecks_anchor_and_heading_after_settling(self):
        anchor = self.robot.pose[:2]
        original_settle = self.robot.settle
        disturbed = False

        def rebound_once(observe):
            nonlocal disturbed
            original_settle(observe)
            if not disturbed:
                x, y, z, tilt, yaw = self.robot.pose
                self.robot.pose = (x + .08, y, z, tilt, math.remainder(
                    yaw + math.radians(7), math.tau))
                disturbed = True

        with patch.object(self.robot, 'settle', side_effect=rebound_once):
            goal = self.send('left', 90.)
            self.assertTrue(goal.accepted)
            response = self.wait(goal.get_result_async())
        self.assertTrue(response.result.success, response.result.message)
        self.assertLessEqual(math.dist(anchor, self.robot.pose[:2]), .05)
        self.assertAlmostEqual(response.result.actual_degrees, 90., delta=3.)
        self.assertEqual(self.commands[-1], (0., 0., 0.))

    def test_carrying_rotation_aborts_when_fresh_arm_feedback_loses_the_object(self):
        self.robot.held = 'start_red_ball'

        def lose_cargo(twist):
            self.commands.append((twist.linear.x, twist.linear.y, twist.angular.z))
            if twist.angular.z:
                self.robot.held = 'empty'
                self.robot.observation_at = monotonic()
                self.robot.pose_at = monotonic()
                self.robot.get_clock().set_ros_time_override(
                    Time(nanoseconds=self.robot.get_clock().now().nanoseconds + 250_000_000))
            self.robot.pose = (*self.robot.pose[:4], math.remainder(
                self.robot.pose[4] + twist.angular.z * 0.25, math.tau))

        with patch.object(self.robot.velocity, 'publish', side_effect=lose_cargo):
            goal = self.send('left', 90.)
            self.assertTrue(goal.accepted)
            response = self.wait(goal.get_result_async())
        self.assertEqual(response.status, GoalStatus.STATUS_ABORTED)
        self.assertFalse(response.result.success)
        self.assertIn('携带物体反馈', response.result.message)
        self.assertEqual(self.commands[-1], (0., 0., 0.))
        self.run_process.assert_not_called()

    def test_concurrent_goal_rejected_and_cancel_stops_active_goal(self):
        goal = self.send('left', 360.)
        self.assertTrue(goal.accepted)
        deadline = monotonic() + 2.
        while not self.commands and monotonic() < deadline:
            self.executor.spin_once(timeout_sec=.05)
        self.assertTrue(any(z > 0 for _, _, z in self.commands))
        self.assertFalse(self.send('right', 45.).accepted)
        cancel = self.wait(goal.cancel_goal_async())
        self.assertEqual([item.goal_id for item in cancel.goals_canceling], [goal.goal_id])
        response = self.wait(goal.get_result_async())
        self.assertEqual(response.status, GoalStatus.STATUS_CANCELED)
        self.assertFalse(response.result.success)
        self.assertEqual(self.commands[-1], (0., 0., 0.))
        self.run_process.assert_not_called()
