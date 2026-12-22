"""Regression checks for stopping the local simulation console."""
from pathlib import Path
import os
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import rclpy
from me332_project.semantic_robot import make_robot
from me332_project.semantic_sim_window import Simulation, parse_and_confirm
import me332_project.semantic_robot as semantic_robot


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory()))
        self.server = SimpleNamespace(plan_lock=Lock(), plans={})
        self.robot = SimpleNamespace(lock=Lock(), generation=1)
        self.request = self.enterContext(patch('me332_project.semantic_sim_window.parse_command'))
        self.move = dict(intent='navigate', target=None, issue=None,
                         actions=[dict(action='move', via='corridor', to='east')])

    def parse(self, text):
        return parse_and_confirm(self.server, self.robot, text, 38191, self.output)

    def test_reset_during_inference_cannot_offer_an_old_plan(self):
        def late_reply(*_):
            self.robot.generation += 1
            return self.move
        self.request.side_effect = late_reply
        with self.assertRaises(ValueError):
            self.parse('去楼梯东侧')
        self.assertFalse(self.server.plans)

    def test_slow_reply_cannot_replace_the_latest_confirmation(self):
        def superseded(*_):
            self.request.side_effect = None
            self.request.return_value = self.move
            self.latest = self.parse('去楼梯东侧')['token']
            return self.move
        self.request.side_effect = superseded
        with self.assertRaises(ValueError):
            self.parse('走到楼梯东边')
        self.assertEqual(list(self.server.plans), [self.latest])

    def test_clarification_discards_the_previous_action(self):
        self.request.return_value = self.move
        first = self.parse('去楼梯东侧')
        self.assertIn(first['token'], self.server.plans)
        self.request.return_value = dict(intent='clarify', target=None, issue='source', actions=[])
        self.assertFalse(self.parse('把红球拿走')['executable'])
        self.assertFalse(self.server.plans)


class StopTests(unittest.TestCase):
    def setUp(self):
        self.directory = self.enterContext(TemporaryDirectory())
        domain = 20 + os.getpid() % 70
        self.enterContext(patch.dict(os.environ, {
            'ROS_DOMAIN_ID': str(domain), 'ROS_LOG_DIR': self.directory,
            'ROS_AUTOMATIC_DISCOVERY_RANGE': 'LOCALHOST',
        }))
        rclpy.init(args=[], domain_id=domain)
        self.addCleanup(rclpy.try_shutdown)
        self.robot = make_robot(Path(self.directory))
        self.addCleanup(self.robot.destroy_node)

    def test_stopping_after_completion_reports_stopped(self):
        self.robot.set_state(phase='completed', message='done')
        with patch('me332_project.semantic_robot.subprocess.run', return_value=subprocess.CompletedProcess([], 0)):
            self.robot.stop()
        self.assertTrue(self.robot.cancel.is_set())
        self.assertEqual(self.robot.status()['phase'], 'stopped')

    def test_pause_timeout_is_reported_as_an_operation_failure(self):
        error = None
        with patch('me332_project.semantic_robot.subprocess.run', side_effect=subprocess.TimeoutExpired('gz', 5)):
            try:
                self.robot.stop()
            except Exception as caught:
                error = caught
        self.assertIsInstance(error, RuntimeError)
        self.assertTrue(self.robot.cancel.is_set())
        self.assertEqual(self.robot.status()['phase'], 'failed')

    def test_shutdown_still_allows_simulation_cleanup(self):
        rclpy.shutdown()
        with patch('me332_project.semantic_robot.subprocess.run', return_value=subprocess.CompletedProcess([], 0)):
            self.robot.stop()
        self.assertEqual(self.robot.status()['phase'], 'stopped')

    def test_simulation_launch_uses_the_checked_in_world_file(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            simulation = Simulation(root, output, False)
            with patch('me332_project.semantic_sim_window.subprocess.Popen') as spawn_process:
                simulation.start()

            command = spawn_process.call_args.args[0]
            world_arg = next(argument for argument in command if argument.startswith('world:='))
            self.assertEqual(
                world_arg,
                f'world:={root / "标准迷宫台阶仿真/标准迷宫台阶仿真.sdf"}',
            )

if __name__ == '__main__':
    unittest.main()
