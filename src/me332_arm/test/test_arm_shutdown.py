"""A normal launch shutdown should not look like a failed grasp."""
from unittest.mock import Mock

import pytest
from rclpy.executors import ExternalShutdownException

from me332_arm import controller


@pytest.mark.parametrize("stop", [KeyboardInterrupt, ExternalShutdownException])
def test_launch_shutdown_releases_the_executor_and_node(monkeypatch, stop):
    node = Mock()
    executor = Mock()
    executor.spin.side_effect = stop
    monkeypatch.setattr(controller, "ArmNode", lambda: node)
    monkeypatch.setattr(controller, "MultiThreadedExecutor", lambda **kwargs: executor)
    monkeypatch.setattr(controller, "rclpy", Mock())
    controller.main()
    executor.shutdown.assert_called_once()
    node.destroy_node.assert_called_once()
