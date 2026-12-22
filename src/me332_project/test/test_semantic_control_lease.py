"""Semantic tasks and gestures share one exclusive base controller."""

from concurrent.futures import Future
from time import monotonic
from types import SimpleNamespace

import pytest
import rclpy

from me332_project.semantic_robot import SCENE_OBJECT_MODELS, make_robot


def completed(success=True, message=''):
    future = Future()
    future.set_result(SimpleNamespace(success=success, message=message))
    return future


@pytest.fixture
def robot(tmp_path):
    rclpy.init(args=[])
    node = make_robot(tmp_path, control_arbiter=True)
    node.pose, node.gait, node.held = (0., 0., .32, 0., 0.), 'idle', 'empty'
    node.pose_at = node.observation_at = monotonic()
    node.objects = {name: (0., 0.) for name in SCENE_OBJECT_MODELS}
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def configure(node, monkeypatch, granted=True):
    releases = []
    for client in node.control_services.values():
        monkeypatch.setattr(client, 'wait_for_service', lambda **kwargs: True)
    monkeypatch.setattr(node.control_services['claim'], 'call_async',
                        lambda request: completed(granted, 'gesture owns the base'))
    monkeypatch.setattr(node.control_services['release'], 'call_async',
                        lambda request: releases.append(request) or completed())
    return releases


def test_semantic_uses_its_own_velocity_source(robot):
    assert robot.velocity.topic_name == '/me332/control/semantic_cmd_vel'


def test_gesture_ownership_rejects_semantic_execution(robot, monkeypatch):
    configure(robot, monkeypatch, granted=False)
    with pytest.raises(ValueError, match='gesture owns'):
        robot.reserve(at_start=False)
    assert not robot.busy
    assert not robot.control_owned


def test_plan_completion_releases_control(robot, monkeypatch):
    releases = configure(robot, monkeypatch)
    robot.reserve(at_start=False)
    assert robot.control_owned
    robot.run_plan([])
    assert not robot.control_owned
    assert not robot.busy
    assert len(releases) == 1


def test_failed_release_latches_stop_and_still_clears_busy(robot, monkeypatch):
    configure(robot, monkeypatch)
    robot.reserve(at_start=False)
    monkeypatch.setattr(robot.control_services['release'], 'call_async',
                        lambda request: completed(False, 'release response lost'))
    monkeypatch.setattr(robot.control_services['stop'], 'call_async',
                        lambda request: completed(True, 'Emergency stop latched'))

    robot.run_plan([])

    assert not robot.busy
    assert not robot.control_owned
    assert robot.cancel.is_set()
    assert robot.state['phase'] == 'failed'
    assert 'release' in robot.state['message'].lower()


def test_emergency_callback_cancels_without_calling_gazebo(robot, monkeypatch):
    releases = configure(robot, monkeypatch)
    robot.reserve(at_start=False)
    commands = []
    monkeypatch.setattr(robot.velocity, 'publish', lambda command: commands.append(command))
    robot.on_control_stop(None)
    assert robot.cancel.is_set()
    assert commands[-1].linear.x == commands[-1].angular.z == 0.
    assert releases == []
