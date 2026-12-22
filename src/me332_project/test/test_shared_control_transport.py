"""Exercise shared ownership over ROS services without starting a physics simulator."""

import os
from threading import Thread
from time import monotonic, sleep

import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from me332_interaction.motion import GestureMotion
from me332_project.cmd_vel_arbiter import CommandArbiter
from me332_project.semantic_robot import make_robot


def until(predicate, timeout=4.):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() > deadline:
            pytest.fail('Shared control ROS service or state update timed out')
        sleep(.01)


def test_real_services_enforce_exclusion_release_and_emergency_reset(tmp_path, monkeypatch):
    rclpy.init(args=['--ros-args', '-p', 'use_control_arbiter:=true'],
               domain_id=20 + os.getpid() % 70)
    arbiter, motion = CommandArbiter(), GestureMotion()
    robot = make_robot(tmp_path, control_arbiter=True)
    backend = rclpy.create_node('shared_control_test_posture')
    posture_requests = []

    def posture(request, response):
        posture_requests.append(request.data)
        response.success = True
        return response

    backend.create_service(SetBool, '/me332/base_stand', posture)
    monkeypatch.setattr(motion, 'fresh_pose', lambda: True)
    motion.pose = (0., 0., .32, 0., 0., 1., monotonic())
    robot.pose, robot.gait, robot.held = (0., 0., .32, 0., 0.), 'idle', 'empty'

    def reserve():
        robot.pose_at = robot.observation_at = monotonic()
        robot.reserve(at_start=False)

    executor = MultiThreadedExecutor(num_threads=4)
    for node in (arbiter, motion, robot, backend):
        executor.add_node(node)
    worker = Thread(target=executor.spin, daemon=True)
    worker.start()
    try:
        assert motion.control_claim.wait_for_service(timeout_sec=3.)
        assert motion.posture.wait_for_service(timeout_sec=3.)
        motion.request(String(data='stand'))
        until(lambda: motion.phase == 'verifying_posture')
        assert arbiter.policy.owner == 'gesture'
        with pytest.raises(ValueError, match='gesture'):
            reserve()
        assert posture_requests == [True]

        motion.finish('succeeded', 'Test completes the measured posture stage')
        until(lambda: arbiter.policy.owner is None)
        reserve()
        assert arbiter.policy.owner == 'semantic'
        motion.request(String(data='crouch'))
        until(lambda: motion.goal is None)
        assert posture_requests == [True]
        assert arbiter.policy.owner == 'semantic'
        robot.release_control()
        robot.busy = False

        stop = robot.control_services['stop'].call_async(Trigger.Request())
        until(stop.done)
        until(lambda: robot.cancel.is_set())
        assert arbiter.policy.stopped
        motion.request(String(data='summon'))
        until(lambda: motion.goal is None)
        assert posture_requests == [True]

        robot.acquire_control(reset=True)
        assert not arbiter.policy.stopped
        assert arbiter.policy.owner == 'semantic'
        robot.cancel.clear()
        robot.release_control()
        motion.request(String(data='crouch'))
        until(lambda: motion.phase == 'verifying_posture')
        assert posture_requests == [True, False]
        motion.finish('succeeded', 'Test completes the measured posture stage')
        until(lambda: arbiter.policy.owner is None)
    finally:
        executor.shutdown(timeout_sec=5.)
        worker.join(timeout=5.)
        for node in (backend, robot, motion, arbiter):
            node.destroy_node()
        rclpy.try_shutdown()


def test_live_height_only_reaches_champ_with_fresh_gesture_ownership(monkeypatch):
    from geometry_msgs.msg import Twist
    import time

    rclpy.init(args=[])
    node = CommandArbiter()
    output = []
    monkeypatch.setattr(node.output, 'publish', output.append)
    now = monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: now)

    def vertical():
        node.publish_command()
        return output[-1].linear.z

    try:
        down = Twist()
        down.linear.z = -.06
        node.policy.claim('semantic')
        node.receive('semantic', down)
        node.receive('gesture', down)
        assert vertical() == 0.
        node.policy.release('semantic')
        node.policy.claim('gesture')
        assert vertical() == 0.
        node.receive('gesture', down)
        assert vertical() == -.06
        now += .31
        assert vertical() == 0.
        up = Twist()
        up.linear.z = 1.
        node.receive('gesture', up)
        assert vertical() == .06
        node.policy.emergency_stop()
        assert vertical() == 0.
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
