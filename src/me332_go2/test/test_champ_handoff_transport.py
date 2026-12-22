"""Exercise the trajectory proxy over an isolated ROS graph."""
import json
from time import monotonic

import pytest
import rclpy
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from me332_go2.champ_handoff_node import ChampJointHandoff
from me332_go2.stairs import JOINTS
from me332_nav.joint_handoff_client import JointHandoffClient


def test_proxy_holds_measured_pose_and_waits_for_release_and_ramp():
    rclpy.init(args=[])
    proxy = ChampJointHandoff()
    peer = rclpy.create_node('test_handoff_peer')
    executor = SingleThreadedExecutor()
    executor.add_node(proxy)
    executor.add_node(peer)
    client = JointHandoffClient(peer)
    raw = peer.create_publisher(JointTrajectory, '/me332/champ/raw_joint_trajectory', 10)
    measured = peer.create_publisher(JointState, '/joint_states', 10)
    output, statuses = [], []
    peer.create_subscription(JointTrajectory,
        '/joint_group_effort_controller/joint_trajectory', output.append, 10)
    peer.create_subscription(String, '/me332/champ/handoff_status',
        lambda m: statuses.append(json.loads(m.data)), 10)

    def tick():
        joints = JointState(name=list(JOINTS), position=[0., .7, -1.4]*4)
        joints.header.stamp = peer.get_clock().now().to_msg()
        measured.publish(joints)
        raw.publish(JointTrajectory(joint_names=list(JOINTS),
            points=[JointTrajectoryPoint(positions=[0., 1., -2.]*4)]))
        executor.spin_once(timeout_sec=.01)

    def until(predicate, timeout=4.):
        end = monotonic()+timeout
        while monotonic() < end:
            tick()
            if predicate():
                return
        pytest.fail('handoff transport did not reach expected state')

    try:
        until(lambda: len(output) > 2)
        client.begin('champ')
        until(client.prepared)
        until(lambda: abs(output[-1].points[0].positions[1]-.7) < 1.e-8)
        assert output[-1].points[0].positions == pytest.approx([0., .7, -1.4]*4)
        assert not any(s.get('phase') == 'settled' for s in statuses)
        assert not client.settled()
        until(client.settled)
        until(lambda: abs(output[-1].points[0].positions[1]-1.) < 1.e-8)
        assert output[-1].points[0].positions == pytest.approx([0., 1., -2.]*4)
        client.cancel()
        until(lambda: any(s.get('phase') == 'aborted' for s in statuses))
        assert not client.settled()
    finally:
        executor.shutdown()
        peer.destroy_node()
        proxy.destroy_node()
        rclpy.try_shutdown()


def test_lost_feedback_aborts_the_ramp_and_cannot_resume_at_its_endpoint():
    rclpy.init(args=[])
    proxy = ChampJointHandoff()
    clock = [10.]
    proxy.seconds = lambda: clock[0]

    def feedback():
        proxy.measured = (clock[0], monotonic(), (.2,)*12)
        proxy.raw = (clock[0], monotonic(), (1.,)*12)

    def request(action):
        proxy.on_request(String(data=json.dumps(dict(token='loss-test', action=action))))

    try:
        feedback()
        request('hold')
        proxy.tick()
        assert proxy.phase == 'prepared'
        request('release')
        clock[0] += .2
        feedback()
        proxy.tick()
        assert proxy.phase == 'ramping'
        clock[0] += .2
        proxy.tick()  # Both streams are now stale.
        assert proxy.phase == 'error'
        clock[0] += 2.
        feedback()
        request('release')
        proxy.tick()
        assert proxy.phase == 'error'
        assert not proxy.blend.ready
        assert proxy.blend.sample(clock[0], (1.,)*12) != (1.,)*12
    finally:
        proxy.destroy_node()
        rclpy.try_shutdown()
