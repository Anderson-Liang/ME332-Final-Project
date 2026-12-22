"""Shared-base gestures must acquire ownership before changing posture or velocity."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip('rclpy')
from rclpy.parameter import Parameter
from std_msgs.msg import String

from me332_interaction.motion import GestureMotion


@pytest.fixture
def shared_motion(monkeypatch):
    rclpy.init(args=['--ros-args', '-p', 'use_control_arbiter:=true'])
    node = GestureMotion()
    monkeypatch.setattr(node, 'fresh_pose', lambda: True)
    monkeypatch.setattr(node.posture, 'service_is_ready', lambda: True)
    node.pose = (0., 0., .32, 0., 0., 1., 1.)
    try:
        yield node
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def completed(success=True, message=''):
    future = Future()
    future.set_result(SimpleNamespace(success=success, message=message))
    return future


def test_shared_motion_routes_commands_to_the_gesture_source(shared_motion):
    node = shared_motion
    assert node.has_parameter('use_control_arbiter')
    assert node.velocity.topic_name == '/me332/control/gesture_cmd_vel'


def test_ownership_must_be_granted_before_requesting_posture(shared_motion, monkeypatch):
    node = shared_motion
    calls = []
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: completed(False, 'semantic owns the base'))
    monkeypatch.setattr(node.posture, 'call_async', lambda request: calls.append(request))
    node.request(String(data='summon'))
    assert node.phase == 'requesting_control'
    assert calls == []
    node.tick()
    assert node.phase == 'failed'
    assert node.goal is None
    assert calls == []


def test_gesture_releases_ownership_after_success(shared_motion, monkeypatch):
    node = shared_motion
    released = []
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: completed())
    monkeypatch.setattr(node.control_release, 'call_async', lambda request: released.append(request) or completed())
    monkeypatch.setattr(node.posture, 'call_async', lambda request: completed())
    node.request(String(data='stand'))
    node.tick()
    assert node.control_owned is True
    assert node.phase == 'requesting_posture'
    node.finish('succeeded', 'measured posture')
    assert node.control_owned is False
    assert len(released) == 1


def test_emergency_stop_cancels_an_active_gesture(shared_motion, monkeypatch):
    node = shared_motion
    released = []
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'call_async', lambda request: released.append(request) or completed())
    node.goal, node.control_owned = 'summon', True
    node.on_control_stop(None)
    assert node.goal is None
    assert node.phase == 'failed'
    assert not node.control_owned
    assert released == []


@pytest.mark.parametrize('busy_gait', ['walking', 'settling', 'posture_transition'])
def test_waits_for_gait_to_settle_before_requesting_next_posture(shared_motion, monkeypatch, busy_gait):
    node = shared_motion
    posture_calls = []
    node.gait = busy_gait
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: completed())
    monkeypatch.setattr(node.posture, 'call_async', lambda request: posture_calls.append(request) or completed())
    node.request(String(data='dismiss'))
    node.tick()
    assert node.control_owned
    assert node.phase == 'waiting_for_gait'
    assert posture_calls == []
    node.gait = 'idle'
    node.tick()
    assert node.phase == 'requesting_posture'
    assert len(posture_calls) == 1


def test_posture_does_not_finish_while_backend_is_still_transitioning(shared_motion, monkeypatch):
    node = shared_motion
    finished = []
    node.goal, node.phase, node.gait = 'crouch', 'verifying_posture', 'posture_transition'
    node.standing_z, node.settled_since = .32, 0.
    node.pose = (0., 0., .25, 0., 0., 1., 1.)
    node.deadline = float('inf')
    monkeypatch.setattr(node, 'finish', lambda *args: finished.append(args))
    node.tick()
    assert finished == []
    node.gait = 'idle'
    node.tick()
    assert finished and finished[0][0] == 'succeeded'


def test_hybrid_champ_ignores_inactive_rl_posture_status(shared_motion, monkeypatch):
    node = shared_motion
    node.hybrid_control = True
    node.on_hybrid_mode(String(data='champ'))
    node.gait = 'posture_transition'
    node.goal = 'stand'
    calls = []
    monkeypatch.setattr(node.posture, 'call_async', lambda request: calls.append(request) or completed())
    node.request_posture()
    assert node.phase == 'requesting_posture'
    assert len(calls) == 1


def test_hybrid_rl_rejects_gesture_posture_without_calling_champ(shared_motion, monkeypatch):
    node = shared_motion
    node.hybrid_control = True
    node.on_hybrid_mode(String(data='rl'))
    node.goal = 'stand'
    calls = []
    monkeypatch.setattr(node.posture, 'call_async', lambda request: calls.append(request) or completed())
    node.request_posture()
    assert node.phase == 'failed'
    assert not calls


def test_hybrid_transition_blocks_gesture_posture(shared_motion, monkeypatch):
    node = shared_motion
    node.hybrid_control = True
    node.on_hybrid_mode(String(data='transition'))
    node.goal = 'stand'
    calls = []
    monkeypatch.setattr(node.posture, 'call_async', lambda request: calls.append(request))

    node.request_posture()

    assert node.hybrid_mode == 'transition'
    assert node.phase == 'failed'
    assert not calls


def test_hybrid_champ_verifies_posture_without_waiting_for_inactive_rl(shared_motion, monkeypatch):
    node = shared_motion
    node.hybrid_control = True
    node.on_hybrid_mode(String(data='champ'))
    node.goal, node.phase, node.gait = 'stand', 'verifying_posture', 'posture_transition'
    node.standing_z, node.settled_since = .24, 0.
    node.pose = (0., 0., .25, 0., 0., 1., 1.)
    node.deadline = float('inf')
    finished = []
    monkeypatch.setattr(node, 'finish', lambda *args: finished.append(args))
    node.tick()
    assert finished and finished[0][0] == 'succeeded'


def test_hybrid_switch_during_claim_releases_a_granted_lease(shared_motion, monkeypatch):
    node = shared_motion
    node.hybrid_control = True
    node.on_hybrid_mode(String(data='rl'))
    node.goal, node.phase = 'stand', 'requesting_control'
    node.pending_kind, node.pending = 'claim', completed()
    node.deadline = float('inf')
    released = []
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'call_async', lambda request: released.append(request) or completed())
    node.tick()
    assert node.phase == 'failed'
    assert not node.control_owned
    assert len(released) == 1


@pytest.mark.parametrize('name, vx, vz', [
    ('summon', .12, 0.), ('dismiss', -.12, 0.), ('stand', 0., .06), ('crouch', 0., -.06),
])
def test_live_motion_renews_past_fixed_target_and_stops_on_release(
        shared_motion, monkeypatch, name, vx, vz):
    import time

    node = shared_motion
    node.hybrid_control = True
    commands, released = [], []
    wall = time.monotonic()
    monkeypatch.setattr(time, 'monotonic', lambda: wall)
    monkeypatch.setattr(node.velocity, 'publish', commands.append)
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: completed())
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'call_async', lambda req: released.append(req) or completed())
    monkeypatch.setattr(node.posture, 'call_async', lambda req: pytest.fail('Non-interruptible posture'))
    for tick in range(12):
        wall += .2
        node.pose = (tick * vx, 0., .24, 0., 0., 1. + tick * .2, wall)
        node.hold(String(data=name))
        node.tick()
        assert node.control_owned
    assert (commands[-1].linear.x, commands[-1].linear.z) == (vx, vz)
    node.hold(String(data='release'))
    assert (commands[-1].linear.x, commands[-1].linear.z) == (0., 0.)
    assert len(released) == 1 and node.goal is None and not node.control_owned
    node.hold(String(data='release'))
    assert len(released) == 1


def test_camera_stall_stops_live_control_even_if_sim_time_pauses(shared_motion, monkeypatch):
    import time

    node = shared_motion
    node.use_control_arbiter = False
    now = time.monotonic()
    commands = []
    monkeypatch.setattr(time, 'monotonic', lambda: now)
    monkeypatch.setattr(node.velocity, 'publish', commands.append)
    node.hold(String(data='crouch'))
    node.tick()
    assert commands[-1].linear.z < 0.
    now += .41
    node.tick()
    assert node.goal is None and commands[-1].linear.z == 0.


def test_release_during_claim_never_starts_motion_or_leaks_control(shared_motion, monkeypatch):
    node = shared_motion
    pending, released, commands = Future(), [], []
    monkeypatch.setattr(node.velocity, 'publish', commands.append)
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: pending)
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'call_async', lambda req: released.append(req) or completed())
    node.hold(String(data='summon'))
    node.hold(String(data='release'))
    pending.set_result(SimpleNamespace(success=True, message=''))
    node.tick()
    assert len(released) == 1 and not node.control_owned and node.goal is None
    assert commands and all(msg.linear.x == msg.linear.z == 0. for msg in commands)


@pytest.mark.parametrize('name', ['stand', 'crouch'])
def test_live_height_stops_output_at_limit_until_hand_is_released(shared_motion, monkeypatch, name):
    node = shared_motion
    node.use_control_arbiter = False
    commands = []
    monkeypatch.setattr(node.velocity, 'publish', commands.append)
    node.hold(String(data=name))
    node.tick()
    assert commands[-1].linear.z != 0.
    node.on_height_limit(String(data=name))
    node.tick()
    assert commands[-1].linear.z == 0.
    assert node.phase == 'height_limit'
    node.hold(String(data=name))
    node.tick()
    assert commands[-1].linear.z == 0.
    node.hold(String(data='release'))
    assert node.goal is None
    node.hold(String(data='stand' if name == 'crouch' else 'crouch'))
    node.tick()
    assert commands[-1].linear.z != 0.


def test_expired_hand_during_claim_still_releases_with_lost_odometry(shared_motion, monkeypatch):
    node = shared_motion
    pending, released = Future(), []
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: pending)
    monkeypatch.setattr(node.control_release, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_release, 'call_async', lambda req: released.append(req) or completed())
    node.hold(String(data='crouch'))
    node.hold(String(data='release'))
    monkeypatch.setattr(node, 'fresh_pose', lambda: False)
    node.tick()
    pending.set_result(SimpleNamespace(success=True, message=''))
    node.tick()
    assert len(released) == 1 and node.goal is None and not node.control_owned


def test_live_release_cannot_cancel_one_shot_or_reset_an_emergency(shared_motion, monkeypatch):
    node = shared_motion
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: completed())
    node.request(String(data='summon'))
    node.hold(String(data='release'))
    assert node.goal == 'summon'
    node.on_control_stop(None)
    node.hold(String(data='release'))
    assert node.phase == 'failed' and node.goal is None


def test_flat_gesture_demo_keeps_gradual_start_with_no_rl_controller(shared_motion, monkeypatch):
    node = shared_motion
    commands = []
    monkeypatch.setattr(node.velocity, 'publish', commands.append)
    monkeypatch.setattr(node.control_claim, 'service_is_ready', lambda: True)
    monkeypatch.setattr(node.control_claim, 'call_async', lambda request: completed())
    node.hold(String(data='summon'))
    node.tick()
    node.pose = (0., 0., .24, 0., 0., 1.1, 1.)
    node.tick()
    assert 0. < commands[-1].linear.x < .12
    node.pose = (.02, 0., .24, 0., 0., 1.4, 1.)
    node.tick()
    assert commands[-1].linear.x == .12
