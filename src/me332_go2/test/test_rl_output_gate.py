"""Safety checks around the RL joint and gain output gate."""
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from me332_go2.rl_node import RLOutputGate


def states(*active):
    names = ('stair_leg_controller', 'rl_kp', 'rl_kd', 'joint_group_effort_controller')
    return [SimpleNamespace(name=n, state='active' if n in active else 'inactive') for n in names]


RL = ('stair_leg_controller', 'rl_kp', 'rl_kd')


def test_hybrid_requires_mode_and_fresh_exclusive_controller_status():
    gate = RLOutputGate(hybrid=True, max_age=0.5)
    gate.update(states(*RL), 10, gate.generation)
    assert not gate.allowed(10)
    gate.set_mode('rl')
    assert not gate.allowed(10)
    gate.update(states(*RL), 10, gate.generation)
    assert gate.allowed(10.49)
    assert not gate.allowed(10.51)
    gate.update(states(*RL, 'joint_group_effort_controller'), 11, gate.generation)
    assert not gate.allowed(11)
    gate.update(states(*RL[:-1]), 12, gate.generation)
    assert not gate.allowed(12)


def test_switch_invalidates_old_responses_and_disables_immediately():
    gate = RLOutputGate(hybrid=True, max_age=.5)
    gate.set_mode('rl')
    old = gate.generation
    gate.update(states(*RL), 1, old)
    assert gate.allowed(1)
    gate.set_mode('champ')
    assert not gate.allowed(1)
    gate.set_mode('rl')
    gate.update(states(*RL), 1.1, old)
    assert not gate.allowed(1.1)
    gate.update(states(*RL), 1.2, gate.generation)
    assert gate.allowed(1.2)
    gate.invalidate()
    assert not gate.allowed(1.2)


def test_standalone_stair_launch_still_requires_active_controllers():
    gate = RLOutputGate(hybrid=False, max_age=.5)
    assert not gate.allowed(1)
    gate.update(states(*RL), 1, gate.generation)
    assert gate.allowed(1)


@pytest.fixture
def hybrid_gait(monkeypatch):
    """Exercise the adapter without a running controller manager or ONNX runtime."""
    from collections import deque
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu, JointState
    from me332_go2.rl_node import RLGait

    monkeypatch.setattr(time, 'monotonic', lambda: 1.)
    gait = RLGait.__new__(RLGait)
    gait.output_gate = RLOutputGate(hybrid=True)
    gait.check_controllers = lambda: None
    gait.entry_duration = .8
    gait.entry_pending, gait.entry_ramp = False, None
    gait.rate_source = 'gyro'
    gait.imu, gait.odom = Imu(), Odometry()
    gait.imu.orientation.w = gait.odom.pose.pose.orientation.w = 1.
    gait.odom.pose.pose.position.z = .237
    gait.joints = JointState()
    gait.joints.name = [str(i) for i in range(12)]
    start = np.tile([0., 1.035, -2.07], 4)
    gait.joints.position, gait.joints.velocity = start.tolist(), [0.]*12
    gait.policy = SimpleNamespace(names=gait.joints.name, reset=lambda: None,
                                  step=lambda *args: np.tile([0., .72, -1.42], 4),
                                  cfg={'kps': [10.]*12, 'kds': [1.]*12})
    gait.alpha, gait.trace, gait.walking = .65, None, False
    gait.command, gait.last_command = np.array([.2, 0., 0.]), 1.
    gait.progress, gait.report_at = deque(maxlen=8), 10.
    gait.tilt_time, gait.last_tilt, gait.landing_fade = None, 0., 1.
    gait.report = lambda state: setattr(gait, 'state', state)
    sent = []
    gait.publisher = SimpleNamespace(publish=lambda msg: sent.append(np.array(msg.data)))
    gait.gains = [SimpleNamespace(publish=lambda msg: None)]*2
    gait.output = list(range(12))
    return gait, sent, start


def test_hybrid_entry_raises_from_measured_pose_only_after_readback(hybrid_gait):
    """A pending velocity must not let the actor abruptly extend all four legs."""
    gait, sent, start = hybrid_gait
    gate = gait.output_gate
    gait.on_controller_mode(SimpleNamespace(data='rl'))
    gait.control(1.)
    assert not sent and not gait.walking
    gate.update(states(*RL), time.monotonic(), gate.generation)
    for t in [1.2, 1.4, 1.6, 2.]:
        gait.last_command = t
        gait.control(t)
        assert not gait.walking
    np.testing.assert_allclose(sent[0], start)
    # Quarter-time is only 15.625% into a cubic easing ramp.
    np.testing.assert_allclose(sent[1], start + .15625*(sent[3]-start))
    np.testing.assert_allclose(sent[2], (start+sent[3])/2)
    np.testing.assert_allclose(.426*np.cos(sent[3][1::3]), .323, atol=1.e-6)
    gait.control(2.02)
    assert gait.walking


def test_lost_readback_restarts_entry_from_new_measurement(hybrid_gait):
    gait, sent, _ = hybrid_gait
    gate = gait.output_gate
    gait.on_controller_mode(SimpleNamespace(data='rl'))
    gate.update(states(*RL), 1., gate.generation)
    gait.control(1.)
    gait.control(1.2)
    gate.invalidate()
    gait.control(1.3)
    assert len(sent) == 2
    changed = np.tile([0., .94, -1.9], 4)
    gait.joints.position = changed.tolist()
    gate.update(states(*RL), 1., gate.generation)
    gait.control(1.9)
    np.testing.assert_allclose(sent[-1], changed)
    assert not gait.walking


def test_aborted_entry_cancels_pending_motion(hybrid_gait):
    gait, sent, _ = hybrid_gait
    gate = gait.output_gate
    gait.on_controller_mode(SimpleNamespace(data='rl'))
    gate.update(states(*RL), 1., gate.generation)
    gait.control(1.)
    gait.on_controller_mode(SimpleNamespace(data='transition'))
    assert not gait.command.any()
    assert not gate.allowed(1.)
    assert len(sent) == 1


def test_disabled_entry_preserves_immediate_walk(hybrid_gait):
    gait, sent, _ = hybrid_gait
    gait.entry_duration = 0.
    gate = gait.output_gate
    gait.on_controller_mode(SimpleNamespace(data='rl'))
    gate.update(states(*RL), 1., gate.generation)
    gait.control(1.)
    assert gait.walking
    assert len(sent) == 1


def test_send_suppresses_all_actual_publishers_until_authorized(monkeypatch):
    import numpy as np
    from me332_go2 import rl_node

    class Publisher:
        def __init__(self):
            self.messages = []
        def publish(self, message):
            self.messages.append(message)

    gate = RLOutputGate(hybrid=True)
    fake = SimpleNamespace(output_gate=gate, gains=[Publisher(), Publisher()],
                           publisher=Publisher(), output=list(range(12)),
                           policy=SimpleNamespace(cfg={'kps': [10.]*12, 'kds': [1.]*12}))
    monkeypatch.setattr(rl_node.time, 'monotonic', lambda: 1.)
    rl_node.RLGait.send(fake, np.zeros(12))
    assert all(not p.messages for p in [*fake.gains, fake.publisher])
    gate.set_mode('rl')
    gate.update(states(*RL), 1., gate.generation)
    rl_node.RLGait.send(fake, np.zeros(12), walking=True)
    assert all(len(p.messages) == 1 for p in [*fake.gains, fake.publisher])
    gate.set_mode('transition')
    rl_node.RLGait.send(fake, np.ones(12))
    assert all(len(p.messages) == 1 for p in [*fake.gains, fake.publisher])


def test_controller_service_loss_timeout_and_stale_response_fail_closed(monkeypatch):
    from me332_go2 import rl_node
    class Future:
        def __init__(self):
            self.ready = False
            self.response = None
        def done(self):
            return self.ready
        def result(self):
            return self.response
    class Client:
        def __init__(self):
            self.ready = True
            self.futures = []
        def service_is_ready(self):
            return self.ready
        def call_async(self, request):
            future = Future()
            self.futures.append(future)
            return future
        def remove_pending_request(self, future):
            pass
    current = [1.]
    monkeypatch.setattr(rl_node.time, 'monotonic', lambda: current[0])
    gate = RLOutputGate(hybrid=True)
    gate.set_mode('rl')
    fake = SimpleNamespace(output_gate=gate, controller_query=None, controller_client=Client())
    rl_node.RLGait.check_controllers(fake)
    first = fake.controller_client.futures[-1]
    first.response = SimpleNamespace(controller=states(*RL))
    first.ready = True
    current[0] = 1.1
    rl_node.RLGait.check_controllers(fake)
    assert gate.allowed(1.1)
    current[0] = 1.7
    assert not gate.allowed(1.7)
    rl_node.RLGait.check_controllers(fake)
    assert not gate.allowed(1.7)
    gate.set_mode('champ')
    gate.set_mode('rl')
    old = fake.controller_client.futures[-1]
    old.response = SimpleNamespace(controller=states(*RL))
    old.ready = True
    current[0] = 1.8
    rl_node.RLGait.check_controllers(fake)
    assert not gate.allowed(1.8)
    fake.controller_client.futures[-1].ready = True
    fake.controller_client.futures[-1].response = None
    current[0] = 1.9
    rl_node.RLGait.check_controllers(fake)
    assert not gate.allowed(1.9)
    fake.controller_client.ready = False
    current[0] = 2.5
    rl_node.RLGait.check_controllers(fake)
    assert not gate.allowed(2.5)
