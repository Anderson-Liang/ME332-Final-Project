"""Controller mode is published only after strict, exclusive readback."""
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
from controller_manager_msgs.srv import SwitchController

from me332_nav.hybrid_control import SWITCH_TIMEOUT, VerifiedHybridSwitch


def completed(value):
    future = Future()
    future.set_result(value)
    return future


class Manager:
    def __init__(self, active, events, bad_readback=False):
        self.active = set(active)
        self.events = events
        self.bad_readback = bad_readback
        self.list = SimpleNamespace(service_is_ready=lambda: True, call_async=self.read)
        self.switch = SimpleNamespace(service_is_ready=lambda: True, call_async=self.change)

    def read(self, request):
        self.events.append('read')
        return completed(SimpleNamespace(controller=[SimpleNamespace(name=name, state='active')
                                                      for name in self.active]))

    def change(self, request):
        assert request.strictness == SwitchController.Request.STRICT
        self.events.append('switch')
        self.active.update(request.activate_controllers)
        if not self.bad_readback:
            self.active.difference_update(request.deactivate_controllers)
        return completed(SimpleNamespace(ok=True))


def test_switch_stops_before_transition_and_confirms_exclusive_ownership():
    events = []
    manager = Manager(['joint_group_effort_controller'], events)
    clock = [10.]
    switch = VerifiedHybridSwitch(manager.switch, manager.list,
        zero=lambda: events.append('zero'), mode=lambda value: events.append(value),
        now=lambda: clock[0])
    switch.start('rl')
    assert events[:2] == ['zero', 'transition']
    clock[0] += .2
    for _ in range(5):
        switch.poll()
    assert events.index('zero') < events.index('switch')
    assert events[-1] == 'rl'
    assert events.count('read') == 2
    assert switch.current == 'rl'


def test_bad_readback_never_publishes_target_controller_mode():
    events = []
    manager = Manager(['joint_group_effort_controller'], events, bad_readback=True)
    clock = [10.]
    switch = VerifiedHybridSwitch(manager.switch, manager.list,
        zero=lambda: events.append('zero'), mode=events.append, now=lambda: clock[0])
    switch.start('rl')
    clock[0] += .2
    with pytest.raises(RuntimeError, match='exclusive'):
        for _ in range(5):
            switch.poll()
    assert 'rl' not in events
    assert switch.current is None


def test_failure_reports_the_last_successful_controller_manager_readback():
    events = []
    manager = Manager(['stair_leg_controller', 'rl_kp', 'rl_kd'], events)
    clock = [10.]
    settled, support = [False], [True]
    handoff = SimpleNamespace(begin=lambda _target: None, prepared=lambda: True,
        settled=lambda: settled[0], cancel=lambda: None)

    def guard():
        if not support[0]:
            raise RuntimeError('landing support became unsafe')

    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
        mode=events.append, guard=guard, now=lambda: clock[0], handoff=handoff)
    switch.start('champ')
    clock[0] += .2
    for _ in range(4):
        assert not switch.poll()
    assert switch.active == {'joint_group_effort_controller'}

    settled[0] = True
    clock[0] += .1
    assert not switch.poll()
    assert switch.stage == 'final_result'
    clock[0] += .1
    support[0] = False
    with pytest.raises(RuntimeError, match='landing support became unsafe') as error:
        switch.poll()

    message = str(error.value)
    assert 'controller_manager_last_readback=' in message
    assert 'joint_group_effort_controller' in message
    assert 'final_result' in message
    assert switch.target is None
    assert switch.last_failure_snapshot['last_confirmed_mode'] == 'champ'
    assert switch.last_failure_snapshot['active_controllers'] == ['joint_group_effort_controller']
    # The final ownership query has been issued but has not yet returned when
    # the support guard fails. The newest confirmed readback is therefore the
    # preceding post-switch query.
    assert switch.last_failure_snapshot['readback_stage'] == 'after_result'


def test_start_clears_a_previous_failure_snapshot():
    events = []
    manager = Manager(['joint_group_effort_controller'], events)
    clock = [10.]
    problem = [True]

    def guard():
        if problem[0]:
            raise RuntimeError('support unavailable')

    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
                                  mode=events.append, guard=guard, now=lambda: clock[0])
    switch.start('rl')
    clock[0] += .2
    with pytest.raises(RuntimeError, match='support unavailable'):
        switch.poll()
    assert switch.last_failure_snapshot is not None

    problem[0] = False
    switch.start('rl')
    assert switch.last_failure_snapshot is None


def test_champ_autostart_is_adopted_without_a_controller_manager_switch():
    events = []
    manager = Manager([], events)
    clock = [10.]
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: events.append('zero'),
                                  mode=events.append, now=lambda: clock[0])

    switch.start('champ')
    clock[0] += .2
    switch.poll()  # Request the first controller-state read.
    switch.poll()  # No gait is active yet, so keep waiting for launch-time CHAMP autostart.

    assert 'switch' not in events
    assert events.count('transition') == 1
    manager.active.add('joint_group_effort_controller')
    clock[0] += .2
    for _ in range(4):
        switch.poll()

    assert events.count('switch') == 0
    assert events[-1] == 'champ'
    assert switch.current == 'champ'


def test_rl_switch_waits_for_a_gait_autostart_before_requesting_activation():
    events = []
    manager = Manager([], events)
    clock = [10.]
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: events.append('zero'),
                                  mode=events.append, now=lambda: clock[0])

    switch.start('rl')
    clock[0] += .2
    switch.poll()
    switch.poll()
    assert 'switch' not in events

    manager.active.add('joint_group_effort_controller')
    clock[0] += .2
    for _ in range(6):
        switch.poll()

    assert events.count('switch') == 1
    assert events[-1] == 'rl'
    assert switch.current == 'rl'


def test_active_gait_with_unavailable_switch_service_times_out():
    events = []
    manager = Manager(['joint_group_effort_controller'], events)
    manager.switch.service_is_ready = lambda: False
    clock = [10.]
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: events.append('zero'),
                                  mode=events.append, now=lambda: clock[0])

    switch.start('rl')
    clock[0] += .2
    switch.poll()
    switch.poll()  # CHAMP is active, so this is now a real switch waiting on its service.
    clock[0] += 12.1

    with pytest.raises(RuntimeError, match='controller manager timeout'):
        switch.poll()
    assert events[-1] == 'transition'


def test_waiting_for_manager_times_out_with_output_disabled():
    events = []
    clock = [10.]
    unavailable = SimpleNamespace(service_is_ready=lambda: False)
    switch = VerifiedHybridSwitch(unavailable, unavailable, zero=lambda: events.append('zero'),
                                  mode=events.append, now=lambda: clock[0])
    switch.start('champ')
    clock[0] = 80.
    with pytest.raises(RuntimeError, match='no gait controller became active'):
        switch.poll()
    assert events[-1] == 'transition'


@pytest.mark.parametrize('sim_seconds, wall_seconds, succeeds', [
    (2.2, 14., True), (4.1, 8., False), (.1, 31., True), (0., 31., False)])
def test_measured_landing_uses_sim_time_but_still_bounds_stalled_support(
        sim_seconds, wall_seconds, succeeds):
    events = []
    manager = Manager(['stair_leg_controller', 'rl_kp', 'rl_kd'], events)
    wall, sim, settled = [0.], [70.], [False]
    handoff = SimpleNamespace(begin=lambda target: None, prepared=lambda: True,
                              settled=lambda: settled[0], cancel=lambda: None)
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
                                  mode=events.append, now=lambda: wall[0], handoff=handoff,
                                  settle_clock=lambda: sim[0])
    switch.start('champ')
    wall[0] = .2
    for _ in range(4):
        assert not switch.poll()
    assert manager.active == {'joint_group_effort_controller'}
    assert 'transition' in events and 'champ' not in events
    wall[0] += wall_seconds
    sim[0] += sim_seconds
    settled[0] = True
    if succeeds:
        assert not switch.poll()
        assert switch.poll()
        assert events[-1] == 'champ'
        assert events.count('read') == 3
    else:
        with pytest.raises(RuntimeError, match='timeout'):
            switch.poll()
        assert 'champ' not in events


def test_guard_failure_during_switch_keeps_output_disabled():
    events = []
    manager = Manager(['joint_group_effort_controller'], events)
    clock = [10.]
    problem = [False]
    def guard():
        if problem[0]:
            raise RuntimeError('cargo lost')
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: events.append('zero'),
                                  mode=events.append, guard=guard, now=lambda: clock[0])
    switch.start('rl')
    problem[0] = True
    with pytest.raises(RuntimeError, match='cargo lost'):
        switch.poll()
    assert 'rl' not in events
    assert events[-1] == 'transition'


def test_target_mode_waits_for_measured_preparation_ramp_and_recovered_support():
    events = []
    manager = Manager(['stair_leg_controller', 'rl_kp', 'rl_kd'], events)
    clock = [10.]
    prepared, settled, support = [False], [False], [True]
    handoff = SimpleNamespace(begin=lambda target: events.append('prepare-'+target),
        prepared=lambda: prepared[0], settled=lambda: settled[0], cancel=lambda: None)
    switch = VerifiedHybridSwitch(manager.switch, manager.list,
        zero=lambda: events.append('zero'), mode=events.append,
        guard=lambda: support[0], now=lambda: clock[0], handoff=handoff)
    switch.start('champ')
    clock[0] += .2
    for _ in range(6):
        assert not switch.poll()
    assert 'switch' not in events
    prepared[0] = True
    for _ in range(4):
        assert not switch.poll()
    assert manager.active == {'joint_group_effort_controller'}
    support[0] = False
    settled[0] = True
    assert not switch.poll()
    assert 'champ' not in events
    support[0] = True
    for _ in range(3):
        switch.poll()
    assert events[-1] == 'champ'


def test_ownership_is_read_back_again_after_the_joint_ramp():
    events = []
    manager = Manager(['stair_leg_controller', 'rl_kp', 'rl_kd'], events)
    clock, settled = [10.], [False]
    handoff = SimpleNamespace(begin=lambda target: None, prepared=lambda: True,
        settled=lambda: settled[0], cancel=lambda: events.append('abort'))
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
        mode=events.append, now=lambda: clock[0], handoff=handoff)
    switch.start('champ')
    clock[0] += .2
    for _ in range(4):
        assert not switch.poll()
    assert manager.active == {'joint_group_effort_controller'}
    manager.active.add('stair_leg_controller')
    settled[0] = True
    with pytest.raises(RuntimeError, match='exclusive'):
        for _ in range(3):
            switch.poll()
    assert 'champ' not in events
    assert 'abort' in events


def test_an_already_active_controller_still_releases_a_previous_pose_hold():
    events = []
    manager = Manager(['joint_group_effort_controller'], events)
    clock, settled = [10.], [False]
    handoff = SimpleNamespace(begin=lambda target: events.append('prepare-'+target),
        prepared=lambda: True, settled=lambda: settled[0], cancel=lambda: None)
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
        mode=events.append, now=lambda: clock[0], handoff=handoff)
    switch.start('champ')
    clock[0] += .2
    for _ in range(4):
        assert not switch.poll()
    assert 'prepare-champ' in events
    assert 'champ' not in events
    settled[0] = True
    for _ in range(4):
        switch.poll()
    assert events[-1] == 'champ'
    assert 'switch' not in events


def test_champ_joint_ramp_timeout_tracks_slow_sim_time_progress():
    events = []
    manager = Manager(['joint_group_effort_controller'], events)
    wall, sim, settled = [0.], [0.], [False]
    handoff = SimpleNamespace(begin=lambda _target: None, prepared=lambda: True,
                              settled=lambda: settled[0], cancel=lambda: None)
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
                                  mode=events.append, now=lambda: wall[0], handoff=handoff,
                                  settle_clock=lambda: sim[0])

    switch.start('champ')
    wall[0] = .2
    assert not switch.poll()
    assert not switch.poll()
    assert switch.stage == 'settling'

    for _ in range(8):
        wall[0] += 3.
        sim[0] += .12
        assert not switch.poll()
    assert wall[0] > SWITCH_TIMEOUT
    assert switch.stage == 'settling'
    assert 'champ' not in events

    wall[0] += 3.
    sim[0] += .12
    settled[0] = True
    assert not switch.poll()
    assert switch.poll()
    assert switch.current == 'champ'
    assert events[-1] == 'champ'


def test_waiting_on_preparation_does_not_refresh_an_old_manager_readback():
    events = []
    manager = Manager(['stair_leg_controller', 'rl_kp', 'rl_kd'], events)
    clock = [0.]
    handoff = SimpleNamespace(begin=lambda target: None, prepared=lambda: False,
                              cancel=lambda: None)
    switch = VerifiedHybridSwitch(manager.switch, manager.list, zero=lambda: None,
                                  mode=events.append, now=lambda: clock[0], handoff=handoff)
    switch.start('champ')
    clock[0] = .2
    assert not switch.poll()
    assert not switch.poll()
    clock[0] = 1.2
    assert not switch.poll()
    assert events.count('read') == 1
    snapshot = switch._failure_snapshot()
    assert snapshot['readback_age_s'] == 1.
    assert snapshot['last_confirmed_mode'] == 'rl'
    assert snapshot['readback_stage'] == 'before_result'
