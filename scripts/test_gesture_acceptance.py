"""Check isolation of the gesture acceptance observer and launched simulator."""

import importlib.util
import io
import json
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location('gesture_acceptance', Path(__file__).with_name('gesture_acceptance.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_joint_replay_keeps_finite_measured_angles_at_simulation_times():
    node = SimpleNamespace(joint_samples=[])
    def deliver(ms, positions):
        message = SimpleNamespace(name=['FR_hip_joint'], position=positions, header=SimpleNamespace(
            stamp=SimpleNamespace(sec=2, nanosec=ms*1_000_000)))
        module.GestureObserver.on_joints(node, message)
    deliver(0, [.1])
    deliver(1, [.11])
    deliver(50, [])
    deliver(52, [float('nan')])
    deliver(75, [.18])
    assert node.joint_samples == [
        dict(sim_s=2., positions={'FR_hip_joint': .1}),
        dict(sim_s=2.075, positions={'FR_hip_joint': .18})]


@pytest.mark.parametrize('gui', [False, True])
def test_observer_and_launch_use_the_same_domain(tmp_path, gui):
    class Process:
        def poll(self):
            return 0

    class Executor:
        def add_node(self, node):
            pass

        def remove_node(self, node):
            pass

    class Observer:
        def __init__(self):
            self.poses = []
            self.events = []

        def destroy_node(self):
            pass

    output = tmp_path / 'run'
    with patch.object(module.subprocess, 'Popen', return_value=Process()) as popen, \
         patch.object(module.rclpy, 'init') as init, patch.object(module.rclpy, 'ok', return_value=False), \
         patch.object(module, 'GestureObserver', Observer), patch.object(module, 'SingleThreadedExecutor', Executor), \
         patch.object(module, 'stop_process', return_value={'groups': [], 'remaining_groups': []}), \
         patch.object(module, 'wait_http_idle', side_effect=TimeoutError('simulator unavailable')):
        args = ['--output', str(output), '--ros-domain-id', '73']
        assert module.main(args + (['--gui'] if gui else [])) == 1
    init.assert_called_once_with(args=[], domain_id=73)
    command = popen.call_args.args[0]
    env = popen.call_args.kwargs['env']
    result = json.loads((output / 'result.json').read_text())
    assert env['ROS_DOMAIN_ID'] == result['ros_domain_id'] == '73'
    assert 'ros_domain_id:=73' in command
    assert f'gui:={str(gui).lower()}' in command
    assert 'enable_osmo:=false' in command
    assert f'walk_distance_m:={0.50 if gui else 0.24}' in command
    assert f'walk_speed_mps:={0.18 if gui else 0.12}' in command
    assert f'gz_partition:={env["GZ_PARTITION"]}' in command
    assert result['gz_partition'] == env['GZ_PARTITION']


@pytest.mark.parametrize('gesture,z', [('stand', .241), ('crouch', .234)])
def test_posture_accepts_champ_relative_height(gesture, z):
    module.verify_posture(gesture, .245, {'z': z})


@pytest.mark.parametrize('gesture,z', [('stand', .238), ('crouch', .238),
                                      ('stand', float('nan')), ('crouch', float('inf'))])
def test_posture_rejects_an_unreached_or_invalid_relative_height(gesture, z):
    with pytest.raises(RuntimeError):
        module.verify_posture(gesture, .245, {'z': z})


@pytest.mark.parametrize('busy', [True, None, 0])
def test_http_idle_waits_until_the_reset_lease_is_explicitly_released(busy):
    initial = {'phase': 'idle', 'pose': {'z': .245}, 'gait': 'idle', 'busy': busy}
    ready = dict(initial, busy=False)
    responses = [io.BytesIO(json.dumps(value).encode()) for value in (initial, ready)]
    with patch.object(module.urllib.request, 'urlopen', side_effect=responses) as opening, \
         patch.object(module.time, 'sleep'):
        assert module.wait_http_idle('http://localhost/state', 2.) == ready
    assert opening.call_count == 2


def controller_fixture(states):
    response = SimpleNamespace(controller=[SimpleNamespace(name=name, state=state)
                                          for name, state in states.items()])
    future = SimpleNamespace(done=lambda: True, result=lambda: response)
    client = SimpleNamespace(srv_name='/controller_manager/list_controllers',
                             wait_for_service=lambda **_: True, call_async=lambda _: future)
    return SimpleNamespace(controllers=client), SimpleNamespace(spin_once=lambda **_: None)


def test_actual_controller_readback_records_exclusive_champ_ownership():
    states = {'joint_group_effort_controller': 'active', 'stair_leg_controller': 'inactive',
              'rl_kp': 'inactive', 'rl_kd': 'inactive', 'arm_controller': 'active'}
    observer, executor = controller_fixture(states)
    snapshot = module.controller_snapshot(observer, executor)
    assert snapshot['states'] == states


@pytest.mark.parametrize('other', ['stair_leg_controller', 'rl_kp', 'rl_kd'])
def test_actual_controller_readback_rejects_any_active_rl_controller(other):
    observer, executor = controller_fixture({'joint_group_effort_controller': 'active', other: 'active'})
    with pytest.raises(RuntimeError, match='CHAMP'):
        module.controller_snapshot(observer, executor)


def test_actual_controller_readback_rejects_missing_champ():
    observer, executor = controller_fixture({'stair_leg_controller': 'inactive'})
    with pytest.raises(RuntimeError, match='CHAMP'):
        module.controller_snapshot(observer, executor)


def test_each_successful_gesture_keeps_actual_controller_snapshots():
    observer, executor = controller_fixture({'joint_group_effort_controller': 'active'})
    observer.events = []
    observer.owner = 'none'
    observer.pose = {'z': .245}
    observer.request = SimpleNamespace(publish=lambda message: observer.events.append(
        {'gesture': message.data, 'state': 'succeeded'}))
    evidence = module.request_gesture(observer, executor, 'stand')
    assert [item['stage'] for item in evidence['controller_checks']] == ['before', 'after']
    assert all(item['states']['joint_group_effort_controller'] == 'active'
               for item in evidence['controller_checks'])
    assert evidence['pose_before'] == evidence['pose_after'] == {'z': .245}


def test_video_observer_never_publishes_the_expected_motion():
    observer, executor = controller_fixture({'joint_group_effort_controller': 'active'})
    observer.events = []
    observer.owner = 'none'
    observer.pose = {'z': .245}
    observer.request = SimpleNamespace(publish=lambda _: pytest.fail('Injected expected gesture'))
    def recognize():
        if not observer.events:
            observer.events.append({'gesture': 'summon', 'state': 'succeeded'})
    replay = SimpleNamespace(poll=recognize)
    assert module.request_gesture(observer, executor, 'summon', replay=replay)['state'] == 'succeeded'


@pytest.mark.parametrize('gesture,distance', [('summon', -.25), ('dismiss', .25),
                                             ('dismiss', -.19), ('summon', float('nan'))])
def test_gesture_walk_requires_measured_signed_progress(gesture, distance):
    with pytest.raises(RuntimeError, match='displacement'):
        module.verify_action(dict(gesture=gesture, displacement_m=distance), .237)


def test_replay_trace_requires_exactly_one_acknowledged_fresh_command(tmp_path):
    trace = tmp_path / 'summon.jsonl'
    row = dict(command='summon', prediction='summon', gesture_hand='right', fresh_hand_motion=True,
               tracking_valid=True, go2_ready=True, ros_delivery='acknowledged')
    trace.write_text(json.dumps(row))
    assert module.verified_prediction(trace, 'summon') == row
    for rows in ([], [row, row], [dict(row, ros_delivery='unconfirmed')],
                 [dict(row, fresh_hand_motion=False)], [dict(row, prediction='dismiss')]):
        trace.write_text('\n'.join(map(json.dumps, rows)))
        with pytest.raises(RuntimeError, match='recognition'):
            module.verified_prediction(trace, 'summon')


def test_nested_launch_sessions_are_included_without_unrelated_groups():
    rows = '10 1 10\n11 10 11\n12 11 11\n13 12 13\n14 1 14\n'
    with patch.object(module.subprocess, 'check_output', return_value=rows), \
         patch.object(module.os, 'getpgrp', return_value=99):
        assert module.descendant_groups(10) == {10, 11, 13}


def test_cleanup_still_stops_nested_groups_after_the_launcher_exited():
    signals = []

    def kill(group, sig):
        signals.append((group, sig))
        if sig == 0:
            raise ProcessLookupError

    process = SimpleNamespace(pid=10, poll=lambda: 0, wait=lambda **_: 0)
    with patch.object(module, 'descendant_groups', return_value={10, 11}), \
         patch.object(module.os, 'killpg', side_effect=kill), patch.object(module.time, 'sleep'):
        cleanup = module.stop_process(process)
    assert (11, signal.SIGINT) in signals
    assert (10, signal.SIGINT) in signals
    assert cleanup['remaining_groups'] == []


def test_running_launch_forwards_first_interrupt_itself():
    from unittest.mock import Mock
    process = Mock(pid=12345)
    process.poll.return_value = None
    with patch.object(module, 'descendant_groups', return_value={12345, 12346}), \
         patch.object(module.os, 'killpg', side_effect=ProcessLookupError), patch.object(module.time, 'sleep'):
        module.stop_process(process)
    process.send_signal.assert_called_once_with(signal.SIGINT)
