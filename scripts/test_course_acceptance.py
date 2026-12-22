"""Checks for the standard-world runner. No model or Gazebo required here."""
import json
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import course_acceptance as course


def test_cli_reloads_python_when_workspace_changes_ros_library_search_path(monkeypatch):
    import runpy
    import sys
    import ros_environment

    def load(_):
        monkeypatch.setenv('LD_LIBRARY_PATH', '/workspace/ros/lib')

    monkeypatch.setenv('LD_LIBRARY_PATH', '/system/ros/lib')
    monkeypatch.setattr(ros_environment, 'load_workspace_environment', load)
    monkeypatch.setattr(sys, 'argv', [course.__file__, '--help'])
    restart = Mock(side_effect=SystemExit(0))
    monkeypatch.setattr(course.os, 'execv', restart)
    with pytest.raises(SystemExit):
        runpy.run_path(course.__file__, run_name='__main__')
    restart.assert_called_once_with(sys.executable, [sys.executable, course.__file__, '--help'])


def test_mode_readback_uses_odometry_time_when_request_started():
    pending = Future()
    node = SimpleNamespace(started=0., events=[], status_topic='stairs_status',
                           end_sim_time=12.3, controller_readbacks=[],
                           controllers=SimpleNamespace(call_async=lambda request: pending))
    course.Recorder.observe(node, 'hybrid/controller_mode', SimpleNamespace(data='rl'))
    node.end_sim_time = 12.4
    pending.set_result(SimpleNamespace(controller=[]))
    assert node.controller_readbacks[0].get('stamp_s') == 12.3
    course.Recorder.observe(node, 'hybrid/controller_mode', SimpleNamespace(data='transition'))
    assert node.events[-1].get('stamp_s') == 12.4


def readback(mode, stamp):
    champ, rl = ('active', 'inactive') if mode == 'champ' else ('inactive', 'active')
    return dict(mode=mode, stamp_s=stamp, states=dict(
        joint_group_effort_controller=champ, stair_leg_controller=rl, rl_kp=rl, rl_kd=rl))


def test_empty_stairs_require_exclusive_rl_from_first_contact_through_landing():
    start, climb, ground = readback('champ', 1.), readback('rl', 9.), readback('champ', 17.)
    records = [start, climb, ground]
    transition = dict(topic='hybrid/controller_mode', data='transition', stamp_s=16.)
    events = [dict(transition, stamp_s=None), dict(transition, stamp_s=8.), transition]
    contacts = [10., 11., 12., 13., 14., 15.]
    course.verify_stair_control(records, events, contacts)
    for bad in (records[1:], records[:-1],
                [start, climb, readback('champ', 12.), readback('rl', 13.), ground],
                [start, readback('rl', 10.2), ground],
                [start, climb, readback('champ', 14.)],
                [start, climb, readback('champ', None)],
                [start, dict(climb, states=dict(climb['states'], rl_kp='inactive')), ground]):
        with pytest.raises(ValueError):
            course.verify_stair_control(bad, events, contacts)
    with pytest.raises(ValueError):
        course.verify_stair_control(records, [*events, dict(transition, stamp_s=12.)], contacts)


def write_delivery_observations(tmp_path):
    """Synthetic foot and cargo samples with first contact at 2 s and landing at 4 s."""
    from me332_go2.stairs import FOOT_RADIUS, JOINTS, LEGS, feet_from_joints
    from standard_evidence import OBJECTS, WEST

    joints = dict(zip(JOINTS, [0., .9, -1.8]*4))
    foot = feet_from_joints(list(joints.values()))[0]
    trace = []
    with (tmp_path/'contacts.csv').open('w') as stream:
        stream.write('sim_ns,FR,FL,RR,RL,other\n')
        names = ['tread_05', 'tread_04', 'tread_03', 'tread_02', 'tread_01', 'link']
        for i, (name, surface) in enumerate(zip(names, WEST.surfaces)):
            x = WEST.origin[0] - (surface.left+surface.right)/2 + foot.x
            for tick in range(80):
                ns = (2000+i*400+tick*5)*1_000_000
                stream.write(f'{ns},{name},{name},{name},{name},\n')
                if tick % 12 == 0:
                    t = ns*1.e-9
                    trace.append(dict(stamp_s=t, joint_stamp_s=t, load_stamp_s=t,
                                      xyz_m=[x, -3.6, surface.height+FOOT_RADIUS-foot.z],
                                      quaternion_xyzw=[0., 0., 1., 0.], leg_joint_positions_rad=joints,
                                      foot_loads_n={leg+'_foot_force': 40. for leg in LEGS}))
    objects = []
    for i in range(61):
        x = max(-3.5, min(0., -.1*(i-8)))
        poses = {name: [*xy, .045] for name, _, xy in OBJECTS.values()}
        poses['arm_base'] = [x, -3.6, .54 if -2.9 <= x <= -1.58 else .24]
        if i >= 5:
            poses['start_red_ball'] = [x-.4, -3.6, .60] if i < 46 else [-3.9, -3.6, .045]
        objects.append([.1*i, 'start_red_ball' if 5 <= i < 46 else 'empty', poses])
    course.save(tmp_path/'observations.json', objects)
    return trace


def test_stair_recorder_keeps_short_loaded_windows_during_rl():
    from me332_go2.stairs import FOOT_RADIUS, JOINTS, LEGS, feet_from_joints
    from nav_msgs.msg import Odometry
    from standard_evidence import WEST

    joints = dict(zip(JOINTS, [0., .9, -1.8]*4))
    foot = feet_from_joints(list(joints.values()))[0]
    node = SimpleNamespace(status_topic='stairs_status', controller_readbacks=[readback('rl', 0.)],
                           leg_positions=joints, foot_loads={leg+'_foot_force': 40. for leg in LEGS},
                           start_sim_time=None, final=None, samples=0, distance=0., trace=[])
    msg = Odometry()
    msg.pose.pose.orientation.z = 1.
    msg.pose.pose.orientation.w = 0.

    def record(tick):
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(tick * 34_000_000, 10**9)
        node.joint_stamp = node.load_stamp = tick * .034
        course.Recorder.odometry(node, msg)

    for surface in WEST.surfaces:
        p = msg.pose.pose.position
        p.x = WEST.origin[0] - (surface.left+surface.right)/2 + foot.x
        p.y, p.z = WEST.origin[1], surface.height + FOOT_RADIUS - foot.z
        # Four successive frames span 102 ms. Keeping every second frame loses this support.
        for _ in range(4 if surface.name == 'descending_2' else 6):
            record(node.samples)
    supports = course.loaded_steps(node.trace)
    assert [r['surface'] for r in supports][-3:] == [
        'descending_1', 'descending_2', 'descending_3']
    with pytest.raises(ValueError, match='descending_2'):
        course.loaded_steps(node.trace[::2])
    # Dropping the last loaded frame leaves only 68 ms on the second step.
    with pytest.raises(ValueError, match='descending_2'):
        course.loaded_steps([r for r in node.trace if r['stamp_s'] != supports[-2]['sim_s']])
    node.controller_readbacks.append(readback('champ', node.end_sim_time))
    recorded = len(node.trace)
    record(node.samples)
    assert len(node.trace) == recorded


def test_delivery_metrics_require_uninterrupted_rl_during_foot_contacts(tmp_path):
    trace = write_delivery_observations(tmp_path)

    def measure(records, events=()):
        course.save(tmp_path/'observer.json', dict(trajectory=trace, sim_s=6., odom_samples=len(trace),
                                                  events=events, controller_readbacks=records))
        return course.metrics('start_red_ball', tmp_path)

    start, climb, ground = readback('champ', 1.), readback('rl', 1.9), readback('champ', 4.3)
    records = [start, climb, ground]
    assert measure(records)['modes'] == ['champ', 'rl', 'champ']
    for bad in ([start, climb, readback('champ', 2.6), readback('rl', 3.), ground],
                [start, readback('rl', 2.1), ground], [start, climb, readback('champ', 3.9)]):
        with pytest.raises(ValueError):
            measure(bad)
    with pytest.raises(ValueError):
        measure(records, [dict(topic='hybrid/controller_mode', data='transition', stamp_s=2.9)])


def test_flat_gui_runs_the_two_worlds_in_order_and_keeps_individual_runs(tmp_path):
    def chosen(*args):
        return course.cases(course.parse_args(['flat', *args]))

    assert chosen('--gui') == chosen('--map', 'both') == ['flat', 'backtrack']
    assert chosen() == chosen('--gui', '--map', 'standard') == ['flat']
    assert chosen('--map', 'backtrack') == ['backtrack']
    with pytest.raises(SystemExit):
        course.parse_args(['stairs', '--gui', '--map', 'both'])
    first, second = [course.launch_command(case, tmp_path, True) for case in chosen('--gui')]
    assert f'world:={course.FLAT}' in first
    assert f'world:={course.BACKTRACK}' in second
    # The navigation stack receives no per-map options or waypoints.
    assert [s for s in first if not s.startswith('world:=')] == [
        s for s in second if not s.startswith('world:=')]


@pytest.mark.parametrize('fail_first', [True, False])
def test_double_demo_waits_for_cleanup_and_isolates_map_sessions(tmp_path, monkeypatch, fail_first):
    from contextlib import contextmanager

    calls = []
    domains = []

    @contextmanager
    def mock_scene(cmd, output):
        domains.append((course.os.environ['ROS_DOMAIN_ID'], course.os.environ['GZ_PARTITION']))
        calls.append(('open', output.name))
        try:
            yield Mock()
        finally:
            calls.append(('close', output.name))
            if fail_first:
                raise RuntimeError('incomplete cleanup')

    @contextmanager
    def observer(case, output):
        yield SimpleNamespace(outcome='succeeded')

    monkeypatch.setattr(course.os, 'environ', course.os.environ.copy())
    monkeypatch.setattr(course, 'local_ros_domains', set)
    monkeypatch.setattr(course, 'observe', observer)
    monkeypatch.setattr(course, 'loopback_port', lambda: 12345)
    monkeypatch.setattr(course, 'wait_for_scene', lambda process, check, timeout: check())
    monkeypatch.setattr(course, 'launch', mock_scene)
    monkeypatch.setattr(course, 'metrics', lambda case, path: {})
    monkeypatch.setattr(course, 'verify_worlds', lambda *args: {})
    out = tmp_path/'run'
    assert course.main(['flat', '--gui', '--output', str(out)]) == int(fail_first)
    expected = [('open', 'flat'), ('close', 'flat')]
    if not fail_first:
        expected += [('open', 'backtrack'), ('close', 'backtrack')]
        assert domains[0][0] != domains[1][0] and domains[0][1] != domains[1][1]
    assert calls == expected
    summary = json.loads((out/'summary.json').read_text())
    assert summary['flat_maps'] == ['flat', 'backtrack']
    assert str(course.BACKTRACK.relative_to(course.ROOT)) in summary['worlds']


def test_automated_trials_use_the_selected_world_and_no_new_video(tmp_path, monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '61')
    flat = course.launch_command('flat', tmp_path, False)
    assert flat[3] == 'standard_flat.launch.py'
    assert f'world:={course.FLAT}' in flat
    assert '--noninteractive' in flat
    assert '--noninteractive' in course.launch_command('flat', tmp_path, True)
    steps = course.launch_command('stairs', tmp_path, True)
    assert steps[3] == 'standard_maze_demo.launch.py'
    assert 'record:=false' in steps and 'gui:=true' in steps
    assert f'output:={tmp_path/"scene"}' in steps
    gestures = course.launch_command('gesture', tmp_path, True)
    assert '--heldout-report' in gestures and '--gui' in gestures
    assert any(s.endswith('gesture_acceptance.py') for s in gestures)
    assert '--audio' not in gestures


@pytest.mark.parametrize('extra, device', [([], 0), (['--camera', '2'], 2)])
def test_gesture_gui_launches_only_live_control_and_never_scores_a_demo(
        tmp_path, monkeypatch, extra, device):
    from contextlib import contextmanager

    output = tmp_path/'live'
    commands = []

    @contextmanager
    def fake_launch(command, directory):
        commands.append(command)
        (directory/'launch.log').write_text('')
        yield SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(course.Path, 'is_char_device', lambda path: str(path) == f'/dev/video{device}')
    monkeypatch.setattr(course, 'verify_worlds', lambda *_: pytest.fail('Live gestures need no maze'))
    monkeypatch.setattr(course, 'launch', fake_launch)
    monkeypatch.setattr(course, 'os', SimpleNamespace(environ={}, getpid=lambda: 12345))
    assert course.main(['gesture', '--gui', *extra, '--output', str(output)]) == 0
    command, = commands
    assert command[:4] == ['ros2', 'launch', 'me332_project', 'gesture_demo.launch.py']
    env = course.os.environ
    assert 'ME332_MAZE_VIEW' not in env
    assert {'gui:=true', 'enable_osmo:=true', f'camera:={device}',
            'walk_speed_mps:=0.18', f'workspace_root:={course.ROOT}'} <= set(command)
    assert env['ROS_AUTOMATIC_DISCOVERY_RANGE'] == 'LOCALHOST'
    assert env['GZ_PARTITION'] == f'me332_course_12345_{env["ROS_DOMAIN_ID"]}'
    assert not any(item.startswith('port:=') for item in command)
    assert not any(item.startswith('walk_distance_m:=') for item in command)
    assert not any('replay' in item or 'heldout' in item for item in command)
    assert not (output/'summary.json').exists()


def test_missing_camera_still_starts_live_preview_and_gazebo(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    monkeypatch.setattr(course.Path, 'is_char_device', lambda path: False)
    monkeypatch.setattr(course, 'loopback_port', lambda: pytest.fail('No semantic server needed'))
    monkeypatch.setattr(course, 'os', SimpleNamespace(environ={}, getpid=lambda: 12346))
    commands = []

    @contextmanager
    def fake_launch(command, directory):
        commands.append(command)
        (directory/'launch.log').write_text('CAMERA_UNAVAILABLE camera=0; showing black preview\n')
        yield SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(course, 'launch', fake_launch)
    output = tmp_path/'no-camera'
    assert course.main(['gesture', '--gui', '--output', str(output)]) == 0
    command, = commands
    assert command[:4] == ['ros2', 'launch', 'me332_project', 'gesture_demo.launch.py']
    assert {'gui:=true', 'enable_osmo:=true', 'camera:=0'} <= set(command)
    assert not any(item.startswith('walk_distance_m:=') for item in command)
    assert not any('replay' in item or 'heldout' in item for item in command)
    message = capsys.readouterr().out
    assert '/dev/video0' in message and '保持黑屏' in message
    assert not (output/'summary.json').exists()


def test_replay_is_explicit_in_gesture_gui_and_automatic_in_batch():
    for args in (['gesture', '--gui', '--replay'], ['gesture'], ['all', '--gui']):
        assert course.parse_args(args).camera is None
    for args in (['gesture', '--gui', '--camera', '-1'], ['gesture', '--camera', '1'],
                 ['gesture', '--gui', '--replay', '--camera', '0'], ['all', '--camera', '0'],
                 ['flat', '--replay']):
        with pytest.raises(SystemExit):
            course.parse_args(args)


def test_only_the_token_for_the_expected_delivery_is_sent_to_execute(tmp_path):
    text = '把起点的红色小球带到台阶的另一头，放下。'
    target = 'start_red_ball'
    plan = dict(token='a'*32, executable=True, label=dict(
        intent='transport', issue=None, target=dict(source='start', color='red'),
        actions=[dict(action='pick'), dict(action='move', via='corridor', to='east'),
                 dict(action='move', via='stairs', to='west'), dict(action='place', at='west')]))
    http = Mock(side_effect=[plan, {'ok': True}])
    result = course.confirm_delivery(http, text, target, tmp_path)
    assert result['steps'][0]['model'] == target
    assert http.call_args_list[0].args == ('/semantic', {'text': text})
    assert http.call_args_list[1].args == ('/execute', {'token': 'a'*32})
    assert json.loads((tmp_path/'request.json').read_text())['text'] == text
    for wrong, expected in ((plan, 'start_blue_ball'), (dict(plan, executable=False), target)):
        http = Mock(return_value=wrong)
        with pytest.raises(ValueError):
            course.confirm_delivery(http, text, expected, tmp_path)
        assert http.call_count == 1


def test_partial_completion_and_unselected_object_movement_fail_the_delivery():
    state = dict(phase='completed', held='empty', step=4, total=4, busy=False,
                 object_motion_events=[], contact_events=[], gait='idle')
    course.check_final(state)
    for invalid in (dict(phase='failed'), dict(held='target_red_ball'), dict(step=3),
                    dict(busy=True), dict(contact_events=[1]), dict(object_motion_events=[1])):
        with pytest.raises(ValueError):
            course.check_final(dict(state, **invalid))


def test_observations_capture_short_grasp_state_changes_at_the_same_timestamp():
    node = SimpleNamespace(objects=[], end_sim_time=1.)
    for name in ['empty', 'empty', 'start_red_ball', 'empty']:
        msg = SimpleNamespace(data=f'{name} start_red_ball .94 .28 .045 0 0 0 1')
        course.Observation.arm(node, msg)
    assert [s[1] for s in node.objects] == ['empty', 'start_red_ball', 'empty']
    assert node.objects[0][2]['start_red_ball'] == [.94, .28, .045]


def test_cli_keeps_each_trial_separate_and_requires_an_expected_model_for_custom_text():
    with pytest.raises(SystemExit):
        course.parse_args(['semantic', '--text', '我的测试指令'])
    with pytest.raises(SystemExit):
        course.parse_args(['flat', '--target', 'target_green_cyl'])
    with pytest.raises(SystemExit):
        course.parse_args(['semantic', '--model-port', '0'])
    options = course.parse_args(['semantic', '--target', 'target_green_cyl', '--text', '测试'])
    assert options.text == '测试'
    assert course.cases(options) == ['target_green_cyl']
    all_cases = course.cases(course.parse_args(['all']))
    assert {'flat', 'stairs', 'gesture', 'language', 'start_red_ball',
            'target_green_cyl', 'target_blue_cube', 'target_red_ball'} <= set(all_cases)
    assert len(all_cases) == len(set(all_cases))


def test_console_opens_native_control_window_without_autoexecuting_a_plan(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    args = course.parse_args(['console', '--gui', '--port', '18631'])
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = KeyboardInterrupt
    seen = []

    @contextmanager
    def fake_launch(command, output):
        seen.append(command)
        yield process
        seen.append('stopped')

    request = Mock(return_value=dict(phase='idle', busy=False, held='empty', gait='idle'))
    monkeypatch.setattr(course, 'request_json', request)
    monkeypatch.setattr(course, 'launch', fake_launch)
    monkeypatch.setattr(course, 'os', SimpleNamespace(environ={}, getpid=lambda: 12345))
    monkeypatch.setattr(course.subprocess, 'run', Mock(return_value=SimpleNamespace(returncode=0)))
    assert course.console(tmp_path, args, 19765, 92) == 0
    assert seen[0][3] == 'semantic_sim.launch.py'
    assert {'gui:=true', 'port:=18631', 'model_port:=19765', 'ros_domain_id:=92'} <= set(seen[0])
    assert seen[-1] == 'stopped'
    assert request.call_count == 1 and request.call_args.args == (18631, '/state')
    desktop = course.subprocess.run.call_args.args[0]
    assert desktop[0] == str(course.ROOT/'.venv-perception/bin/python')
    assert desktop[1] == str(course.ROOT/'scripts/semantic_desktop.py')
    assert desktop[2:] == ['--port', '18631']
    assert '浏览器' not in capsys.readouterr().out
    assert not (tmp_path/'summary.json').exists()


@pytest.mark.parametrize('bad', [
    ['flat', '--port', '12345'], ['console', '--port', '0'],
    ['console', '--port', '12345', '--model-port', '12345'],
    ['console', '--target', 'target_green_cyl'],
])
def test_console_separates_interactive_and_automated_options(bad):
    with pytest.raises(SystemExit):
        course.parse_args(bad)


@pytest.mark.parametrize('mode', ['stopped', 'unavailable', 'another_partition'])
def test_flat_shutdown_prefers_its_own_gazebo_service(monkeypatch, tmp_path, mode):
    import gesture_acceptance
    import signal

    monkeypatch.setenv('ROS_DOMAIN_ID', '48')
    partition = f'me332_course_{course.os.getpid()}_48'
    monkeypatch.setenv('GZ_PARTITION', 'other' if mode == 'another_partition' else partition)
    process = Mock(pid=1234)
    process.poll.return_value = None
    process.wait.side_effect = lambda **kw: setattr(process.poll, 'return_value', 0)
    service = Mock()
    if mode == 'unavailable':
        service.side_effect = course.subprocess.TimeoutExpired('gz', 2.)
    monkeypatch.setattr(course.subprocess, 'Popen', lambda *args, **kw: process)
    monkeypatch.setattr(course.subprocess, 'run', service)
    monkeypatch.setattr(gesture_acceptance, 'descendant_groups', lambda pid: {1234, 1235})
    monkeypatch.setattr(course.os, 'killpg', Mock(side_effect=ProcessLookupError))
    with course.launch(course.launch_command('flat', tmp_path, True), tmp_path):
        service.assert_not_called()
    if mode == 'another_partition':
        service.assert_not_called()
    else:
        assert {'gz', 'service', '/server_control', 'stop: true'} <= set(service.call_args.args[0])
    if mode == 'stopped':
        process.send_signal.assert_not_called()
    else:
        process.send_signal.assert_called_once_with(signal.SIGINT)
    assert json.loads((tmp_path/'cleanup.json').read_text()) == {
        'groups': [1234, 1235], 'remaining': []}


def test_gui_launch_reaps_nested_gazebo_group_before_scoring(monkeypatch, tmp_path):
    # Gazebo can outlive ros2 launch in a separate process group.
    import gesture_acceptance
    import signal

    process = Mock(pid=1234)
    process.poll.return_value = None
    monkeypatch.setattr(course.subprocess, 'Popen', lambda *args, **kw: process)
    live = {1234, 1235}
    process.send_signal.side_effect = lambda sig: live.discard(1234)

    def signal_group(group, sig):
        if group not in live:
            raise ProcessLookupError()
        if sig == signal.SIGINT:
            live.remove(group)

    monkeypatch.setattr(gesture_acceptance, 'descendant_groups', lambda pid: set(live))
    monkeypatch.setattr(course.os, 'killpg', signal_group)
    monkeypatch.setattr(course.time, 'sleep', lambda s: None)
    with course.launch(['ros2', 'launch'], tmp_path):
        pass
    assert not live
    assert json.loads((tmp_path/'cleanup.json').read_text()) == {
        'groups': [1234, 1235], 'remaining': []}
