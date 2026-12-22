"""The semantic launch has private Gazebo and arm process groups."""
import os
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from me332_project import semantic_sim_window as window


def test_semantic_resets_use_private_standard_stair_gaits(tmp_path, monkeypatch):
    from ament_index_python.packages import get_package_share_directory

    root = Path(__file__).resolve().parents[3]
    go2 = Path(get_package_share_directory('me332_go2'))
    commands = []
    monkeypatch.delenv('ME332_RL_TRACE_DIR', raising=False)
    monkeypatch.setattr(window.subprocess, 'Popen',
                        lambda command, **kwargs: commands.append(command))
    simulation = window.Simulation(root, tmp_path, True)
    simulation.start()
    simulation.stop()
    simulation.start()
    profiles = []
    for command in commands:
        params = dict(arg.split(':=', 1) for arg in command[4:])
        assert params['world'] == str(root/'标准迷宫台阶仿真/标准迷宫台阶仿真.sdf')
        assert params['gui'] == 'true'
        assert params.get('goal_camera', 'false') == 'false'
        assert params.get('rl_alpha') == '0.65'
        assert params['rl_entry_duration'] == '1.2'
        assert params['rl_landing_fade'] == '1.0'
        assert params['rl_head'] == str(go2/'config/rl_residual.json')
        assert params['swing_height'] == '0.04'
        profile = Path(params['champ_profile'])
        assert profile.is_relative_to(tmp_path)
        gait = yaml.safe_load((profile/'gait.yaml').read_text())
        assert gait['stance_duration'] == .14
        assert gait['max_linear_velocity_x'] == .50
        assert gait['max_angular_velocity_z'] == 1.80
        tracking = yaml.safe_load((profile/'tracking.yaml').read_text())
        assert tracking['champ_straight_tracker']['ros__parameters']['max_longitudinal_speed'] == .50
        profiles.append(profile)
    assert len(set(profiles)) == 2


def test_scene_ready_checks_fresh_upright_pose_even_when_gait_is_idle(monkeypatch):
    monkeypatch.setattr(window, 'monotonic', lambda: 10.)
    robot = SimpleNamespace(held='empty', gait='idle', observation_at=9.9, pose_at=9.9,
                            pose=(0., 0., .24, 3.14, -1.57))
    assert not window.scene_ready(robot)
    robot.pose = (0., .01, .237, .007, -1.57)
    assert window.scene_ready(robot)
    robot.pose_at = 7.
    assert not window.scene_ready(robot)
    robot.pose_at, robot.observation_at = 9.9, 7.
    assert not window.scene_ready(robot)


def test_resets_preserve_each_worlds_actor_and_contact_traces(tmp_path, monkeypatch):
    scene = tmp_path / 'scene'
    scene.mkdir()
    monkeypatch.setenv('ME332_RL_TRACE_DIR', str(tmp_path))
    traces = []

    def launch_world(*args, env=None, **kwargs):
        directory = Path((env or os.environ)['ME332_RL_TRACE_DIR'])
        traces.append(directory)
        # Gazebo truncates contacts on startup, then RLGait creates actor exclusively.
        (directory / 'contacts.csv').write_text(str(len(traces)))
        with (directory / 'actor.csv').open('x') as actor:
            actor.write(str(len(traces)))
        return Mock()

    monkeypatch.setattr(window.subprocess, 'Popen', launch_world)
    monkeypatch.setattr(window, 'stop_simulation', lambda process: None)
    simulation = window.Simulation(tmp_path, scene, True)
    for _ in range(3):
        simulation.start()
        simulation.stop()

    assert traces[0] == tmp_path  # course_acceptance reads the first run here
    assert os.environ['ME332_RL_TRACE_DIR'] == str(tmp_path)
    for filename in ('actor.csv', 'contacts.csv'):
        assert [(directory / filename).read_text() for directory in traces] == ['1', '2', '3']


def test_forwarded_interrupt_during_pause_does_not_orphan_children(monkeypatch):
    robot, arm, simulation = Mock(), Mock(), Mock()
    cleanup = Mock()
    monkeypatch.setattr(window, 'stop_simulation', cleanup)
    robot.stop.side_effect = KeyboardInterrupt
    window.shutdown_scene(robot, simulation, arm)
    simulation.close.assert_called_once()
    cleanup.assert_called_once_with(arm)


def test_arm_is_stopped_even_if_gazebo_teardown_fails(monkeypatch):
    robot, arm, simulation = Mock(), Mock(), Mock()
    cleanup = Mock()
    monkeypatch.setattr(window, 'stop_simulation', cleanup)
    simulation.close.side_effect = RuntimeError('broken base')
    with pytest.raises(RuntimeError, match='broken base'):
        window.shutdown_scene(robot, simulation, arm)
    cleanup.assert_called_once_with(arm)


def test_shutdown_prevents_late_reset_from_starting_another_world(tmp_path, monkeypatch):
    spawn = Mock()
    monkeypatch.setattr(window.subprocess, 'Popen', spawn)
    simulation = window.Simulation(tmp_path, tmp_path, False)
    simulation.close()
    with pytest.raises(RuntimeError):
        simulation.start()
    spawn.assert_not_called()


def test_repeated_launch_signals_request_one_orderly_exit():
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    with window.shutdown_signals() as requested:
        assert not requested()
        for s in (signal.SIGINT, signal.SIGINT, signal.SIGTERM):
            os.kill(os.getpid(), s)
            assert requested()
    assert all(signal.getsignal(s) == handler for s, handler in previous.items())
