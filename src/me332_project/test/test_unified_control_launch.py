"""Check that the unified entry composes one simulator with shared controls."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from launch import LaunchContext
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            LogInfo, OpaqueFunction, SetEnvironmentVariable, Shutdown, TimerAction)
from launch.utilities import perform_substitutions
from launch.utilities import normalize_to_list_of_substitutions
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters

PROJECT = Path(__file__).resolve().parents[3]
LAUNCH = PROJECT / 'src/me332_project/launch'


def load_launch(name):
    os.environ.setdefault('ROS_LOG_DIR', '/tmp/me332-unified-launch-tests')
    spec = importlib.util.spec_from_file_location(name.replace('.', '_'), LAUNCH / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actions = module.generate_launch_description().entities
    context = LaunchContext()
    for action in actions:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    return context, actions


def test_unified_entry_uses_one_private_domain_and_one_semantic_simulator():
    context, actions = load_launch('unified_control.launch.py')

    environment = {perform_substitutions(context, action.name): perform_substitutions(context, action.value)
                   for action in actions
                   if isinstance(action, SetEnvironmentVariable)}
    assert 0 <= int(environment['ROS_DOMAIN_ID']) <= 232
    assert environment['GZ_PARTITION'].startswith('me332_unified_')
    second_context, second_actions = load_launch('unified_control.launch.py')
    second_environment = {perform_substitutions(second_context, action.name):
                          perform_substitutions(second_context, action.value)
                          for action in second_actions if isinstance(action, SetEnvironmentVariable)}
    assert environment['GZ_PARTITION'] != second_environment['GZ_PARTITION']
    timers = [action for action in actions if isinstance(action, TimerAction)]
    assert len(timers) == 1 and timers[0].period == 5.0
    simulators = [action for action in timers[0].actions if isinstance(action, IncludeLaunchDescription)]
    assert len(simulators) == 1
    simulators[0].launch_description_source.get_launch_description(context)
    assert simulators[0].launch_description_source.location.endswith('semantic_sim.launch.py')
    assert not any(isinstance(action, IncludeLaunchDescription)
                   and action.launch_description_source.location.endswith('gesture_demo.launch.py')
                   for action in actions)


def test_unified_entry_starts_arbiter_and_hand_motion_on_the_semantic_domain():
    context, actions = load_launch('unified_control.launch.py')

    executables = [action.node_executable for action in actions if isinstance(action, Node)]
    assert executables.count('cmd_vel_arbiter') == 1
    assert executables.count('gesture_motion') == 1
    preview = next(action for action in actions
                   if isinstance(action, ExecuteProcess) and not isinstance(action, Node))
    process = preview.process_description
    process.prepare(context, preview)
    assert 'me332_interaction.gesture_areslstm_preview' in process.final_cmd
    assert not preview.condition.evaluate(LaunchContext())


@pytest.mark.parametrize('settings, distance', [({}, .24), ({'walk_distance_m': '0.5'}, .5)])
def test_unified_motion_receives_requested_distance(settings, distance):
    context, actions = load_launch('unified_control.launch.py')
    context.launch_configurations.update(settings)
    motion = next(a for a in actions if isinstance(a, Node) and a.node_executable == 'gesture_motion')
    assert evaluate_parameters(context, motion._Node__parameters)[0]['walk_distance_m'] == distance


def test_live_preview_publishes_from_selected_camera():
    context, actions = load_launch('unified_control.launch.py')
    context.launch_configurations.update(enable_osmo='true', camera='2')
    preview, = [a for a in actions if isinstance(a, ExecuteProcess) and not isinstance(a, Node)
                and a.condition.evaluate(context)]
    preview.process_description.prepare(context, preview)
    assert preview.process_description.final_cmd[1:] == [
        '-m', 'me332_interaction.gesture_areslstm_preview', '--camera', '2', '--choose-hand', '--publish',
        '--allow-missing-camera']
    on_exit = preview._ExecuteLocal__on_exit
    assert isinstance(on_exit(SimpleNamespace(returncode=0), context)[0], Shutdown)
    failure = on_exit(SimpleNamespace(returncode=1), context)
    assert isinstance(failure[0], LogInfo)
    assert isinstance(failure[1], Shutdown)


@pytest.mark.parametrize('bad', ['0', '-0.1', '0.61', 'nan'])
def test_invalid_gesture_distance_fails_before_launch(bad):
    context, actions = load_launch('unified_control.launch.py')
    context.launch_configurations.update(walk_distance_m=bad)
    with pytest.raises(ValueError, match='walk_distance_m'):
        next(a for a in actions if isinstance(a, OpaqueFunction)).execute(context)


def test_unified_entry_propagates_custom_isolation_and_offers_video_replay():
    context, actions = load_launch('unified_control.launch.py')
    context.launch_configurations.update(ros_domain_id='77', gz_partition='gesture_test_unique',
                                         gesture_replay_dir='/tmp/gesture_clips')
    environment = {perform_substitutions(context, action.name): perform_substitutions(context, action.value)
                   for action in actions if isinstance(action, SetEnvironmentVariable)}
    assert environment['ROS_DOMAIN_ID'] == '77'
    assert environment['GZ_PARTITION'] == 'gesture_test_unique'
    simulator = next(action for timer in actions if isinstance(timer, TimerAction)
                     for action in timer.actions if isinstance(action, IncludeLaunchDescription))
    arguments = {k: perform_substitutions(context, normalize_to_list_of_substitutions(v))
                 for k, v in simulator.launch_arguments}
    assert arguments['ros_domain_id'] == '77'
    assert arguments['gz_partition'] == 'gesture_test_unique'
    processes = [action for action in actions if isinstance(action, ExecuteProcess) and not isinstance(action, Node)]
    replay = next(action for action in processes if action.condition.evaluate(context))
    replay.process_description.prepare(context, replay)
    assert 'me332_interaction.gesture_replay' in replay.process_description.final_cmd
    assert '/tmp/gesture_clips' in replay.process_description.final_cmd


def test_semantic_launcher_passes_custom_isolation_to_window():
    context, actions = load_launch('semantic_sim.launch.py')
    context.launch_configurations.update(ros_domain_id='77', gz_partition='gesture_test_unique')
    module_spec = importlib.util.spec_from_file_location('semantic_custom', LAUNCH / 'semantic_sim.launch.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    process = module._launch(context)[0]
    env = {perform_substitutions(context, key): perform_substitutions(context, value)
           for key, value in process.process_description._Executable__additional_env}
    assert env['ROS_DOMAIN_ID'] == '77'
    assert env['GZ_PARTITION'] == 'gesture_test_unique'
