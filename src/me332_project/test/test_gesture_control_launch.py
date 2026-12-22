import importlib.util
import math
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction
from launch_ros.actions import Node
from launch_ros.utilities import evaluate_parameters


LAUNCH_DIRECTORY = Path(__file__).parents[1] / 'launch'
PROJECT = Path(__file__).resolve().parents[3]


def _load_launch(name, **overrides):
    os.environ.setdefault('ROS_LOG_DIR', '/tmp/me332-gesture-launch-test-log')
    path = LAUNCH_DIRECTORY / name
    spec = importlib.util.spec_from_file_location(name.replace('.', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actions = module.generate_launch_description().entities
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    for action in actions:
        if isinstance(action, DeclareLaunchArgument):
            action.execute(context)
    return context, actions


def _preview_process(actions):
    return next(action for action in actions
                if isinstance(action, ExecuteProcess) and not isinstance(action, Node))


def test_existing_demo_keeps_manual_mode_and_configures_optional_osmo(tmp_path):
    context, actions = _load_launch('gesture_demo.launch.py', workspace_root=str(tmp_path))
    config = context.launch_configurations
    controller = next(action for action in actions
                      if isinstance(action, Node) and action.node_executable == 'gesture_motion')
    preview = _preview_process(actions)
    assert config['gui'] == 'false'
    assert config['enable_osmo'] == 'false'
    assert config['walk_speed_mps'] == '0.12'
    assert not preview.condition.evaluate(context)
    # Manual mode does not require any camera or model files.
    next(action for action in actions if isinstance(action, OpaqueFunction)).execute(context)

    config.update(enable_osmo='true', camera='3', walk_speed_mps='0.15')
    assert preview.condition.evaluate(context)
    params, = evaluate_parameters(context, controller._Node__parameters)
    assert params['stand_height_m'] == 0.228
    assert params['crouch_height_m'] == 0.212
    assert params['walk_speed_mps'] == 0.15
    assert params['use_control_arbiter'] is True
    arbiter, = [a for a in actions if isinstance(a, Node) and a.node_executable == 'cmd_vel_arbiter']
    assert arbiter.condition.evaluate(context)
    process = preview.process_description
    process.prepare(context, preview)
    assert process.final_cmd == [str(tmp_path / '.venv-perception/bin/python'), '-m',
                                 'me332_interaction.gesture_areslstm_preview', '--camera', '3',
                                 '--choose-hand', '--publish', '--allow-missing-camera']
    assert preview.shell is False
    assert process.final_cwd == str(tmp_path)
    assert process.final_env['PYTHONPATH'].split(os.pathsep)[:2] == [
        str(tmp_path / '.local/gesture-tap/deps'), str(tmp_path / 'src/me332_interaction')]


def test_gesture_demo_spawns_at_origin_on_one_unobstructed_plane(monkeypatch):
    context, actions = _load_launch('gesture_demo.launch.py')
    simulation, = [a for a in actions if isinstance(a, IncludeLaunchDescription)]
    forwarded = dict(simulation.launch_arguments)
    assert [float(forwarded[k]) for k in ('x', 'y', 'yaw')] == [0., 0., 0.]
    assert forwarded['stairs_mode'] == 'false'
    # Resolve the launch substitution against source data even before colcon install.
    from launch_ros.substitutions import FindPackageShare
    monkeypatch.setattr(FindPackageShare, 'find', lambda self, name: str(PROJECT / 'src' / name))
    world_path = Path(forwarded['world'].perform(context))
    world, = ET.parse(world_path).findall('world')
    assert world.get('name') == forwarded['world_name']
    assert not world.findall('.//include')
    floor, = world.iter('model')
    assert floor.findtext('static') == 'true'
    link, = floor.findall('link')
    for kind in ('collision', 'visual'):
        surface, = link.findall(kind)
        plane = surface.find('geometry/plane')
        assert plane is not None
        assert list(map(float, plane.findtext('normal').split())) == [0., 0., 1.]
        for part in (floor, link, surface):
            assert not any(map(float, part.findtext('pose', '0 0 0 0 0 0').split()))
    assert not world.findall('.//box')
    assert not world.findall('.//heightmap')
    plugins = {p.get('name') for p in world.findall('plugin')}
    assert {'gz::sim::systems::Physics', 'gz::sim::systems::UserCommands',
            'gz::sim::systems::SceneBroadcaster', 'gz::sim::systems::Imu',
            'gz::sim::systems::Contact'} <= plugins
    # Only the user should move the view after it opens on the starting position.
    assert world.find("gui/plugin[@filename='InteractiveViewControl']") is not None
    assert world.find("gui/plugin[@filename='CameraTracking']") is None
    assert world.find('.//follow_target') is None
    pose = world.findtext("gui/plugin[@filename='MinimalScene']/camera_pose")
    x, y, z, _, pitch, yaw = map(float, pose.split())
    assert math.atan2(-y, -x) == pytest.approx(yaw, abs=.01)
    assert math.atan2(z - .25, math.hypot(x, y)) == pytest.approx(pitch, abs=.01)


def test_dedicated_gesture_control_launch_starts_gui_go2_and_osmo_together():
    context, actions = _load_launch('gesture_control.launch.py')
    assert context.launch_configurations['gui'] == 'true'
    assert context.launch_configurations['walk_speed_mps'] == '0.12'
    simulation = next(action for action in actions if isinstance(action, IncludeLaunchDescription))
    forwarded = dict(simulation.launch_arguments)
    context.launch_configurations.update(gui='false', walk_speed_mps='0.16')
    assert forwarded['gui'].perform(context) == 'false'
    assert forwarded['enable_osmo'] == 'true'
    assert forwarded['walk_speed_mps'].perform(context) == '0.16'


@pytest.mark.parametrize('speed', ['0', '-0.1', '0.201', 'nan', 'inf', 'xyz'])
def test_invalid_speeds_are_rejected_before_simulation_starts(speed):
    context, actions = _load_launch('gesture_demo.launch.py', walk_speed_mps=speed)
    for action in actions:
        if isinstance(action, OpaqueFunction):
            with pytest.raises(ValueError):
                action.execute(context)
            return
        assert not isinstance(action, (IncludeLaunchDescription, ExecuteProcess))
    pytest.fail('Missing speed validation')


def test_osmo_preflight_reports_the_missing_file(tmp_path):
    context, actions = _load_launch('gesture_demo.launch.py', enable_osmo='true',
                                    workspace_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match='venv-perception'):
        next(a for a in actions if isinstance(a, OpaqueFunction)).execute(context)
