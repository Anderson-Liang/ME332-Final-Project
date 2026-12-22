"""Standard launch entries resolve required ROS plugins without a shell wrapper."""

import importlib.util
import os
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import OpaqueFunction, SetEnvironmentVariable


PROJECT = Path(__file__).resolve().parents[3]
REQUIRED = {
    'gz_ros2_control': ('libgz_ros2_control-system.so', 'gz_ros2_control__pluginlib__plugin'),
    'imu_sensor_broadcaster': ('libimu_sensor_broadcaster.so', 'controller_interface__pluginlib__plugin'),
}
ENVIRONMENT_PATHS = ('AMENT_PREFIX_PATH', 'CMAKE_PREFIX_PATH', 'LD_LIBRARY_PATH',
                     'PYTHONPATH', 'GZ_SIM_SYSTEM_PLUGIN_PATH')


def install_plugin(prefix, name):
    library, resource = REQUIRED[name]
    package = prefix / 'share' / name
    package.mkdir(parents=True, exist_ok=True)
    (package / 'package.xml').write_text('<package/>')
    (package / 'plugins.xml').write_text('<library/>')
    (prefix / 'lib').mkdir(exist_ok=True)
    (prefix / 'lib' / library).touch()
    index = prefix / 'share/ament_index/resource_index'
    for kind, content in (('packages', ''), (resource, f'share/{name}/plugins.xml\n')):
        marker = index / kind / name
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(content)


@pytest.fixture
def plugins(tmp_path):
    workspace = tmp_path / 'workspace'
    system = tmp_path / 'system'
    fallback = workspace / '.preflight/root/opt/ros/jazzy'
    for name in REQUIRED:
        install_plugin(system, name)
        install_plugin(fallback, name)
    return workspace, system, fallback


def resolve(start, environment):
    from me332_go2.plugin_environment import controller_plugin_environment
    return controller_plugin_environment(start, environment)


def test_complete_system_plugins_keep_the_existing_environment(plugins):
    workspace, system, _fallback = plugins
    environment = {'AMENT_PREFIX_PATH': str(system), 'LD_LIBRARY_PATH': str(system / 'lib')}
    assert resolve(workspace / 'install/me332_project/share/me332_project/launch/hybrid_base.launch.py',
                   environment) == {}


@pytest.mark.parametrize('missing', ['library', 'plugin_index', 'plugin_xml', 'package_index'])
def test_missing_imu_resources_select_the_complete_project_fallback(plugins, missing):
    workspace, system, fallback = plugins
    paths = {
        'library': system / 'lib/libimu_sensor_broadcaster.so',
        'plugin_index': system / 'share/ament_index/resource_index/controller_interface__pluginlib__plugin/imu_sensor_broadcaster',
        'plugin_xml': system / 'share/imu_sensor_broadcaster/plugins.xml',
        'package_index': system / 'share/ament_index/resource_index/packages/imu_sensor_broadcaster',
    }
    paths[missing].unlink()
    original = {'AMENT_PREFIX_PATH': str(system), 'LD_LIBRARY_PATH': '/existing/lib',
                'PYTHONPATH': '/existing/python', 'GZ_SIM_SYSTEM_PLUGIN_PATH': '/existing/gz'}
    environment = dict(original)
    resolved = resolve(workspace / 'install/me332_project/share/me332_project/launch/hybrid_base.launch.py',
                       environment)
    assert resolved['AMENT_PREFIX_PATH'].split(os.pathsep) == [str(fallback), str(system)]
    assert resolved['CMAKE_PREFIX_PATH'].split(os.pathsep)[0] == str(fallback)
    assert resolved['LD_LIBRARY_PATH'].split(os.pathsep)[:2] == [
        str(fallback / 'lib'), str(workspace / '.preflight/root/usr/lib/x86_64-linux-gnu')]
    assert resolved['LD_LIBRARY_PATH'].endswith('/existing/lib')
    assert resolved['PYTHONPATH'].endswith('/existing/python')
    assert resolved['GZ_SIM_SYSTEM_PLUGIN_PATH'].split(os.pathsep) == [str(fallback / 'lib'), '/existing/gz']
    assert environment == original


def test_missing_gazebo_control_also_selects_the_project_fallback(plugins):
    workspace, system, fallback = plugins
    (system / 'lib/libgz_ros2_control-system.so').unlink()
    resolved = resolve(workspace / 'src/me332_go2/launch/base.launch.py', {'AMENT_PREFIX_PATH': str(system)})
    assert resolved['AMENT_PREFIX_PATH'].split(os.pathsep)[0] == str(fallback)


def test_fallback_is_located_from_workspace_override_in_a_separate_install(plugins, tmp_path):
    workspace, system, fallback = plugins
    (system / 'lib/libimu_sensor_broadcaster.so').unlink()
    resolved = resolve(tmp_path / 'separate-install/share/me332_project/launch/hybrid_base.launch.py',
                       {'AMENT_PREFIX_PATH': str(system), 'ME332_WORKSPACE_ROOT': str(workspace)})
    assert resolved['AMENT_PREFIX_PATH'].split(os.pathsep)[0] == str(fallback)


def test_existing_fallback_paths_are_not_duplicated_and_library_paths_are_restored(plugins):
    workspace, system, fallback = plugins
    resolved = resolve(workspace / 'src/me332_go2/launch/base.launch.py', {
        'AMENT_PREFIX_PATH': f'{fallback}:{system}',
        'CMAKE_PREFIX_PATH': f'{fallback}:{system}',
        'GZ_SIM_SYSTEM_PLUGIN_PATH': f'{fallback}/lib:/existing/gz'})
    for name in ENVIRONMENT_PATHS:
        parts = resolved[name].split(os.pathsep)
        assert len(parts) == len(set(parts))
        assert '' not in parts
    assert resolved['LD_LIBRARY_PATH'].split(os.pathsep)[0] == str(fallback / 'lib')


@pytest.mark.parametrize('missing', ['library', 'plugin_index', 'plugin_xml'])
def test_incomplete_imu_in_both_locations_fails_before_gazebo_is_started(plugins, missing):
    workspace, system, fallback = plugins
    for prefix in (system, fallback):
        path = {
            'library': prefix / 'lib/libimu_sensor_broadcaster.so',
            'plugin_index': prefix / 'share/ament_index/resource_index/controller_interface__pluginlib__plugin/imu_sensor_broadcaster',
            'plugin_xml': prefix / 'share/imu_sensor_broadcaster/plugins.xml',
        }[missing]
        path.unlink()
    with pytest.raises(RuntimeError, match='imu_sensor_broadcaster'):
        resolve(workspace / 'install/me332_project/share/me332_project/launch/hybrid_base.launch.py',
                {'AMENT_PREFIX_PATH': str(system)})


def test_incomplete_fallback_cannot_mask_a_complete_system_plugin(plugins):
    workspace, system, fallback = plugins
    (system / 'lib/libimu_sensor_broadcaster.so').unlink()
    (fallback / 'lib/libgz_ros2_control-system.so').unlink()
    with pytest.raises(RuntimeError, match='gz_ros2_control'):
        resolve(workspace / 'src/me332_go2/launch/base.launch.py', {'AMENT_PREFIX_PATH': str(system)})


@pytest.mark.parametrize('entry', ['src/me332_go2/launch/base.launch.py',
                                  'src/me332_project/launch/hybrid_base.launch.py'])
def test_formal_launch_applies_plugin_environment_before_simulation_setup(entry, plugins, monkeypatch):
    workspace, system, fallback = plugins
    (system / 'lib/libimu_sensor_broadcaster.so').unlink()
    for name in ENVIRONMENT_PATHS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('AMENT_PREFIX_PATH', str(system))
    monkeypatch.setenv('ME332_WORKSPACE_ROOT', str(workspace))
    path = PROJECT / entry
    spec = importlib.util.spec_from_file_location('plugin_environment_' + path.parent.parent.name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    actions = module.generate_launch_description().entities
    opaque = [action for action in actions if isinstance(action, OpaqueFunction)]
    assert len(opaque) >= 2
    context = LaunchContext()
    changes = opaque[0].execute(context)
    assert changes and all(isinstance(action, SetEnvironmentVariable) for action in changes)
    for action in changes:
        action.execute(context)
    assert context.environment['AMENT_PREFIX_PATH'].split(os.pathsep)[0] == str(fallback)
    assert context.environment['LD_LIBRARY_PATH'].split(os.pathsep)[0] == str(fallback / 'lib')
