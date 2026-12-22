"""Resolve required controller plugins for direct ROS launch invocations."""

import os
from pathlib import Path
import sys
import sysconfig


REQUIRED_PLUGINS = {
    'gz_ros2_control': ('libgz_ros2_control-system.so', 'gz_ros2_control__pluginlib__plugin'),
    'imu_sensor_broadcaster': ('libimu_sensor_broadcaster.so', 'controller_interface__pluginlib__plugin'),
}


def _plugin_is_complete(prefix, package):
    if prefix is None:
        return False
    library, resource = REQUIRED_PLUGINS[package]
    index = prefix / 'share/ament_index/resource_index'
    required = (prefix / 'share' / package / 'package.xml', prefix / 'lib' / library,
                index / 'packages' / package, index / resource / package)
    if not all(path.is_file() for path in required):
        return False
    try:
        descriptions = [line.strip() for line in required[-1].read_text().splitlines() if line.strip()]
    except (OSError, UnicodeError):
        return False
    return bool(descriptions) and all((prefix / item).is_file() for item in descriptions)


def _selected_prefix(prefixes, package):
    # Match the first package marker selected by ament_index, including an
    # incomplete overlay which would otherwise hide a complete lower prefix.
    return next((prefix for prefix in prefixes
                 if (prefix / 'share/ament_index/resource_index/packages' / package).is_file()), None)


def _fallback_prefix(start, environment):
    configured = environment.get('ME332_WORKSPACE_ROOT')
    if configured:
        return Path(configured).expanduser().resolve() / '.preflight/root/opt/ros/jazzy'
    path = Path(start).expanduser().resolve()
    for candidate in (path, *path.parents):
        fallback = candidate / '.preflight/root/opt/ros/jazzy'
        if fallback.is_dir():
            return fallback
    return None


def _prepend(existing, *paths):
    parts = [str(path) for path in paths if path]
    parts.extend(part for part in existing.split(os.pathsep) if part)
    return os.pathsep.join(dict.fromkeys(parts))


def controller_plugin_environment(start, environment=None):
    """Return launch environment changes, requiring both real controller plugins.

    A complete sourced ROS installation is preserved.  When a required plugin
    is absent, the project's prepared ROS prefix is added before processes are
    created.  Missing plugin libraries, indexes, or XML descriptions remain a
    startup error.  Runtime startup still checks the active IMU and its stream.
    """
    environment = os.environ if environment is None else environment
    prefixes = [Path(part).expanduser() for part in environment.get('AMENT_PREFIX_PATH', '').split(os.pathsep)
                if part]
    fallback = _fallback_prefix(start, environment)
    missing = [package for package in REQUIRED_PLUGINS
               if not _plugin_is_complete(_selected_prefix(prefixes, package), package)]
    if missing:
        prefixes = ([fallback] if fallback is not None else []) + prefixes
        for package in REQUIRED_PLUGINS:
            if not _plugin_is_complete(_selected_prefix(prefixes, package), package):
                raise RuntimeError(
                    f'Required ROS plugin {package} is incomplete in the sourced ROS environment '
                    f'and project fallback {fallback}. Install its runtime package or prepare '
                    'the project dependencies before launching.')
    using_fallback = fallback is not None and any(
        _selected_prefix(prefixes, package) == fallback for package in REQUIRED_PLUGINS)
    if not using_fallback:
        return {}

    dependency_root = fallback.parents[2]
    python_version = f'python{sys.version_info.major}.{sys.version_info.minor}'
    multiarch = sysconfig.get_config_var('MULTIARCH')
    dependency_lib = dependency_root / 'usr/lib'
    if multiarch:
        dependency_lib /= multiarch
    return {
        'AMENT_PREFIX_PATH': _prepend(environment.get('AMENT_PREFIX_PATH', ''), fallback),
        'CMAKE_PREFIX_PATH': _prepend(environment.get('CMAKE_PREFIX_PATH', ''), fallback),
        'LD_LIBRARY_PATH': _prepend(environment.get('LD_LIBRARY_PATH', ''), fallback / 'lib', dependency_lib),
        'PYTHONPATH': _prepend(environment.get('PYTHONPATH', ''),
                               dependency_root / 'usr/lib/python3/dist-packages',
                               fallback / 'lib' / python_version / 'site-packages',
                               fallback / 'local/lib' / python_version / 'dist-packages'),
        'GZ_SIM_SYSTEM_PLUGIN_PATH': _prepend(environment.get('GZ_SIM_SYSTEM_PLUGIN_PATH', ''), fallback / 'lib'),
    }
