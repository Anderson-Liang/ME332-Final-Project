"""Exercise system and project-fallback ROS plugin resolution."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
PACKAGES = {
    "gz_ros2_control": (
        "libgz_ros2_control-system.so",
        "gz_ros2_control__pluginlib__plugin",
    ),
    "imu_sensor_broadcaster": (
        "libimu_sensor_broadcaster.so",
        "controller_interface__pluginlib__plugin",
    ),
}


def install_package_resources(prefix, package):
    library, plugin_resource = PACKAGES[package]
    (prefix / "share" / package).mkdir(parents=True, exist_ok=True)
    (prefix / "share" / package / "package.xml").write_text("<package/>")
    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    (prefix / "lib" / library).touch()
    plugin_index = prefix / "share/ament_index/resource_index" / plugin_resource / package
    plugin_index.parent.mkdir(parents=True, exist_ok=True)
    plugin_index.touch()
    package_index = prefix / "share/ament_index/resource_index/packages" / package
    package_index.parent.mkdir(parents=True, exist_ok=True)
    package_index.touch()


def setup_fixture(tmp_path, *, system_packages, fallback_packages):
    workspace = tmp_path / "workspace"
    system = tmp_path / "ros"
    fallback = workspace / ".preflight/root/opt/ros/jazzy"
    (workspace / "scripts").mkdir(parents=True)
    shutil.copy(PROJECT / "scripts/use_workspace.bash", workspace / "scripts/use_workspace.bash")
    (workspace / "install").mkdir()
    (workspace / "install/local_setup.bash").write_text("")
    (system / "share").mkdir(parents=True)
    (system / "setup.bash").write_text(
        'export PATH="$ME332_TEST_BIN:$PATH"\nexport AMENT_PREFIX_PATH="$ME332_ROS_PREFIX"\n')
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ros2 = bin_dir / "ros2"
    ros2.write_text("""#!/usr/bin/env bash
set -eu
if [[ \"$1\" != pkg || \"$2\" != prefix || $# != 3 ]]; then
  exit 2
fi
IFS=: read -r -a prefixes <<< \"${AMENT_PREFIX_PATH:-}\"
for prefix in \"${prefixes[@]}\"; do
  if [[ -r \"$prefix/share/ament_index/resource_index/packages/$3\" ]]; then
    printf '%s\\n' \"$prefix\"
    exit 0
  fi
done
exit 1
""")
    ros2.chmod(0o755)
    for package in system_packages:
        install_package_resources(system, package)
    for package in fallback_packages:
        install_package_resources(fallback, package)
    return workspace, system, fallback, bin_dir


def source_workspace(workspace, system, bin_dir):
    command = (
        'source "$1/scripts/use_workspace.bash" && '
        'printf "AMENT=%s\\nGZ=%s\\nRL=%s\\n" "$AMENT_PREFIX_PATH" "$GZ_SIM_SYSTEM_PLUGIN_PATH" "$ME332_RL_ROOT" && '
        'printf "GZ_PACKAGE=%s\\nIMU_PACKAGE=%s\\n" '
        '"$(ros2 pkg prefix gz_ros2_control)" "$(ros2 pkg prefix imu_sensor_broadcaster)"'
    )
    environment = os.environ.copy()
    environment.update(ME332_ROS_PREFIX=str(system), ME332_TEST_BIN=str(bin_dir))
    return subprocess.run(
        ["bash", "-c", command, "me332-environment-test", str(workspace)],
        cwd=workspace,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def test_falls_back_when_only_imu_broadcaster_is_missing(tmp_path):
    workspace, system, fallback, bin_dir = setup_fixture(
        tmp_path,
        system_packages=("gz_ros2_control",),
        fallback_packages=PACKAGES,
    )

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode == 0, result.stderr
    assert f"AMENT={fallback}:{system}" in result.stdout
    assert f"GZ={fallback}/lib:" in result.stdout
    assert f"GZ_PACKAGE={fallback}" in result.stdout
    assert f"IMU_PACKAGE={fallback}" in result.stdout


def test_falls_back_when_only_gazebo_control_plugin_is_missing(tmp_path):
    workspace, system, fallback, bin_dir = setup_fixture(
        tmp_path,
        system_packages=("imu_sensor_broadcaster",),
        fallback_packages=PACKAGES,
    )

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode == 0, result.stderr
    assert f"AMENT={fallback}:{system}" in result.stdout
    assert f"GZ={fallback}/lib:" in result.stdout
    assert f"GZ_PACKAGE={fallback}" in result.stdout
    assert f"IMU_PACKAGE={fallback}" in result.stdout


def test_keeps_complete_system_plugins_without_using_the_fallback(tmp_path):
    workspace, system, fallback, bin_dir = setup_fixture(
        tmp_path,
        system_packages=PACKAGES,
        fallback_packages=PACKAGES,
    )

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode == 0, result.stderr
    assert f"AMENT={system}" in result.stdout
    assert f"GZ_PACKAGE={system}" in result.stdout
    assert f"IMU_PACKAGE={system}" in result.stdout


def test_fails_when_system_plugin_index_is_missing_and_fallback_is_incomplete(tmp_path):
    workspace, system, fallback, bin_dir = setup_fixture(
        tmp_path,
        system_packages=PACKAGES,
        fallback_packages=PACKAGES,
    )
    (system / "share/ament_index/resource_index/controller_interface__pluginlib__plugin/imu_sensor_broadcaster").unlink()
    (fallback / "share/ament_index/resource_index/controller_interface__pluginlib__plugin/imu_sensor_broadcaster").unlink()

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode != 0
    assert "imu_sensor_broadcaster is incomplete" in result.stderr


def test_fails_when_plugin_library_is_missing_from_system_and_fallback(tmp_path):
    workspace, system, fallback, bin_dir = setup_fixture(
        tmp_path,
        system_packages=(),
        fallback_packages=PACKAGES,
    )
    (fallback / "lib/libimu_sensor_broadcaster.so").unlink()

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode != 0
    assert "imu_sensor_broadcaster is incomplete" in result.stderr


def test_workspace_root_can_be_found_from_an_installed_package_path(tmp_path, monkeypatch):
    from ros_environment import find_workspace_root

    # Other acceptance tests load the real workspace environment in-process.
    # This case exercises path discovery without an explicit root override.
    monkeypatch.delenv("ME332_WORKSPACE_ROOT", raising=False)
    workspace = tmp_path / "workspace"
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "scripts/use_workspace.bash").touch()
    installed_module = workspace / "install/me332_interaction/lib/python3.12/site-packages/me332_interaction/speech.py"
    installed_module.parent.mkdir(parents=True)
    installed_module.touch()

    assert find_workspace_root(installed_module) == workspace


def test_workspace_root_uses_explicit_environment_when_running_from_an_installed_module(tmp_path, monkeypatch):
    from ros_environment import find_workspace_root

    workspace = tmp_path / "workspace"
    (workspace / "scripts").mkdir(parents=True)
    (workspace / "scripts/use_workspace.bash").touch()
    installed_module = tmp_path / "isolated/site-packages/me332_interaction/speech.py"
    installed_module.parent.mkdir(parents=True)
    installed_module.touch()
    monkeypatch.setenv("ME332_WORKSPACE_ROOT", str(workspace))

    assert find_workspace_root(installed_module) == workspace


def test_workspace_environment_exports_rl_location(tmp_path, monkeypatch):
    monkeypatch.delenv('ME332_RL_ROOT', raising=False)
    workspace, system, _fallback, bin_dir = setup_fixture(
        tmp_path, system_packages=PACKAGES, fallback_packages=PACKAGES)

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode == 0, result.stderr
    assert f'RL={workspace}/.local/rl' in result.stdout


def test_workspace_environment_preserves_explicit_rl_location(tmp_path, monkeypatch):
    configured = tmp_path / 'custom-rl-runtime'
    monkeypatch.setenv('ME332_RL_ROOT', str(configured))
    workspace, system, _fallback, bin_dir = setup_fixture(
        tmp_path, system_packages=PACKAGES, fallback_packages=PACKAGES)

    result = source_workspace(workspace, system, bin_dir)

    assert result.returncode == 0, result.stderr
    assert f'RL={configured}' in result.stdout


def test_loading_workspace_environment_updates_python_import_path(tmp_path):
    workspace = tmp_path / "workspace"
    module_dir = tmp_path / "python-modules"
    (workspace / "scripts").mkdir(parents=True)
    module_dir.mkdir()
    (module_dir / "workspace_only_module.py").write_text("VALUE = 'loaded'\n")
    (workspace / "scripts/use_workspace.bash").write_text(
        f'export PYTHONPATH="{module_dir}:$PYTHONPATH"\n')

    command = [
        sys.executable,
        "-c",
        "import importlib, sys; "
        f"sys.path.insert(0, {str(PROJECT / 'scripts')!r}); "
        "from ros_environment import load_workspace_environment; "
        f"load_workspace_environment({str(workspace)!r}); "
        "module = importlib.import_module('workspace_only_module'); "
        "print(module.VALUE)",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "loaded"
