"""RL launch paths must remain stable when commands run outside the project."""

import importlib.util
from pathlib import Path

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument


PROJECT = Path(__file__).resolve().parents[3]
ENTRIES = (
    PROJECT / 'src/me332_go2/launch/base.launch.py',
    PROJECT / 'src/me332_project/launch/hybrid_base.launch.py',
)


def launch_rl_root(path, **overrides):
    spec = importlib.util.spec_from_file_location(path.stem.replace('.', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    for action in module.generate_launch_description().entities:
        if isinstance(action, DeclareLaunchArgument) and action.name == 'rl_root':
            action.execute(context)
            return context.launch_configurations['rl_root']
    raise AssertionError(f'rl_root argument is missing from {path}')


@pytest.mark.parametrize('path', ENTRIES, ids=('base', 'hybrid'))
def test_rl_default_uses_project_location_outside_workspace(path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('ME332_RL_ROOT', raising=False)
    monkeypatch.delenv('ME332_WORKSPACE_ROOT', raising=False)

    assert launch_rl_root(path) == str(PROJECT / '.local/rl')


@pytest.mark.parametrize('path', ENTRIES, ids=('base', 'hybrid'))
def test_rl_environment_override_is_preserved(path, tmp_path, monkeypatch):
    override = tmp_path / 'separate-rl-runtime'
    monkeypatch.setenv('ME332_RL_ROOT', str(override))

    assert launch_rl_root(path) == str(override)


@pytest.mark.parametrize('path', ENTRIES, ids=('base', 'hybrid'))
def test_explicit_rl_launch_argument_takes_priority(path, tmp_path, monkeypatch):
    monkeypatch.setenv('ME332_RL_ROOT', str(tmp_path / 'environment-rl-runtime'))
    explicit = str(tmp_path / 'explicit-rl-runtime')

    assert launch_rl_root(path, rl_root=explicit) == explicit


def test_rl_assets_are_located_above_an_installed_package(tmp_path, monkeypatch):
    from me332_go2.rl_policy import default_rl_root

    monkeypatch.delenv('ME332_RL_ROOT', raising=False)
    monkeypatch.delenv('ME332_WORKSPACE_ROOT', raising=False)
    workspace = tmp_path / 'workspace'
    (workspace / 'scripts').mkdir(parents=True)
    (workspace / 'scripts/use_workspace.bash').touch()
    installed_module = workspace / 'install/me332_go2/lib/python3.12/site-packages/me332_go2/rl_policy.py'

    assert default_rl_root(installed_module) == str(workspace / '.local/rl')


def test_rl_workspace_override_handles_a_separate_install_prefix(tmp_path, monkeypatch):
    from me332_go2.rl_policy import default_rl_root

    monkeypatch.delenv('ME332_RL_ROOT', raising=False)
    monkeypatch.setenv('ME332_WORKSPACE_ROOT', str(tmp_path / 'workspace'))

    assert default_rl_root(tmp_path / 'global-install/policy.py') == str(tmp_path / 'workspace/.local/rl')


def test_unknown_rl_location_keeps_explicit_launch_override_available(tmp_path, monkeypatch):
    from me332_go2.rl_policy import default_rl_root

    monkeypatch.delenv('ME332_RL_ROOT', raising=False)
    monkeypatch.delenv('ME332_WORKSPACE_ROOT', raising=False)
    monkeypatch.chdir(PROJECT)

    assert default_rl_root(tmp_path / 'global-install/policy.py') == ''
