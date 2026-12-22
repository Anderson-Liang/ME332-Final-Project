"""Live Osmo preview shared by the flat gesture demo and unified simulator."""

import os

from launch.actions import ExecuteProcess, LogInfo, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution


def _camera_exited(event, context):
    if context.is_shutdown:
        return
    if event.returncode:
        reason = f'Live camera preview failed (exit {event.returncode})'
        return [LogInfo(msg=reason), Shutdown(reason=reason)]
    return [Shutdown(reason='Live camera preview closed')]


def live_camera(root):
    return ExecuteProcess(
        condition=IfCondition(LaunchConfiguration('enable_osmo', default='false')),
        cmd=[PathJoinSubstitution([root, '.venv-perception/bin/python']),
             '-m', 'me332_interaction.gesture_areslstm_preview', '--camera',
             LaunchConfiguration('camera'), '--choose-hand', '--publish',
             '--allow-missing-camera'],
        cwd=root, output='screen', on_exit=_camera_exited, additional_env={
            'PYTHONPATH': [PathJoinSubstitution([root, '.local/gesture-tap/deps']), os.pathsep,
                           PathJoinSubstitution([root, 'src/me332_interaction']), os.pathsep,
                           EnvironmentVariable('PYTHONPATH', default_value='')],
            'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
        })
