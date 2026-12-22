"""Run semantic commands and optional camera gestures against one standard-maze Go2."""

import os
from pathlib import Path
import secrets
import uuid

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, NotEqualsSubstitution, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from me332_project.gesture_camera import live_camera


def _validate(context):
    domain = int(LaunchConfiguration('ros_domain_id').perform(context))
    if not 0 <= domain <= 232:
        raise ValueError('ros_domain_id must be between 0 and 232')
    if not LaunchConfiguration('gz_partition').perform(context).strip():
        raise ValueError('gz_partition must not be empty')
    speed = float(LaunchConfiguration('walk_speed_mps').perform(context))
    if not 0.01 <= speed <= 0.20:
        raise ValueError('walk_speed_mps must be between 0.01 and 0.20 m/s')
    distance = float(LaunchConfiguration('walk_distance_m').perform(context))
    if not 0.01 <= distance <= 0.60:
        raise ValueError('walk_distance_m must be between 0.01 and 0.60 m')
    stand = float(LaunchConfiguration('stand_height_m').perform(context))
    crouch = float(LaunchConfiguration('crouch_height_m').perform(context))
    if stand < 0.0 or crouch < 0.0 or ((stand == 0.0) != (crouch == 0.0)):
        raise ValueError('Set both absolute posture heights to zero for RL-relative checks, or set both to positive values')
    if stand > 0.0 and not crouch < stand:
        raise ValueError('crouch_height_m must be lower than stand_height_m')
    replay_dir = LaunchConfiguration('gesture_replay_dir').perform(context)
    camera_enabled = IfCondition(LaunchConfiguration('enable_osmo')).evaluate(context)
    if camera_enabled and replay_dir:
        raise ValueError('Choose either Osmo camera or gesture replay')
    if replay_dir and not Path(replay_dir).is_dir():
        raise FileNotFoundError(f'Gesture replay directory not found: {replay_dir}')
    if camera_enabled or replay_dir:
        root = Path(LaunchConfiguration('workspace_root').perform(context))
        if camera_enabled and int(LaunchConfiguration('camera').perform(context)) < 0:
            raise ValueError('camera must be a nonnegative device index')
        for asset in ('.venv-perception/bin/python', 'models/gesture_areslstm_right.pt',
                      'models/hand_landmarker.task', 'models/pose_landmarker_lite.task'):
            if not (root / asset).is_file():
                raise FileNotFoundError(f'Missing gesture dependency {root / asset}')


def generate_launch_description():
    from me332_project.standard_maze_demo import local_ros_domains

    project = next((path for path in Path(__file__).resolve().parents
                    if (path / 'src/me332_interaction/package.xml').is_file()), Path.cwd())
    available_domains = sorted(set(range(10, 101)) - local_ros_domains())
    if not available_domains:
        raise RuntimeError('No unused local ROS domain was found')
    root = LaunchConfiguration('workspace_root')
    return LaunchDescription([
        DeclareLaunchArgument('workspace_root', default_value=str(project)),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('port', default_value='18765'),
        DeclareLaunchArgument('model_port', default_value='18766'),
        DeclareLaunchArgument('output', default_value=str(project / 'outputs/unified_control')),
        DeclareLaunchArgument('enable_osmo', default_value='false'),
        DeclareLaunchArgument('gesture_replay_dir', default_value=''),
        DeclareLaunchArgument('ros_domain_id', default_value=str(secrets.choice(available_domains))),
        DeclareLaunchArgument('gz_partition', default_value=f'me332_unified_{uuid.uuid4().hex}'),
        DeclareLaunchArgument('camera', default_value='0'),
        DeclareLaunchArgument('walk_speed_mps', default_value='0.12'),
        DeclareLaunchArgument('walk_distance_m', default_value='0.24'),
        DeclareLaunchArgument('stand_height_m', default_value='0.0'),
        DeclareLaunchArgument('crouch_height_m', default_value='0.0'),
        DeclareLaunchArgument('crouch_height_delta_m', default_value='0.010'),
        SetEnvironmentVariable('ROS_DOMAIN_ID', LaunchConfiguration('ros_domain_id')),
        SetEnvironmentVariable('GZ_PARTITION', LaunchConfiguration('gz_partition')),
        SetEnvironmentVariable('GZ_IP', '127.0.0.1'),
        SetEnvironmentVariable('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST'),
        LogInfo(msg=['Unified ROS_DOMAIN_ID=', LaunchConfiguration('ros_domain_id'),
                     ' GZ_PARTITION=', LaunchConfiguration('gz_partition')]),
        OpaqueFunction(function=_validate),
        Node(package='me332_project', executable='cmd_vel_arbiter', output='screen'),
        Node(package='me332_interaction', executable='gesture_motion', output='screen', parameters=[{
            'use_control_arbiter': True,
            'hybrid_control': True,
            'stand_height_m': ParameterValue(LaunchConfiguration('stand_height_m'), value_type=float),
            'crouch_height_m': ParameterValue(LaunchConfiguration('crouch_height_m'), value_type=float),
            'crouch_height_delta_m': ParameterValue(LaunchConfiguration('crouch_height_delta_m'), value_type=float),
            'walk_speed_mps': ParameterValue(LaunchConfiguration('walk_speed_mps'), value_type=float),
            'walk_distance_m': ParameterValue(LaunchConfiguration('walk_distance_m'), value_type=float),
        }]),
        TimerAction(period=5.0, actions=[IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(Path(__file__).with_name('semantic_sim.launch.py'))),
            launch_arguments={
                'workspace_root': root,
                'gui': LaunchConfiguration('gui'),
                'port': LaunchConfiguration('port'),
                'model_port': LaunchConfiguration('model_port'),
                'output': LaunchConfiguration('output'),
                'use_control_arbiter': 'true',
                'ros_domain_id': LaunchConfiguration('ros_domain_id'),
                'gz_partition': LaunchConfiguration('gz_partition'),
            }.items())]),
        live_camera(root),
        ExecuteProcess(
            condition=IfCondition(NotEqualsSubstitution(LaunchConfiguration('gesture_replay_dir'), '')),
            cmd=[PathJoinSubstitution([root, '.venv-perception/bin/python']),
                 '-m', 'me332_interaction.gesture_replay',
                 LaunchConfiguration('gesture_replay_dir'), '--port', LaunchConfiguration('port')],
            cwd=root, output='screen', additional_env={
                'PYTHONPATH': [PathJoinSubstitution([root, '.local/gesture-tap/deps']), os.pathsep,
                               PathJoinSubstitution([root, 'src/me332_interaction']), os.pathsep,
                               EnvironmentVariable('PYTHONPATH', default_value='')],
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
            }),
    ])
