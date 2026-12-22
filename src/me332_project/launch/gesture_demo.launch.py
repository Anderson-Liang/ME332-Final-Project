"""Go2 gesture scene, optionally including the Osmo recognition window."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, Shutdown,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from me332_project.gesture_camera import live_camera


def _validate_settings(context):
    speed = float(LaunchConfiguration('walk_speed_mps').perform(context))
    if not 0.01 <= speed <= 0.20:
        raise ValueError('walk_speed_mps must be between 0.01 and 0.20 m/s')
    if IfCondition(LaunchConfiguration('enable_osmo')).evaluate(context):
        if int(LaunchConfiguration('camera').perform(context)) < 0:
            raise ValueError('camera must be a nonnegative device index')
        root = Path(LaunchConfiguration('workspace_root').perform(context))
        if not root.is_absolute():
            raise ValueError('workspace_root must be an absolute path')
        for asset in ('.venv-perception/bin/python', 'models/gesture_areslstm_right.pt',
                      'models/hand_landmarker.task', 'models/pose_landmarker_lite.task'):
            if not (root / asset).is_file():
                raise FileNotFoundError(f'Missing Osmo dependency: {root / asset}. Check workspace_root.')


def generate_launch_description():
    base_launch = PathJoinSubstitution([FindPackageShare('me332_go2'), 'launch', 'base.launch.py'])
    world = PathJoinSubstitution([FindPackageShare('me332_nav'), 'worlds', 'me332_gesture_plane.sdf'])
    project = next((p for p in Path(__file__).resolve().parents
                    if (p / 'src/me332_interaction/package.xml').is_file()), Path.cwd())
    root = LaunchConfiguration('workspace_root')
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('record_dir', default_value=''),
        DeclareLaunchArgument('balance_assist', default_value='true'),
        DeclareLaunchArgument('enable_osmo', default_value='false'),
        DeclareLaunchArgument('workspace_root', default_value=str(project),
                              description='Absolute project path containing models and .venv-perception'),
        DeclareLaunchArgument('camera', default_value='0', description='Osmo V4L2 camera index'),
        DeclareLaunchArgument('walk_speed_mps', default_value='0.12',
                              description='Speed for summon and dismiss in m/s (0.01 to 0.20)'),
        OpaqueFunction(function=_validate_settings),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(base_launch), launch_arguments={
            'world': world, 'world_name': 'me332_gesture_plane', 'x': '0.0', 'y': '0.0', 'yaw': '0.0',
            'stairs_mode': 'false',
            'balance_assist': LaunchConfiguration('balance_assist'), 'gui': LaunchConfiguration('gui'),
            'record_dir': LaunchConfiguration('record_dir'),
        }.items()),
        Node(package='me332_project', executable='cmd_vel_arbiter', output='screen',
             condition=IfCondition(LaunchConfiguration('enable_osmo')),
             on_exit=Shutdown(reason='Gesture velocity arbiter exited')),
        Node(package='me332_interaction', executable='gesture_motion', output='screen',
             parameters=[{'stand_height_m': 0.228, 'crouch_height_m': 0.212,
                          'use_control_arbiter': ParameterValue(LaunchConfiguration('enable_osmo'),
                                                                value_type=bool),
                          'walk_speed_mps': ParameterValue(LaunchConfiguration('walk_speed_mps'),
                                                           value_type=float)}],
             on_exit=Shutdown(reason='Gesture controller exited')),
        live_camera(root),
    ])
