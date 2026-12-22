from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def include(package, filename, **arguments):
    source = PathJoinSubstitution([FindPackageShare(package), 'launch', filename])
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(source), launch_arguments=arguments.items()
    )


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=PathJoinSubstitution([
            FindPackageShare('me332_nav'), 'worlds', 'me332_maze.sdf',
        ])),
        DeclareLaunchArgument('world_name', default_value='me332_maze'),
        DeclareLaunchArgument('x', default_value='0.8'),
        DeclareLaunchArgument('y', default_value='0.8'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('record_dir', default_value=''),
        DeclareLaunchArgument('balance_assist', default_value='true'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('target_color', default_value='red'),
        DeclareLaunchArgument('dock_tolerance', default_value='0.10'),
        DeclareLaunchArgument('max_linear_speed', default_value='0.11'),
        DeclareLaunchArgument('max_angular_speed', default_value='0.28'),
        DeclareLaunchArgument('maze_config', default_value=PathJoinSubstitution([
            FindPackageShare('me332_nav'), 'config', 'maze.json',
        ])),
        include('me332_go2', 'base.launch.py',
                world=LaunchConfiguration('world'), world_name=LaunchConfiguration('world_name'),
                x=LaunchConfiguration('x'), y=LaunchConfiguration('y'),
                yaw=LaunchConfiguration('yaw'), gui=LaunchConfiguration('gui'),
                balance_assist=LaunchConfiguration('balance_assist'),
                record_dir=LaunchConfiguration('record_dir')),
        include('me332_arm', 'arm.launch.py',
                target_color=LaunchConfiguration('target_color'), use_sim_time='true'),
        Node(package='me332_nav', executable='navigator', name='navigator', output='screen',
             parameters=[{'use_sim_time': True, 'maze_config': ParameterValue(
                 LaunchConfiguration('maze_config'), value_type=str),
                 'dock_tolerance': ParameterValue(LaunchConfiguration('dock_tolerance'),
                                                  value_type=float),
                 'max_linear_speed': ParameterValue(LaunchConfiguration('max_linear_speed'),
                                                    value_type=float),
                 'max_angular_speed': ParameterValue(LaunchConfiguration('max_angular_speed'),
                                                     value_type=float)}]),
        Node(package='me332_project', executable='mission', name='me332_mission', output='screen',
             parameters=[{'use_sim_time': True, 'autostart': ParameterValue(
                 LaunchConfiguration('autostart'), value_type=bool)}]),
    ])
