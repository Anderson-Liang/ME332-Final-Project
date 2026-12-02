from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    base_launch = PathJoinSubstitution([FindPackageShare('me332_go2'), 'launch', 'base.launch.py'])
    world = PathJoinSubstitution([FindPackageShare('me332_nav'), 'worlds', 'me332_steps.sdf'])
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('record_dir', default_value=''),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(base_launch), launch_arguments={
            'world': world, 'world_name': 'me332_steps', 'x': '0.8', 'y': '-0.35',
            'balance_assist': 'true', 'gui': LaunchConfiguration('gui'),
            'record_dir': LaunchConfiguration('record_dir'),
        }.items()),
        Node(package='me332_interaction', executable='gesture_motion', output='screen'),
    ])
