"""Launch the Go2 simulation and the hand-selectable Osmo controller together."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    demo = PathJoinSubstitution([FindPackageShare('me332_project'), 'launch', 'gesture_demo.launch.py'])
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', description='Show the Gazebo window'),
        DeclareLaunchArgument('walk_speed_mps', default_value='0.12',
                              description='Speed for summon and dismiss in m/s (0.01 to 0.20)'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(demo), launch_arguments={
            'gui': LaunchConfiguration('gui'),
            'walk_speed_mps': LaunchConfiguration('walk_speed_mps'),
            'enable_osmo': 'true',
        }.items()),
    ])
