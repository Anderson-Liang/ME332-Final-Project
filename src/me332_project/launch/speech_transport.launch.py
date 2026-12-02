from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    steps_launch = PathJoinSubstitution([FindPackageShare('me332_project'), 'launch', 'stairs.launch.py'])
    arm_launch = PathJoinSubstitution([FindPackageShare('me332_arm'), 'launch', 'arm.launch.py'])
    world = PathJoinSubstitution([FindPackageShare('me332_nav'), 'worlds', 'me332_steps_cargo.sdf'])
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('record_dir', default_value=''),
        DeclareLaunchArgument('stairs_config', default_value=''),
        DeclareLaunchArgument('stair_lateral_damping', default_value='false'),
        DeclareLaunchArgument('stair_longitudinal_damping', default_value='false'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(steps_launch), launch_arguments={
            'autostart': 'false', 'world': world, 'gui': LaunchConfiguration('gui'),
            'record_dir': LaunchConfiguration('record_dir'),
            'stairs_config': LaunchConfiguration('stairs_config'),
            'stair_lateral_damping': LaunchConfiguration('stair_lateral_damping'),
            'stair_longitudinal_damping': LaunchConfiguration('stair_longitudinal_damping'),
        }.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(arm_launch)),
        Node(package='me332_interaction', executable='transport_mission', output='screen'),
    ])
