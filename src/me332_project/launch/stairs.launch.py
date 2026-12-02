from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    base_launch = PathJoinSubstitution([
        FindPackageShare('me332_go2'), 'launch', 'base.launch.py',
    ])
    world = PathJoinSubstitution([FindPackageShare('me332_nav'), 'worlds', 'me332_steps.sdf'])
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('world', default_value=world),
        DeclareLaunchArgument('start_x', default_value='0.80'),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('balance_assist', default_value='true'),
        DeclareLaunchArgument('stair_heading_assist', default_value='true'),
        DeclareLaunchArgument('stair_lateral_damping', default_value='false'),
        DeclareLaunchArgument('stair_longitudinal_damping', default_value='false'),
        DeclareLaunchArgument('stairs_require_contact', default_value='true'),
        DeclareLaunchArgument('stairs_config', default_value=''),
        DeclareLaunchArgument('record_dir', default_value=''),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(base_launch),
            launch_arguments={
                'world': LaunchConfiguration('world'), 'world_name': 'me332_steps', 'stairs_mode': 'true',
                'gui': LaunchConfiguration('gui'), 'x': LaunchConfiguration('start_x'), 'y': '0.80',
                'balance_assist': LaunchConfiguration('balance_assist'),
                'stair_heading_assist': LaunchConfiguration('stair_heading_assist'),
                'stair_lateral_damping': LaunchConfiguration('stair_lateral_damping'),
                'stair_longitudinal_damping': LaunchConfiguration('stair_longitudinal_damping'),
                'stairs_require_contact': LaunchConfiguration('stairs_require_contact'),
                'stairs_config': LaunchConfiguration('stairs_config'),
                'record_dir': LaunchConfiguration('record_dir'),
            }.items(),
        ),
        Node(
            package='me332_nav', executable='stairs_navigator', output='screen',
            parameters=[{'use_sim_time': True, 'autostart': ParameterValue(
                LaunchConfiguration('autostart'), value_type=bool)}],
        ),
    ])
