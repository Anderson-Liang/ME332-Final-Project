from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    steps_launch = PathJoinSubstitution([FindPackageShare('me332_project'), 'launch', 'stairs.launch.py'])
    world = PathJoinSubstitution([FindPackageShare('me332_nav'), 'worlds', 'me332_steps_cargo.sdf'])
    residual = PathJoinSubstitution([FindPackageShare('me332_go2'), 'config', 'rl_residual.json'])
    return LaunchDescription([
        # Speech transport uses RL only while the stair navigator is crossing
        # the steps.  The hybrid base keeps ordinary motion on CHAMP.
        DeclareLaunchArgument('stair_controller', default_value='rl', choices=['rl']),
        DeclareLaunchArgument('rl_alpha', default_value='0.65'),
        DeclareLaunchArgument('rl_head', default_value=residual),
        DeclareLaunchArgument('crossing_speed', default_value='0.20'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('record_dir', default_value=''),
        DeclareLaunchArgument('stairs_config', default_value=''),
        DeclareLaunchArgument('stair_lateral_damping', default_value='false'),
        DeclareLaunchArgument('stair_longitudinal_damping', default_value='false'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(steps_launch), launch_arguments={
            'rl_alpha': LaunchConfiguration('rl_alpha'),
            'rl_head': LaunchConfiguration('rl_head'),
            'stair_controller': LaunchConfiguration('stair_controller'),
            'crossing_speed': LaunchConfiguration('crossing_speed'),
            'foot_contact_evidence': 'true',
            'autostart': 'false', 'world': world, 'gui': LaunchConfiguration('gui'),
            'record_dir': LaunchConfiguration('record_dir'),
            'stairs_config': LaunchConfiguration('stairs_config'),
            'stair_lateral_damping': LaunchConfiguration('stair_lateral_damping'),
            'stair_longitudinal_damping': LaunchConfiguration('stair_longitudinal_damping'),
        }.items()),
        Node(package='me332_interaction', executable='transport_mission', output='screen'),
    ])
