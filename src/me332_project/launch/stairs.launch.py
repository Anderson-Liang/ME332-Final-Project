from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EqualsSubstitution, IfElseSubstitution, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def validate_controller(context):
    if (LaunchConfiguration('stair_course').perform(context) != 'long'
            and LaunchConfiguration('stair_controller').perform(context) != 'rl'):
        raise ValueError('The isolated stair course requires stair_controller:=rl')
    return []


def generate_launch_description():
    # Keep CHAMP available for approach and recovery.  The stair navigator
    # switches to RL only for the measured crossing.
    base_launch = PathJoinSubstitution([
        FindPackageShare('me332_project'), 'launch', 'hybrid_base.launch.py',
    ])
    arm_launch = PathJoinSubstitution([
        FindPackageShare('me332_arm'), 'launch', 'arm.launch.py',
    ])
    world = PathJoinSubstitution([FindPackageShare('me332_nav'), 'worlds', 'me332_steps.sdf'])
    isolated_world = PathJoinSubstitution([
        FindPackageShare('me332_nav'), 'worlds', 'me332_steps_demo.sdf',
    ])
    residual = PathJoinSubstitution([FindPackageShare('me332_go2'), 'config', 'rl_residual.json'])
    course = LaunchConfiguration('stair_course')
    long_course = EqualsSubstitution(course, 'long')
    west = EqualsSubstitution(course, 'isolated_west')

    def course_default(long_value, isolated_value):
        return IfElseSubstitution(long_course, long_value, isolated_value)

    policy_args = {
        'rl_alpha': course_default('1.0', '0.65'),
        'rl_head': course_default('none', residual),
        'rl_rate_z': course_default('gyro', 'imu_delta'),
        'rl_descent': course_default('0.0', '0.08'),
        'rl_ascent_trim': course_default('0.0', '0.025'),
        'rl_landing_fade': course_default('0.0', '1.0'),
    }
    return LaunchDescription([
        DeclareLaunchArgument('stair_course', default_value='long',
                              choices=['long', 'isolated_east', 'isolated_west']),
        # All stair traversals use the trained policy.  Flat-ground commands
        # enter through the hybrid runner and are handed to CHAMP there.
        DeclareLaunchArgument('stair_controller', default_value='rl', choices=['rl']),
        *[DeclareLaunchArgument(name, default_value=value) for name, value in policy_args.items()],
        DeclareLaunchArgument('crossing_speed', default_value=course_default('0.12', '0.20')),
        DeclareLaunchArgument('foot_contact_evidence', default_value='false'),
        DeclareLaunchArgument('finish_recovery_speed', default_value='0.14'),
        DeclareLaunchArgument('finish_recovery_timeout', default_value='8.0'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('world', default_value=course_default(
            world, isolated_world)),
        DeclareLaunchArgument('start_x', default_value=course_default(
            '0.80', IfElseSubstitution(west, '-0.835', '-3.635'))),
        DeclareLaunchArgument('autostart', default_value='true'),
        DeclareLaunchArgument('balance_assist', default_value=course_default('true', 'false')),
        DeclareLaunchArgument('stair_heading_assist', default_value=course_default('true', 'false')),
        DeclareLaunchArgument('stair_lateral_damping', default_value='false'),
        DeclareLaunchArgument('stair_longitudinal_damping', default_value='false'),
        DeclareLaunchArgument('stairs_require_contact', default_value='true'),
        DeclareLaunchArgument('stairs_config', default_value=''),
        DeclareLaunchArgument('record_dir', default_value=''),
        OpaqueFunction(function=validate_controller),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(base_launch),
            launch_arguments={
                'world': LaunchConfiguration('world'), 'stairs_mode': 'true',
                'world_name': course_default('me332_steps', 'standard_maze_stairs_only'),
                **{name: LaunchConfiguration(name) for name in policy_args},
                'stair_controller': LaunchConfiguration('stair_controller'),
                'gui': LaunchConfiguration('gui'), 'x': LaunchConfiguration('start_x'),
                'y': course_default('0.80', '-3.60'),
                'yaw': IfElseSubstitution(west, '3.141592653589793', '0.0'),
                'balance_assist': LaunchConfiguration('balance_assist'),
                'stair_heading_assist': LaunchConfiguration('stair_heading_assist'),
                'stair_lateral_damping': LaunchConfiguration('stair_lateral_damping'),
                'stair_longitudinal_damping': LaunchConfiguration('stair_longitudinal_damping'),
                'stairs_require_contact': LaunchConfiguration('stairs_require_contact'),
                'stairs_config': LaunchConfiguration('stairs_config'),
                'record_dir': LaunchConfiguration('record_dir'),
            }.items(),
        ),
        # The stair navigator checks fresh object and cargo state throughout
        # the crossing.  Keep the publisher on every stair entry, including
        # standalone trials, and share the same arm node with speech transport.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(arm_launch),
            launch_arguments={'use_sim_time': 'true'}.items(),
        ),
        Node(
            package='me332_nav', executable='stairs_navigator', output='screen',
            parameters=[{'use_sim_time': True,
                         'stair_course': ParameterValue(course, value_type=str),
                         # An observed isolated crossing took 38.6 simulated seconds
                         # including the verified CHAMP recovery on the landing.
                         'traverse_timeout': ParameterValue(course_default('300.0', '50.0'), value_type=float),
                         'rl_gait': ParameterValue(EqualsSubstitution(
                             LaunchConfiguration('stair_controller'), 'rl'), value_type=bool),
                         'crossing_speed': ParameterValue(LaunchConfiguration('crossing_speed'), value_type=float),
                         'foot_contact_evidence': ParameterValue(
                             LaunchConfiguration('foot_contact_evidence'), value_type=bool),
                         'finish_recovery_speed': ParameterValue(
                             LaunchConfiguration('finish_recovery_speed'), value_type=float),
                         'finish_recovery_timeout': ParameterValue(
                             LaunchConfiguration('finish_recovery_timeout'), value_type=float),
                         'autostart': ParameterValue(
                LaunchConfiguration('autostart'), value_type=bool)}],
        ),
    ])
