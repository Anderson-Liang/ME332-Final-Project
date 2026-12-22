from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    bridge_config = PathJoinSubstitution([
        FindPackageShare("me332_arm"), "config", "bridge.yaml"
    ])
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("target_color", default_value="red",
                              choices=["red", "green", "blue"]),
        DeclareLaunchArgument("target_model", default_value=""),
        DeclareLaunchArgument("target_half_height", default_value="0.025"),
        DeclareLaunchArgument("deposit_y", default_value="0.25"),
        Node(
            package="ros_gz_bridge", executable="parameter_bridge",
            name="me332_arm_bridge", parameters=[{"config_file": bridge_config}],
        ),
        Node(
            package="me332_arm", executable="arm_node", output="screen",
            parameters=[{
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "target_color": LaunchConfiguration("target_color"),
                "target_model": ParameterValue(LaunchConfiguration("target_model"), value_type=str),
                "target_half_height": ParameterValue(LaunchConfiguration("target_half_height"), value_type=float),
                "deposit_y": ParameterValue(LaunchConfiguration("deposit_y"), value_type=float),
            }],
        ),
    ])
