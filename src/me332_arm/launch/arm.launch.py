from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    bridge_config = PathJoinSubstitution([
        FindPackageShare("me332_arm"), "config", "bridge.yaml"
    ])
    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("target_color", default_value="red",
                              choices=["red", "green", "blue"]),
        Node(
            package="ros_gz_bridge", executable="parameter_bridge",
            name="me332_arm_bridge", parameters=[{"config_file": bridge_config}],
        ),
        Node(
            package="me332_arm", executable="arm_node", output="screen",
            parameters=[{
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "target_color": LaunchConfiguration("target_color"),
            }],
        ),
    ])
