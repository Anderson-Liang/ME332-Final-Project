"""Pick up the observed red ball, place it, then explore from a blank lidar map."""
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from me332_project.standard_maze_demo import default_workspace_root


def include(package, file, **kwargs):
    path = PathJoinSubstitution([FindPackageShare(package), "launch", file])
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=kwargs.items())


def generate_launch_description():
    world = LaunchConfiguration("world")
    high_step = LaunchConfiguration("goal_high_step")
    return LaunchDescription([
        DeclareLaunchArgument("world", default_value=str(
            default_workspace_root() / "标准迷宫仿真/标准迷宫仿真.sdf")),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("record_dir", default_value=""),
        DeclareLaunchArgument("autostart", default_value="true"),
        DeclareLaunchArgument("goal_high_step", default_value="true",
                              description="Use the RGB goal disc to raise CHAMP steps near the rim"),
        include("me332_go2", "base.launch.py", world=world, world_name="standard_maze_flat",
                x="0", y="0", yaw="0", balance_assist="false", gui=LaunchConfiguration("gui"),
                record_dir=LaunchConfiguration("record_dir"), online_maze="true"),
        include("me332_arm", "arm.launch.py", target_model="start_red_ball",
                target_half_height="0.045", deposit_y="-0.25"),
        ExecuteProcess(cmd=[sys.executable, "-m", "me332_nav.maze_mapper",
                            "--ros-args", "-p", "use_sim_time:=true"], output="screen"),
        Node(package="me332_nav", executable="navigator", output="screen",
             parameters=[{"use_sim_time": True, "online_maze": True,
                          "goal_high_step": ParameterValue(high_step, value_type=bool),
                          "route_timeout": 230., "max_linear_speed": .22, "max_angular_speed": .46,
                          "dock_tolerance": .055, "settle_time": .8}]),
        Node(package="me332_project", executable="mission", output="screen",
             parameters=[{"use_sim_time": True, "finish_maze": True, "navigation_timeout": 800.,
                          "autostart": ParameterValue(LaunchConfiguration("autostart"), value_type=bool)}]),
    ])
