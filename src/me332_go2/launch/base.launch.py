from pathlib import Path
from shlex import quote

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    EmitEvent,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro

from me332_go2.description import configure_robot


def start_after(process, actions, name):
    def handle_exit(event, _context):
        if event.returncode != 0:
            reason = f"{name} exited with code {event.returncode}"
            return [LogInfo(msg=reason), EmitEvent(event=Shutdown(reason=reason))]
        return actions

    return RegisterEventHandler(OnProcessExit(target_action=process, on_exit=handle_exit))


def launch_setup(context):
    config = {key: LaunchConfiguration(key).perform(context) for key in
              ("world", "world_name", "x", "y", "z", "yaw", "gui", "record_dir", "balance_assist",
               "stairs_mode", "stairs_require_contact", "stairs_config", "stair_heading_assist",
               "stair_lateral_damping", "stair_longitudinal_damping")}
    world = Path(config["world"]).expanduser()
    if not world.is_absolute() or not world.is_file():
        raise RuntimeError(f"world must point to an existing absolute SDF path: {world}")
    be_headless = config["gui"].lower() not in ("true", "1")
    arguments = f'-r -v 3 {"-s" if be_headless else ""} {quote(str(world))}'
    if config["record_dir"]:
        recording = Path(config["record_dir"]).expanduser().resolve()
        arguments += f' --record-path {quote(str(recording))} --record-period 0.05'
    gaz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("ros_gz_sim")) / "launch" / "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": arguments, "on_exit_shutdown": "true"}.items(),
    )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/model/me332_go2/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ],
        remappings=[("/model/me332_go2/odometry", "/odom")],
        output="screen",
    )
    base_package = Path(get_package_share_directory("me332_go2"))
    arm_config = Path(get_package_share_directory("me332_arm")) / "config" / "controllers.yaml"
    use_stairs = config["stairs_mode"].lower() in ("true", "1")
    hold_heading = use_stairs and config["stair_heading_assist"].lower() in ("true", "1")
    damp_lateral = use_stairs and config["stair_lateral_damping"].lower() in ("true", "1")
    damp_longitudinal = use_stairs and config["stair_longitudinal_damping"].lower() in ("true", "1")
    expanded = xacro.process_file(
        str(base_package / "urdf" / "robot.xacro"),
        mappings={"GAZEBO": "true", "balance_assist": config["balance_assist"].lower(),
                  "stair_heading_assist": str(hold_heading).lower(),
                  "stair_lateral_damping": str(damp_lateral).lower(),
                  "stair_longitudinal_damping": str(damp_longitudinal).lower()},
    ).toxml()
    stairs_config = (Path(config["stairs_config"]).expanduser() if config["stairs_config"]
                     else base_package / "config" / "stairs.yaml")
    description = configure_robot(
        expanded, arm_config, base_package / "config" / "startup.yaml",
        stairs_config=stairs_config if use_stairs else None,
    )
    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": ParameterValue(description, value_type=str),
                     "use_sim_time": True}],
        output="screen",
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=["-world", config["world_name"], "-name", "me332_go2",
                   "-topic", "/robot_description", "-x", config["x"],
                   "-y", config["y"], "-z", config["z"], "-Y", config["yaw"]],
        output="screen",
    )
    controllers = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster", "imu_sensor_broadcaster",
            "stair_leg_controller" if use_stairs else "unitree_guide_controller",
            "arm_controller", "gripper_controller", "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30", "--switch-timeout", "10", "--activate-as-group",
        ],
        output="screen",
    )
    adapter_parameters = ([str(stairs_config), {"require_contact":
        config["stairs_require_contact"].lower() in ("true", "1")}]
        if use_stairs else [])
    base_adapter = Node(
        package="me332_go2",
        executable="stair_gait" if use_stairs else "base_adapter",
        parameters=[*adapter_parameters, {"use_sim_time": True}],
        output="screen",
    )
    plugin_dir = Path(get_package_prefix("gz_quadruped_hardware")) / "lib"
    balance_plugin_dir = Path(get_package_prefix("me332_go2")) / "lib"
    return [
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(plugin_dir)),
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(balance_plugin_dir)),
        start_after(spawn, [controllers], "Go2 spawn"),
        start_after(controllers, [base_adapter], "Go2 controller activation"),
        gaz, bridge, state_publisher, spawn,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", description="Absolute path to the Gazebo SDF world"),
        DeclareLaunchArgument("world_name", default_value="me332_maze"),
        DeclareLaunchArgument("x", default_value="0.80"),
        DeclareLaunchArgument("y", default_value="0.80"),
        DeclareLaunchArgument("z", default_value="0.36"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument(
            "balance_assist", default_value="false",
            description="Enable the Gazebo-only roll/pitch torque assist",
        ),
        DeclareLaunchArgument("record_dir", default_value=""),
        DeclareLaunchArgument("stairs_mode", default_value="false"),
        DeclareLaunchArgument("stair_heading_assist", default_value="false"),
        DeclareLaunchArgument("stair_lateral_damping", default_value="false"),
        DeclareLaunchArgument("stair_longitudinal_damping", default_value="false"),
        DeclareLaunchArgument("stairs_require_contact", default_value="true"),
        DeclareLaunchArgument("stairs_config", default_value=""),
        OpaqueFunction(function=launch_setup),
    ])
