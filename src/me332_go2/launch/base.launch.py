from pathlib import Path
from shlex import quote
import sys
import os
import yaml

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    EmitEvent,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import launch_config
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro

from me332_go2.champ_project import (
    configure_flat,
    configure_maze_camera,
    flat_profile_for_course,
    gazebo_view,
    maze_rviz,
    start_surface,
)
from me332_go2.champ_startup import FLAT_CONTROLLERS
from me332_go2.description import configure_robot
from me332_go2.front_camera import CAMERA_BRIDGE
from me332_go2.front_lidar import CLOUD_BRIDGE
from me332_go2.plugin_environment import controller_plugin_environment
from me332_go2.rl_policy import default_rl_root


def start_after(process, actions, name):
    def handle_exit(event, _context):
        if event.returncode != 0:
            reason = f"{name} exited with code {event.returncode}"
            return [LogInfo(msg=reason), EmitEvent(event=Shutdown(reason=reason))]
        return actions

    return RegisterEventHandler(OnProcessExit(target_action=process, on_exit=handle_exit))


def finish_exploration(_event, context):
    """Let Gazebo flush the recorded lidar run before the ROS launch shuts down."""
    if context.is_shutdown:
        return []
    shutdown = EmitEvent(event=Shutdown(reason="Maze exploration finished"))
    # Only run_lidar_maze.bash creates a dedicated server partition for us.
    # Never request a stop on a user's default or shared Gazebo partition.
    partition = context.environment.get("GZ_PARTITION", "")
    if not (partition.startswith("me332_vision_maze_")
            and partition.removeprefix("me332_vision_maze_").isdigit()):
        return [shutdown]
    stop = ExecuteProcess(cmd=[
        "gz", "service", "-s", "/server_control", "--reqtype", "gz.msgs.ServerControl",
        "--reptype", "gz.msgs.Boolean", "--timeout", "2000", "--req", "stop: true",
    ])
    # on_exit_shutdown handles the normal server exit. Bound failed startups too.
    return [stop, TimerAction(period=6., actions=[shutdown])]


def prepare_controller_environment(context):
    return [SetEnvironmentVariable(name, value) for name, value in
            controller_plugin_environment(__file__, context.environment).items()]


def launch_setup(context):
    config = {key: LaunchConfiguration(key).perform(context) for key in
              ("world", "world_name", "x", "y", "z", "yaw", "gui", "record_dir", "balance_assist",
               "maze_explore_dir", "goal_camera", "online_maze",
               "stair_controller", "rl_alpha", "rl_head", "rl_rate_z", "rl_descent", "rl_landing_fade", "rl_reverse_descent", "rl_ascent_trim", "rl_root", "stairs_mode", "stairs_require_contact", "stairs_config", "stair_heading_assist",
               "stair_lateral_damping", "stair_longitudinal_damping")}
    world = Path(config["world"]).expanduser()
    if not world.is_absolute() or not world.is_file():
        raise RuntimeError(f"world must point to an existing absolute SDF path: {world}")
    explore = bool(config["maze_explore_dir"])
    online = config["online_maze"].lower() in ("true", "1")
    if explore and online:
        raise ValueError("Select a single maze navigator")
    camera = online or explore or config["goal_camera"].lower() in ("true", "1")
    be_headless = config["gui"].lower() not in ("true", "1")
    use_egl = camera and be_headless and not context.environment.get("DISPLAY")
    bridge_topics = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/model/me332_go2/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
    ]
    bridge_remaps = [("/model/me332_go2/odometry", "/sim_truth/odom" if explore else "/odom")]
    if camera:
        bridge_topics.extend(CAMERA_BRIDGE)
    if online or explore:
        bridge_topics.append(CLOUD_BRIDGE)
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=bridge_topics,
        remappings=bridge_remaps,
        output="screen",
    )
    base_package = Path(get_package_share_directory("me332_go2"))
    arm_config = Path(get_package_share_directory("me332_arm")) / "config" / "controllers.yaml"
    use_stairs = config["stairs_mode"].lower() in ("true", "1")
    use_rl = use_stairs and config["stair_controller"] == "rl"
    rl_config = None
    if use_rl:
        from me332_go2.rl_policy import deployment
        if not config['rl_root'].strip():
            raise RuntimeError('Set rl_root or ME332_RL_ROOT, or source scripts/use_workspace.bash to locate RL assets')
        rl_root = Path(config["rl_root"]).expanduser().resolve()
        rl_config = deployment(rl_root)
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
    flat_profiles = base_package / "config" / "champ"
    startup_config = base_package / "config" / "startup.yaml" if use_stairs else flat_profiles / "controllers.yaml"
    if use_rl:
        # Expose the existing joint gain interfaces only for the RL gait.
        params = yaml.safe_load(stairs_config.read_text())
        order = params["stair_leg_controller"]["ros__parameters"]["joints"]
        for gain in ("kp", "kd"):
            name = f"rl_{gain}"
            params["controller_manager"]["ros__parameters"][name] = {
                "type": "forward_command_controller/ForwardCommandController"}
            params[name] = {"ros__parameters": {"joints": list(order), "interface_name": gain}}
        stairs_config = Path(launch_config.log_dir) / "rl_controllers.yaml"
        stairs_config.write_text(yaml.safe_dump(params))
    description = configure_robot(
        expanded, arm_config, startup_config,
        stairs_config=stairs_config if use_stairs else None, rl_config=rl_config,
    )
    if use_rl and os.environ.get("ME332_RL_TRACE_DIR"):
        from xml.etree import ElementTree as ET
        robot = ET.fromstring(description)
        ET.SubElement(ET.SubElement(robot, "gazebo"), "plugin", {
            "filename": "libme332_rl_contacts.so", "name": "me332::RLContacts"})
        description = ET.tostring(robot, encoding="unicode")
    if camera:
        if use_stairs or config["world_name"] != "standard_maze_flat":
            raise ValueError("The maze camera requires the flat standard maze")
        description, world = configure_maze_camera(
            description, world, Path(launch_config.log_dir), use_egl=use_egl,
            with_lidar=online or explore)
    flat_profiles = flat_profile_for_course(
        flat_profiles, Path(launch_config.log_dir), config["world_name"], explore
    )
    model_world = world
    flat_nodes = []
    spawn_height = config["z"] or "0.36"
    if not use_stairs:
        model_world, description, stance_height, flat_nodes = configure_flat(
            description, world, config["world_name"], Path(launch_config.log_dir), flat_profiles)
        spawn_height = config["z"] or str(stance_height + start_surface(
            world, config["world_name"], config["x"], config["y"]))

    run_flag = "-r " if use_stairs else ""
    view = gazebo_view(base_package, config["world_name"], be_headless)
    arguments = f'{run_flag}-v 3 {view} {quote(str(model_world))}'
    if use_egl:
        arguments += " --headless-rendering"
    elif camera and be_headless and not (online or explore):
        arguments += " --render-engine-server ogre"
    if config["record_dir"]:
        recording = Path(config["record_dir"]).expanduser().resolve()
        arguments += f' --record-path {quote(str(recording))} --record-period 0.05'
    gaz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            str(Path(get_package_share_directory("ros_gz_sim")) / "launch" / "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": arguments, "on_exit_shutdown": "true"}.items(),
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
                   "-y", config["y"], "-z", spawn_height, "-Y", config["yaw"]],
        output="screen",
    )
    controlled = (["joint_state_broadcaster", "imu_sensor_broadcaster", "stair_leg_controller",
                   "arm_controller", "gripper_controller"] if use_stairs else list(FLAT_CONTROLLERS))
    if use_rl:
        controlled.extend(["rl_kp", "rl_kd"])
    controllers = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            *controlled, "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30", "--switch-timeout", "10",
            "--activate-as-group" if use_stairs else "--inactive",
        ],
        output="screen",
    )
    adapter_parameters = ([str(stairs_config), {"require_contact":
        config["stairs_require_contact"].lower() in ("true", "1")}]
        if use_stairs else [])
    base_adapter = Node(
        package="me332_go2",
        executable="stair_gait" if use_stairs else "champ_adapter",
        parameters=[*adapter_parameters, {"use_sim_time": True}],
        output="screen",
    )
    if use_rl:
        base_adapter = ExecuteProcess(
            cmd=[str(rl_root/"env/bin/python"), "-m", "me332_go2.rl_node", "--ros-args",
                 "-p", "use_sim_time:=true", "-p", f"rl_root:={rl_root}",
                 "-p", "rl_alpha:=" + str(float(config["rl_alpha"])),
                 "-p", "rl_ascent_trim:=" + str(float(config["rl_ascent_trim"])),
                 "-p", "rl_reverse_descent:=" + str(float(config["rl_reverse_descent"])),
                 "-p", "rl_landing_fade:=" + str(float(config["rl_landing_fade"])),
                 "-p", "rl_descent:=" + str(float(config["rl_descent"])),
                 "-p", "rl_rate_z:=" + config["rl_rate_z"],
                 "-p", "rl_head:=" + config["rl_head"],
                 "-p", f"output_joints:={order}"],
            output="screen", on_exit=[EmitEvent(event=Shutdown(reason="RL adapter exited"))])
    explore_nodes = []
    if explore:
        explore_nodes.append(ExecuteProcess(
            cmd=[sys.executable, "-m", "me332_nav.lidar_explore",
                 str(Path(config["maze_explore_dir"]).resolve()), "--ros-args", "-p", "use_sim_time:=true"],
            output="screen", on_exit=finish_exploration))
    after_controllers = [base_adapter]
    startup_handlers = []
    if use_stairs:
        check_imu = ExecuteProcess(
            cmd=[sys.executable, "-m", "me332_go2.champ_startup", "--check-imu"],
            output="screen",
        )
        after_controllers = [check_imu]
        startup_handlers.append(start_after(check_imu, [base_adapter], "Stair IMU startup check"))
    else:
        activate = ExecuteProcess(cmd=[sys.executable, "-m", "me332_go2.champ_startup", config["world_name"]],
                                  output="screen")
        after_controllers = [activate]
        startup_handlers.append(start_after(activate, [base_adapter], "Paused CHAMP startup"))
    plugin_dir = Path(get_package_prefix("gz_quadruped_hardware")) / "lib"
    balance_plugin_dir = Path(get_package_prefix("me332_go2")) / "lib"
    return [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(world.parent)),
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(plugin_dir)),
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(balance_plugin_dir)),
        start_after(spawn, [controllers], "Go2 spawn"),
        start_after(controllers, after_controllers, "Go2 controller activation"),
        *startup_handlers, gaz, bridge, state_publisher, *flat_nodes, spawn, *explore_nodes,
        *([maze_rviz(base_package)] if online and not be_headless else []),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("world", description="Absolute path to the Gazebo SDF world"),
        DeclareLaunchArgument("world_name", default_value="me332_maze"),
        DeclareLaunchArgument("x", default_value="0.80"),
        DeclareLaunchArgument("y", default_value="0.80"),
        DeclareLaunchArgument("z", default_value="", description="Spawn height; defaults to the selected gait stance"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument(
            "balance_assist", default_value="false",
            description="Enable the Gazebo-only roll/pitch torque assist",
        ),
        DeclareLaunchArgument("record_dir", default_value=""),
        DeclareLaunchArgument("goal_camera", default_value="false"),
        DeclareLaunchArgument("online_maze", default_value="false"),
        DeclareLaunchArgument("maze_explore_dir", default_value=""),
        DeclareLaunchArgument("stair_controller", default_value="classic", choices=["classic", "rl"]),
        DeclareLaunchArgument("rl_alpha", default_value="1.0"),
        DeclareLaunchArgument("rl_ascent_trim", default_value="0.0",
                              description="Maximum uphill speed trim in m/s (0 to 0.05)"),
        DeclareLaunchArgument("rl_reverse_descent", default_value="0.0",
                              description="Max reverse descent correction in m/s, 0 disables"),
        DeclareLaunchArgument("rl_landing_fade", default_value="0.0",
                              description="Forward descent compensation fade in seconds, 0 disables"),
        DeclareLaunchArgument("rl_descent", default_value="0.0",
                              description="Maximum downhill speed compensation in m/s (0 to 0.12)"),
        DeclareLaunchArgument("rl_rate_z", default_value="gyro", choices=["gyro", "imu_delta"]),
        DeclareLaunchArgument("rl_head", default_value="none"),
        DeclareLaunchArgument("rl_root", default_value=default_rl_root(__file__)),
        DeclareLaunchArgument("stairs_mode", default_value="false"),
        DeclareLaunchArgument("stair_heading_assist", default_value="false"),
        DeclareLaunchArgument("stair_lateral_damping", default_value="false"),
        DeclareLaunchArgument("stair_longitudinal_damping", default_value="false"),
        DeclareLaunchArgument("stairs_require_contact", default_value="true"),
        DeclareLaunchArgument("stairs_config", default_value=""),
        OpaqueFunction(function=prepare_controller_environment),
        OpaqueFunction(function=launch_setup),
    ])
