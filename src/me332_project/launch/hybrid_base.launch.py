"""CHAMP/RL controller setup migrated from the successful empty-load trial-03.

The companion pilot follows measured odometry and a known waypoint route.
No manipulation, gesture, or voice task is performed by this entry.
"""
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
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.logging import launch_config
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import xacro

from me332_go2 import STANDARD_SWING_HEIGHT
from me332_go2.champ_project import configure_flat, configure_maze_camera, gazebo_view
from me332_go2.champ_startup import FLAT_CONTROLLERS
from me332_go2.description import configure_robot
from me332_go2.front_camera import CAMERA_BRIDGE
from me332_go2.plugin_environment import controller_plugin_environment
from me332_go2.rl_policy import default_rl_root


def start_after(process, actions, name):
    def handle_exit(event, _context):
        if event.returncode != 0:
            reason = f"{name} exited with code {event.returncode}"
            return [LogInfo(msg=reason), EmitEvent(event=Shutdown(reason=reason))]
        return actions

    return RegisterEventHandler(OnProcessExit(target_action=process, on_exit=handle_exit))


def prepare_controller_environment(context):
    return [SetEnvironmentVariable(name, value) for name, value in
            controller_plugin_environment(__file__, context.environment).items()]


def launch_setup(context):
    config = {key: LaunchConfiguration(key).perform(context) for key in
              ("world", "world_name", "x", "y", "z", "yaw", "gui", "record_dir", "balance_assist",
               "champ_profile", "goal_camera", "stair_controller", "rl_alpha", "rl_head", "rl_rate_z", "rl_descent", "rl_landing_fade", "rl_reverse_descent", "rl_ascent_trim", "rl_root", "stairs_mode", "stairs_require_contact", "stairs_config", "stair_heading_assist",
               "stair_lateral_damping", "stair_longitudinal_damping", "swing_height", "rl_entry_duration")}
    world = Path(config["world"]).expanduser()
    if not world.is_absolute() or not world.is_file():
        raise RuntimeError(f"world must point to an existing absolute SDF path: {world}")
    camera = config["goal_camera"].lower() in ("true", "1")
    be_headless = config["gui"].lower() not in ("true", "1")
    use_egl = camera and be_headless and not context.environment.get("DISPLAY")
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/model/me332_go2/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
            *(CAMERA_BRIDGE if camera else ()),
            "/me332/contacts/target_red_ball@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
            "/me332/contacts/target_green_cyl@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
            "/me332/contacts/target_blue_cube@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
            "/me332/contacts/start_red_ball@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
            "/me332/contacts/start_green_ball@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
            "/me332/contacts/start_blue_ball@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts",
        ],
        remappings=[("/model/me332_go2/odometry", "/odom"),
                    ("/me332/contacts/target_red_ball", "/me332/world_contacts"),
                    ("/me332/contacts/target_green_cyl", "/me332/world_contacts"),
                    ("/me332/contacts/target_blue_cube", "/me332/world_contacts"),
                    ("/me332/contacts/start_red_ball", "/me332/world_contacts"),
                    ("/me332/contacts/start_green_ball", "/me332/world_contacts"),
                    ("/me332/contacts/start_blue_ball", "/me332/world_contacts")],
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
    flat_profiles = (Path(config["champ_profile"]).expanduser()
                     if config["champ_profile"] else base_package / "config" / "champ")
    if not (flat_profiles / "gait.yaml").is_file() or not (flat_profiles / "tracking.yaml").is_file():
        raise RuntimeError(f"CHAMP profile must contain gait.yaml and tracking.yaml: {flat_profiles}")
    startup_config = flat_profiles / "controllers.yaml"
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
        description, world = configure_maze_camera(
            description, world, Path(launch_config.log_dir), use_egl=use_egl)
    if config["swing_height"]:
        from shutil import copytree
        pilot_profile = Path(launch_config.log_dir) / "hybrid-profile"
        copytree(flat_profiles, pilot_profile, dirs_exist_ok=True)
        gait = yaml.safe_load((pilot_profile / "gait.yaml").read_text())
        gait["swing_height"] = float(config["swing_height"])
        (pilot_profile / "gait.yaml").write_text(yaml.safe_dump(gait))
        flat_profiles = pilot_profile
    model_world, description, stance_height, flat_nodes = configure_flat(
        description, world, config["world_name"], Path(launch_config.log_dir), flat_profiles)
    spawn_height = config["z"] or str(stance_height)

    view = gazebo_view(base_package, config["world_name"], be_headless)
    arguments = f'-v 3 {view} {quote(str(model_world))}'
    if camera and be_headless:
        arguments += " --headless-rendering" if use_egl else " --render-engine-server ogre"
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
    controlled = list(FLAT_CONTROLLERS)
    if use_rl:
        controlled += ["stair_leg_controller", "rl_kp", "rl_kd"]
    controllers = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            *controlled, "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "30", "--switch-timeout", "10",
            "--service-call-timeout", "45",  # Loading plugins can stall on GUI startup.
            "--inactive",
        ],
        output="screen",
    )
    base_adapter = Node(
        package="me332_go2",
        executable="champ_adapter",
        parameters=[{"use_sim_time": True}], remappings=[("/cmd_vel","/hybrid/champ_cmd")],
        output="screen",
    )
    command_mux = Node(
        package="me332_project", executable="hybrid_cmd_mux", output="screen",
    )
    adapters = [base_adapter]
    if use_rl:
        rl_adapter = ExecuteProcess(
            cmd=[str(rl_root/"env/bin/python"), "-m", "me332_go2.rl_node", "--ros-args",
                 "-p", "use_sim_time:=true", "-p", "rl_hybrid_control:=true", "-p", f"rl_root:={rl_root}",
                 "-p", "rl_alpha:=" + str(float(config["rl_alpha"])),
                 "-p", "rl_entry_duration:=" + str(float(config["rl_entry_duration"])),
                 "-p", "rl_ascent_trim:=" + str(float(config["rl_ascent_trim"])),
                 "-p", "rl_reverse_descent:=" + str(float(config["rl_reverse_descent"])),
                 "-p", "rl_landing_fade:=" + str(float(config["rl_landing_fade"])),
                 "-p", "rl_descent:=" + str(float(config["rl_descent"])),
                 "-p", "rl_rate_z:=" + config["rl_rate_z"],
                 "-p", "rl_head:=" + config["rl_head"],
                 "-p", f"output_joints:={order}", "-r", "/cmd_vel:=/hybrid/rl_cmd",
                 "-r", "/me332/base_stand:=/me332/hybrid/rl/base_stand"],
            output="screen", on_exit=[EmitEvent(event=Shutdown(reason="RL adapter exited"))])
        adapters.append(rl_adapter)
    activate = ExecuteProcess(cmd=[sys.executable, "-m", "me332_go2.champ_startup", config["world_name"]],
                              output="screen")
    after_controllers = [activate]
    startup_handlers = [start_after(activate, adapters, "Paused CHAMP startup")]
    plugin_dir = Path(get_package_prefix("gz_quadruped_hardware")) / "lib"
    balance_plugin_dir = Path(get_package_prefix("me332_go2")) / "lib"
    return [
        AppendEnvironmentVariable("GZ_SIM_RESOURCE_PATH", str(world.parent)),
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(plugin_dir)),
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(balance_plugin_dir)),
        start_after(spawn, [controllers], "Go2 spawn"),
        start_after(controllers, after_controllers, "Go2 controller activation"),
        *startup_handlers, gaz, bridge, state_publisher, *flat_nodes, command_mux, spawn,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("swing_height", default_value=str(STANDARD_SWING_HEIGHT),
                              description="Normal CHAMP swing clearance in metres"),
        DeclareLaunchArgument("goal_camera", default_value="false"),
        DeclareLaunchArgument("world", description="Absolute path to the Gazebo SDF world"),
        DeclareLaunchArgument("world_name", default_value="standard_maze"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("z", default_value="", description="Spawn height; defaults to the selected gait stance"),
        DeclareLaunchArgument("yaw", default_value="-1.57079632679"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument(
            "balance_assist", default_value="false",
            description="Enable the Gazebo-only roll/pitch torque assist",
        ),
        DeclareLaunchArgument("record_dir", default_value=""),
        DeclareLaunchArgument("champ_profile", default_value="",
                              description="Optional per-run CHAMP gait and tracking profile"),
        DeclareLaunchArgument("stair_controller", default_value="rl", choices=["rl"]),
        DeclareLaunchArgument("rl_alpha", default_value="1.0"),
        DeclareLaunchArgument("rl_entry_duration", default_value="0.0",
                              description="Seconds to raise the measured CHAMP stance before RL walking"),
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
        DeclareLaunchArgument("stairs_mode", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("stair_heading_assist", default_value="false"),
        DeclareLaunchArgument("stair_lateral_damping", default_value="false"),
        DeclareLaunchArgument("stair_longitudinal_damping", default_value="false"),
        DeclareLaunchArgument("stairs_require_contact", default_value="true"),
        DeclareLaunchArgument("stairs_config", default_value=""),
        OpaqueFunction(function=prepare_controller_environment),
        OpaqueFunction(function=launch_setup),
    ])
