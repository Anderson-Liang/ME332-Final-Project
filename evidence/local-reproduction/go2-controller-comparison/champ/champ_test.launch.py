import json
import math
import os
from pathlib import Path
from shlex import quote
import sys
from xml.etree import ElementTree as ET

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from me332_go2.description import configure_robot
import xacro
import yaml


HERE = Path(__file__).resolve().parent
BASE = HERE.parent.parent / "go2-gait-2026-12-06" / "baseline"
UPSTREAM = HERE / "upstream" / "unitree_go2_sim" / "config"
TUNING = HERE / "tuning"
PER_FOOT = TUNING / "reverse-stop-per-foot"
PER_FOOT_PROFILES = TUNING / "reverse-stop-three-way" / "profiles"
PROJECT_PROFILES = HERE.parents[3] / "src" / "me332_go2" / "config" / "champ"
CONTROLLER_VARIANTS = ("auto", "project", "per-foot", "environment")
UNSPECIFIED_PROFILE = "__default__"
LEG_PREFIXES = {"left_front": "FL", "right_front": "FR", "left_hind": "RL", "right_hind": "RR"}
TUNABLE_GAIT = {"com_x_translation", "swing_height", "stance_depth", "stance_duration", "nominal_height",
                "backward_landing_softness", "backward_stop_transition_s", "backward_stop_support_hold_s",
                "backward_stop_per_foot_unload", "backward_leveling_m"}


def share(package):
    return Path(get_package_share_directory(package))


def controller_settings(variant, gait_profile, straight_profile, stable_start):
    gait_profile = None if gait_profile == UNSPECIFIED_PROFILE else gait_profile
    straight_profile = None if straight_profile == UNSPECIFIED_PROFILE else straight_profile
    custom_profiles = gait_profile is not None or straight_profile is not None
    if variant == "auto":
        variant = "environment" if custom_profiles or not stable_start else "project"
    if variant == "environment":
        return variant, gait_profile or "", straight_profile or "", {
            "package": "champ_base", "executable": "quadruped_controller_node",
        }
    if custom_profiles:
        raise ValueError("Custom gait and straight profiles require controller_variant:=environment")

    # Pin the tested library as well as the executable, even with an old ROS overlay sourced.
    lib_dir = PER_FOOT / "runtime" / "champ_base" / "lib"
    executable = lib_dir / "champ_base" / "quadruped_controller_node"
    if not os.access(executable, os.X_OK) or not (lib_dir / "libquadruped_controller.so").is_file():
        raise RuntimeError(f"Missing original CHAMP per-foot runtime in {lib_dir}")
    library_path = os.pathsep.join(filter(None, (str(lib_dir), os.environ.get("LD_LIBRARY_PATH"))))
    if variant == "project":
        gait = PROJECT_PROFILES / "gait.yaml"
        straight = PROJECT_PROFILES / "tracking.yaml"
    else:
        gait = PER_FOOT_PROFILES / "candidate.yaml"
        straight = PER_FOOT_PROFILES / "tracking.yaml"
    return variant, str(gait), str(straight), {
        "executable": str(executable),
        "additional_env": {"LD_LIBRARY_PATH": library_path},
    }


def seed_champ_stance(robot, control, leg_joints, gait):
    # Solve the ME332 Go2's sagittal standing pose for the CHAMP foot targets.
    height = gait["nominal_height"]
    offset = gait["com_x_translation"]
    if gait["knee_orientation"] != ">>" or gait["pantograph_leg"]:
        raise ValueError("The startup pose requires the standard ME332 Go2 knee geometry")
    angles = {}
    ground_clearances = []
    for joints in leg_joints.values():
        hip, thigh, calf, foot = (robot.find(f"./joint[@name='{name}']") for name in joints)
        upper, lower = (abs(float(joint.find("origin").get("xyz").split()[2])) for joint in (calf, foot))
        knee = -math.acos((height * height + offset * offset - upper * upper - lower * lower) / (2 * upper * lower))
        shoulder = math.atan2(-offset, height) + math.atan2(-lower * math.sin(knee), upper + lower * math.cos(knee))
        for joint, angle in zip((hip, thigh, calf), (0.0, shoulder, knee), strict=True):
            name = joint.get("name")
            state = control.find(f"./joint[@name='{name}']/state_interface[@name='position']/param[@name='initial_value']")
            state.text = str(angle)
            angles[name] = angle
        foot_link = foot.find("child").get("link")
        sphere = robot.find(f"./link[@name='{foot_link}']/collision/geometry/sphere")
        ground_clearances.append(height + float(sphere.get("radius")))
    return angles, max(ground_clearances) + 0.002


def setup(context):
    record_path = Path(LaunchConfiguration("record_path").perform(context)).resolve()
    paused_start = LaunchConfiguration("paused_start").perform(context) == "true"
    stable_start = LaunchConfiguration("stable_start").perform(context) == "true"
    if stable_start and not paused_start:
        raise ValueError("Stable startup requires a paused world")
    variant, profile, straight_profile, champ_node_options = controller_settings(
        LaunchConfiguration("controller_variant").perform(context),
        LaunchConfiguration("gait_profile").perform(context),
        LaunchConfiguration("straight_profile").perform(context),
        stable_start,
    )
    output = record_path.parent
    world = BASE / "flat.sdf"
    foot_observer = LaunchConfiguration("foot_support_observer").perform(context)
    if foot_observer or variant in ("project", "per-foot"):
        observer = (Path(foot_observer) if foot_observer else
                    PER_FOOT / "observer" / "build" / "libme332_foot_support_observer.so").resolve(strict=True)
        instrumented = ET.parse(world)
        ET.SubElement(instrumented.find("world"), "plugin",
                      filename=str(observer), name="me332::FootSupportObserver")
        world = output / "flat-observed.sdf"
        instrumented.write(world, encoding="utf-8")
    leg_joints = {
        leg: [f"{prefix}_{joint}" for joint in ("hip_joint", "thigh_joint", "calf_joint", "foot_fixed")]
        for leg, prefix in LEG_PREFIXES.items()
    }
    leg_links = {
        leg: [f"{prefix}_{link}" for link in ("hip", "thigh", "calf", "foot")]
        for leg, prefix in LEG_PREFIXES.items()
    }
    gait = yaml.safe_load((UPSTREAM / "gait" / "gait.yaml").read_text())["/**"]["ros__parameters"]
    if profile:
        overrides = yaml.safe_load(Path(profile).read_text())
        if not isinstance(overrides, dict) or not overrides or overrides.keys() - TUNABLE_GAIT:
            raise ValueError(f"Invalid gait profile: {profile}")
        gait["gait"].update({name: float(value) for name, value in overrides.items()})
    (output / "gait.yaml").write_text(yaml.safe_dump(gait, sort_keys=False))
    config = yaml.safe_load((UPSTREAM / "ros_control" / "ros_control.yaml").read_text())
    manager = config["controller_manager"]["ros__parameters"]
    manager["joint_state_broadcaster"] = manager.pop("joint_states_controller")
    # Keep the 500 Hz ME332 manager cadence and use the upstream CHAMP effort JTC gains.
    manager["update_rate"] = 500
    joint_state = config.pop("joint_states_controller")
    config["joint_state_broadcaster"] = joint_state
    leg_control = config["joint_group_effort_controller"]["ros__parameters"]
    leg_control["joints"] = [joint for joints in leg_joints.values() for joint in joints[:3]]
    leg_control["gains"] = dict(zip(leg_control["joints"], leg_control["gains"].values(), strict=True))
    control_file = output / "controllers.yaml"
    control_file.write_text(yaml.safe_dump(config, sort_keys=False))

    raw_description = xacro.process_file(
        str(share("me332_go2") / "urdf" / "robot.xacro"),
        mappings={"GAZEBO": "true", "balance_assist": "false"},
    ).toxml()
    xml = ET.fromstring(configure_robot(
        raw_description, share("me332_arm") / "config" / "controllers.yaml", control_file
    ))
    control = xml.find("./ros2_control[@name='GazeboSystem']")
    for joint_name in leg_control["joints"]:
        joint = control.find(f"./joint[@name='{joint_name}']")
        # The JTC PID supplies effort. Disable the hardware plugin's parallel leg PD.
        for name in ("me332_kp", "me332_kd"):
            joint.find(f"./param[@name='{name}']").text = "0"
    initial_stance, spawn_height = seed_champ_stance(xml, control, leg_joints, gait["gait"]) if stable_start else ({}, 0.36)
    (output / "spawn.json").write_text(json.dumps({
        "pose": [0.0, 0.0, spawn_height, 0.0], "initial_leg_positions_rad": initial_stance,
    }, indent=2) + "\n")
    description = ET.tostring(xml, encoding="unicode")
    (output / "robot.urdf").write_text(description)
    state = Node(
        package="robot_state_publisher", executable="robot_state_publisher",
        parameters=[{"robot_description": ParameterValue(description, value_type=str), "use_sim_time": True}],
        output="screen",
    )
    spawn = Node(
        package="ros_gz_sim", executable="create",
        arguments=["-world", "me332_gait_probe", "-name", "me332_go2", "-topic", "/robot_description",
                   "-x", "0", "-y", "0", "-z", str(spawn_height), "-Y", "0"],
        output="screen",
    )
    spawner = Node(
        package="controller_manager", executable="spawner",
        arguments=[
            "joint_state_broadcaster", "joint_group_effort_controller", "arm_controller",
            "gripper_controller", "--inactive" if stable_start else "--activate-as-group",
            "--controller-manager-timeout", "30",
            "--switch-timeout", "10",
        ],
        output="screen",
    )
    bridge = Node(
        package="ros_gz_bridge", executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/model/me332_go2/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry",
        ],
        remappings=[("/model/me332_go2/odometry", "/odom")],
        output="screen",
    )
    champ_input = "/cmd_vel"
    tracking = []
    champ_remappings = []
    sensor_script = LaunchConfiguration("sensor_odometry_script").perform(context)
    if sensor_script:
        sensor_path = Path(sensor_script).resolve(strict=True)
        tracking.append(ExecuteProcess(
            cmd=[sys.executable, str(sensor_path), "--urdf", str(output / "robot.urdf"),
                 "--log", str(output / "sensor-odometry.csv")],
            output="screen",
        ))
        champ_remappings.append(("/champ_experiment/foot_support", "/champ/feedback/foot_support"))
    if straight_profile:
        profile_path = Path(straight_profile).resolve(strict=True)
        tracker_script = LaunchConfiguration("straight_tracker_script").perform(context)
        tracker_path = Path(tracker_script).resolve(strict=True) if tracker_script else TUNING / "straight_tracker.py"
        feedback_odom = ("/champ/feedback/odometry" if sensor_script else
                         LaunchConfiguration("feedback_odom_topic").perform(context))
        champ_input = "/champ/cmd_vel_corrected"
        (output / "straight-tracking.yaml").write_text(profile_path.read_text())
        tracking.append(ExecuteProcess(
            cmd=[sys.executable, str(tracker_path), "--ros-args",
                 "--params-file", str(profile_path), "-p", "use_sim_time:=true", "-p", f"odom_topic:={feedback_odom}"],
            output="screen",
        ))
    champ = Node(
        **champ_node_options,
        parameters=[{
            "gazebo": True, "publish_joint_states": True, "publish_joint_control": True,
            "publish_foot_contacts": False, "hardware_connected": False, "close_loop_odom": True,
            "joint_controller_topic": "joint_group_effort_controller/joint_trajectory",
            "use_sim_time": True, "urdf": ParameterValue(description, value_type=str),
            "joints_map": leg_joints, "links_map": {"base": "trunk", **leg_links}, **gait,
        }],
        remappings=[("/cmd_vel/smooth", champ_input), *champ_remappings],
        output="screen",
    )
    gaz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(share("ros_gz_sim") / "launch" / "gz_sim.launch.py")),
        launch_arguments={
            "gz_args": f"{'' if paused_start else '-r '}-s -v 3 {quote(str(world))} --record-path {quote(str(record_path))} --record-period {0.02 if stable_start else 0.05}",
            "on_exit_shutdown": "true",
        }.items(),
    )

    def after_spawn(event, _context):
        if event.returncode:
            return [EmitEvent(event=Shutdown(reason=f"Spawn failed with {event.returncode}"))]
        return [spawner]

    return [
        LogInfo(msg=f"CHAMP Gazebo variant={variant}"),
        AppendEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", str(Path(get_package_prefix("gz_quadruped_hardware")) / "lib")),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=after_spawn)),
        gaz, bridge, state, *tracking, champ, spawn,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("record_path"),
        DeclareLaunchArgument("paused_start", default_value="true"),
        DeclareLaunchArgument("stable_start", default_value="true"),
        DeclareLaunchArgument("controller_variant", default_value="auto", choices=CONTROLLER_VARIANTS),
        DeclareLaunchArgument("gait_profile", default_value=UNSPECIFIED_PROFILE),
        DeclareLaunchArgument("straight_profile", default_value=UNSPECIFIED_PROFILE),
        DeclareLaunchArgument("feedback_odom_topic", default_value="/odom"),
        DeclareLaunchArgument("sensor_odometry_script", default_value=""),
        DeclareLaunchArgument("foot_support_observer", default_value=""),
        DeclareLaunchArgument("straight_tracker_script", default_value=""),
        OpaqueFunction(function=setup),
    ])
