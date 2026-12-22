"""Project Gazebo configuration for the selected CHAMP per-foot controller."""
import math
import os
from pathlib import Path
from shlex import quote
import sys
from xml.etree import ElementTree as ET

from launch.actions import ExecuteProcess
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml

from . import front_camera as camera

LEGS = {"left_front": "FL", "right_front": "FR", "left_hind": "RL", "right_hind": "RR"}


def gazebo_view(package, world_name, headless):
    """Keep the original SDFs and local Gazebo preferences untouched."""
    if headless:
        return '-s'
    if world_name not in ('standard_maze', 'standard_maze_flat'):
        return ''
    profile = (package/'config'/'standard_maze_gui.config').resolve(strict=True)
    return f'--render-engine-gui ogre --gui-config {quote(str(profile))}'


def flat_profile_for_course(flat_profiles, output, world_name, explore):
    """Select a per-run gait profile, clearing the flat marker's raised rim."""
    if not explore and world_name != 'standard_maze_flat':
        return flat_profiles

    from shutil import copytree

    name = 'lidar_flat_gait' if explore else 'standard_flat_gait'
    profile = output / name
    copytree(flat_profiles, profile)
    gait_path = profile / 'gait.yaml'
    gait = yaml.safe_load(gait_path.read_text())
    # Keep the raised goal disc clearance while reducing the flat course's foot lift.
    gait['swing_height'] = .04 if explore else .03
    gait_path.write_text(yaml.safe_dump(gait))
    return profile


def start_surface(world, world_name, x, y):
    """Height under the centered stance on the standard flat start disc."""
    if world_name != 'standard_maze_flat':
        return 0.
    marker = ET.parse(world).find("./world[@name='standard_maze_flat']/model[@name='start_marker']")
    if marker is None:
        return 0.
    length = marker.findtext('link/collision/geometry/cylinder/length')
    cx, cy, z = map(float, marker.findtext('pose').split()[:3])
    if length and math.hypot(float(x)-cx, float(y)-cy) < 1e-6:
        return z + float(length)/2
    return 0.


def champ_root():
    if "ME332_CHAMP_ROOT" in os.environ:
        return Path(os.environ["ME332_CHAMP_ROOT"]).resolve(strict=True)
    for parent in Path(__file__).resolve().parents:
        root = parent / "evidence/local-reproduction/go2-controller-comparison/champ"
        if root.is_dir():
            return root
    raise RuntimeError("Source scripts/use_workspace.bash and run scripts/prepare_champ.bash.")


def maze_rviz(package):
    return Node(package="rviz2", executable="rviz2",
                arguments=["-d", str(package / "config" / "maze_lidar.rviz")],
                parameters=[{"use_sim_time": True}], output="screen")


def configure_maze_camera(description, world, output, *, use_egl, lidar_plugin=None, online_maze=False):
    """Add RGB and optional lidar to the robot without changing the GUI camera."""
    robot = ET.fromstring(description)
    if lidar_plugin is not None:
        g = ET.SubElement(robot, "gazebo")
        ET.SubElement(g, "plugin", filename=str(Path(lidar_plugin).resolve(strict=True)),
                      name="me332::PhysicsLidar")
    if online_maze:
        # Scan above the folded arm without changing inertia or foot contact.
        mount = "0 0 0.36"
        ET.SubElement(robot, "link", name="me332_lidar")
        joint = ET.SubElement(robot, "joint", name="me332_lidar_joint", type="fixed")
        ET.SubElement(joint, "parent", link="trunk")
        ET.SubElement(joint, "child", link="me332_lidar")
        ET.SubElement(joint, "origin", xyz=mount)
        robot.append(ET.fromstring(f"""<gazebo reference="trunk">
          <sensor name="maze_lidar" type="gpu_lidar">
            <pose>{mount} 0 0 0</pose><gz_frame_id>me332_lidar</gz_frame_id>
            <topic>/scan</topic><always_on>true</always_on><update_rate>8</update_rate>
            <visualize>false</visualize>
            <lidar><scan>
              <horizontal><samples>720</samples><resolution>1</resolution>
                <min_angle>{-math.pi}</min_angle><max_angle>{math.pi}</max_angle>
              </horizontal>
            </scan>
            <range><min>0.06</min><max>8.0</max><resolution>0.01</resolution></range>
            </lidar>
          </sensor>
        </gazebo>"""))
    # SDFormat folds the fixed front_camera joint into the trunk. Apply its
    # transform exactly once, including in the navigation projection.
    joint = robot.find("./joint[@name='camera_joint_front']")
    if (joint is None or joint.get('type') != 'fixed'
            or joint.find('parent').get('link') != 'trunk'
            or joint.find('child').get('link') != 'front_camera'
            or tuple(map(float, joint.find('origin').get('xyz').split())) != camera.OFFSET
            or any(map(float, joint.find('origin').get('rpy', '0 0 0').split()))):
        raise ValueError("Go2 front_camera mount does not match the maze calibration")
    robot.append(ET.fromstring(f"""<gazebo reference="front_camera">
      <sensor name="maze_rgb" type="camera">
        <topic>{camera.IMAGE_TOPIC}</topic><gz_frame_id>front_camera</gz_frame_id>
        <always_on>true</always_on><update_rate>{camera.RATE}</update_rate>
        <camera><horizontal_fov>{camera.HORIZONTAL_FOV}</horizontal_fov>
          <image><width>{camera.WIDTH}</width><height>{camera.HEIGHT}</height><format>R8G8B8</format></image>
          <clip><near>{camera.NEAR}</near><far>{camera.FAR}</far></clip>
          <noise><type>gaussian</type><mean>0.0</mean><stddev>0.007</stddev></noise>
          <optical_frame_id>front_camera</optical_frame_id>
          <camera_info_topic>{camera.INFO_TOPIC}</camera_info_topic>
        </camera>
      </sensor>
    </gazebo>"""))
    description = ET.tostring(robot, encoding="unicode")
    scene = ET.parse(world)
    w = scene.find("world")
    if lidar_plugin is not None:
        dart = ET.SubElement(w.find("physics"), "dart")
        ET.SubElement(dart, "collision_detector").text = "bullet"
    sensor = ET.SubElement(w, "plugin", filename="gz-sim-sensors-system", name="gz::sim::systems::Sensors")
    # OGRE 1 can return only range_min for the GPU lidar on Intel Iris Xe.
    # Render the onboard sensors separately from Gazebo's overview window.
    ET.SubElement(sensor, "render_engine").text = "ogre2" if online_maze or use_egl else "ogre"
    world = output / ("maze_lidar_camera.sdf" if lidar_plugin is not None else "goal_camera.sdf")
    scene.write(world, encoding="utf-8", xml_declaration=True)
    return description, world


def observed_world(world, name, observer, output):
    document = ET.parse(world)
    selected = next((w for w in document.findall("world") if w.get("name") == name), None)
    if selected is None:
        raise ValueError(f"World {name!r} is missing from {world}")
    if not any(plugin.get("name") == "me332::FootSupportObserver" for plugin in selected.findall("plugin")):
        ET.SubElement(selected, "plugin", filename=str(observer.resolve(strict=True)),
                      name="me332::FootSupportObserver")
    # Gazebo normally resolves relative assets beside the original SDF.
    for uri in document.iter("uri"):
        value = (uri.text or "").strip()
        if value and "://" not in value and not Path(value).is_absolute():
            resource = world.parent / value
            if resource.exists():
                uri.text = str(resource.resolve())
    document.write(output, encoding="utf-8", xml_declaration=True)


def configure_flat(description, world, world_name, output, profile_dir):
    root = champ_root()
    per_foot = root / "tuning/reverse-stop-per-foot"
    observed = output / "champ-world.sdf"
    observer = per_foot / "observer/build/libme332_foot_support_observer.so"
    observed_world(world, world_name, observer, observed)

    default_gait = root / "upstream/unitree_go2_sim/config/gait/gait.yaml"
    gait = yaml.safe_load(default_gait.read_text())["/**"]["ros__parameters"]["gait"]
    gait.update(yaml.safe_load((profile_dir / "gait.yaml").read_text()))
    robot = ET.fromstring(description)
    control = robot.find("./ros2_control[@name='GazeboSystem']")
    joint_map = {}
    link_map = {}
    spawn_heights = []
    for leg, prefix in LEGS.items():
        names = [f"{prefix}_{part}" for part in ("hip_joint", "thigh_joint", "calf_joint", "foot_fixed")]
        joint_map[leg] = names
        link_map[leg] = [f"{prefix}_{part}" for part in ("hip", "thigh", "calf", "foot")]
        hip, thigh, calf, foot = [robot.find(f"./joint[@name='{name}']") for name in names]
        upper, lower = [abs(float(j.find("origin").get("xyz").split()[2])) for j in (calf, foot)]
        height, offset = gait["nominal_height"], gait["com_x_translation"]
        knee = -math.acos((height**2 + offset**2 - upper**2 - lower**2) / (2 * upper * lower))
        shoulder = math.atan2(-offset, height) + math.atan2(-lower * math.sin(knee),
                                                          upper + lower * math.cos(knee))
        for joint, position in zip((hip, thigh, calf), (0.0, shoulder, knee), strict=True):
            leg_joint = control.find(f"./joint[@name='{joint.get('name')}']")
            state = leg_joint.find("./state_interface[@name='position']/param[@name='initial_value']")
            state.text = str(position)
            # Hardware masks position gains while CHAMP owns effort. Retain
            # configured gains for a measured-position hold on RL activation.
        foot_link = foot.find("child").get("link")
        radius = float(robot.find(f"./link[@name='{foot_link}']/collision/geometry/sphere").get("radius"))
        spawn_heights.append(height + radius + 0.002)

    description = ET.tostring(robot, encoding="unicode")
    lib = per_foot / "runtime/champ_base/lib"
    messages = root / "install/champ_msgs"
    tracker = root / "tuning/straight_tracker.py"
    executable = (lib / "champ_base/quadruped_controller_node").resolve(strict=True)
    library_path = os.pathsep.join(filter(None, (str(lib), str(messages / "lib"), os.getenv("LD_LIBRARY_PATH"))))
    ament_path = os.pathsep.join(filter(None, (str(messages), os.getenv("AMENT_PREFIX_PATH"))))
    champ = Node(
        executable=str(executable), additional_env={"LD_LIBRARY_PATH": library_path, "AMENT_PREFIX_PATH": ament_path},
        parameters=[{
            "gazebo": True, "publish_joint_states": True, "publish_joint_control": True,
            "publish_foot_contacts": False, "hardware_connected": False, "close_loop_odom": True,
            "joint_controller_topic": "/me332/champ/raw_joint_trajectory",
            "use_sim_time": True, "urdf": ParameterValue(description, value_type=str),
            "joints_map": joint_map, "links_map": {"base": "trunk", **link_map}, "gait": gait,
        }], remappings=[("/cmd_vel/smooth", "/champ/cmd_vel_corrected")], output="screen")
    tracking = ExecuteProcess(
        cmd=[sys.executable, str(tracker.resolve(strict=True)), "--ros-args", "--params-file",
             str(profile_dir / "tracking.yaml"), "-p", "use_sim_time:=true", "-r", "/cmd_vel:=/champ/cmd_vel_ready"],
        output="screen")
    handoff = Node(package='me332_go2', executable='champ_joint_handoff',
                   parameters=[{'use_sim_time': True}], output='screen')
    return observed, description, max(spawn_heights), [champ, tracking, handoff]
