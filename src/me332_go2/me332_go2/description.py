from xml.etree import ElementTree


def add_param(element, name, value):
    ElementTree.SubElement(element, "param", {"name": name}).text = str(value)


def configure_robot(xml, arm_controller_config, startup_config, stairs_config=None):
    robot = ElementTree.fromstring(xml)
    control = robot.find("./ros2_control[@name='GazeboSystem']")
    arm_control = robot.find("me332_arm_control")
    plugin = robot.find("./gazebo/plugin[@name='gz_quadruped_hardware::GazeboSimQuadrupedPlugin']")
    if any(element is None for element in (control, arm_control, plugin)):
        raise ValueError("The expanded Go2 description is missing control or Gazebo plugin elements")
    for joint in arm_control.findall("joint"):
        control.append(joint)
    robot.remove(arm_control)
    ElementTree.SubElement(plugin, "parameters").text = str(arm_controller_config)
    ElementTree.SubElement(plugin, "parameters").text = str(startup_config)
    if stairs_config is not None:
        ElementTree.SubElement(plugin, "parameters").text = str(stairs_config)

    # Initialize leg joints in the controller's nominal standing posture before
    # the world advances. The simulated robot remains freely supported by its feet.
    stand = {"hip": 0.0, "thigh": 0.67, "calf": -1.3}
    for leg in ("FR", "FL", "RR", "RL"):
        for joint_type, angle in stand.items():
            joint = control.find(f"./joint[@name='{leg}_{joint_type}_joint']")
            state = None if joint is None else joint.find("./state_interface[@name='position']")
            if state is None:
                raise ValueError(f"Missing position state for {leg}_{joint_type}_joint")
            if state.find("./param[@name='initial_value']") is None:
                add_param(state, "initial_value", angle)
            add_param(joint, "me332_kp", 130.0 if stairs_config is not None else 80.0)
            add_param(joint, "me332_kd", 5.0 if stairs_config is not None else 3.5)
            if stairs_config is not None:
                add_param(joint, "me332_effort_limit", 35.55 if joint_type == "calf" else 23.7)
    return ElementTree.tostring(robot, encoding="unicode")
