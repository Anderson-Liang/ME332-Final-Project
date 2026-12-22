"""Activate CHAMP's controllers at bounded physics steps before releasing Gazebo."""
from collections import deque
import math
import subprocess
import sys
import time

from controller_manager_msgs.srv import ListControllers, SwitchController
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


FLAT_CONTROLLERS = ("joint_state_broadcaster", "imu_sensor_broadcaster",
                    "joint_group_effort_controller", "arm_controller", "gripper_controller")
IMU_TOPIC = "/imu_sensor_broadcaster/imu"
IMU_SAMPLE_COUNT = 3
IMU_MAX_RECEIPT_AGE = 0.75
IMU_MAX_STAMP_GAP = 0.5


def world_control(name, request):
    response = subprocess.run(
        ["gz", "service", "-s", f"/world/{name}/control", "--reqtype", "gz.msgs.WorldControl",
         "--reptype", "gz.msgs.Boolean", "--timeout", "5000", "--req", request],
        capture_output=True, text=True, timeout=7, check=True)
    if "data: true" not in response.stdout:
        raise RuntimeError(f"Gazebo rejected {request!r}: {response.stdout} {response.stderr}")


def require_active_imu_controller(states):
    """Raise unless the IMU broadcaster is present and active."""
    state = states.get("imu_sensor_broadcaster")
    if state is None:
        raise RuntimeError("imu_sensor_broadcaster is missing from controller_manager")
    if state != "active":
        raise RuntimeError(f"imu_sensor_broadcaster is inactive (state={state})")


def validate_imu_samples(samples, now, max_age=IMU_MAX_RECEIPT_AGE,
                         max_gap=IMU_MAX_STAMP_GAP):
    """Validate (simulation_stamp_seconds, wall_receipt_seconds) samples."""
    samples = list(samples)
    if len(samples) < IMU_SAMPLE_COUNT:
        raise RuntimeError(f"IMU stream requires at least {IMU_SAMPLE_COUNT} samples")
    recent = samples[-IMU_SAMPLE_COUNT:]
    stamps = [stamp for stamp, _received_at in recent]
    if any(not math.isfinite(stamp) or stamp < 0 for stamp in stamps):
        raise RuntimeError("IMU stream contains an invalid timestamp")
    if any(later <= earlier for earlier, later in zip(stamps, stamps[1:])):
        raise RuntimeError("IMU timestamps are not strictly increasing")
    if any(later - earlier > max_gap for earlier, later in zip(stamps, stamps[1:])):
        raise RuntimeError("IMU timestamp gap exceeds the allowed interval")
    receipt_times = [received_at for _stamp, received_at in recent]
    if any(not math.isfinite(received_at) for received_at in receipt_times):
        raise RuntimeError("IMU stream contains an invalid receipt time")
    if any(later <= earlier for earlier, later in zip(receipt_times, receipt_times[1:])):
        raise RuntimeError("IMU samples were not received continuously")
    if any(later - earlier > max_age for earlier, later in zip(receipt_times, receipt_times[1:])):
        raise RuntimeError("IMU receipt gap exceeds the allowed interval")
    if now - receipt_times[-1] > max_age:
        raise RuntimeError("IMU stream is stale")


def wait_for_active_imu_controller(node, timeout_sec=8.0):
    """Poll lifecycle state until the IMU broadcaster becomes active."""
    listing = node.create_client(ListControllers, "/controller_manager/list_controllers")
    if not listing.wait_for_service(timeout_sec=5):
        raise RuntimeError("controller_manager is unavailable while checking IMU startup")
    deadline = time.monotonic() + timeout_sec
    last_state = "unknown"
    while time.monotonic() < deadline:
        controller_future = listing.call_async(ListControllers.Request())
        rclpy.spin_until_future_complete(
            node, controller_future, timeout_sec=min(1.0, max(0.0, deadline - time.monotonic())))
        if controller_future.done() and controller_future.exception() is None:
            states = {controller.name: controller.state
                      for controller in controller_future.result().controller}
            last_state = states.get("imu_sensor_broadcaster", "missing")
            if last_state == "active":
                return
        rclpy.spin_once(node, timeout_sec=0.1)
    raise RuntimeError(f"imu_sensor_broadcaster did not become active (last state={last_state})")


def verify_imu_stream(node, timeout_sec=8.0):
    """Wait for an active IMU broadcaster and a fresh, advancing IMU stream."""
    wait_for_active_imu_controller(node, timeout_sec=min(5.0, timeout_sec))

    samples = deque(maxlen=IMU_SAMPLE_COUNT)
    subscription = node.create_subscription(
        Imu, IMU_TOPIC,
        lambda message: samples.append((
            message.header.stamp.sec + message.header.stamp.nanosec * 1e-9,
            time.monotonic(),
        )),
        qos_profile_sensor_data,
    )
    deadline = time.monotonic() + timeout_sec
    last_error = None
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(0.1, max(0.0, deadline - time.monotonic())))
            if len(samples) < IMU_SAMPLE_COUNT:
                continue
            try:
                validate_imu_samples(samples, time.monotonic())
                node.get_logger().info(
                    f"IMU broadcaster active; {len(samples)} advancing samples received on {IMU_TOPIC}."
                )
                return
            except RuntimeError as error:
                last_error = error
    finally:
        node.destroy_subscription(subscription)
    detail = f" Last sample check: {last_error}." if last_error else " No samples received."
    raise RuntimeError(f"IMU data did not become fresh and continuous within {timeout_sec:.1f}s.{detail}")


def controller_client(node, service_type, name):
    """Retry DDS discovery only, while the world is still paused."""
    endpoint = f'/controller_manager/{name}'
    for attempt in range(3):
        client = node.create_client(service_type, endpoint)
        if client.wait_for_service(timeout_sec=5.):
            return client
        node.destroy_client(client)
        if attempt < 2:
            node.get_logger().warning(f'Retrying discovery of {endpoint} before activating CHAMP')
    raise RuntimeError(f'CHAMP controller manager is unavailable at {endpoint} after 15 s')


def activate(node, world_name):
    switch = controller_client(node, SwitchController, 'switch_controller')
    listing = controller_client(node, ListControllers, 'list_controllers')
    request = SwitchController.Request(activate_controllers=list(FLAT_CONTROLLERS),
                                       strictness=SwitchController.Request.STRICT, activate_asap=True)
    request.timeout.sec = 8
    future = switch.call_async(request)
    for _ in range(8):
        rclpy.spin_until_future_complete(node, future, timeout_sec=0.20)
        if future.done():
            break
        world_control(world_name, "pause: true multi_step: 4")
    rclpy.spin_until_future_complete(node, future, timeout_sec=0.5)
    if not future.done() or future.exception() is not None or not future.result().ok:
        raise RuntimeError("CHAMP leg and arm controllers could not activate at startup")
    states = listing.call_async(ListControllers.Request())
    rclpy.spin_until_future_complete(node, states, timeout_sec=2.0)
    if not states.done() or states.exception() is not None:
        raise RuntimeError("controller_manager did not return controller states after activation")
    active = {c.name: c for c in states.result().controller if c.state == "active"} if states.done() else {}
    if (not set(FLAT_CONTROLLERS).issubset(active)
            or len(active["joint_group_effort_controller"].claimed_interfaces) != 12):
        raise RuntimeError("CHAMP expected the leg JTC to own all twelve effort interfaces")
    world_control(world_name, "pause: false")
    verify_imu_stream(node)
    node.get_logger().info("CHAMP controls all 12 leg joints; Gazebo resumed with a healthy IMU stream.")


if __name__ == "__main__":
    check_imu_only = len(sys.argv) > 1 and sys.argv[1] == "--check-imu"
    world = None if check_imu_only else sys.argv[1]
    rclpy.init(args=[])
    node = rclpy.create_node("me332_imu_startup_check" if check_imu_only else "me332_champ_startup")
    try:
        verify_imu_stream(node) if check_imu_only else activate(node, world)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
