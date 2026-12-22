#!/usr/bin/env python3
"""Correct CHAMP straight-line tracking and calibrate in-place turn rates."""

from dataclasses import dataclass, fields
import math
import signal


ZERO = (0.0,) * 6


@dataclass(frozen=True)
class Settings:
    forward_scale: float = 0.94
    reverse_scale: float = 0.88
    longitudinal_gain: float = 0.8
    max_longitudinal_correction: float = 0.05
    max_longitudinal_speed: float = 0.3
    lateral_gain: float = 0.6
    max_lateral_correction: float = 0.055
    heading_gain: float = 1.6
    max_heading_correction: float = 0.18
    reverse_heading_gain: float = 0.0
    turn_left_scale: float = 1.0
    turn_right_scale: float = 1.0
    turn_heading_gain: float = 0.0
    turn_max_correction: float = 0.055
    turn_position_gain: float = 0.0
    turn_max_translation_correction: float = 0.05
    turn_error_filter_s: float = 0.0
    odom_timeout: float = 0.25
    command_timeout: float = 0.35

    def __post_init__(self):
        positive = ("forward_scale", "reverse_scale", "max_longitudinal_speed", "turn_left_scale",
                    "turn_right_scale", "odom_timeout", "command_timeout")
        for field in fields(self):
            value = getattr(self, field.name)
            if not math.isfinite(value) or value < 0 or (field.name in positive and value == 0):
                raise ValueError(f"Invalid value for {field.name}: {value}")


def clamp(value, limit):
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class OdometrySample:
    stamp: float
    x: float
    y: float
    yaw: float
    frames: tuple[str, str]


class StraightTracker:
    def __init__(self, settings):
        self.settings = settings
        self.odom = None
        self.start_pose = None
        self.last_time = None
        self.last_command_time = None
        self.last_requested_speed = 0.0
        self.desired_distance = 0.0
        self.turn_frames = None
        self.turn_reference_x = 0.0
        self.turn_reference_y = 0.0
        self.turn_reference_yaw = 0.0
        self.turn_yaw_error = 0.0
        self.last_requested_turn_rate = 0.0
        self.output = ZERO

    def observe_odometry(self, stamp, x, y, rotation, frames, *, received_at=None):
        if (not all(math.isfinite(value) for value in (stamp, x, y, *rotation))
                or stamp <= 0.0 or not all(frames)
                or (received_at is not None and stamp > received_at + 0.05)
                or (self.odom is not None and stamp <= self.odom.stamp)):
            return
        norm = math.hypot(*rotation)
        if norm < 1e-6 or not math.isfinite(norm):
            return
        qx, qy, qz, qw = (value / norm for value in rotation)
        yaw = math.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz))
        self.odom = OdometrySample(stamp, x, y, yaw, frames)

    def odometry_is_fresh(self, now):
        return self.odom is not None and -0.05 <= now - self.odom.stamp <= self.settings.odom_timeout

    def update_clock(self, now):
        rewound = self.last_time is not None and now < self.last_time
        self.last_time = now
        if rewound:
            self.odom = None
            self.start_pose = None
            self.turn_frames = None
            self.last_command_time = None
        return rewound

    def command(self, now, twist):
        self.update_clock(now)
        previous_time = self.last_command_time
        self.last_command_time = now
        pure_turn = twist[5] != 0.0 and not any(twist[:5])
        if not pure_turn:
            self.turn_frames = None
        if not all(math.isfinite(value) for value in twist):
            self.start_pose = None
            self.turn_frames = None
            self.output = ZERO
        elif pure_turn:
            self.start_pose = None
            self.output = self.track_turn(now, previous_time, twist[5])
        elif twist[0] == 0.0 or any(twist[1:]):
            self.start_pose = None
            self.output = twist
        elif self.odometry_is_fresh(now):
            self.output = self.track(
                now, previous_time, twist[0],
                reverse_heading=twist[0] < 0.0 and not any(twist[1:]),
            )
        else:
            self.start_pose = None
            self.output = ZERO
        return self.output

    def track_turn(self, now, previous_time, requested_rate):
        config = self.settings
        scale = config.turn_left_scale if requested_rate > 0.0 else config.turn_right_scale
        feedforward = requested_rate * scale
        if not config.turn_heading_gain and not config.turn_position_gain:
            return 0.0, 0.0, 0.0, 0.0, 0.0, feedforward
        if not self.odometry_is_fresh(now):
            self.turn_frames = None
            return ZERO
        if (self.turn_frames != self.odom.frames or previous_time is None
                or now - previous_time > config.command_timeout or requested_rate * self.last_requested_turn_rate <= 0.0):
            self.turn_frames = self.odom.frames
            self.turn_reference_x = self.odom.x
            self.turn_reference_y = self.odom.y
            self.turn_reference_yaw = self.odom.yaw
            self.turn_yaw_error = 0.0
        else:
            dt = now - previous_time
            self.turn_reference_yaw += self.last_requested_turn_rate * dt
            if config.turn_heading_gain:
                yaw_error = math.remainder(self.turn_reference_yaw - self.odom.yaw, math.tau)
                # Smooth the heading error across the roll of the diagonal trot.
                weight = dt / (config.turn_error_filter_s + dt) if config.turn_error_filter_s else 1.0
                self.turn_yaw_error += weight * (yaw_error - self.turn_yaw_error)
        self.last_requested_turn_rate = requested_rate

        direction = math.copysign(1.0, requested_rate)
        yaw_correction = clamp(config.turn_heading_gain * self.turn_yaw_error, config.turn_max_correction)
        yaw_rate = direction * max(0.0, direction * (feedforward + yaw_correction))

        dx = self.odom.x - self.turn_reference_x
        dy = self.odom.y - self.turn_reference_y
        cos_yaw, sin_yaw = math.cos(self.odom.yaw), math.sin(self.odom.yaw)
        body_x_error = cos_yaw * dx + sin_yaw * dy
        body_y_error = -sin_yaw * dx + cos_yaw * dy
        body_x = clamp(-config.turn_position_gain * body_x_error,
                       config.turn_max_translation_correction)
        body_y = clamp(-config.turn_position_gain * body_y_error,
                       config.turn_max_translation_correction)
        return body_x, body_y, 0.0, 0.0, 0.0, yaw_rate

    def track(self, now, previous_time, requested_speed, *, reverse_heading=False):
        config = self.settings
        requested_speed = clamp(requested_speed, config.max_longitudinal_speed)
        direction = math.copysign(1.0, requested_speed)
        if (self.start_pose is None or math.copysign(1.0, self.last_requested_speed) != direction
                or now - previous_time > config.command_timeout or self.start_pose.frames != self.odom.frames):
            self.start_pose = self.odom
            self.desired_distance = 0.0
        else:
            self.desired_distance += self.last_requested_speed * (now - previous_time)
        self.last_requested_speed = requested_speed

        start = self.start_pose
        dx, dy = self.odom.x - start.x, self.odom.y - start.y
        cos_start, sin_start = math.cos(start.yaw), math.sin(start.yaw)
        along = cos_start * dx + sin_start * dy
        cross = -sin_start * dx + cos_start * dy
        heading_error = math.remainder(self.odom.yaw - start.yaw, math.tau)

        scale = config.forward_scale if direction > 0.0 else config.reverse_scale
        along_speed = requested_speed * scale + clamp(
            config.longitudinal_gain * (self.desired_distance - along), config.max_longitudinal_correction
        )
        along_speed = direction * max(0.0, min(config.max_longitudinal_speed, direction * along_speed))
        cross_speed = clamp(-config.lateral_gain * cross, config.max_lateral_correction)
        cos_heading, sin_heading = math.cos(heading_error), math.sin(heading_error)
        body_x = cos_heading * along_speed + sin_heading * cross_speed
        body_x = direction * max(0.0, min(config.max_longitudinal_speed, direction * body_x))
        body_y = clamp(-sin_heading * along_speed + cos_heading * cross_speed, config.max_lateral_correction)
        heading_gain = config.heading_gain
        if reverse_heading and config.reverse_heading_gain:
            heading_gain = config.reverse_heading_gain
        yaw_rate = clamp(-heading_gain * heading_error, config.max_heading_correction)
        return body_x, body_y, 0.0, 0.0, 0.0, yaw_rate

    def watchdog(self, now):
        rewound = self.update_clock(now)
        tracking = self.start_pose is not None or self.turn_frames is not None
        if self.output == ZERO and not tracking:
            return None
        if (rewound or now - self.last_command_time > self.settings.command_timeout
                or (tracking and not self.odometry_is_fresh(now))):
            self.start_pose = None
            self.turn_frames = None
            self.output = ZERO
            return ZERO
        return None


def main():
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    class TrackerNode(Node):
        def __init__(self):
            super().__init__("champ_straight_tracker")
            default_settings = Settings()
            settings = Settings(**{
                field.name: self.declare_parameter(field.name, getattr(default_settings, field.name)).value
                for field in fields(default_settings)
            })
            odom_topic = self.declare_parameter("odom_topic", "/odom").value
            if not odom_topic:
                raise ValueError("odom_topic must name an odometry topic")
            self.tracker = StraightTracker(settings)
            self.output = self.create_publisher(Twist, "/champ/cmd_vel_corrected", 10)
            self.create_subscription(Twist, "/cmd_vel", self.on_command, 10)
            self.create_subscription(Odometry, odom_topic, self.on_odom, qos_profile_sensor_data)
            self.create_timer(0.025, self.on_watchdog)
            self.get_logger().info(f"Straight-line feedback source: {odom_topic}")

        def seconds(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def on_odom(self, message):
            header = message.header
            stamp = header.stamp.sec + header.stamp.nanosec * 1e-9
            position = message.pose.pose.position
            orientation = message.pose.pose.orientation
            self.tracker.observe_odometry(
                stamp, position.x, position.y, (orientation.x, orientation.y, orientation.z, orientation.w),
                (header.frame_id, message.child_frame_id), received_at=self.seconds(),
            )

        def on_command(self, message):
            linear, angular = message.linear, message.angular
            self.publish(self.tracker.command(self.seconds(), (linear.x, linear.y, linear.z,
                                                               angular.x, angular.y, angular.z)))

        def on_watchdog(self):
            stop = self.tracker.watchdog(self.seconds())
            if stop is not None:
                self.publish(stop)

        def publish(self, values):
            message = Twist()
            message.linear.x, message.linear.y, message.linear.z = values[:3]
            message.angular.x, message.angular.y, message.angular.z = values[3:]
            self.output.publish(message)

    rclpy.init()
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # The launch service can forward SIGINT after the process group receives it.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
