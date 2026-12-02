"""Waypoint feedback controller independent of ROS message types."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Command:
    linear: float
    angular: float
    done: bool = False
    lateral: float = 0.0


@dataclass
class TiltGuard:
    limit: float
    hold_seconds: float
    raised_at: float | None = None

    def __post_init__(self):
        if not (0 < self.limit < math.pi and math.isfinite(self.hold_seconds) and self.hold_seconds >= 0):
            raise ValueError("Expected a body tilt limit in (0, pi) and a nonnegative hold time")

    def check(self, body_tilt, odom_time):
        """Return whether to stop now and whether excessive tilt persisted."""
        if body_tilt <= self.limit:
            self.raised_at = None
            return False, False
        if self.raised_at is None or odom_time < self.raised_at:
            self.raised_at = odom_time
        return True, odom_time - self.raised_at >= self.hold_seconds


def angular_error(target, current):
    return (target - current + math.pi) % math.tau - math.pi


class WaypointFollower:
    def __init__(
        self,
        waypoints,
        final_yaw,
        max_linear=0.20,
        max_angular=0.45,
        corner_tolerance=0.10,
        dock_tolerance=0.035,
        dock_yaw_tolerance=0.075,
        max_lateral=0.15,
    ):
        self.waypoints = tuple(waypoints)
        self.final_yaw = final_yaw
        self.max_linear = max_linear
        self.max_angular = max_angular
        self.max_lateral = max_lateral
        self.corner_tolerance = corner_tolerance
        self.dock_tolerance = dock_tolerance
        self.dock_yaw_tolerance = dock_yaw_tolerance
        self.index = 0
        self.initial_yaw = None
        self.turn_anchor = None
        self.aligning_dock = False
        if not self.waypoints or min(
            max_linear, max_angular, corner_tolerance, dock_tolerance, dock_yaw_tolerance,
            max_lateral,
        ) <= 0:
            raise ValueError("the follower requires waypoints and positive limits")

    def turn(self, error):
        # The Go2 trot controller starts stepping above 0.20 rad/s in pure yaw.
        speed = min(self.max_angular, max(0.24, abs(1.5 * error)))
        return math.copysign(speed, error)

    def motion(self, pose, target, angular, limit, gain):
        dx, dy = target[0] - pose.x, target[1] - pose.y
        if math.hypot(dx, dy) < 0.018:
            return Command(0.0, angular)
        cos_yaw, sin_yaw = math.cos(pose.yaw), math.sin(pose.yaw)
        forward = cos_yaw * dx + sin_yaw * dy
        lateral = -sin_yaw * dx + cos_yaw * dy
        largest = max(abs(forward), abs(lateral))
        # At least one body axis must exceed the Guide trot activation threshold.
        scale = min(limit / largest, max(gain, 0.05 / largest))
        return Command(
            max(-self.max_linear, min(self.max_linear, scale * forward)),
            angular,
            lateral=max(-self.max_lateral, min(self.max_lateral, scale * lateral)),
        )

    def step(self, pose):
        if self.initial_yaw is None:
            self.initial_yaw = pose.yaw
        goal = self.waypoints[self.index]
        distance = math.hypot(goal[0] - pose.x, goal[1] - pose.y)
        at_final = self.index == len(self.waypoints) - 1
        if not at_final and distance <= self.corner_tolerance:
            self.index += 1
            self.turn_anchor = None
            return Command(0.0, 0.0)
        if at_final and (self.aligning_dock or distance <= self.corner_tolerance):
            self.aligning_dock = True
            heading_error = angular_error(self.final_yaw, pose.yaw)
            yaw_ready = abs(heading_error) <= self.dock_yaw_tolerance
            if yaw_ready and distance <= self.dock_tolerance:
                return Command(0.0, 0.0, done=True)
            angular = 0.0 if yaw_ready else self.turn(heading_error)
            return self.motion(pose, goal, angular, limit=0.12, gain=2.0)

        anchor = (pose.x, pose.y)
        heading = self.initial_yaw
        if self.index:
            previous = self.waypoints[self.index - 1]
            heading = math.atan2(goal[1] - previous[1], goal[0] - previous[0])
            progress = (
                (pose.x - previous[0]) * math.cos(heading)
                + (pose.y - previous[1]) * math.sin(heading)
            )
            if progress < 0.23:
                anchor = previous

        heading_error = angular_error(heading, pose.yaw)
        if self.turn_anchor is not None and abs(heading_error) <= 0.18:
            self.turn_anchor = None
        if self.turn_anchor is None and abs(heading_error) > 0.33:
            self.turn_anchor = anchor
        if self.turn_anchor is not None:
            return self.motion(
                pose, self.turn_anchor, self.turn(heading_error), limit=0.15, gain=2.0
            )
        angular = max(-self.max_angular, min(self.max_angular, 1.8 * heading_error))
        return self.motion(pose, goal, angular, limit=self.max_linear, gain=1.0)
