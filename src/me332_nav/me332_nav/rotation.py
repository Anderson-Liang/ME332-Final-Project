"""Odometry feedback for a relative, in-place Go2 turn."""

from dataclasses import dataclass
import math


ROTATION_POSITION_TOLERANCE_M = 0.05
# Clear the standard world's 21 mm start disc while reducing turn oscillation.
ROTATION_SWING_HEIGHT_M = 0.03
ROTATION_MAX_POSITION_DRIFT_M = 0.20


@dataclass(frozen=True)
class RotationCommand:
    angular: float
    done: bool = False
    linear: float = 0.0
    lateral: float = 0.0


def position_hold_velocity(anchor, current, yaw, *, gain=0.8, max_speed=0.06, deadband=0.01):
    """Return a bounded body-frame velocity that holds the rotation start point."""
    try:
        anchor = tuple(anchor)
        current = tuple(current)
        valid = (len(anchor) == len(current) == 2
                 and all(type(value) in (int, float) and math.isfinite(value)
                         for value in (*anchor, *current, yaw, gain, max_speed, deadband)))
    except (TypeError, ValueError, OverflowError):
        valid = False
    if (not valid or gain <= 0. or not 0. < max_speed <= 0.2
            or not 0. <= deadband < 0.1):
        raise ValueError("旋转位置反馈参数无效")

    dx, dy = anchor[0] - current[0], anchor[1] - current[1]
    error = math.hypot(dx, dy)
    if error <= deadband:
        return 0.0, 0.0
    world_x, world_y = gain * dx, gain * dy
    scale = min(1.0, max_speed / math.hypot(world_x, world_y))
    world_x *= scale
    world_y *= scale
    cosine, sine = math.cos(yaw), math.sin(yaw)
    return cosine * world_x + sine * world_y, -sine * world_x + cosine * world_y


class RelativeRotation:
    """Track signed travel through yaw wraps, including motion after braking."""

    MAX_CORRECTIONS = 3
    # The measured walking-to-stance yaw rebound can reach about 29 degrees.
    MAX_COMPENSATION = math.radians(35)

    def __init__(self, direction, degrees, yaw):
        if (direction not in ("left", "right") or type(degrees) not in (int, float)
                or not 1 <= degrees <= 360):
            raise ValueError("旋转需要左右方向和1到360度的有效角度")
        self._direction = 1 if direction == "left" else -1
        self.target = self._direction * math.radians(degrees)
        self.tolerance = math.radians(min(1.0, degrees * 0.1))
        self.settled_tolerance = math.radians(min(3.0, degrees * 0.2))
        self.previous = self._check_yaw(yaw)
        self.turned = 0.0
        self._brake_at = self.target
        self._stopped_at = None
        self._corrections = 0

    @staticmethod
    def _check_yaw(yaw):
        try:
            valid = type(yaw) in (int, float) and math.isfinite(yaw)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("旋转里程计角度无效")
        return yaw

    @property
    def turned_degrees(self):
        return math.degrees(self.turned)

    def observe(self, yaw):
        """Consume a yaw sample, also usable while the legs are settling."""
        delta = self._check_yaw(yaw) - self.previous
        self.turned += math.atan2(math.sin(delta), math.cos(delta))
        self.previous = yaw

    def step(self, yaw):
        """Brake on reaching or crossing the threshold. Verify with settled()."""
        self.observe(yaw)
        remaining = self._direction * (self._brake_at - self.turned)
        if self._stopped_at is None and remaining <= self.tolerance:
            self._stopped_at = self.turned
        if self._stopped_at is not None:
            return RotationCommand(0.0, done=True)
        # Match the pure-yaw stepping threshold used by WaypointFollower.
        speed = min(0.35, max(0.24, 1.5 * remaining))
        return RotationCommand(self._direction * speed)

    def settled(self, yaw):
        """Verify the actual final angle, or prepare one bounded correction."""
        self.observe(yaw)
        if self._stopped_at is None:
            raise RuntimeError("旋转尚未停车，无法复核角度")
        error = self.target - self.turned
        if abs(error) <= self.settled_tolerance:
            return True
        if self._corrections >= self.MAX_CORRECTIONS:
            raise RuntimeError("旋转纠偏后站稳角度仍超出容差，已停车")

        # Returning to a fixed stance can undo a turn. Learn the signed change
        # along the previous travel direction, then apply it to the next one.
        rebound = self._direction * (self._stopped_at - self.turned)
        limit = min(self.MAX_COMPENSATION, abs(self.target) * 0.25)
        # If the base coasted instead, brake earlier but still travel at least
        # half the measured error before asking the legs to settle again.
        adjustment = max(-limit, -abs(error) / 2, min(limit, rebound))
        self._direction = math.copysign(1.0, error)
        self._brake_at = self.target + self._direction * adjustment
        self._stopped_at = None
        self._corrections += 1
        return False
