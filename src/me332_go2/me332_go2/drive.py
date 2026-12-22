import math


class GaitInput:
    """Translate ROS body-frame speeds to the pinned Guide controller's inputs."""

    pose_odom_timeout = .25
    pose_transition_timeout = 3.1
    crouched_height = .225
    standing_height = .290

    def __init__(self, command_timeout=0.5):
        self.command_timeout = command_timeout
        self.start_time = None
        self.last_sample = None
        self.twist_time = None
        self.axes = (0.0, 0.0, 0.0)
        self.height = None
        self.height_time = None
        self.posture = "trot"
        self.pose_request_time = None
        self.pose_switch_seen = False

    def set_height(self, now, height):
        self.height = height if math.isfinite(height) and .03 < height < 1.0 else None
        self.height_time = now

    def height_is_fresh(self, now):
        return self.height is not None and 0 <= now - self.height_time <= self.pose_odom_timeout

    def request_stand(self, now, stand):
        if not self.height_is_fresh(now):
            return False, "No fresh valid Gazebo odometry height."
        if self.start_time is None or now - self.start_time < 2.0:
            return False, "Guide startup is still settling."
        transition = "raising" if stand else "lowering"
        if self.posture in ("raising", "lowering"):
            accepted = self.posture == transition
            return accepted, "Pose request already active." if accepted else "Pose transition active."
        if self.posture == ("trot" if stand else "down"):
            return True, "Pose already selected."
        self.posture = transition
        self.pose_request_time = now
        self.pose_switch_seen = False
        self.twist_time = None
        return True, "Rise accepted." if stand else "Crouch accepted."

    def set_twist(self, now, forward, left, yaw_rate):
        self.twist_time = now
        if not all(math.isfinite(value) for value in (forward, left, yaw_rate)):
            self.axes = (0.0, 0.0, 0.0)
            return
        forward = max(-0.20, min(0.20, forward))
        left = max(-0.15, min(0.15, left))
        yaw_rate = max(-0.45, min(0.45, yaw_rate))
        # Guide's code maps ly to +x, lx to -y, and rx to -yaw.
        self.axes = (-left / 0.3, forward / 0.4, -yaw_rate / 0.5)

    def sample(self, now):
        if self.start_time is None or now < self.last_sample:
            self.start_time = now
            self.twist_time = None
            self.posture = "trot"
        self.last_sample = now
        elapsed = now - self.start_time
        if self.posture != "trot":
            command = self.pose_command(now)
            return command, 0.0, 0.0, 0.0
        # The simulation activates in FIXEDSTAND. Sending 4 requests
        # trotting once the Guide controller has finished its stand sequence.
        fresh = self.twist_time is not None and 0 <= now - self.twist_time <= self.command_timeout
        axes = self.axes if elapsed >= 2.0 and fresh else (0.0, 0.0, 0.0)
        return 4, *axes

    def pose_command(self, now):
        if self.posture in ("down", "held"):
            return 0
        raising = self.posture == "raising"
        if self.height_is_fresh(now):
            if raising and self.height >= self.standing_height:
                self.posture = "trot"
                self.twist_time = None
                return 4
            if not raising and self.height <= self.crouched_height:
                self.posture = "down"
                return 0
            # The same upstream command toggles each fixed posture. Once
            # physical motion toward the other posture is visible, release it.
            if (raising and self.height >= .255) or (not raising and self.height <= .275):
                self.pose_switch_seen = True
        if now - self.pose_request_time >= self.pose_transition_timeout:
            self.posture = "held"
            return 0
        if not self.height_is_fresh(now) or self.pose_switch_seen:
            return 0
        return 2
