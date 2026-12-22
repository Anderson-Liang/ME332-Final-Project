"""Fresh cargo pose, ground clearance and arm-controller safety checks."""
import math
from time import monotonic

from me332_arm.kinematics import transport_pose


CONTROLLER_JOINTS = {
    'arm_controller': ('arm_yaw_joint', 'arm_shoulder_joint',
                       'arm_elbow_joint', 'arm_wrist_joint'),
    'gripper_controller': ('gripper_left_joint', 'gripper_right_joint'),
}


class CargoSafety:
    """Consume the arm's existing observations and trajectory feedback."""

    def __init__(self, terrain_height, *, now=monotonic):
        self.terrain_height = terrain_height
        self.now = now
        self.objects = {}
        self.held = 'unknown'
        self.observed_at = None
        self.feedback = {}
        self.minimum_clearance = math.inf

    def receive_observations(self, message):
        parts = message.data.split()
        if not parts or (len(parts)-1) % 8:
            return
        objects = {}
        try:
            for index in range(1, len(parts), 8):
                values = tuple(map(float, parts[index+1:index+8]))
                if len(values) != 7 or not all(map(math.isfinite, values)):
                    return
                objects[parts[index]] = values
        except ValueError:
            return
        self.held, self.objects = parts[0], objects
        self.observed_at = self.now()

    def receive_controller(self, name, message):
        expected = CONTROLLER_JOINTS.get(name)
        names = tuple(getattr(message, 'joint_names', ()))
        positions = tuple(getattr(message.feedback, 'positions', ()))
        velocities = tuple(getattr(message.feedback, 'velocities', ()))
        if (expected is None or names != expected or len(positions) != len(expected)
                or len(velocities) != len(expected)
                or not all(math.isfinite(value) for value in (*positions, *velocities))):
            self.feedback.pop(name, None)
            return
        self.feedback[name] = (self.now(), names, positions, velocities)

    def problem(self, expected, *, half_height=.025):
        now = self.now()
        if self.observed_at is None or now-self.observed_at > 2.:
            return 'cargo arm observation is missing or stale'
        if self.held != expected:
            return f'arm reports holding {self.held} while expected cargo is {expected}'
        if not {'arm_base', 'palm', expected} <= self.objects.keys():
            return f'cargo observation is missing arm_base, palm or {expected}'
        cargo = self.objects[expected]
        try:
            terrain = self.terrain_height(cargo[0], cargo[1])
        except Exception:
            return 'cargo terrain height could not be determined'
        clearance = cargo[2]-half_height-terrain
        if not math.isfinite(clearance) or clearance < .04:
            return f'cargo clearance {clearance:.3f} m is below 0.040 m'
        self.minimum_clearance = min(self.minimum_clearance, clearance)
        for name in ('arm_controller', 'gripper_controller'):
            feedback = self.feedback.get(name)
            if feedback is None or now-feedback[0] > 2.:
                return f'{name} feedback is missing or stale'
            _, names, positions, velocities = feedback
            if name == 'arm_controller':
                target = transport_pose(expected)
                actual_by_name = dict(zip(names, positions))
                if max(abs(actual_by_name[joint]-desired)
                       for joint, desired in zip(CONTROLLER_JOINTS[name], target)) > .30:
                    return 'arm is not in its stowed transport pose'
        return None
