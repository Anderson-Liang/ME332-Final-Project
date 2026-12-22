"""Yaw plus planar three-pitch-joint arm. Distances are metres."""

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, isfinite, pi, sin

mount_x = 0.188
mount_z = 0.089
upper = 0.245
forearm = 0.300
tool_offset = 0.096
# Stow the jaws over the rear of the trunk, clear of the front camera and lidar.
stow = (pi, -1.8, 1.95, pi / 2 - .15)
limits = ((-pi, pi), (-2.12, 1.40), (0.0, 2.9), (-2.70, 2.60))
work_yaw_limit = 1.35


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


@dataclass(frozen=True)
class Pose:
    position: tuple[float, float, float]
    rotation: tuple[float, float, float, float]

    def rotate(self, point, inverse=False):
        x, y, z, w = self.rotation
        vector = (-x, -y, -z) if inverse else (x, y, z)
        first = cross(vector, point)
        second = cross(vector, first)
        return tuple(point[i] + 2 * (w * first[i] + second[i]) for i in range(3))

    def transform(self, point):
        return tuple(a + b for a, b in zip(self.position, self.rotate(point)))

    def inverse_transform(self, point):
        return self.rotate(tuple(a - b for a, b in zip(point, self.position)), inverse=True)


def solve(target, pitch=pi / 2):
    """Elbow-up inverse kinematics for the center between the jaws."""
    x, y, z = target
    if not all(isfinite(value) for value in (*target, pitch)):
        raise ValueError("Target pose must be finite")
    yaw = atan2(y, x - mount_x)
    # Reserve the rear sector for raised joint-space turns. Low Cartesian
    # approaches from behind would drive the fingers through the trunk.
    if abs(yaw) > work_yaw_limit:
        raise ValueError(f"Target exceeds the forward manipulation yaw limit at {target!r}")
    wrist_r = hypot(x - mount_x, y) - tool_offset * cos(pitch)
    wrist_z = z - mount_z + tool_offset * sin(pitch)
    elbow_cos = (wrist_r**2 + wrist_z**2 - upper**2 - forearm**2) / (2 * upper * forearm)
    if not -1 - 1e-9 <= elbow_cos <= 1 + 1e-9:
        raise ValueError(f"Target unreachable by the arm at {target!r}")
    elbow = acos(min(1.0, max(-1.0, elbow_cos)))
    shoulder = atan2(-wrist_z, wrist_r) - atan2(forearm * sin(elbow), upper + forearm * cos(elbow))
    wrist = pitch - shoulder - elbow
    joints = (yaw, shoulder, elbow, wrist)
    if any(not lo <= q <= hi for q, (lo, hi) in zip(joints, limits)):
        raise ValueError(f"Target exceeds a mechanical joint limit at {target!r}")
    return joints


def transport_pose(model):
    """Both courses keep cargo over the trunk in the same raised pose."""
    return stow


def forward(joints):
    yaw, shoulder, elbow, wrist = joints
    pitch = shoulder + elbow + wrist
    radius = upper * cos(shoulder) + forearm * cos(shoulder + elbow) + tool_offset * cos(pitch)
    z = mount_z - upper * sin(shoulder) - forearm * sin(shoulder + elbow) - tool_offset * sin(pitch)
    return (mount_x + radius * cos(yaw), radius * sin(yaw), z), pitch


def target_from_world(base, point, *, horizontal=False):
    """Choose a world-down or world-horizontal tool axis despite body tilt."""
    local = base.inverse_transform(point)
    yaw = atan2(local[1], local[0] - mount_x)
    if horizontal:
        radial_z = base.rotate((cos(yaw), sin(yaw), 0.0))[2]
        up_z = base.rotate((0.0, 0.0, 1.0))[2]
        return local, atan2(radial_z, up_z)
    down = base.rotate((0.0, 0.0, -1.0), inverse=True)
    pitch = atan2(-down[2], down[0] * cos(yaw) + down[1] * sin(yaw))
    return local, pitch
