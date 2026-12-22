"""Conservative four-leg posture targets for the simulation RL adapter."""

import math


LINK_LENGTH_M = 0.213
JOINT_LIMITS = ((-1.5708, 3.4907), (-2.7227, -0.83776))
DEFAULT_CROUCH_LOWERING_M = 0.10


def _foot_xz(thigh, calf, length):
    return (-length * (math.sin(thigh) + math.sin(thigh + calf)),
            -length * (math.cos(thigh) + math.cos(thigh + calf)))


def crouch_target(stand, lowering_m=DEFAULT_CROUCH_LOWERING_M, link_length_m=LINK_LENGTH_M):
    """Lower the standing pose while preserving each foot's horizontal position.

    The target is derived from two-link leg geometry and checked against the
    vendor Go2 joint limits. Completion is still determined from measured odometry.
    """
    if len(stand) != 12 or not all(math.isfinite(float(value)) for value in stand):
        raise ValueError('Expected twelve finite standing joint angles')
    if not math.isfinite(lowering_m) or not 0.005 <= lowering_m <= 0.10:
        raise ValueError('lowering_m must be between 0.005 and 0.10 m')
    if not math.isfinite(link_length_m) or link_length_m <= 0:
        raise ValueError('link_length_m must be positive and finite')

    result = [float(value) for value in stand]
    for offset in range(0, 12, 3):
        thigh, calf = result[offset + 1:offset + 3]
        x, z = _foot_xz(thigh, calf, link_length_m)
        target_z = z + lowering_m
        radius_squared = x*x + target_z*target_z
        cosine = (radius_squared - 2*link_length_m*link_length_m) / (2*link_length_m*link_length_m)
        if not -1.0 <= cosine <= 1.0:
            raise ValueError('Requested crouch height is outside the leg workspace')
        target_calf = -math.acos(cosine)
        middle = math.atan2(-x, -target_z)
        target_thigh = middle - target_calf / 2.0
        for value, (lower, upper) in zip((target_thigh, target_calf), JOINT_LIMITS):
            if not lower <= value <= upper:
                raise ValueError('Requested crouch target exceeds the Go2 joint limits')
        result[offset + 1] = target_thigh
        result[offset + 2] = target_calf
    return result


def posture_request_allowed(initialized, status, walking, command):
    """Reject posture changes unless the RL gait has settled at zero velocity."""
    if not initialized:
        return False, 'RL gait has not reached its ready state'
    if status.startswith('blocked:'):
        return False, 'RL gait is blocked and requires reset'
    if walking or any(abs(value) > 1e-4 for value in command):
        return False, 'Stop the base and wait for the gait to settle before changing posture'
    if status != 'idle':
        return False, 'RL gait must be idle before changing posture'
    return True, ''


def posture_height_reached(standing, height_m):
    """Check the measured body-height target used by the gesture controller."""
    if not math.isfinite(height_m):
        return False
    return height_m >= 0.29 if standing else height_m <= 0.245
