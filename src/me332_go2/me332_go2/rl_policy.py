"""Go2 RL Lab mixed MoE-CTS 82500. All vectors here use policy order, quaternions wxyz."""
from hashlib import sha256
from pathlib import Path
import json
import os

import numpy as np
import yaml


MODEL = "6ad8e4672301be9d2e3c610b2c9a79cf2833993fd0a6b253622e96faab1a8f95"
DEPLOY = "2debbfa70b38f0188743c8e68e6e600064cace459afc22af4ca4c26c7f2267ca"
FEATURES = (3, 3, 3, 12, 12, 12)
DT = 0.02


def default_rl_root(start=None):
    """Resolve local RL assets from the selected workspace independently of cwd."""
    configured = os.environ.get('ME332_RL_ROOT')
    if configured:
        return str(Path(configured).expanduser().resolve())
    workspace = os.environ.get('ME332_WORKSPACE_ROOT')
    if workspace:
        return str(Path(workspace).expanduser().resolve() / '.local/rl')
    path = Path(start or __file__).expanduser().resolve()
    for parent in (path, *path.parents):
        if (parent / 'scripts/use_workspace.bash').is_file():
            return str(parent / '.local/rl')
    # A globally installed package may have no local asset directory. Keep the
    # default empty so an explicit launch argument can still supply it.
    return ''


def checked(path, digest):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected Go2 RL Lab artifact: {path}")
    return data


def deployment(root):
    path = Path(root) / 'go2_rl_lab/deploy/deploy_mujoco/config.yaml'
    return yaml.safe_load(checked(path, DEPLOY))


def gravity(q):
    norm = np.linalg.norm(q)
    if not 0.95 < norm < 1.05:
        raise ValueError("Invalid orientation")
    w, x, y, z = np.asarray(q) / norm
    return np.array([2*(w*y-z*x), -2*(z*y+w*x), 1-2*(w*w+z*z)], dtype=np.float32)


def body_rate_z(previous, current, dt):
    """Z component of log(q_prev^-1 q_now) / dt in the body frame, wxyz."""
    if not (0. < dt < .12):
        raise ValueError('Invalid IMU interval')
    w, x, y, z = previous
    a, b, c, d = current
    scalar = w*a+x*b+y*c+z*d
    vector = np.array([w*b-x*a-y*d+z*c, w*c+x*d-y*a-z*b, w*d-x*c+y*b-z*a])
    length = np.linalg.norm(vector)
    if length < 1.e-12:
        return 0.
    angle = 2*np.arctan2(length, abs(scalar))
    return float(np.copysign(angle, scalar)*vector[2]/(length*dt))


def body_speed(wxyz, dx, dy, dt):
    """Project planar odometry onto the heading, in the same wxyz order as gravity."""
    w, x, y, z = wxyz
    return (dx*(1-2*(y*y+z*z)) + dy*2*(w*z+x*y)) / dt


def reverse_target(request, speed, gravity_x, amount):
    """Taper reverse assistance with nose-up pitch and measured body speed."""
    if request >= 0. or speed >= 0. or amount <= 0. or gravity_x >= -.12:
        return request
    tilt = min(1., (-gravity_x - .12) / .13)
    fade = min(1., max(0., (speed - request + .02) / .05))
    boost = min(amount, -.5 * request) * tilt**2 * (3. - 2.*tilt) * fade
    return max(-.6, request - boost)


def landing_tilt(request, gravity_x, previous, dt, fade_s):
    """Bound the loss of downhill compensation as the front feet reach flat ground."""
    if request <= 0. or fade_s <= 0. or gravity_x <= -.12:
        return 0.
    peak = .225
    return max(0., min(peak, gravity_x), previous - peak * dt / fade_s)


def forward_target(request, speed, gravity_x, descent, ascent_trim=0.):
    """Shape only positive commands. Keep the original overspeed limit and reverse cap."""
    if request <= 0.:
        return request
    excess = speed - request
    if descent > 0 and gravity_x > 0 and excess < .035:
        # Positive projected gravity means nose down. Fade in up to ~13 degrees,
        # then taper back to the unmodified command by the overspeed threshold.
        tilt = min(1., gravity_x / .225)
        fade = min(1., (.035 - excess) / .055)
        boost = min(descent, .5 * request) * tilt**2 * (3. - 2.*tilt) * fade
        return min(.6, request + boost)
    limited = request - min(request + .12, max(0., 1.4*(excess - .035)))
    if ascent_trim > 0 and gravity_x < -.12:
        # Keep the flat pitch bias out. Smoothly ease off on the climbing stance.
        tilt = min(1., (-gravity_x-.12)/.16)
        trim = min(ascent_trim, .25*request)*tilt**2*(3. - 2.*tilt)
        return min(limited, request-trim)
    return limited


def indices(names, wanted):
    if len(names) != len(set(names)):
        raise ValueError('Duplicate joint names')
    return [names.index(name) for name in wanted]


def hind_swing_clearance(target, q, dq, orientation_wxyz, body_position,
                         body_linear_velocity, body_angular_velocity, command,
                         floor_z, config):
    """Lift planned rear-foot swings while preserving their horizontal trajectory."""
    from me332_go2.stairs import JOINTS as STAIR_JOINTS
    from me332_go2.stairs import Point, Quaternion, feet_from_joints, inverse_leg

    q = np.asarray(q, dtype=np.float64)
    dq = np.asarray(dq, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    orientation = np.asarray(orientation_wxyz, dtype=np.float64)
    position = np.asarray(body_position, dtype=np.float64)
    linear = np.asarray(body_linear_velocity, dtype=np.float64)
    angular = np.asarray(body_angular_velocity, dtype=np.float64)
    command = np.asarray(command, dtype=np.float64)
    if (q.shape != (12,) or dq.shape != (12,) or target.shape != (12,)
            or orientation.shape != (4,) or position.shape != (3,) or linear.shape != (3,)
            or angular.shape != (3,) or command.shape != (3,)
            or not all(np.isfinite(value).all() for value in
                       (q, dq, target, orientation, position, linear, angular, command))):
        raise ValueError('Invalid hind-foot clearance state')
    norm = np.linalg.norm(orientation)
    if not 0.95 < norm < 1.05:
        raise ValueError('Invalid hind-foot clearance orientation')
    if command[0] <= 0.05 or abs(command[1]) > 0.08 or abs(command[2]) > 0.15:
        return target.astype(np.float32)

    clearance = float(config.get('clearance', 0.03))
    swing_start = float(config.get('swing_start', 0.04))
    swing_full = float(config.get('swing_full', 0.24))
    if (not np.isfinite([floor_z, clearance, swing_start, swing_full]).all()
            or not 0.020 <= clearance <= 0.080
            or not 0. <= swing_start < swing_full <= 0.8):
        raise ValueError('Invalid hind-foot clearance configuration')

    policy_names = tuple(f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
                         for joint in ('hip', 'thigh', 'calf'))
    policy_to_stairs = indices(policy_names, STAIR_JOINTS)
    q_stairs = q[policy_to_stairs]
    dq_stairs = dq[policy_to_stairs]
    target_stairs = target[policy_to_stairs].copy()
    unit = orientation / norm
    rotation = Quaternion(unit[1], unit[2], unit[3], unit[0])
    inverse_rotation = rotation.inverse()

    # A centered finite difference of the analytic leg model provides the rear
    # foot velocity relative to the body, without adding sensors to the policy.
    epsilon = 0.002
    ahead = feet_from_joints(q_stairs + epsilon*dq_stairs)
    behind = feet_from_joints(q_stairs - epsilon*dq_stairs)
    current = feet_from_joints(q_stairs)
    planned = feet_from_joints(target_stairs)
    output = target_stairs.copy()
    for leg in (2, 3):  # RR and RL in stair kinematic order
        foot_velocity = (ahead[leg] - behind[leg])
        foot_velocity = np.array([foot_velocity.x, foot_velocity.y, foot_velocity.z]) / (2*epsilon)
        foot_local = np.array([current[leg].x, current[leg].y, current[leg].z])
        # The IMU angular rate rotates a point around the body origin.
        foot_velocity += np.cross(angular, foot_local)
        rotated_velocity = rotation.rotate(Point(*foot_velocity))
        world_vx = linear[0] + rotated_velocity.x
        gate = np.clip((world_vx - swing_start) / (swing_full - swing_start), 0., 1.)
        gate = gate*gate*(3. - 2.*gate)
        if gate <= 0.:
            continue

        foot = planned[leg]
        world = rotation.rotate(foot) + Point(*position)
        desired_z = max(world.z, float(floor_z) + 0.022 + clearance)
        if desired_z <= world.z + 1.e-6:
            continue
        local = inverse_rotation.rotate(Point(world.x-position[0],
                                               world.y-position[1],
                                               desired_z-position[2]))
        angles = inverse_leg(leg, local)
        candidate = np.asarray(angles)
        # Avoid a large IK jump if the network target is outside this leg's
        # reachable workspace. The normal actor target remains in force then.
        delta = candidate - target_stairs[3*leg:3*leg+3]
        if np.max(np.abs(delta)) > 0.55:
            continue
        output[3*leg:3*leg+3] += gate*delta

    policy_target = np.empty(12, dtype=np.float32)
    policy_target[policy_to_stairs] = output
    return policy_target


def level_stance(q, orientation_wxyz, foot_height=-0.323):
    """Level roll/pitch at the current heading, preserving the world XY footprint."""
    from me332_go2.stairs import JOINTS as STAIR_JOINTS
    from me332_go2.stairs import Point, Quaternion, feet_from_joints, inverse_leg

    q = np.asarray(q, dtype=np.float64)
    orientation = np.asarray(orientation_wxyz, dtype=np.float64)
    if q.shape != (12,) or not np.isfinite(q).all():
        raise ValueError('Expected 12 finite policy-order joint positions')
    if orientation.shape != (4,) or not np.isfinite(orientation).all():
        raise ValueError('Expected a finite wxyz orientation quaternion')
    norm = np.linalg.norm(orientation)
    if not 0.95 < norm < 1.05:
        raise ValueError('Invalid orientation')
    if not np.isfinite(foot_height) or foot_height >= 0.:
        raise ValueError('Foot height must be finite and below the body origin')

    # Policy order is FL, FR, RL, RR while the stair kinematics use FR, FL, RR, RL.
    policy_names = tuple(f'{leg}_{joint}_joint' for leg in ('FL', 'FR', 'RL', 'RR')
                         for joint in ('hip', 'thigh', 'calf'))
    policy_to_stairs = indices(policy_names, STAIR_JOINTS)
    stairs_q = q[policy_to_stairs]
    unit = orientation / norm
    body_rotation = Quaternion(unit[1], unit[2], unit[3], unit[0])
    # IK targets belong to the desired level body frame, whose yaw stays at
    # the current heading. Remove that heading from the world projection.
    half_yaw = body_rotation.yaw() / 2.
    heading_inverse = Quaternion(0., 0., -np.sin(half_yaw), np.cos(half_yaw))

    targets = []
    for foot in feet_from_joints(stairs_q):
        projected = heading_inverse.rotate(body_rotation.rotate(foot))
        targets.append(Point(projected.x, projected.y, float(foot_height)))
    stairs_target = np.asarray([
        angle
        for leg, target in enumerate(targets)
        for angle in inverse_leg(leg, target)
    ])

    # Reject unreachable requests instead of silently returning clamped IK angles.
    realized = feet_from_joints(stairs_target)
    for wanted, actual in zip(targets, realized):
        error = np.linalg.norm([wanted.x-actual.x, wanted.y-actual.y, wanted.z-actual.z])
        if error > 1.e-5:
            raise ValueError(f'Level stance target is unreachable (foot error {error:.6f} m)')

    policy_target = np.empty(12, dtype=np.float64)
    policy_target[policy_to_stairs] = stairs_target
    return policy_target.astype(np.float32)


class Policy:
    def __init__(self, root):
        import onnxruntime as ort
        self.cfg = cfg = deployment(root)
        self.names = cfg['policy_joint_names']
        self.rest = np.array(cfg['default_angles'], dtype=np.float32)
        self.scales = np.array(cfg['command_scale'], dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.net = ort.InferenceSession(checked(Path(root) / 'policy.onnx', MODEL),
                                       options, providers=['CPUExecutionProvider'])
        self.history = np.zeros((1, 450), dtype=np.float32)
        # Official TorchScript forward shifts each FEATURE GROUP independently.
        self.blocks = []
        start = 0
        for size in FEATURES:
            self.blocks.append(self.history[0, start:start+10*size].reshape(10, size))
            start += 10 * size
        self.action = np.zeros(12, dtype=np.float32)
        self.residual = None

    def load_head(self, file):
        record = json.loads(Path(file).read_text())
        weights = np.array(record['weights'], dtype=np.float32)
        if (record['base'] != MODEL or record['format'] != 'me332-residual-v1'
                or weights.shape != (6,) or not np.isfinite(weights).all() or abs(weights).max() > 1):
            raise ValueError('Invalid residual checkpoint')
        self.residual = weights

    def reset(self):
        self.history.fill(0)
        self.action.fill(0)

    def infer(self, frame):
        if frame.shape != (45,) or not np.isfinite(frame).all():
            raise ValueError("Invalid observation")
        i = 0
        for block, dim in zip(self.blocks, FEATURES):
            block[:-1] = block[1:]
            block[-1] = frame[i:i+dim]
            i += dim
        action = self.net.run(['actions'], {'obs': self.history})[0][0]
        if not np.isfinite(action).all():
            raise ValueError('Non-finite policy output')
        return action

    def step(self, gyro, g, command, q, dq):
        cfg = self.cfg
        frame = np.concatenate((np.asarray(gyro)*cfg['ang_vel_scale'], g, command*self.scales,
                                (q-self.rest)*cfg['dof_pos_scale'], dq*cfg['dof_vel_scale'],
                                self.action)).astype(np.float32)
        limit = cfg['action_clip']
        action = self.infer(frame)
        if self.residual is not None and command[0] > 0:
            # Tied left/right linear residual head. Learn joint offsets, pitch
            # response and a damping term in the original actor's action units.
            a, b, c, d, e, f = self.residual
            pitch = np.clip(g[0]*5., -1., 1.)
            delta = np.zeros((4, 3), dtype=np.float32)
            delta[:, 1] = a + b*pitch
            delta[:, 2] = c
            delta[:2, 2] += d + e*pitch
            delta[2:, 2] -= d + e*pitch
            update = delta.ravel() - f*np.clip(dq*.15, -1., 1.)
            action += min(1., command[0]/.2)*np.clip(update, -.32, .32)
        self.action[:] = np.clip(action, -limit, limit)
        return self.rest + self.action * cfg['action_scale']
