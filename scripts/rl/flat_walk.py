"""Go2 RL Lab flat walk, headless. From the project root, see docs/rl-flat.md.

.local/rl/env/bin/python scripts/rl/flat_walk.py evidence/rl/flat_v1
"""
import argparse
import csv
import json
import math
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from go2_rl_lab.deploy.deploy_mujoco.utils.mujoco import (
    ASSET_DIR, clip_torque_speed, configure_mujoco, get_gravity_orientation, pd_control,
)
from me332_go2.rl_policy import DT, MODEL, Policy, hind_swing_clearance

ROOT = Path('.local/rl')
PROFILE = Path('src/me332_go2/config/rl_flat_v1.json')
LEGS = ('FL', 'FR', 'RL', 'RR')


def scene(cfg):
    """Retain the upstream inertias, joints, collisions, motors and plane during search."""
    robot = ET.parse(ASSET_DIR/'go2.xml').getroot()
    for parent in robot.iter():
        for item in list(parent):
            if item.tag == 'mesh' or (item.tag == 'geom' and item.get('class') == 'visual'):
                parent.remove(item)
    floor = ET.parse(ASSET_DIR/cfg['terrains']['flat']).find("worldbody/geom[@name='floor']")
    del floor.attrib['material']
    robot.find('worldbody').append(floor)
    for leg in LEGS:
        foot = robot.find(f".//body[@name='{leg}_calf']/geom[@size='0.022']")
        foot.set('name', leg+'_sole')
    model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding='unicode'))
    configure_mujoco(model, cfg)
    assert [model.joint(i).name for i in range(1, 13)] == cfg['policy_joint_names']
    assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 13))
    assert math.isclose(model.opt.timestep*cfg['control_decimation'], DT)
    return model


def schedule(t):
    """Continuous forward velocity reference in m/s, t in simulation seconds."""
    return np.interp(t, [1., 2., 6., 7., 11., 12., 13., 14.], [0., .35, .35, .60, .60, .35, .35, 0.])


def command(ref, y, yaw, speed, gains):
    if not ref or not gains:
        return np.array([ref, 0., 0.])
    return np.array([np.clip(ref*gains['scale'] + gains['kp_v']*(ref-speed), 0., .85),
                     np.clip(-gains['kp_y']*y, -.12, .12),
                     np.clip(-gains['kp_yaw']*yaw, -.3, .3)])


def simulate(policy, model, profile, seed=None):
    """One uninterrupted rollout. No external forces or state writes after initialization."""
    policy.reset()
    gains = profile.get('control', {})
    policy.residual = None
    if 'weights' in profile:
        weights = np.asarray(profile['weights'], dtype=np.float32)
        if (profile.get('base') != MODEL or profile.get('format') != 'me332-residual-v1'
                or weights.shape != (6,) or not np.isfinite(weights).all() or abs(weights).max() > 1.):
            raise ValueError('Invalid flat residual or model hash')
        policy.residual = weights
    cfg = policy.cfg
    data = mj.MjData(model)
    if seed is not None:
        rng = np.random.default_rng(seed)
        model.geom_friction[:, 0] = rng.uniform(.65, 1.05)
        model.dof_armature[6:] = rng.uniform(.007, .012)
        model.dof_damping[6:] = rng.uniform(0., .06)
        angle = rng.uniform(-.035, .035)
        data.qpos[3:7] = [math.cos(angle/2), 0., 0., math.sin(angle/2)]
    kp, kd = (np.asarray(cfg[k], dtype=np.float32) for k in ('kps', 'kds'))
    target = policy.rest.copy()
    data.qpos[7:] = target
    mj.mj_forward(model, data)
    floor = model.geom('floor').id
    feet = [model.geom(k+'_sole').id for k in LEGS]
    # Leave time for the initial drop from the MJCF spawn pose before the standing shot.
    t = np.arange(-75, 801)*DT
    ref = schedule(t)
    q = np.empty((len(t), model.nq))
    rates = np.empty((len(t), 6))
    attitude = np.empty((len(t), 3))
    cmd = np.empty((len(t), 3))
    contact = np.empty((len(t), 4), dtype=bool)
    stance = None
    lowered = np.zeros(4)
    blend = 0.
    idle = 0.
    for i, desired in enumerate(ref):
        for _ in range(cfg['control_decimation']):
            dq = data.qvel[6:]
            effort = pd_control(target, data.qpos[7:], kp, dq, kd)
            if blend:
                effort = (1.-blend)*effort + blend*pd_control(stance, data.qpos[7:], 95., dq, 3.)
            data.ctrl[:] = clip_torque_speed(effort, dq, cfg['motor'])
            mj.mj_step(model, data)
        q[i], rates[i] = data.qpos, data.qvel[:6]
        g = get_gravity_orientation(q[i, 3:7])
        w, a, b, c = q[i, 3:7]
        yaw = math.atan2(2*(w*c+a*b), 1-2*(b*b+c*c))
        attitude[i] = math.atan2(-g[1], -g[2]), math.asin(np.clip(g[0], -1, 1)), yaw
        if q[i, 2] < .15 or g[2] > -.70 or not np.all(np.isfinite(q[i])):
            raise ValueError(f'Unstable pose at t={t[i]}')
        start = max(0, i-10)
        speed = (q[i, 0]-q[start, 0])/max(DT, (i-start)*DT)
        if t[i] == 0:
            origin = q[i, :2].copy()
        y = q[i, 1]-origin[1] if t[i] >= 0 else 0.
        cmd[i] = command(desired, y, yaw, speed, gains)
        new = policy.step(rates[i, 3:], g, cmd[i], q[i, 7:], data.qvel[6:])
        target += gains.get('alpha', 1.)*(new-target)
        if gains.get('hind_clearance'):
            target = hind_swing_clearance(
                target, q[i, 7:], data.qvel[6:], q[i, 3:7], q[i, :3],
                data.qvel[:3], data.qvel[3:6], cmd[i], 0., gains['hind_clearance'])
        # Contacts resolved by the final 5 ms substep of this control frame.
        pairs = data.contact.geom
        touching = pairs[np.any(pairs == floor, axis=1)]
        contact[i] = [np.any(touching == k) for k in feet]
        if gains.get('hold'):
            # Raise damping without a step in proportional torque, lower any unloaded foot.
            idle = idle+DT if desired == 0. else 0.
            if idle > .34 and stance is None and abs(speed) < .055:
                lowered.fill(0.)
                stance = q[i, 7:] + (kp/95.)*(target-q[i, 7:])
            if idle and stance is not None:
                blend = min(1., blend+DT/.18)
                if blend >= .99:
                    for leg in np.flatnonzero(~contact[i] & (lowered < .38)):
                        # Symmetrically open the knee around the hip-to-foot line.
                        opening = min(.016, max(0., model.jnt_range[3*leg+3, 1] - stance[3*leg+2]))
                        stance[3*leg+1:3*leg+3] += [-.5*opening, opening]
                        lowered[leg] += opening
            else:
                blend = max(0., blend-DT/gains.get('release_s', .16))
                if not blend:
                    stance = None
    return dict(t=t, ref=ref, q=q, rates=rates, attitude=attitude, cmd=cmd,
                contact=contact, xy=q[:, :2]-origin)


def metrics(trace):
    t, ref, xy = (trace[k] for k in ('t', 'ref', 'xy'))
    x, y = xy.T
    roll, pitch, yaw = np.degrees(trace['attitude']).T
    moving = (t >= 1) & (t <= 14)
    speed = (np.interp(t+.10, t, x) - np.interp(t-.10, t, x))/.20

    def mean_speed(start, end):
        return (np.interp(end, t, x)-np.interp(start, t, x))/(end-start)

    def peak(signal):
        return abs(signal[t >= 0]).max()

    return dict(distance=x[-1], slow=mean_speed(2.5, 6), fast=mean_speed(7.5, 11),
                speed_mae=abs(speed[moving]-ref[moving]).mean(), lateral=peak(y),
                roll=peak(roll), pitch=peak(pitch), yaw=peak(yaw),
                shake=np.linalg.norm(trace['rates'][moving, 3:5], axis=1).mean(),
                bob=trace['q'][moving, 2].std(),
                drift=np.linalg.norm(xy[t >= 15]-xy[t == 15], axis=1).max(),
                stop=peak((t >= 15)*speed),
                support=trace['contact'][t >= 15].mean())


def hind_foot_metrics(trace, model):
    """Measure rear-foot shuffling and swing height over both forward speeds."""
    data = mj.MjData(model)
    ids = [model.geom(k+'_sole').id for k in ('RL', 'RR')]
    soles = np.empty((len(trace['q']), 2, 3))
    for i, pose in enumerate(trace['q']):
        data.qpos[:] = pose
        mj.mj_forward(model, data)
        soles[i] = data.geom_xpos[ids]
    soles[:, :, 2] -= model.geom_size[ids, 0]
    t = trace['t']
    skim_ratios, lift_ratios, travel_totals = [], [], []
    for start, end in ((2.5, 6.), (7.5, 11.)):
        window = (t[:-1] >= start) & (t[1:] <= end)
        travel = np.maximum(0., np.diff(soles[:, :, 0], axis=0))[window]
        height = .5*(soles[:-1, :, 2]+soles[1:, :, 2])[window]
        total = travel.sum(axis=0)
        safe_total = np.maximum(total, 1.e-12)
        skim_ratios.extend(((travel*(height < .005)).sum(axis=0)/safe_total).tolist())
        lift_ratios.extend(((travel*(height > .020)).sum(axis=0)/safe_total).tolist())
        travel_totals.extend(total.tolist())
    return dict(hind_skim=max(skim_ratios), hind_lifted=min(lift_ratios),
                hind_travel=min(travel_totals))


def save_run(folder, name, trace):
    np.savez_compressed(folder/f'{name}.npz', **trace)
    t, ref, cmd, xy = (trace[k] for k in ('t', 'ref', 'cmd', 'xy'))
    speed = (np.interp(t+.10, t, xy[:, 0]) - np.interp(t-.10, t, xy[:, 0]))/.20
    with (folder/f'{name}.csv').open('w') as file:
        writer = csv.writer(file)
        writer.writerow(['sim_s', 'target_mps', 'actor_vx', 'actor_vy', 'actor_wz',
                         'vx_200ms', 'dx_m', 'dy_m', 'z_m', 'roll_deg', 'pitch_deg', 'yaw_deg', *LEGS])
        for i in np.flatnonzero(t >= 0):
            writer.writerow([t[i], ref[i], *cmd[i], speed[i], *xy[i], trace['q'][i, 2],
                             *np.degrees(trace['attitude'][i]), *trace['contact'][i].astype(int)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--profile', type=Path, default=PROFILE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    actor = Policy(ROOT)
    profile_data = args.profile.read_bytes()
    summary = dict(base=MODEL, profile_sha256=sha256(profile_data).hexdigest())
    for name, profile in [('raw', {}), ('v1', json.loads(profile_data))]:
        trace = simulate(actor, scene(actor.cfg), profile)
        summary[name] = metrics(trace)
        print(name, summary[name])
        save_run(args.out, name, trace)
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
