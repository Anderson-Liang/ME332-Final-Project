"""Headless CPU rollouts on upstream collision geometry and project SDF steps."""
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from me332_arm import kinematics as arm
from me332_go2.rl_policy import Policy, DT, gravity
from me332_nav.stairs import StairSample, StairWitness


ROOT = Path('.local/rl')


def vec(values):
    return ' '.join(map(str, values))


def add_arm(base, cargo):
    """Rigid stow equivalent. Fixed boxes preserve link masses, COMs and inertias."""
    yaw, a, b, c = arm.stow
    turret = ET.SubElement(base, 'body', name='arm_mount', pos=vec([arm.mount_x, 0., arm.mount_z]),
                           quat=vec([math.cos(yaw/2), 0, 0, math.sin(yaw/2)]))

    def box(name, mass, xyz, size, pitch=0.):
        body = ET.SubElement(turret, 'body', name=name, pos=vec(xyz),
                             quat=vec([math.cos(pitch/2), 0, math.sin(pitch/2), 0]))
        ET.SubElement(body, 'geom', type='box', mass=str(mass),
                      size=vec(np.array(size)/2), contype='0', conaffinity='0')

    def along(xyz, length, pitch):
        return xyz + np.array([length*math.cos(pitch), 0, -length*math.sin(pitch)])

    mount = np.zeros(3)
    elbow = along(mount, arm.upper, a)
    wrist = along(elbow, arm.forearm, a+b)
    box('turret', .11, mount-[0, 0, .021], [.068, .076, .046])
    box('upper', .14, (mount+elbow)/2, [.245, .039, .038], a)
    box('forearm', .11, (elbow+wrist)/2, [.300, .031, .032], a+b)
    box('palm', .075, along(wrist, .018, a+b+c), [.044, .11, .035], a+b+c)
    for sign in [-1, 1]:
        center = along(wrist, .073, a+b+c) + [0, sign*(.031 if cargo else .053), 0]
        box(f'finger{sign}', .023, center, [.088, .012, .024], a+b+c)
    if cargo:
        box('cube', .032, along(wrist, arm.tool_offset, a+b+c), [.05]*3)


def scene(cfg, cargo=False, flat=False):
    tree = ET.parse(ROOT/'go2_rl_lab/deploy/deploy_mujoco/assets/go2.xml')
    root = tree.getroot()
    # Only strip non-colliding visual meshes (upstream stores them in Git LFS).
    for parent in root.iter():
        for child in list(parent):
            if child.tag == 'mesh' or (child.tag == 'geom' and child.get('class') == 'visual'):
                parent.remove(child)
    world = root.find('worldbody')
    add_arm(world.find("body[@name='base']"), cargo)
    for item in ET.parse('src/me332_nav/worlds/me332_steps.sdf').findall('world/model'):
        name = item.get('name')
        if name == 'steps_floor' or (name.startswith('stair_') and not flat):
            xyz = item.findtext('pose').split()[:3]
            size = np.fromstring(item.findtext('link/collision/geometry/box/size'), sep=' ')
            ET.SubElement(world, 'geom', name=name, type='box', pos=vec(xyz), size=vec(size/2))
    ET.SubElement(root, 'option', timestep=str(cfg['simulation_dt']),
                  integrator=cfg['integrator'], solver=cfg['solver'].capitalize(),
                  iterations=str(cfg['solver_iterations']), ls_iterations=str(cfg['line_search_iterations']))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    assert [model.joint(i).name for i in range(1,13)] == cfg['policy_joint_names']
    assert np.array_equal(model.actuator_trnid[:,0], np.arange(1,13))
    assert math.isclose(model.opt.timestep*cfg['control_decimation'], DT)
    return model


def rollout(policy, model, speed=.2, seed=0, flat=False, trace=None):
    start = time.monotonic()
    data = mj.MjData(model)
    rng = np.random.default_rng(seed)
    policy.reset()
    cfg = policy.cfg
    data.qpos[:3] = [.8+rng.uniform(-.03,.03), .8+rng.uniform(-.02,.02), .36]
    data.qpos[7:] = policy.rest
    motor = cfg['motor']
    kp, kd = np.array(cfg['kps']), np.array(cfg['kds'])
    witness = None
    done = None
    reason = 'timeout'
    logs = []
    for tick in range(2300):
        x,y,z = data.qpos[:3]
        w,i,j,k = data.qpos[3:7]
        yaw = math.atan2(2*(w*k+i*j), 1-2*(j*j+k*k))
        g = gravity(data.qpos[3:7])
        if tick == 100:
            witness = StairWitness(z)
        if g[2] > -.70 or z < .14 or abs(y-.8) > .46 or abs(yaw) > .55:
            reason = 'pose'
            break
        cmd = np.zeros(3)
        if witness is not None:
            if not flat and tick % 3 == 0:
                try:
                    witness.observe(StairSample(data.time, x,y,z,yaw))
                except ValueError as error:
                    reason = str(error)
                    break
            if done is None and (witness.done or (flat and x >= 2.8)):
                done = tick
            if done is None:
                cmd[:] = [speed, np.clip(1.1*(.8-y), -.08, .08), np.clip(-1.5*yaw,-.22,.22)]
                logs.append([data.qvel[0], y-.8, g[0], g[1], data.qvel[3], data.qvel[4]])
            elif tick-done >= 50 and np.linalg.norm(data.qvel[:2]) < .045 and abs(z-witness.ground_z)<.06:
                if x >= (2.8 if flat else 6.08):
                    reason = 'succeeded'
                else:
                    reason = 'rolled_back'
                break
        if trace is not None:
            trace.append([data.time,x,y,z,yaw,*g,*data.qvel[:6]])
        target = policy.step(data.qvel[3:6], g, cmd, data.qpos[7:], data.qvel[6:])
        for _ in range(cfg['control_decimation']):
            dq = data.qvel[6:]
            effort = kp*(target-data.qpos[7:])-kd*dq
            cap = np.where(dq*effort>0, motor['Y1'], motor['Y2'])
            cap *= np.clip((motor['X2']-abs(dq))/(motor['X2']-motor['X1']),0.,1.)
            data.ctrl[:] = np.clip(effort, -cap, cap)
            mj.mj_step(model,data)
    stats = np.array(logs or [[0]*6])
    return dict(seed=seed, result=reason, steps=witness.index if witness else 0, x=x, y=y, z=z,
                sim=data.time, wall=time.monotonic()-start, speed=stats[:,0].mean(),
                pause=float((abs(stats[:,0])<.01).mean()), reverse=float((stats[:,0]<-.01).mean()),
                lateral=abs(stats[:,1]).mean(), tilt=np.linalg.norm(stats[:,2:4], axis=1).mean(),
                shake=np.linalg.norm(stats[:,4:],axis=1).mean())


if __name__ == '__main__':
    import json
    policy = Policy(ROOT)
    for cargo,flat in [(False, True), (False, False), (True, False)]:
        model = scene(policy.cfg, cargo, flat)
        for seed in range(3):
            print(json.dumps(dict(cargo=cargo, flat=flat, **rollout(policy,model,seed=seed,flat=flat))),flush=True)
