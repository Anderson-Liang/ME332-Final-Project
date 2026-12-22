"""Audit foot clearance and contact slip in saved level-ground Gazebo trials.

From me332_final_project:
    source scripts/use_workspace.bash
    python3 scripts/rl/flat_gazebo_feet.py evidence/rl/flat_gazebo_v1/calibrated evidence/rl/flat_gazebo_v2/baseline

Times are simulation milliseconds. Contacts are sampled at 1 kHz. Height peaks
are sampled, not interpolated. Slip covers only adjacent replay poses entirely
in contact, so compare slip_ms with contact_ms before comparing distances.
Cruise is the recorded steady-speed interval. Braking runs from its end until
the final zero command. Return is the first second after that command.
"""
import argparse
import csv
import json
from pathlib import Path
import sqlite3
from xml.etree import ElementTree as ET

from gz.msgs10.serialized_map_pb2 import SerializedStateMap
import numpy as np
from scipy.spatial.transform import Rotation


# Gazebo Sim 8 component identifiers, as in replay_video.py.
POSE, NAME = -7527930132038368260, -998690179357215250
LINK, PARENT, MODEL_SDF = -3677718506378185967, 50322453549405034, 2204389715118210201
LEGS = ('FR', 'FL', 'RR', 'RL')
MAIN_MS = 90


def entities(state):
    nodes = {i: e.components for i, e in state.entities.items()}
    root = next(i for i, c in nodes.items() if NAME in c and c[NAME].component == b'me332_go2')
    links = {c[NAME].component.decode(): i for i, c in nodes.items()
             if LINK in c and int(c[PARENT].component) == root}
    model = ET.fromstring(nodes[root][MODEL_SDF].component)
    feet = [f'{leg}_foot' for leg in LEGS]
    radii = []
    for foot in feet:
        collision = model.find(f".//link[@name='{foot}']/collision")
        if np.any(np.fromstring(collision.findtext('pose', '0 0 0'), sep=' ')[:3]):
            raise ValueError(f'Expected a centered spherical collision for {foot}')
        radii.append(float(collision.findtext('geometry/sphere/radius')) * 1000)
    return [root, *(links[name] for name in feet)], radii


def replay(folder):
    """Reconstruct world poses from the recorded model and relative link transforms."""
    db = sqlite3.connect(f'file:{folder}/replay/state.tlog?mode=ro', uri=True)
    ids, last, stamps, poses = None, {}, [], []
    try:
        for ns, data in db.execute(
                'SELECT time_recv,message FROM messages JOIN topics ON topics.id=topic_id '
                "WHERE name LIKE '%/changed_state' ORDER BY messages.id"):
            state = SerializedStateMap.FromString(data)
            if ids is None:
                ids, radii = entities(state)
            for key in ids:
                if key in state.entities and POSE in state.entities[key].components:
                    raw = state.entities[key].components[POSE].component
                    last[key] = np.fromstring(raw, sep=' ')
            stamps.append(ns // 1_000_000)
            poses.append([last[key] for key in ids])
    finally:
        db.close()
    t = np.asarray(stamps)
    p = np.asarray(poses)
    if len(t) < 3 or np.any(np.diff(t) <= 0) or not np.isfinite(p).all():
        raise ValueError(f'{folder}: invalid replay')
    root = Rotation.from_euler('xyz', p[:, 0, 3:])
    for i, (leg, radius) in enumerate(zip(LEGS, radii), start=1):
        center = (p[:, 0, :3] + root.apply(p[:, i, :3])) * 1000
        rot = root * Rotation.from_euler('xyz', p[:, i, 3:])
        # Approximate the integral of v_center + omega x (0,0,-r) at the floor.
        # Pure rolling moves the foot center without slipping at the contact.
        angle = (rot[1:] * rot[:-1].inv()).as_rotvec()
        delta = np.diff(center, axis=0)
        slip = delta + np.cross(angle, [0., 0., -radius])
        yield leg, t, center[:, 2] - radius, delta[:, :2], slip[:, :2]


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def complete_lifts(gap, stamps, lo, hi):
    episodes = runs(gap)
    for i, (a, b) in enumerate(episodes):
        if b - a < MAIN_MS or a == 0 or b == len(gap):
            continue
        if lo <= stamps[a] and stamps[b] <= hi:
            yield a, b, episodes[:i]


def diagonal_air_pct(front_gap, rear_gap, stamps, lo, hi):
    """Rear foot air fraction during the middle 60% of diagonal front swings."""
    fractions = []
    for a, b, _ in complete_lifts(front_gap, stamps, lo, hi):
        margin = round(.2 * (b - a))
        fractions.append(rear_gap[a + margin:b - margin].mean())
    return np.mean(fractions) * 100 if fractions else None


def swings(gap, stamps, t, height, lo, hi):
    """Keep complete long flights. Flag short lifts followed by renewed support."""
    for a, b, previous in complete_lifts(gap, stamps, lo, hi):
        start, end = stamps[a], stamps[b]
        peak = height[(t >= start) & (t < end)]
        # In the prior 200 ms, did a lift of >=10 ms precede >=10 ms of contact?
        preceding = 0
        for x, y in reversed(previous):
            if a - y > 200:
                break
            if 10 <= y - x < MAIN_MS and any(v - u >= 10 for u, v in runs(~gap[y:a])):
                preceding = int((~gap[y:a]).sum())
                break
        yield dict(lift_ms=start, touchdown_ms=end, air_ms=end - start, samples=len(peak),
                   peak_mm=peak.max() if len(peak) else None, recontact_ms=preceding)


def analyze(folder, summary, flights, intervals):
    result = json.loads((folder / 'result.json').read_text())
    path = np.genfromtxt(folder / 'path.csv', names=True, delimiter=',')
    stop = np.flatnonzero(path['command_vx'] != 0)[-1] + 1
    zero = round(path['sim'][stop] * 1000)
    start, end = (round(v * 1000) for v in result['cruise_sim_s'])
    phases = {'cruise': (start, end), 'braking': (end, zero), 'return': (zero, zero + 1000)}
    with (folder / 'contacts.csv').open() as file:
        contacts = list(csv.DictReader(file))
    stamps = np.array([int(c['sim_ns']) // 1_000_000 for c in contacts])
    if not np.all(np.diff(stamps) == 1) or stamps[0] > start or stamps[-1] < zero + 1000:
        raise ValueError(f'{folder}: incomplete 1 ms contact trace')
    gaps = {leg: np.array([not c[leg] for c in contacts]) for leg in LEGS}
    for leg, t, height, delta, slip in replay(folder):
        if t[0] > start or t[-1] < zero + 1000:
            raise ValueError(f'{folder}: incomplete replay')
        if any(c[leg] not in ('', 'link') for c in contacts):
            raise ValueError(f'{folder}: expected only the flat ground link')
        gap = gaps[leg]
        diagonal = {'RL': 'FR', 'RR': 'FL'}.get(leg)
        calf = np.array([f'{leg}_calf@' in c['other'] for c in contacts])
        # Test every 1 ms sample between the two poses, including both endpoints.
        counts = np.r_[0, np.cumsum(gap)]
        idx = np.clip(t - stamps[0], 0, len(gap) - 1)
        planted = counts[idx[1:] + 1] == counts[idx[:-1]]
        distance = np.linalg.norm(slip, axis=1)
        for phase, (lo, hi) in phases.items():
            tag = dict(case=folder.name, phase=phase, leg=leg)
            mask = (stamps >= lo) & (stamps < hi)
            span = (t[:-1] >= lo) & (t[1:] <= hi)
            used = span & planted
            moves = list(swings(gap, stamps, t, height, lo, hi))
            flights.extend({**tag, **f} for f in moves)
            peaks = [f['peak_mm'] for f in moves if f['peak_mm'] is not None]
            for j in np.flatnonzero(span):
                intervals.append(dict(**tag, t_ms=t[j], dt_ms=t[j+1] - t[j], clearance_mm=height[j],
                                      contact=int(not gap[idx[j]]), planted=int(planted[j]),
                                      slip_mm=distance[j] if planted[j] else None))
            summary.append(dict(
                **tag, start_ms=lo, end_ms=hi, pose_period_ms=np.median(np.diff(t)[span]),
                contact_ms=(mask & ~gap).sum(), calf_ms=(mask & calf).sum(),
                air_pct=100 * gap[mask].mean(), flights=len(moves),
                diagonal_mid_air_pct=diagonal_air_pct(gaps[diagonal], gap, stamps, lo, hi) if diagonal else None,
                recontacts=sum(f['recontact_ms'] > 0 for f in moves),
                air_median_ms=np.median([f['air_ms'] for f in moves]) if moves else None,
                peak_median_mm=np.median(peaks) if peaks else None,
                peak_min_mm=min(peaks, default=None), slip_ms=np.diff(t)[used].sum(),
                center_path_mm=np.linalg.norm(delta[used], axis=1).sum(),
                slip_mm=distance[used].sum(), signed_slip_x_mm=slip[used, 0].sum(),
                worst_interval_mm=distance[used].max() if used.any() else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', type=Path, help='Parent of east1, east2, ... or a single trial')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    cases = [args.group] if (args.group / 'result.json').is_file() else sorted(args.group.glob('east*'))
    if not cases:
        parser.error('No Gazebo trials found')
    summary, flights, intervals = [], [], []
    for folder in cases:
        analyze(folder, summary, flights, intervals)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in [('summary', summary), ('swings', flights), ('intervals', intervals)]:
        with (args.out / f'{name}.csv').open('w', newline='') as file:
            if data:
                writer = csv.DictWriter(file, fieldnames=data[0], lineterminator='\n')
                writer.writeheader()
                writer.writerows(data)
    for leg in LEGS:
        main_swings = [r for r in flights if r['leg'] == leg and r['phase'] == 'cruise']
        peaks = [f['peak_mm'] for f in main_swings if f['peak_mm'] is not None]
        slip = [np.mean([r['slip_mm'] for r in summary if r['leg'] == leg and r['phase'] == phase])
                for phase in ('cruise', 'return')]
        air = [f['air_ms'] for f in main_swings]
        print(leg, 'complete cruise swings', len(air), 'median peak mm', round(np.median(peaks), 2) if peaks else '-',
              'median air ms', np.median(air) if air else '-', 'mean sampled slip mm (cruise, return)',
              np.round(slip, 2))


if __name__ == '__main__':
    main()
