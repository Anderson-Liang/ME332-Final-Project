"""Check speech mission receipts against a read-only Gazebo Harmonic replay."""
import argparse
from contextlib import closing
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from me332_interaction.speech import parse_transport
from me332_nav.stairs import CARGO_CUBES, FINISH_X, SURFACES
from speech_default_recheck import check_readbacks

MODELS = {'me332_go2': 'go2', **{f'me332_{color}_cube': color for color, *_ in CARGO_CUBES}}
PHASES = ['waiting', 'picking', 'stowing', 'waiting_to_cross', 'starting_crossing',
          'crossing', 'placing', 'recovering', 'rearming', 'succeeded']


def samples(path):
    """Gazebo changed_state is incremental, so retain the last unchanged pose."""
    from gz.msgs10.serialized_map_pb2 import SerializedStateMap
    from audit_lidar_maze import NAME, POSE

    names, poses = {}, {}
    last = None
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        for ns, raw in db.execute("""
            SELECT time_recv, message FROM messages JOIN topics ON topics.id=topic_id
            WHERE name LIKE '%/changed_state' ORDER BY messages.id
        """):
            state = SerializedStateMap.FromString(raw)
            for key, entity in state.entities.items():
                fields = entity.components
                if NAME in fields:
                    model = fields[NAME].component.decode()
                    if model in MODELS:
                        names[key] = MODELS[model]
                if key in names and POSE in fields:
                    xyz = tuple(map(float, fields[POSE].component.split()[:3]))
                    if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
                        raise ValueError('Invalid replay pose')
                    poses[names[key]] = xyz
            if len(poses) != len(MODELS):
                continue
            t = ns * 1e-9
            if last is not None and not 0 <= t - last <= .15:
                raise ValueError(f'Replay gap or reset at {t:.3f} s')
            last = t
            yield t, poses.copy()
    if last is None:
        raise ValueError('Replay missing robot or cargo')


def check_carry(rows, color, start, landing, until):
    from me332_interaction.transport import cube_clearance

    crossing = [poses for t, poses in rows if start <= t <= landing]
    after = [(t, poses) for t, poses in rows if landing < t <= until]
    if not crossing or not after or after[-1][0] < landing + 1.:
        raise ValueError('Replay ends before delivery and return')
    end = after[-1][1]
    final = end[color]
    clearance = min(cube_clearance(p[color]) for p in crossing)
    separation = max(math.dist(p['go2'], p[color]) for p in crossing)
    drift = max(math.dist(p[color], final) for t, p in after if t >= after[-1][0] - 1.)
    return_error = math.dist(end['go2'][:2], (.80, .80))
    checks = {
        'starts_on_near_floor': rows[0][1][color][0] < SURFACES[0].left
                                and abs(rows[0][1][color][2] - .025) < .005,
        'carried_above_steps': clearance >= .040 and separation <= .55,
        'deposited_on_far_floor': final[0] >= FINISH_X and abs(final[2] - .025) <= .005
                                  and drift <= .01,
        'returned': return_error <= .12,
    }
    return {'color': color, 'start_s': start, 'landing_s': landing,
            'min_clearance_m': clearance, 'max_base_to_cube_m': separation,
            'deposit_xyz_m': final, 'last_second_drift_m': drift,
            'return_error_m': return_error, 'checks': checks}


def audit(trial, replay, csv_path=None):
    result = json.loads((trial / 'result.json').read_text())
    tasks = result.get('tasks', [result])
    if len(tasks) not in (1, 2) or (len(tasks) == 2 and not result.get('same_simulation')):
        raise ValueError('Expected one or two requests in a single simulation')
    if len({task['request_id'] for task in tasks}) != len(tasks):
        raise ValueError('Duplicate request IDs')
    if len({task['request']['color'] for task in tasks}) != len(tasks):
        raise ValueError('Duplicate requested colors')
    readbacks = json.loads((trial / 'controller-readbacks.json').read_text())
    errors = check_readbacks(readbacks, crossings=len(tasks))
    if any(task['outcome'] != 'succeeded' or task['recovery'] != 'idle' for task in tasks):
        return {'passed': False, 'errors': errors + ['Missing successful mission or idle receipt']}
    evidence = [json.loads(line.split('STAIR_EVIDENCE ', 1)[1])
                for line in (trial / 'launch.log').read_text().splitlines()
                if 'STAIR_EVIDENCE ' in line]
    sequence = ['baseline', *(step.name for step in SURFACES), 'landing']
    if [s['surface'] for s in evidence] != sequence * len(tasks):
        raise ValueError('Missing or out-of-order stair evidence')
    stamps = [s['pose']['sim_time'] for s in evidence]
    if not all(a < b for a, b in zip(stamps, stamps[1:])):
        raise ValueError('Stair timestamps are not increasing')
    rows = list(samples(replay))
    for witness in evidence:
        pose = witness['pose']
        t, point = min(rows, key=lambda row: abs(row[0] - pose['sim_time']))
        xyz = tuple(pose[key] for key in 'xyz')
        if abs(t - pose['sim_time']) > .10 or not math.dist(point['go2'], xyz) <= .05:
            raise ValueError('Replay and stair log do not match')
    summaries = []
    for i, task in enumerate(tasks):
        color = task['request']['color']
        folder = trial if len(tasks) == 1 else trial / f'task-{i + 1:02d}'
        digest = hashlib.sha256((folder / 'audio.wav').read_bytes()).hexdigest()
        request = dict(parse_transport(task['transcript']), request_id=task['request_id'])
        if digest != task['audio']['sha256'] or request != task['request']:
            errors.append(f'{color}: audio hash or parsed request mismatch')
        if ([event['state'] for event in task['events']] != PHASES
                or any(event['request_id'] != task['request_id'] for event in task['events'])):
            errors.append(f'{color}: incomplete or mismatched mission events')
        start = i * len(sequence)
        end = start + len(sequence)
        until = stamps[end] if end < len(stamps) else rows[-1][0]
        summary = check_carry(rows, color, stamps[start], stamps[end - 1], until)
        feet = evidence[start+1:end-1]
        summary['support_heights_m'] = [s['measured_support_height'] for s in feet]
        summary['checks']['six_contacts'] = all(
            s['evidence_method'] == 'loaded_foot_contact' and s['supporting_legs']
            and abs(s['measured_support_height'] - step.height) <= .025
            for step, s in zip(SURFACES, feet))
        summary['checks']['landed'] = evidence[end-1]['pose']['x'] >= FINISH_X
        summary['checks']['remained_placed'] = math.dist(
            rows[-1][1][color], summary['deposit_xyz_m']) <= .01
        errors.extend(f'{color}: {key}' for key, ok in summary['checks'].items() if not ok)
        summaries.append(summary)
    if csv_path is not None:
        with csv_path.open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['sim_s', *(f'{name}_{axis}_m' for name in MODELS.values() for axis in 'xyz')])
            for t, poses in rows:
                writer.writerow([round(t, 6), *(v for name in MODELS.values() for v in poses[name])])
    return {'passed': not errors, 'errors': errors, 'tasks': summaries,
            'samples': len(rows), 'readbacks': len(readbacks), 'end_s': rows[-1][0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', type=Path, help='output directory of speech_acceptance.py')
    parser.add_argument('replay', type=Path, help='Gazebo state.tlog')
    parser.add_argument('--csv', type=Path, help='new file for robot and cargo positions')
    args = parser.parse_args()
    try:
        result = audit(args.trial, args.replay, args.csv)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
