#!/usr/bin/env python3
"""Recompute the ME332 acceptance results from an existing run without starting Gazebo."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from course_acceptance import (BACKTRACK, FLAT, FLAT_WORLDS, STAIRS, ROOT, check_final, metrics,
                               verify_plan, verify_worlds)
from maze_language import CASES, DELIVERIES, check_label


ALL = ('flat', 'stairs', 'gesture', 'language', *DELIVERIES)


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def check_language(directory):
    rows = lines(directory/'cases.jsonl')
    if [(r['text'], r['expected']) for r in rows] != CASES or any('error' in r for r in rows):
        raise ValueError('Missing, changed or failed text requests')
    for row in rows:
        check_label(row['label'], row['expected'])
    return dict(passed=len(rows))


def check_delivery(case, directory):
    request = read(directory/'request.json')
    plan, text = request['plan'], request['text']
    receipt = read(directory/'result.json')
    if (lines(directory/'scene/predictions.jsonl') != [dict(text=text, **plan)]
            or receipt['text'] != text or receipt['plan'] != plan
            or receipt['steps'] != json.loads(json.dumps(verify_plan(plan, case)))):
        raise ValueError('Predicted and confirmed plans differ')
    states = lines(directory/'state.jsonl')
    steps = [s['step'] for s in states if s['phase'] == 'running' and s['step']]
    if (not states or not steps or steps != sorted(steps) or set(steps) != {1, 2, 3, 4}
            or receipt['initial']['phase'] != 'idle' or states[-1] != receipt['final']
            or any(s['contact_events'] or s['object_motion_events'] for s in states)):
        raise ValueError('Incomplete or inconsistent execution trace')
    check_final(states[-1])
    return dict(text=text, label=plan['label'])


def compare(case, measured, stored):
    for key, value in json.loads(json.dumps(measured, allow_nan=False)).items():
        if key not in stored or stored[key] != value:
            raise ValueError(f'{case}: measured {key} differs from summary')


def review(directory, case=None):
    report = read(directory/'summary.json')
    selected = (case,) if case else ALL
    flat_maps = report.get('flat_maps', ['flat'])
    if flat_maps not in (['flat'], ['backtrack'], ['flat', 'backtrack']):
        raise ValueError('Unexpected flat maze selection')
    if case == 'flat':
        selected = flat_maps
    elif case == 'backtrack' and case not in flat_maps:
        raise ValueError('No backtrack world in this run')
    results = report['results']
    if any(results.get(name, {}).get('outcome') != 'passed' for name in selected):
        raise ValueError('Incomplete or failed run')
    files = [FLAT, STAIRS]
    if 'backtrack' in flat_maps:
        files.append(BACKTRACK)
    worlds = {str(w.relative_to(ROOT)): sha256(w.read_bytes()).hexdigest() for w in files}
    if (report['asr'] != 'skipped' or report['worlds'] != worlds
            or report['geometry'] != verify_worlds(FLAT, STAIRS, STAIRS)):
        raise ValueError('Unexpected world geometry or verification scope')
    for name in selected:
        path = directory/name
        if name == 'language':
            measured = check_language(path)
        else:
            if name in DELIVERIES or name in FLAT_WORLDS:
                if read(path/'cleanup.json')['remaining']:
                    raise ValueError(f'{name}: process cleanup incomplete')
            measured = metrics(name, path)
            if name in DELIVERIES:
                measured.update(check_delivery(name, path))
        compare(name, measured, results[name])
        print(f'{name} verified')
    print(f'{len(selected)} case(s) verified for {report["head"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Run containing summary.json and original traces')
    parser.add_argument('--case', choices=(*ALL, 'backtrack'),
                        help='Check one item. The flat case verifies every selected flat map.')
    options = parser.parse_args()
    review(options.directory, options.case)
