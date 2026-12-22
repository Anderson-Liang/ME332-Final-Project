"""Summarize Gazebo gait_review recordings without grading motion quality.

Motion and flight span an action and its following rest. The last action
sample is the pre-stop reference. Leg statistics cover only the action.
clearance_mm retains the original peak minimum sole height above world z=0.
Each leg's lift is measured from its most recent loaded sole height, so a
foot resting on a raised marker contributes zero lift. This local estimate
is approximate during a step across a change in floor height.
"""
import csv
import math
from pathlib import Path
import sys

import numpy as np


LEGS = ('FL', 'FR', 'RL', 'RR')
# CHAMP per_foot_unload.h uses 20 N for a loaded foot. The observer runs
# at 5 ms intervals. Keep the original 10 ms limit on continuous evidence.
LOADED_N = 20.
MAX_GAP_S = .010 + 1e-9
STRAIGHT = ('forward', 'reverse')
LATERAL = ('left', 'right')
TURNS = ('turn_left', 'turn_right')
HEADER = (
    'phase,wall_start,wall_end,forward_m,left_m,yaw_deg,z_span_mm,tilt_deg,flight_ms,clearance_mm,'
    'yaw_before_stop_deg,stop_delta_yaw_deg,cross_track_max_mm,turn_radius_max_mm,support_gap_max_ms'
).split(',') + [f'{leg}_{metric}' for leg in LEGS for metric in ('mean_load_n', 'lift_p95_mm')]


def read_support(path):
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f'{path} missing or empty')
    try:
        feet = np.loadtxt(path, delimiter=',', ndmin=2)
    except ValueError as exc:
        raise ValueError(f'{path} invalid support record ({exc})') from exc
    if (feet.shape[1] != 9 or not np.isfinite(feet).all()
            or (np.diff(feet[:, 0]) <= 0).any()):
        raise ValueError(f'{path} requires increasing timestamps, four loads and four sole heights')
    return feet


def foot_metrics(tag, feet, start, stop, end):
    samples = feet[(feet[:, 0] >= start) & (feet[:, 0] <= end)]
    active = samples[samples[:, 0] <= stop]
    if len(active) < 2:
        raise ValueError(f'support.csv has insufficient samples during {tag} at {start:.3f} s')
    times = samples[:, 0]
    gap = np.diff(times, prepend=start, append=end).max()
    if gap > MAX_GAP_S:
        print(f'support.csv gap of {gap * 1000:.1f} ms during {tag} at {start:.3f} s', file=sys.stderr)

    # A loaded foot can be 21 mm above z=0 on either marker disc. Only
    # count intervals where all soles are clear AND all legs are unloaded.
    lowest = samples[:, 5:].min(axis=1)
    airborne = (lowest > .001) & (samples[:, 1:5].max(axis=1) < LOADED_N)
    flight = 0.
    since = None
    for stamp, flying in zip(times, airborne):
        if not flying:
            since = None
            continue
        if since is None or stamp - previous > MAX_GAP_S:
            since = stamp
        flight = max(flight, stamp - since)
        previous = stamp

    legs = []
    for i, leg in enumerate(LEGS):
        load, height = active[:, i+1], active[:, i+5]
        last = np.maximum.accumulate(np.where(load >= LOADED_N, np.arange(len(load)), -1))
        valid = last >= 0
        lift = None
        if valid.any():
            rise = height[valid] - height[last[valid]]
            lift = np.percentile(np.maximum(rise, 0), 95) * 1000
        else:
            print(f'support.csv has no loaded {leg} sample during {tag}', file=sys.stderr)
        legs.extend((load.mean(), lift))
    return flight * 1000, lowest.max() * 1000, gap * 1000, legs


def phase_metrics(tag, rows, count, feet):
    keys = ('t', 'x', 'y', 'z', 'yaw', 'roll', 'pitch', 'wall')
    try:
        values = np.array([[float(row[k]) for k in keys] for row in rows])
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f'data.csv has invalid odometry during {tag}') from exc
    t, x, y, z, a, r, p, wall = values.T
    if not np.isfinite(values).all() or (np.diff(t) <= 0).any():
        raise ValueError(f'data.csv requires finite values and increasing times during {tag}')
    c, s = math.cos(a[0]), math.sin(a[0])
    dx, dy = x-x[0], y-y[0]
    forward, left = c*dx+s*dy, -s*dx+c*dy
    yaw = np.degrees(np.unwrap(a) - a[0])
    cross = radius = before = braking = None
    if tag in STRAIGHT + LATERAL:
        cross = np.abs(left if tag in STRAIGHT else forward).max() * 1000
    elif tag in TURNS:
        radius = np.hypot(dx, dy).max() * 1000
    if len(rows) > count:
        before = yaw[count-1]
        braking = yaw[-1] - before
    elif tag in STRAIGHT + LATERAL + TURNS:
        print(f'data.csv missing rest after {tag}', file=sys.stderr)
    flight, clearance, gap, legs = foot_metrics(tag, feet, t[0], t[count-1], t[-1])
    return (wall[0], wall[-1], forward[-1], left[-1], yaw[-1], np.ptp(z)*1000,
            np.degrees(np.hypot(r, p).max()), flight, clearance, before, braking,
            cross, radius, gap, *legs)


def report(folder):
    with (folder/'data.csv').open() as stream:
        data = list(csv.DictReader(stream))
    if not data or 'phase' not in data[0]:
        raise ValueError('data.csv missing odometry or phase column')
    feet = read_support(folder/'support.csv')
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(HEADER)
    i = 0
    written = False
    while i < len(data):
        start = i
        tag = data[i]['phase']
        while i < len(data) and data[i]['phase'] == tag:
            i += 1
        if tag in ('ready', 'rest', 'idle', ''):
            continue
        if i-start < 3:
            print(f'data.csv skipping {tag} with fewer than three observations', file=sys.stderr)
            continue
        j = i
        while j < len(data) and data[j]['phase'] == 'rest':
            j += 1
        metrics = phase_metrics(tag, data[start:j], i-start, feet)
        writer.writerow([tag, *(round(float(v), 3) if v is not None else '' for v in metrics)])
        written = True
    if not written:
        raise ValueError('data.csv has no measurable phases')


if __name__ == '__main__':
    report(Path(sys.argv[1]))
