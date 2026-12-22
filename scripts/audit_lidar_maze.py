"""Read-only post-run check for Gazebo Harmonic. Never imported by navigation."""
import argparse
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3

from gz.msgs10.serialized_map_pb2 import SerializedStateMap


# Gazebo Sim component IDs in the recorded SerializedStateMap.
NAME = -998690179357215250
POSE = -7527930132038368260
REPLAY_SHUTDOWN_GAP = .70


def positions(path, stop):
    robot = goal = center = None
    samples = []
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute("""
            SELECT time_recv, message FROM messages JOIN topics ON topics.id = topic_id
            WHERE name LIKE '%/changed_state' ORDER BY messages.id
        """)
        for ns, raw in rows:
            t = ns * 1e-9
            if t > stop + .70:  # Do not score a powered-down robot.
                break
            entities = SerializedStateMap.FromString(raw).entities
            if robot is None or goal is None:
                names = {v.components[NAME].component: k for k, v in entities.items()
                         if NAME in v.components}
                robot = names.get(b'me332_go2', robot)
                goal = names.get(b'goal_marker', goal)
            if goal in entities and POSE in entities[goal].components:
                center = tuple(map(float, entities[goal].components[POSE].component.split()[:2]))
            if robot in entities and POSE in entities[robot].components:
                point = tuple(map(float, entities[robot].components[POSE].component.split()[:2]))
                samples.append((t, point))
    # Gazebo's recorder can stop publishing changed_state shortly before the
    # controller writes its result while the server is shutting down. Keep a
    # bounded pre-stop sample, and let audit() shorten the stability window.
    if center is None or not samples or samples[-1][0] < stop - REPLAY_SHUTDOWN_GAP:
        raise ValueError('Replay missing the marker or final robot pose')
    return center, samples


def audit(directory, tolerance):
    result = json.loads((directory / 'result.json').read_text())
    stop = result['sim']
    marker, samples = positions(directory / 'replay/state.tlog', stop)
    end, point = samples[-1]
    error = math.dist(point, marker)
    late = [(t, p) for t, p in samples if t >= stop - 1.30]
    movement = max(math.dist(p, point) for t, p in late)
    gap = max(0., stop - end)
    window = .60 if gap > .15 else 1.
    settled = len(late) >= 5 and end - late[0][0] >= window and movement <= .03
    # Downsample the gait oscillations for a comparable estimate of route length.
    route = []
    for t, p in samples:
        if not route or t - route[-1][0] >= .50 - 1e-6:
            route.append((t, p))
    length = sum(math.dist(a[1], b[1]) for a, b in zip(route, route[1:]))
    length += math.dist(route[-1][1], point)
    return dict(outcome=result['outcome'], sim_s=stop, audit_s=end,
                replay_gap_s=gap, settle_window_s=window, position_m=point,
                marker_m=marker, error_m=error, tolerance_m=tolerance,
                settled=settled, settled_motion_m=movement, route_m=length,
                passed=result['outcome'] == 'goal_center_stopped' and error <= tolerance and settled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--tolerance', type=float, default=.065, help='Center tolerance in meters')
    args = parser.parse_args()
    try:
        summary = audit(args.directory, args.tolerance)
    except (OSError, KeyError, ValueError, sqlite3.Error, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(summary, indent=2))
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
