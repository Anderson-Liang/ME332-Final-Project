import csv
import math

import pytest

from gait_metrics import report


def record(folder, phase='left', *, rest=True, feet=None):
    with (folder / 'data.csv').open('w') as out:
        rows = csv.writer(out)
        rows.writerow('wall t phase x y z yaw roll pitch'.split())
        for i, (x, y, yaw) in enumerate([(0, 0, 180), (.05, -.12, -177), (.01, -.08, -175),
                                         (0, -.09, 179), (0, -.1, 178)]):
            tag = phase if i < 3 or not rest else 'rest'
            rows.writerow([i, i * .01, tag, x, y, .25, math.radians(yaw), 0, 0])
    if feet is None:
        feet = [[i * .005, 20, 30, 40, 50, .021, .021, .021, .021] for i in range(9)]
    with (folder / 'support.csv').open('w') as out:
        csv.writer(out).writerows(feet)


def measurement(folder, capsys):
    report(folder)
    output = capsys.readouterr()
    row, = csv.DictReader(output.out.splitlines())
    return row, output.err


def test_stopping_yaw_unwraps_and_drift_uses_initial_body_frame(tmp_path, capsys):
    record(tmp_path)
    row, _ = measurement(tmp_path, capsys)
    assert float(row['left_m']) == .1
    assert float(row['yaw_deg']) == -2
    assert float(row['yaw_before_stop_deg']) == 5
    assert float(row['stop_delta_yaw_deg']) == -7
    assert float(row['cross_track_max_mm']) == 50
    assert row['turn_radius_max_mm'] == ''


def test_turn_reports_peak_radius_even_if_robot_returns_near_origin(tmp_path, capsys):
    record(tmp_path, 'turn_left')
    row, _ = measurement(tmp_path, capsys)
    assert float(row['turn_radius_max_mm']) == 130
    assert row['cross_track_max_mm'] == ''


def test_loaded_marker_is_not_flight(tmp_path, capsys):
    record(tmp_path)
    row, _ = measurement(tmp_path, capsys)
    assert float(row['clearance_mm']) == 21  # Legacy world height above z=0
    assert float(row['flight_ms']) == 0
    for leg, load in zip(('FL', 'FR', 'RL', 'RR'), (20, 30, 40, 50)):
        assert float(row[f'{leg}_mean_load_n']) == load
        assert float(row[f'{leg}_lift_p95_mm']) == 0


def test_unloaded_feet_must_clear_floor_and_sampling_gaps_break_flight(tmp_path, capsys):
    feet = [[0, 30, 30, 30, 30, 0, 0, 0, 0],
            [.005, 0, 0, 0, 0, 0, .01, .02, .03]]
    feet.extend([t, 0, 0, 0, 0, .005, .01, .02, .03] for t in (.01, .015, .03, .035, .04))
    record(tmp_path, feet=feet)
    row, warning = measurement(tmp_path, capsys)
    assert float(row['flight_ms']) == 10
    assert float(row['support_gap_max_ms']) == 15
    assert 'support.csv' in warning
    assert [float(row[f'{leg}_lift_p95_mm']) for leg in ('FL', 'FR', 'RL', 'RR')] == [5, 10, 20, 30]


def test_missing_rest_does_not_report_perfect_stop(tmp_path, capsys):
    record(tmp_path, 'reverse', rest=False)
    row, warning = measurement(tmp_path, capsys)
    assert row['stop_delta_yaw_deg'] == ''
    assert 'rest' in warning
    assert float(row['cross_track_max_mm']) == 120


@pytest.mark.parametrize('feet', [[], [[1] * 9], [[0] * 8], [[0] * 8 + [float('nan')]]])
def test_missing_or_invalid_support_is_explicit(tmp_path, feet):
    record(tmp_path, feet=feet)
    with pytest.raises(ValueError, match='support.csv'):
        report(tmp_path)
