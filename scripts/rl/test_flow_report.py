import numpy as np
import pytest


def test_no_penalty_for_flat_ground_braking_or_start():
    from flow_report import motion
    # Uniform 0.2 m/s until well beyond the final edge. Then stand for two seconds.
    t = np.arange(0, 16, .02)
    s = np.minimum(.20*t - .70, 1.90)
    row = motion(t, s, np.zeros_like(t))[0]
    assert row['slow_s'] == 0
    assert row['speed_std'] == pytest.approx(0, abs=1e-10)
    assert row['acc_rms'] == pytest.approx(0, abs=1e-10)
    assert row['descent_min_v'] == pytest.approx(.20)


def test_subsecond_dip_is_visible_even_without_a_one_second_pause():
    from flow_report import motion
    t = np.arange(0, 16, .02)
    s = .2*t - .7 - .15*np.clip(t-9.,0.,.5)
    row = motion(t, s, np.zeros_like(t))[0]
    assert row['descent_min_v'] == pytest.approx(.05)
    assert .40 < row['slow_s'] < .56
    assert row['acc_rms'] > 0
    assert row['ascent_std'] == pytest.approx(0.,abs=1e-10)


def test_launch_failure_is_retained_without_fabricated_metrics(tmp_path):
    from flow_report import evaluate
    trial = tmp_path/'unstarted'/'west1'
    trial.mkdir(parents=True)
    (trial/'result.json').write_text('{"case":"west1","outcome":"launch_exit","total_wall_s":7}')
    row, series = evaluate(trial)
    assert row['outcome'] == 'launch_exit'
    assert not row['passed'] and not row['started']
    assert 'speed_std' not in row and series is None
