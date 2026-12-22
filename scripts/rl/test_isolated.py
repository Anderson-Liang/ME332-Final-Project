"""A launcher may exit without forwarding Ctrl-C to its simulator child."""
import signal
import subprocess
import sys


def test_shutdown_reaches_the_child_process(tmp_path):
    from isolated import stop_simulation
    done = tmp_path / 'record-closed'
    child = """
import signal, sys
from pathlib import Path
def finish(*_):
    Path(sys.argv[1]).touch()
    sys.exit(0)
signal.signal(signal.SIGINT, finish)
print('ready', flush=True)
signal.pause()
"""
    launch = subprocess.Popen([sys.executable, '-c',
        'import subprocess,sys,signal; subprocess.Popen(sys.argv[1:]); signal.pause()',
        sys.executable, '-c', child, str(done)], start_new_session=True, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True)
    assert launch.stdout.readline().strip() == 'ready'
    stop_simulation(launch)
    assert launch.poll() is not None
    assert done.exists()


def test_smooth_profile_is_opt_in_and_keeps_safety_limits():
    from isolated import parse_args
    original = parse_args(['out'])
    adjusted = parse_args(['out', '--smooth'])
    assert (original.rate_z, original.descent, original.ascent_trim) == ('gyro', 0., 0.)
    assert adjusted.rate_z == 'imu_delta'
    assert adjusted.descent == .08
    assert adjusted.ascent_trim == .025
    assert adjusted.yaw_limit == original.yaw_limit == .22
    assert adjusted.speed == original.speed == .2
    assert adjusted.alpha == original.alpha == .65


def test_reject_conflicting_tuning_and_profile():
    import pytest
    from isolated import parse_args
    with pytest.raises(SystemExit):
        parse_args(['out', '--smooth', '--descent', '0'])


def test_back_down_switches_once_only_with_rear_feet_on_crest():
    from isolated import should_back_down
    assert not should_back_down(.68, .34, .88, .63)
    assert not should_back_down(.50, .37, .84, .60)
    assert should_back_down(.68, .415, .91, .627)


def test_intended_return_is_not_counted_as_a_stall_or_wrong_way():
    from isolated import metrics
    # Go up in +x, then walk back facing the same way.
    rows = []
    for n in range(150):
        t = n / 10
        s = .68 - abs(t-7.)*.2
        rows.append([t, t, s, 0., .63, s, 0., 0., 0., 0., s-.2, s+.2, .2, .32,
                     .2 if n < 70 else -.2])
    result = metrics(rows, 'landed')
    assert result['passed']
    assert result['reverse_s'] == 0.
    assert result['mean_v'] > .19
    assert result['min_progress_1s'] > .195


def test_reverse_descent_profile_and_explicit_rollback():
    import pytest
    from isolated import parse_args
    args = ['out', '--smooth', '--back-down']
    assert parse_args(args).reverse_descent == .10
    assert parse_args(args + ['--reverse-descent', '0']).reverse_descent == 0.
    assert parse_args(['out', '--smooth']).reverse_descent == 0.
    assert parse_args(['out', '--back-down']).reverse_descent == 0.
    for value in ['-.01', '.13', 'nan']:
        with pytest.raises(SystemExit):
            parse_args(args + ['--reverse-descent', value])


def test_earlier_turn_leaves_room_for_next_front_swing():
    from isolated import should_back_down
    assert not should_back_down(.61, .39, .84, .63, .62)
    assert not should_back_down(.64, .33, .86, .63, .62)
    assert should_back_down(.63, .40, .84, .63, .62)


def test_back_down_defaults_preserve_reversible_turn_setting():
    import pytest
    from isolated import parse_args
    assert parse_args(['out', '--smooth', '--back-down']).turn_at == .62
    assert parse_args(['out', '--back-down']).turn_at == .675
    assert parse_args(['out', '--smooth', '--back-down', '--turn-at', '.675']).turn_at == .675
    with pytest.raises(SystemExit):
        parse_args(['out', '--back-down', '--turn-at', '.99'])
