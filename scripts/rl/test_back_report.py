import numpy as np
import pytest


def test_count_return_touches_only_after_commanded_reversal():
    from trace_report import return_touches
    times = np.arange(8.)
    feet = np.array([['tread_0'+i]*4 for i in '01233211'])
    assert return_touches(times, feet, 0, 4, 7, ['tread_01','tread_02','tread_03']) == [1., 2., 3., 5., 6.]
    assert return_touches(times, feet, 0, 6, 7, ['tread_01','tread_02','tread_03'])[3] is None


def test_back_window_excludes_turn_and_halt_but_keeps_interior_stall():
    from back_report import segment
    t = np.arange(0., 11., .01)
    s = .68 - .2*np.clip(t-1, 0, 6.5)
    row, _, _ = segment(t,s)
    assert row['descent_s'] == pytest.approx(3.85,abs=.011)
    assert row['avg_back_mps'] == pytest.approx(.2)
    assert row['slow_s'] == 0.
    s = .68 - .2*np.clip(t-1-np.clip(t-3,0,1), 0, 6.5)
    row, _, _ = segment(t,s)
    assert row['slow_s'] > .95 and row['pause_back_s'] >= .80
