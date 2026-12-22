import numpy as np
import pytest


def test_only_far_side_ground_and_last_rear_exit_count():
    from hind_report import landing
    times = np.arange(10000)*.001
    feet = np.full((len(times),4), 'link', dtype='<U16')
    feet[2000:6500] = 'tread_03'
    feet[6500:7600,2:] = 'tread_05'
    feet[7300:7400,2:] = ''
    feet[7600:8000,2] = 'link|tread_05'
    feet[8000:8100,2] = ''
    result = landing(times,.2*times,times,feet)
    assert result['last_rear_off_s'] == pytest.approx(1.5)
    assert result['rear_ground_s'] == pytest.approx(1.6)
    assert result['rear_min_mps'] == pytest.approx(.2)
    assert result['rear_slow_s'] == 0
