import numpy as np
import pytest


def test_overlay_uses_simulation_time_and_splits_off_braking():
    from flow_video import speed_trace
    t = np.arange(4., 20., .02)
    s = np.minimum(.2*(t-4.)-.7,1.90)
    dt, v, mask = speed_trace(t, s)
    assert dt[0] == 0.
    assert v[mask].min() == pytest.approx(.20)
    assert dt[mask][-1] < 11.51
    assert v[-1] == 0.


def test_video_frame_association_preserves_the_source_time():
    from flow_video import clip_times
    # One initial burst from the recording service, then normal 20 Hz sampling.
    out = clip_times([1., 1.002, 1.05, 1.10, 1.15], 1.8)
    np.testing.assert_allclose(out, [-.80,-.75,-.70,-.65])
