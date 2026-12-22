import numpy as np
import pytest

pytest.importorskip("torch")

from me332_interaction.gesture_areslstm import FEATURE_SIZE, HAND_VALID_INDICES, SAMPLE_HZ, WINDOW_FRAMES
from me332_interaction.gesture_areslstm_live_window import MAX_LIVE_SAMPLE_GAP, LiveLandmarkWindow


def features(value, left=True, right=True):
    row = np.full(FEATURE_SIZE, value, dtype=np.float32)
    row[list(HAND_VALID_INDICES)] = (left, right)
    return row


def test_five_hz_samples_make_a_regular_twenty_frame_window():
    window = LiveLandmarkWindow()
    for timestamp in np.arange(7) / 5:
        window.push(timestamp, features(timestamp))
    assert window.clip() is None

    window.push(1.4, features(1.4))
    clip = window.clip()
    times = 1.4 - np.arange(WINDOW_FRAMES - 1, -1, -1) / SAMPLE_HZ
    assert len(clip) == WINDOW_FRAMES
    np.testing.assert_allclose([t for t, _ in clip], times)
    np.testing.assert_allclose([row[0] for _, row in clip], times, atol=1e-6)
    np.testing.assert_array_equal(clip[-1][1], features(1.4))
    assert all(row.dtype == np.float32 for _, row in clip)


def test_large_gap_restarts_the_window():
    window = LiveLandmarkWindow()
    for timestamp in np.arange(8) / 5:
        window.push(timestamp, features(timestamp))
    assert window.clip() is not None

    restarted_at = 1.4 + MAX_LIVE_SAMPLE_GAP + 0.03
    window.push(restarted_at, features(restarted_at))
    assert window.clip() is None
    for offset in np.arange(1, 8) / 5:
        window.push(restarted_at + offset, features(restarted_at + offset))
    assert window.clip()[0][0] >= restarted_at
    window.clear()
    assert window.clip() is None


def test_hand_loss_copies_nearest_side_without_dimming_the_other_hand():
    window = LiveLandmarkWindow()
    for timestamp in np.arange(8) / 5:
        present = timestamp < 0.81
        row = features(timestamp, left=present)
        row[0] = 4.0 if present else 0.0
        window.push(timestamp, row)
    clip = window.clip()
    before_loss = next(row for t, row in clip if abs(t - (1.4 - 8 / 15)) < 1e-8)
    after_loss = next(row for t, row in clip if abs(t - (1.4 - 7 / 15)) < 1e-8)
    assert (before_loss[0], before_loss[HAND_VALID_INDICES[0]]) == (4.0, 1.0)
    assert (after_loss[0], after_loss[HAND_VALID_INDICES[0]]) == (0.0, 0.0)
    assert before_loss[HAND_VALID_INDICES[1] + 1] == pytest.approx(1.4 - 8 / 15)
    assert after_loss[HAND_VALID_INDICES[1]] == 1.0


def test_duplicate_timestamps_are_rejected():
    window = LiveLandmarkWindow()
    window.push(1.0, features(1.0))
    with pytest.raises(ValueError, match="increasing"):
        window.push(1.0, features(0.0))
