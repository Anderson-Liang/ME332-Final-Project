import numpy as np
import pytest

torch = pytest.importorskip('torch')

from me332_interaction.gesture_areslstm import (
    AResLSTM, FEATURE_SIZE, HAND_VALID_INDICES, WINDOW_FRAMES, hand_features,
    load_checkpoint, save_checkpoint,
)
from me332_interaction.gesture_tap_config import CLASSES


def test_wrist_local_features_keep_finger_motion_and_ignore_image_origin():
    points = np.arange(63, dtype=np.float32).reshape(21, 3)
    features, _ = hand_features(points)
    translated, _ = hand_features(points + [400, 250, 50])
    scaled, _ = hand_features(points * 1.5)
    np.testing.assert_allclose(features, translated)
    np.testing.assert_allclose(features, scaled, rtol=1e-6)
    bent = points.copy()
    bent[8, 2] += 25
    flexion, _ = hand_features(bent)
    assert flexion[8, 2] != pytest.approx(features[8, 2])


def test_checkpoint_preserves_scores_for_fixed_past_window(tmp_path):
    torch.set_num_threads(1)
    model = AResLSTM().eval()
    windows = torch.zeros(2, WINDOW_FRAMES, FEATURE_SIZE)
    windows[:, :, HAND_VALID_INDICES[0]] = 1
    path = tmp_path / 'areslstm.pt'
    with torch.inference_mode():
        scores = model(windows)
        assert scores.shape == (2, len(CLASSES))
        assert scores.isfinite().all()
        save_checkpoint(model, path)
        torch.testing.assert_close(load_checkpoint(path)(windows), scores)
