import numpy as np
import pytest

torch = pytest.importorskip('torch')

from me332_interaction.gesture_areslstm import AResLSTM, FEATURE_SIZE, SIDE_FEATURES, WINDOW_FRAMES
from me332_interaction.gesture_areslstm import save_checkpoint
from me332_interaction.gesture_areslstm_right import (
    RightAResLSTM, _right_model_inputs, load_right_checkpoint, mirror_left_as_right,
    save_right_checkpoint, warm_start_right_model,
)


def _window():
    inputs = torch.zeros(1, WINDOW_FRAMES, FEATURE_SIZE)
    right = inputs[..., SIDE_FEATURES:]
    right[..., 69:71] = 1
    right[..., 63] = 1
    palm = right[..., :63].unflatten(-1, (21, 3))
    palm[..., 5, :] = torch.tensor([1., 0., 1.])
    palm[..., 17, :] = torch.tensor([-1., 0., 1.])
    palm[..., [8, 12, 16, 20], 2] = 2
    return inputs


def test_palm_orientation_flips_and_left_side_is_ignored():
    inputs = _window()
    transformed = _right_model_inputs(inputs)
    assert torch.all(transformed[..., 1] == -1)
    inputs[..., :SIDE_FEATURES] = torch.rand_like(inputs[..., :SIDE_FEATURES])
    torch.testing.assert_close(_right_model_inputs(inputs), transformed)

    right = inputs[..., SIDE_FEATURES:]
    palm = right[..., :63].unflatten(-1, (21, 3))
    palm[..., 5, 0] *= -1
    palm[..., 17, 0] *= -1
    assert torch.all(_right_model_inputs(inputs)[..., 1] == 1)


def test_velocity_retains_direction_without_treating_track_gap_as_motion():
    inputs = _window()
    right = inputs[..., SIDE_FEATURES:]
    right[:, 1, 63] = 0.8
    right[:, 2, 70] = 0
    right[:, 3, 63] = 1.6
    transformed = _right_model_inputs(inputs)
    assert transformed[0, 1, 9] == pytest.approx(0.2)
    assert torch.count_nonzero(transformed[0, 2:4, 6:10]) == 0
    assert torch.count_nonzero(transformed[0, 2, :6]) == 0


def test_mirrored_left_windows_reproduce_right_logits_without_mutating_input():
    torch.set_num_threads(1)
    right_input = _window()
    right = right_input.numpy()[..., SIDE_FEATURES:]
    right[..., 63] = np.linspace(1., 0.2, WINDOW_FRAMES, dtype=np.float32)
    right[..., 66] = -0.4

    # A real left slot uses the opposite x for local landmarks and body motion.
    left_input = np.ones_like(right_input.numpy())
    left = left_input[..., :SIDE_FEATURES]
    left[:] = right
    left[..., :63:3] *= -1
    left[..., 63] *= -1
    left[..., 66] *= -1
    source = left_input.copy()

    canonical = mirror_left_as_right(left_input)
    np.testing.assert_array_equal(left_input, source)
    np.testing.assert_array_equal(canonical, right_input.numpy())
    np.testing.assert_array_equal(mirror_left_as_right(left_input[0, 0]), canonical[0, 0])
    model = RightAResLSTM().eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(torch.from_numpy(canonical)), model(right_input))


def test_warm_start_and_right_format_keep_new_input_profile(tmp_path, monkeypatch):
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    torch.set_num_threads(1)
    old, new = tmp_path / 'old.pt', tmp_path / 'right.pt'
    original = AResLSTM()
    with torch.no_grad():
        original.classifier[-1].bias.fill_(7)
    save_checkpoint(original, old)

    model = warm_start_right_model(old).eval()
    assert model.uses_right_hand
    assert torch.count_nonzero(model.stem[0].weight[:, :SIDE_FEATURES]) == 0
    torch.testing.assert_close(model.stem[0].weight[:, SIDE_FEATURES:], original.stem[0].weight[:, SIDE_FEATURES:])
    torch.testing.assert_close(model.attention.weight, original.attention.weight)
    assert not torch.equal(model.classifier[-1].bias, original.classifier[-1].bias)

    save_right_checkpoint(model, new)
    with torch.inference_mode():
        inputs = _window()
        torch.testing.assert_close(load_right_checkpoint(new)(inputs), model(inputs))
    with pytest.raises(ValueError, match='Incompatible'):
        load_right_checkpoint(old)
