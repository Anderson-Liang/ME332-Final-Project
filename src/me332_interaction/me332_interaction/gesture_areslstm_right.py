"""A-ResLSTM input profile for anatomical right-hand palm gestures."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn.functional import normalize

from .gesture_areslstm import (
    AResLSTM, FEATURE_SIZE, SAMPLE_HZ, SIDE_FEATURES, WINDOW_FRAMES, load_checkpoint,
)
from .gesture_tap_config import CLASSES


RIGHT_CHECKPOINT_FORMAT = 'me332-areslstm-right-palm-v1'
_CHECKPOINT_METADATA = {
    'format': RIGHT_CHECKPOINT_FORMAT,
    'classes': tuple(CLASSES),
    'input_shape': (WINDOW_FRAMES, FEATURE_SIZE),
    'sample_hz': SAMPLE_HZ,
}


def mirror_left_as_right(features: np.ndarray) -> np.ndarray:
    """Reflect camera x to map anatomical left landmarks into the right slot."""
    if features.shape[-1:] != (FEATURE_SIZE,):
        raise ValueError(f'Expected {FEATURE_SIZE} features per frame, got {features.shape}')
    mirrored = np.zeros_like(features)
    right = mirrored[..., SIDE_FEATURES:]
    right[:] = features[..., :SIDE_FEATURES]
    right[..., :63:3] *= -1
    right[..., (63, 66)] *= -1
    return mirrored


def _valid_deltas(sequence, valid):
    """Compute adjacent displacement only when both observations are valid."""
    deltas = sequence[:, 1:] - sequence[:, :-1]
    deltas = torch.where(valid[:, 1:] & valid[:, :-1], deltas, 0.0)
    return torch.cat((torch.zeros_like(sequence[:, :1]), deltas), dim=1)


def _right_model_inputs(features):
    right = torch.nan_to_num(features[..., SIDE_FEATURES:], nan=0.0, posinf=0.0, neginf=0.0)
    hand_visible = right[..., 70:71] > 0.5
    hand = torch.where(hand_visible, right[..., :63], 0.0)
    joints = hand.unflatten(-1, (21, 3))
    wrist_local = joints[..., 0, :]
    radial = joints[..., 5, :] - wrist_local
    ulnar = joints[..., 17, :] - wrist_local
    # With anatomical right landmarks and camera y down, positive normal y
    # represents a downward-facing palm. Degenerate geometry stays zero.
    palm_normal = normalize(torch.linalg.cross(radial, ulnar, dim=-1), dim=-1, eps=1e-6)
    fingertip_center = joints[..., [8, 12, 16, 20], :].mean(dim=-2)
    finger_direction = normalize(fingertip_center - wrist_local, dim=-1, eps=1e-6)

    wrist = right[..., 63:66]
    arm_visible = hand_visible & (right[..., 69:70] >= 0.45)
    wrist_displacement = _valid_deltas(wrist, arm_visible).clamp(-1, 1)
    wrist_distance = torch.linalg.vector_norm(wrist, dim=-1, keepdim=True)
    toward_body = -_valid_deltas(wrist_distance, arm_visible).clamp(-1, 1)
    inward = normalize(-wrist, dim=-1, eps=1e-6)
    palm_facing_body = torch.where(arm_visible, (palm_normal * inward).sum(-1, keepdim=True), 0.0)
    normal_change = _valid_deltas(palm_normal, hand_visible)

    geometry = torch.cat((palm_normal, finger_direction, wrist_displacement, toward_body,
                          palm_facing_body, normal_change), dim=-1)
    # Keep the landmark cache and recurrent architecture compatible. Repurpose
    # the former left-hand channels for geometry computed from the right hand.
    spare = torch.zeros_like(right[..., geometry.shape[-1]:])
    valid_palm_size = torch.where(hand_visible, right[..., 71:72], 0.0)
    return torch.cat((geometry, spare, hand, right[..., 63:71], valid_palm_size), dim=-1)


class RightAResLSTM(AResLSTM):
    uses_right_hand = True

    def forward(self, features):
        return super().forward(_right_model_inputs(features))


def warm_start_right_model(old_checkpoint):
    """Reuse temporal features and initialize a classifier for the new labels."""
    previous = load_checkpoint(old_checkpoint)
    model = RightAResLSTM()
    parameters = model.state_dict()
    parameters.update({name: value for name, value in previous.state_dict().items()
                       if not name.startswith('classifier.')})
    model.load_state_dict(parameters)
    with torch.no_grad():
        model.stem[0].weight[:, :SIDE_FEATURES].zero_()
    return model


def save_right_checkpoint(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.pt', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({**_CHECKPOINT_METADATA, 'state_dict': model.state_dict()}, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_right_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (not isinstance(checkpoint, dict)
            or any(checkpoint.get(key) != value for key, value in _CHECKPOINT_METADATA.items())):
        raise ValueError(f'Incompatible right-hand A-ResLSTM checkpoint: {path}')
    model = RightAResLSTM()
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()
