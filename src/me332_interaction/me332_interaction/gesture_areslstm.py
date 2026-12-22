"""Hand and arm landmarks for an adapted Gesture Spotter A-ResLSTM."""

from contextlib import ExitStack
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from .gesture_tap_config import CLASSES


SAMPLE_HZ = 15
WINDOW_FRAMES = 20
WINDOW_STRIDE = 2
SIDE_FEATURES = 72
FEATURE_SIZE = 2 * SIDE_FEATURES
HAND_VALID_INDICES = (70, SIDE_FEATURES + 70)
CHECKPOINT_FORMAT = 'me332-areslstm-v1'
POSE_INDICES = ((11, 13, 15), (12, 14, 16))


@dataclass(frozen=True)
class Observation:
    features: np.ndarray
    hands: tuple[np.ndarray, ...]
    pose: np.ndarray | None


def hand_features(points):
    """Keep finger motion in camera axes, relative to position and palm size."""
    relative = points - points[0]
    palm = max(float(np.linalg.norm(relative[9])), 1.0)
    return relative / palm, palm


def _pixels(landmarks, width, height):
    return np.asarray([(point.x * width, point.y * height, point.z * width)
                       for point in landmarks], dtype=np.float32)


def _assign_hands(hands, body, visibility, scale):
    """Prefer stable handedness and use wrists to resolve low-confidence matches."""
    def cost(hand, side):
        points, handedness, confidence = hand
        wrist = POSE_INDICES[side][2]
        penalty = (2.0 if confidence >= 0.8 else 0.35) if handedness != side else 0.0
        if body is not None and visibility[wrist] >= 0.45:
            return penalty + min(float(np.linalg.norm(points[0, :2] - body[wrist, :2])) / scale, 1.5)
        return penalty + 0.15

    sides = min(permutations(range(2), len(hands)),
                key=lambda assignment: sum(cost(hand, side) for hand, side in zip(hands, assignment)))
    assigned = [None, None]
    for hand, side in zip(hands, sides):
        assigned[side] = hand[0]
    return assigned


class LandmarkExtractor:
    """Share the same MediaPipe VIDEO preprocessing between clips and preview."""

    def __init__(self, hand_model, pose_model):
        self.hand_model = str(hand_model)
        self.pose_model = str(pose_model)

    def __enter__(self):
        import mediapipe as mp

        self.mp = mp
        vision = mp.tasks.vision
        with ExitStack() as stack:
            self.hand = stack.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=self.hand_model),
                    running_mode=vision.RunningMode.VIDEO, num_hands=2,
                ),
            ))
            self.pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=self.pose_model),
                    running_mode=vision.RunningMode.VIDEO, num_poses=1,
                ),
            ))
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        return self._resources.__exit__(*exc)

    def extract(self, frame_bgr, timestamp_ms):
        import cv2

        height, width = frame_bgr.shape[:2]
        if max(height, width) > 640:
            ratio = 640 / max(height, width)
            frame_bgr = cv2.resize(frame_bgr, (round(width * ratio), round(height * ratio)),
                                   interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        hand_result = self.hand.detect_for_video(image, timestamp_ms)
        pose_result = self.pose.detect_for_video(image, timestamp_ms)
        hands = [
            (_pixels(points, width, height), 0 if category[0].category_name == 'Left' else 1,
             float(category[0].score))
            for points, category in zip(hand_result.hand_landmarks, hand_result.handedness)
        ]
        pose = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
        body = _pixels(pose, width, height) if pose is not None else None
        visibility = [point.visibility or 0.0 for point in pose] if pose is not None else []
        shoulders_visible = body is not None and min(visibility[11], visibility[12]) >= 0.45
        scale = max(float(np.linalg.norm(body[11] - body[12])), 0.08 * width) if shoulders_visible else 0.26 * width
        assigned = _assign_hands(hands, body if shoulders_visible else None, visibility, scale)
        features = np.zeros((2, SIDE_FEATURES), dtype=np.float32)
        for side, (shoulder, elbow, wrist) in enumerate(POSE_INDICES):
            points = assigned[side]
            if points is not None:
                local, palm = hand_features(points)
                features[side, :63] = local.ravel()
                features[side, 70:] = (1.0, palm / scale)
            if shoulders_visible:
                anchor = (body[11] + body[12]) / 2
                if visibility[wrist] >= 0.4:
                    features[side, 63:66] = (body[wrist] - anchor) / scale
                if points is not None:
                    features[side, 63:65] = (points[0, :2] - anchor[:2]) / scale
                if visibility[elbow] >= 0.4:
                    features[side, 66:69] = (body[elbow] - anchor) / scale
                features[side, 69] = min(visibility[shoulder], visibility[elbow], visibility[wrist])
        np.clip(features, -6.0, 6.0, out=features)
        return Observation(
            features.ravel(),
            tuple(points[:, :2] for points in assigned if points is not None),
            None if body is None else body[:, :2],
        )


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, sequence):
        return torch.relu(sequence + self.layers(sequence))


class AResLSTM(nn.Module):
    """Paper-inspired residual temporal stem, BiLSTM and Luong attention.

    The smaller stem and recurrent layers process only the trailing observed
    landmark window, with no dependency on frames after the output time.
    Reference: https://shawnshenjx.github.io/files/Gesture_Spotter.pdf
    """

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(FEATURE_SIZE, 64, 5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            ResidualTemporalBlock(64),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            ResidualTemporalBlock(96),
        )
        self.recurrent = nn.LSTM(96, 64, num_layers=2, batch_first=True,
                                 bidirectional=True, dropout=0.15)
        self.attention = nn.Linear(128, 128, bias=False)
        self.classifier = nn.Sequential(
            nn.Linear(256, 96), nn.ReLU(), nn.Dropout(0.25), nn.Linear(96, len(CLASSES)),
        )

    def forward(self, features):
        sequence = self.stem(features.transpose(1, 2)).transpose(1, 2)
        sequence, (hidden, _) = self.recurrent(sequence)
        query = torch.cat((hidden[-2], hidden[-1]), dim=1)
        scores = torch.bmm(self.attention(sequence), query.unsqueeze(-1))
        context = torch.bmm(torch.softmax(scores, dim=1).transpose(1, 2), sequence).squeeze(1)
        return self.classifier(torch.cat((query, context), dim=1))


def save_checkpoint(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix='.pt', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({
            'format': CHECKPOINT_FORMAT, 'classes': tuple(CLASSES),
            'input_shape': (WINDOW_FRAMES, FEATURE_SIZE), 'sample_hz': SAMPLE_HZ,
            'state_dict': model.state_dict(),
        }, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    expected = {
        'format': CHECKPOINT_FORMAT, 'classes': tuple(CLASSES),
        'input_shape': (WINDOW_FRAMES, FEATURE_SIZE), 'sample_hz': SAMPLE_HZ,
    }
    if not isinstance(checkpoint, dict) or any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ValueError(f'Incompatible A-ResLSTM checkpoint: {path}')
    model = AResLSTM()
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()
