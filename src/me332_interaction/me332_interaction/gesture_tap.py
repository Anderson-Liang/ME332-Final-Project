"""MobileNetV2 video classifier with temporal average pooling."""

import os
from pathlib import Path
import pickle
import tempfile

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .gesture_tap_config import CLASSES, CLIP_FRAMES, CLIP_SECONDS


IMAGE_SIZE = 224
RESIZE_SIZE = 256
RGB_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
CHECKPOINT_METADATA = {
    "architecture": "mobilenet_v2_tap",
    "version": 1,
    "classes": list(CLASSES),
    "clip_frames": CLIP_FRAMES,
    "clip_seconds": CLIP_SECONDS,
    "image_size": IMAGE_SIZE,
    "resize_size": RESIZE_SIZE,
}


def checkpoint_metadata(temporal_segments):
    if type(temporal_segments) is not int or temporal_segments not in (1, 4):
        raise ValueError("Expected 1 or 4 temporal segments")
    metadata = {**CHECKPOINT_METADATA, "classes": list(CLASSES)}
    if temporal_segments == 4:
        metadata.update(version=2, temporal_segments=4)
    return metadata


class MobileNetV2TAP(nn.Module):
    def __init__(self, pretrained=False, temporal_segments=1):
        super().__init__()
        checkpoint_metadata(temporal_segments)
        self.temporal_segments = temporal_segments
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.classifier = nn.Linear(backbone.last_channel * temporal_segments, len(CLASSES))

    def pooled_embeddings(self, clips):
        batch_size, frames = clips.shape[:2]
        if self.temporal_segments == 4 and frames != CLIP_FRAMES:
            raise ValueError(f"Expected {CLIP_FRAMES} sampled frames, got {frames}")
        frame_features = self.features(clips.flatten(0, 1))
        frame_embeddings = frame_features.mean(dim=(2, 3))
        frame_embeddings = frame_embeddings.reshape(batch_size, frames, -1)
        if self.temporal_segments == 1:
            return frame_embeddings.mean(dim=1)
        frames_per_segment = frames // self.temporal_segments
        segments = frame_embeddings.unflatten(1, (self.temporal_segments, frames_per_segment))
        return segments.mean(dim=2).flatten(1)

    def forward(self, clips):
        return self.classifier(self.pooled_embeddings(clips))


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or install a working CUDA runtime.")
    return torch.device(name)


def clip_tensor(frames):
    """Convert a sampled sequence of OpenCV BGR frames to normalized RGB."""
    if len(frames) != CLIP_FRAMES:
        raise ValueError(f"Expected {CLIP_FRAMES} sampled frames, got {len(frames)}")
    images = []
    for frame in frames:
        height, width = frame.shape[:2]
        scale = RESIZE_SIZE / min(height, width)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        height, width = resized.shape[:2]
        top, left = (height - IMAGE_SIZE) // 2, (width - IMAGE_SIZE) // 2
        crop = resized[top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]
        images.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
    return pixels.sub_(RGB_MEAN).div_(RGB_STD)


def read_clip(path):
    """Uniformly sample the complete, pre-segmented training or evaluation clip."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 1:
            raise ValueError(f"Video does not report any frames: {path}")
        sample_at = np.linspace(0, frame_count - 1, CLIP_FRAMES).round().astype(int)
        samples = []
        for index in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video stopped decoding at frame {index + 1}: {path}")
            while len(samples) < CLIP_FRAMES and sample_at[len(samples)] == index:
                samples.append(frame)
        return clip_tensor(samples)
    finally:
        capture.release()


def save_checkpoint(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**checkpoint_metadata(model.temporal_segments), "state_dict": model.state_dict()}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temporary_path = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.close()
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


def load_checkpoint(path, device):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, pickle.UnpicklingError) as exc:
        raise ValueError(f"Cannot read MobileNetV2-TAP checkpoint: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Incompatible MobileNetV2-TAP checkpoint: {path}")
    version = payload.get("version")
    temporal_segments = 4 if type(version) is int and version == 2 else 1
    expected_metadata = checkpoint_metadata(temporal_segments)
    if any(
        type(payload.get(key)) is not type(value) or payload[key] != value
        for key, value in expected_metadata.items()
    ):
        raise ValueError(f"Incompatible MobileNetV2-TAP checkpoint: {path}")
    if not isinstance(payload.get("state_dict"), dict):
        raise ValueError(f"MobileNetV2-TAP checkpoint has no model weights: {path}")
    model = MobileNetV2TAP(temporal_segments=temporal_segments)
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()
