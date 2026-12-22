"""Resample irregular live landmarks onto the model's training cadence."""

import math
from collections import deque

import numpy as np

from .gesture_areslstm import FEATURE_SIZE, HAND_VALID_INDICES, SAMPLE_HZ, SIDE_FEATURES, WINDOW_FRAMES


MAX_LIVE_SAMPLE_GAP = 0.50
_FRAME_OFFSETS = np.arange(WINDOW_FRAMES - 1, -1, -1) / SAMPLE_HZ
_WINDOW_SPAN = _FRAME_OFFSETS[0]


class LiveLandmarkWindow:
    """Keep one trailing window of observed, timestamped landmarks."""

    def __init__(self):
        self._samples = deque()

    def clear(self):
        self._samples.clear()

    def push(self, timestamp, features):
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("Live landmark timestamp must be finite")
        row = np.array(features, dtype=np.float32, copy=True)
        if row.shape != (FEATURE_SIZE,):
            raise ValueError(f"Expected {FEATURE_SIZE} live landmark features")
        if self._samples:
            gap = timestamp - self._samples[-1][0]
            if gap <= 0:
                raise ValueError("Live landmark timestamps must be strictly increasing")
            if gap > MAX_LIVE_SAMPLE_GAP:
                self.clear()

        self._samples.append((timestamp, row))
        oldest_needed = timestamp - _WINDOW_SPAN
        while len(self._samples) > 1 and self._samples[1][0] <= oldest_needed:
            self._samples.popleft()

    def clip(self):
        if not self._samples:
            return None
        newest = self._samples[-1][0]
        if newest - self._samples[0][0] + 1e-9 < _WINDOW_SPAN:
            return None

        grid = newest - _FRAME_OFFSETS
        timestamps, rows = zip(*self._samples)
        timestamps = np.asarray(timestamps)
        observed = np.stack(rows).reshape(-1, 2, SIDE_FEATURES)
        before = np.clip(np.searchsorted(timestamps, grid, side="right") - 1, 0, len(timestamps) - 1)
        after = np.minimum(before + 1, len(timestamps) - 1)
        interval = timestamps[after] - timestamps[before]
        fraction = np.divide(grid - timestamps[before], interval, out=np.zeros_like(grid), where=interval > 0)
        weight = np.clip(fraction, 0, 1).astype(np.float32)[:, None, None]
        earlier, later = observed[before], observed[after]

        # Interpolating between tracked and missing landmarks would invent a
        # shrinking hand. Keep each side's real features at the nearest sample.
        validity = HAND_VALID_INDICES[0]
        same_tracking = (earlier[..., validity] > 0.5) == (later[..., validity] > 0.5)
        nearest = np.where(weight > 0.5, later, earlier)
        interpolated = earlier * (1 - weight) + later * weight
        output = np.where(same_tracking[..., None], interpolated, nearest)
        return tuple(zip(grid, output.reshape(WINDOW_FRAMES, FEATURE_SIZE)))
