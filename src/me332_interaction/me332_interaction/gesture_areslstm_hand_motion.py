"""Track observed motion in the hand selected for live gesture control."""

from collections import deque

import numpy as np

from .gesture_areslstm import HAND_VALID_INDICES, SIDE_FEATURES
from .gesture_areslstm_live_window import MAX_LIVE_SAMPLE_GAP


_TIP_INDICES = (8, 12, 16, 20)
_MOTION_LOOKBACK = 0.60
_EVIDENCE_LIFETIME = 0.80
_WRIST_DISPLACEMENT = 0.035
_TIP_DISPLACEMENT = 0.48


class HandMotionEvidence:
    """Detect wrist or finger movement from successive real observations."""

    def __init__(self, *, continuous=False):
        # A live wave can reverse after moving just a quarter palm length.
        # Use smaller excursions with much shorter retention than replay.
        self.wrist_displacement = .020 if continuous else _WRIST_DISPLACEMENT
        self.tip_displacement = .25 if continuous else _TIP_DISPLACEMENT
        self.lifetime = .30 if continuous else _EVIDENCE_LIFETIME
        self._samples = deque()
        self.clear()

    def clear(self):
        self._samples.clear()
        self._side = None
        self._evidence_at = None

    def observe(self, timestamp, observation, hand_side, frame_shape):
        if hand_side not in ("left", "right") or not np.isfinite(timestamp):
            self.clear()
            return
        side = 0 if hand_side == "left" else 1
        if not observation.hands or not observation.features[HAND_VALID_INDICES[side]] > 0.5:
            self.clear()
            return

        hand = observation.hands[0] if side == 0 else observation.hands[-1]
        height, width = frame_shape[:2]
        wrist = np.asarray(hand[0, :2]) / (width, height)
        begin = side * SIDE_FEATURES
        palm_relative = observation.features[begin:begin + 63].reshape(21, 3)
        tips = palm_relative[list(_TIP_INDICES), :2]
        if not np.isfinite(wrist).all() or not np.isfinite(tips).all():
            self.clear()
            return

        if self._side != side or (
            self._samples and not 0 < timestamp - self._samples[-1][0] <= MAX_LIVE_SAMPLE_GAP
        ):
            self.clear()
        self._side = side
        while self._samples and timestamp - self._samples[0][0] > _MOTION_LOOKBACK:
            self._samples.popleft()

        moving = any(
            np.linalg.norm(wrist - past_wrist) >= self.wrist_displacement
            or np.median(np.linalg.norm(tips - past_tips, axis=1)) >= self.tip_displacement
            for _, past_wrist, past_tips in self._samples
        )
        if moving:
            self._evidence_at = timestamp
            # Compare further movement with the new pose rather than letting
            # its distance from old samples refresh evidence while held.
            self._samples.clear()
        self._samples.append((timestamp, wrist, tips))

    def recent(self, timestamp):
        return (self._evidence_at is not None
                and 0 <= timestamp - self._evidence_at <= self.lifetime
                and 0 <= timestamp - self._samples[-1][0] <= MAX_LIVE_SAMPLE_GAP)
