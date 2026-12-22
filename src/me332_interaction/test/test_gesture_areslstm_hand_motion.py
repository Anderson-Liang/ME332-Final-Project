from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from me332_interaction.gesture_areslstm import FEATURE_SIZE, HAND_VALID_INDICES, SIDE_FEATURES
from me332_interaction.gesture_areslstm_hand_motion import HandMotionEvidence


FRAME_SHAPE = (720, 1280, 3)


def observation(left_x=0.2, right_x=0.7, right_tip_x=0.0, right_valid=True):
    features = np.zeros(FEATURE_SIZE, dtype=np.float32)
    features[list(HAND_VALID_INDICES)] = (1, right_valid)
    right = features[SIDE_FEATURES:SIDE_FEATURES + 63].reshape(21, 3)
    right[[8, 12, 16, 20], 0] = right_tip_x
    wrists = (left_x, right_x) if right_valid else (left_x,)
    hands = tuple(np.array([[wrist * FRAME_SHAPE[1], 400]]) for wrist in wrists)
    return SimpleNamespace(features=features, hands=hands)


def test_stationary_selected_hand_ignores_other_hand_motion():
    evidence = HandMotionEvidence()
    for timestamp, left_x in ((0, 0.2), (0.2, 0.8), (0.4, 0.2)):
        evidence.observe(timestamp, observation(left_x=left_x), "right", FRAME_SHAPE)
    assert not evidence.recent(0.4)


def test_sustained_wrist_displacement_counts_but_a_held_pose_stops_refreshing():
    evidence = HandMotionEvidence()
    for timestamp, x in ((0, 0.7), (0.2, 0.72), (0.4, 0.74), (0.7, 0.74), (0.9, 0.74), (1.25, 0.74)):
        evidence.observe(timestamp, observation(right_x=x), "right", FRAME_SHAPE)
        assert evidence.recent(timestamp) == (0.4 <= timestamp <= 0.9)


def test_fingertip_displacement_and_missing_hand():
    evidence = HandMotionEvidence()
    evidence.observe(0, observation(), "right", FRAME_SHAPE)
    evidence.observe(0.3, observation(right_tip_x=0.6), "right", FRAME_SHAPE)
    assert evidence.recent(0.3)
    evidence.observe(0.4, observation(right_valid=False), "right", FRAME_SHAPE)
    assert not evidence.recent(0.4)
    evidence.observe(0.5, observation(), "right", FRAME_SHAPE)
    assert not evidence.recent(0.5)


def test_long_gaps_and_hand_switch_do_not_supply_displacement():
    evidence = HandMotionEvidence()
    evidence.observe(0, observation(), "right", FRAME_SHAPE)
    evidence.observe(0.55, observation(right_x=0.8), "right", FRAME_SHAPE)
    assert not evidence.recent(0.55)
    evidence.observe(0.65, observation(right_x=0.9), "right", FRAME_SHAPE)
    assert evidence.recent(0.65)
    evidence.observe(0.7, observation(left_x=0.6), "left", FRAME_SHAPE)
    assert not evidence.recent(0.7)


def test_small_repeated_finger_movements_keep_live_command_through_turnarounds():
    from me332_interaction.gesture_areslstm_preview import Frame, LiveGestureGate

    settings = SimpleNamespace(confidence=.7, release_confidence=.45, confirm_count=2)
    sent = []
    gate = LiveGestureGate(settings, sent.append)
    image = np.empty(FRAME_SHAPE, dtype=np.uint8)
    for tick in range(20):
        frame = Frame(tick, image, tick / 15, '')
        tip_x = .30 * ((min(tick, 12) // 4) % 2)
        gate.observe(frame, observation(right_tip_x=tip_x), 'right')
        if tick % 2 == 0:
            gate.update(frame, {'prediction': 'summon', 'score': .96}, ready=True)
    assert sent == ['summon'] * 6 + ['release']
