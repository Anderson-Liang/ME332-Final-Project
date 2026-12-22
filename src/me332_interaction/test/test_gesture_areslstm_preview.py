from io import StringIO
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from me332_interaction import gesture_areslstm_preview as preview
from me332_interaction.gesture_areslstm import FEATURE_SIZE, HAND_VALID_INDICES, Observation
from me332_interaction.gesture_areslstm_preview import EventGate, _tracked_hands, main
from me332_interaction.gesture_ros_feedback import MotionFeedback


def test_left_mode_cannot_latch_while_only_right_hand_is_tracked():
    left, right = np.ones((21, 2)), np.zeros((21, 2))
    features = np.zeros(FEATURE_SIZE, dtype=np.float32)
    features[HAND_VALID_INDICES[1]] = 1
    right_only = Observation(features.copy(), (right,), None)
    features[HAND_VALID_INDICES[0]] = 1
    both = Observation(features, (left, right), None)
    gate = EventGate(0.7, 0.45, 2, 2, 0.6)

    assert not _tracked_hands(right_only, "left")
    assert _tracked_hands(both, "left")[0] is left
    assert _tracked_hands(both, "right")[0] is right
    assert len(_tracked_hands(both, None)) == 2
    for timestamp, observation in ((0.0, right_only), (0.2, right_only), (0.4, both)):
        assert gate.update(timestamp, "summon", 0.9, bool(_tracked_hands(observation, "left"))) is None
    assert gate.update(0.6, "summon", 0.9, bool(_tracked_hands(both, "left"))) == "summon"


def test_cli_rejects_selecting_both_single_hand_modes():
    with pytest.raises(SystemExit) as error:
        main(["--checkpoint", "unused.pt", "--left-hand", "--right-hand"])
    assert error.value.code == 2


@pytest.mark.parametrize("args", [
    ["--allow-missing-camera", "--headless"],
    ["--allow-missing-camera", "--video", "clip.mp4"],
])
def test_missing_camera_fallback_requires_a_live_preview(args):
    with pytest.raises(SystemExit) as error:
        main([*args, "--choose-hand", "--checkpoint", str(__file__)])
    assert error.value.code == 2


def test_missing_camera_feedback_keeps_a_black_window_until_closed(monkeypatch):
    shown = []

    def show(cv2, image, observation, verdict, gate, last_command, **kwargs):
        assert image.shape == (720, 1280, 3)
        assert not np.any(image)
        assert observation is None and verdict is None and last_command is None
        assert kwargs["source_message"] == "未检测到摄像头"
        shown.append(True)
        return len(shown) < 3

    monkeypatch.setattr(preview, "_show", show)
    preview._show_missing_camera(None, None, None, "未检测到摄像头")
    assert len(shown) == 3


def test_a_different_sustained_gesture_can_follow_a_latched_gesture():
    gate = EventGate(0.7, 0.45, 2, 2, 0.6)
    observations = [
        (0.0, "crouch"), (0.2, "crouch"),
        (0.3, "summon"), (0.5, "summon"), (0.7, "summon"),
        (0.9, "stand"), (1.1, "summon"), (1.3, "summon"), (1.5, "summon"),
        (1.7, "summon"), (1.9, "summon"), (2.1, "summon"),
    ]
    emitted = [(timestamp, command) for timestamp, label in observations
               if (command := gate.update(timestamp, label, 0.95, True, allow_switch=True))]
    assert emitted == [(0.2, "crouch"), (1.5, "summon")]


def test_stationary_predictions_cannot_override_a_latched_gesture():
    gate = EventGate(0.7, 0.45, 2, 2, 0.6)
    assert gate.update(0.0, "crouch", 0.95, True) is None
    assert gate.update(0.2, "crouch", 0.95, True) == "crouch"
    assert all(gate.update(timestamp, "summon", 0.999, True) is None
               for timestamp in (0.9, 1.1, 1.3, 2.0))


def test_stale_or_unrelated_completion_cannot_clear_the_in_flight_request():
    feedback = MotionFeedback()
    feedback.started("summon")

    def report(gesture, source_timestamp):
        feedback.receive(SimpleNamespace(data=json.dumps({"gesture": gesture, "state": "succeeded"})),
                         {"source_timestamp": source_timestamp})

    report("summon", feedback.sent_at_ns - 1)
    report("dismiss", feedback.sent_at_ns + 1)
    assert feedback.pending == "summon"
    report("summon", feedback.sent_at_ns + 2)
    assert feedback.pending is None and feedback.state == "succeeded"


@pytest.mark.parametrize("first_acknowledged", [True, False])
def test_switching_hands_flushes_window_and_releases_previous_command(monkeypatch, first_acknowledged):
    controls = SimpleNamespace(selected=None)
    options = SimpleNamespace(confidence=0.7, release_confidence=0.45, confirm_count=2,
                              release_count=2, cooldown=10.0, headless=True, gesture_hand=None,
                              ready=None)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    landmarks = np.zeros((21, 2))
    features = np.zeros(FEATURE_SIZE, dtype=np.float32)
    features[list(HAND_VALID_INDICES)] = 1
    observation = Observation(features, (landmarks, landmarks), None)
    extractor = SimpleNamespace(extract=lambda image, timestamp: observation)

    def frames():
        for frame_number in range(54):
            if frame_number == 4:
                controls.selected = "left"
            if frame_number == 29:
                controls.selected = "right"
            yield preview.Frame(frame_number, image, frame_number / 15, "")

    def predict(model, window, hand):
        return {"prediction": "summon", "score": 0.9, "scores": {"summon": 0.9}}

    monkeypatch.setattr(preview, "_predict", predict)
    trace = StringIO()
    published = []

    def publish(command):
        published.append(command)
        if len(published) == 1 and not first_acknowledged:
            raise RuntimeError("No delivery acknowledgement")

    preview._preview(None, frames(), extractor, None, options, trace, 15, controls=controls,
                     publish=publish)
    records = [json.loads(line) for line in trace.getvalue().splitlines()]
    assert [row["gesture_hand"] for row in records if row["command"]] == ["left", "right"]
    assert published == [row["command"] for row in records if row["command"]]
    first_delivery = "acknowledged" if first_acknowledged else "unconfirmed"
    assert [row["ros_delivery"] for row in records if row["command"]] == [first_delivery, "acknowledged"]
    assert all(row["ros_delivery"] is None for row in records if not row["command"])
    first_left = next(row for row in records if row["gesture_hand"] == "left")
    first_right = next(row for row in records if row["gesture_hand"] == "right")
    assert first_left["window_start_seconds"] == pytest.approx(4 / 15, abs=1e-6)
    assert first_right["window_start_seconds"] == pytest.approx(29 / 15, abs=1e-6)
    assert first_right["active_command"] is None


def test_slow_live_landmarks_still_produce_a_fixed_duration_gesture(monkeypatch):
    options = SimpleNamespace(confidence=0.7, release_confidence=0.45, confirm_count=2,
                              release_count=2, cooldown=0.6, headless=True, gesture_hand="right",
                              ready=None)
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    features = np.zeros(FEATURE_SIZE, dtype=np.float32)
    features[HAND_VALID_INDICES[1]] = 1
    observation = Observation(features, (np.zeros((21, 2)),), None)
    extractor = SimpleNamespace(extract=lambda image, timestamp: observation)
    frames = (preview.Frame(i, image, i * 0.3, "") for i in range(12))
    monkeypatch.setattr(preview, "_predict", lambda *_: {
        "prediction": "summon", "score": 0.9, "scores": {"summon": 0.9},
    })
    trace = StringIO()
    published = []
    preview._preview(None, frames, extractor, None, options, trace, 30, publish=published.append,
                     live=True)
    records = [json.loads(line) for line in trace.getvalue().splitlines()]
    assert published == []  # A stationary hand must not drive live motion.
    assert records[0]["capture_seconds"] == pytest.approx(1.5)
    assert all(row["capture_seconds"] - row["window_start_seconds"] == pytest.approx(19 / 15, abs=1e-6)
               for row in records)


def test_preview_distinguishes_prediction_from_command_and_go2_outcome():
    feedback = MotionFeedback()
    feedback.state = 'waiting_for_base'
    assert preview._go2_status(feedback) == '等待底盘就绪'
    feedback.state = 'idle'
    assert preview._go2_status(feedback) == '已就绪'
    feedback.started('summon')
    assert preview._go2_status(feedback) == '等待回执'
    for state, label in [('walking', '行走中'), ('succeeded', '动作完成')]:
        feedback.receive(SimpleNamespace(data=json.dumps({'gesture': 'summon', 'state': state})), {})
        assert preview._go2_status(feedback) == label


def test_go2_busy_blocks_new_commands_but_still_observes_release(monkeypatch):
    options = SimpleNamespace(confidence=0.7, release_confidence=0.45, confirm_count=2,
                              release_count=2, cooldown=0.6, headless=True, gesture_hand='right',
                              ready=None)
    features = np.zeros(FEATURE_SIZE, dtype=np.float32)
    features[HAND_VALID_INDICES[1]] = 1
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    feedback = SimpleNamespace(ready=lambda: not 23 <= current < 40)
    sent = []

    def frames():
        nonlocal current
        for current in range(55):
            yield preview.Frame(current, image, current / 15, '')

    def extract(image, timestamp):
        return Observation(features, (np.full((21, 2), current % 2),), None)

    def predict(*args):
        label = 'background' if 24 <= current < 30 else 'summon'
        return {'prediction': label, 'score': 0.99, 'scores': {label: 0.99}}

    current = 0
    monkeypatch.setattr(preview, '_predict', predict)
    preview._preview(None, frames(), SimpleNamespace(extract=extract), None, options, None, 15,
                     publish=lambda cmd: sent.append((cmd, current)), motion_feedback=feedback)
    assert [cmd for cmd, _ in sent] == ['summon', 'summon']
    assert sent[0][1] < 23 and sent[1][1] > 40


@pytest.mark.parametrize('interrupt', ['lost', 'still', 'background', 'switch', 'reverse',
                                       'uncertain', 'stale', 'close', 'camera_error', 'gap'])
def test_live_refresh_during_motion_and_release_on_interruption(monkeypatch, interrupt):
    options = SimpleNamespace(confidence=.7, release_confidence=.45, confirm_count=2,
                              release_count=2, cooldown=.6, headless=True, gesture_hand='right', ready=None)
    controls = SimpleNamespace(selected='right')
    published = []
    current = 0
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    feedback = SimpleNamespace(ready=lambda: not published or published[-1][0] == 'release')

    def frames():
        nonlocal current
        for current in range(42):
            if current == 28:
                if interrupt == 'switch':
                    controls.selected = 'left'
                if interrupt == 'camera_error':
                    raise preview.CameraUnavailable('disconnected')
                if interrupt == 'close':
                    return
            age = .7 if current >= 28 and interrupt == 'stale' else 0.
            gap = .39 if current >= 28 and interrupt == 'gap' else 0.
            yield preview.Frame(current, image, current / 15 + gap, '', preview.time.monotonic() - age)

    def extract(image, timestamp):
        features = np.zeros(FEATURE_SIZE, dtype=np.float32)
        if current >= 28 and interrupt == 'lost':
            return Observation(features, (), None)
        features[HAND_VALID_INDICES[1]] = 1
        x = 50 if current >= 28 and interrupt == 'still' else 50 + 10 * (current % 2)
        return Observation(features, (np.full((21, 2), x),), None)

    def predict(*args):
        label, score = 'summon', .95
        if current >= 28:
            if interrupt == 'background':
                label = 'background'
            if interrupt == 'reverse':
                label = 'dismiss'
            if interrupt == 'uncertain':
                score = .31
        return {'prediction': label, 'score': score, 'scores': {label: score}}

    monkeypatch.setattr(preview, '_predict', predict)
    try:
        preview._preview(None, frames(), SimpleNamespace(extract=extract), None, options, None, 15,
                         controls=controls, publish=lambda cmd: published.append((cmd, current)),
                         live=True, motion_feedback=feedback)
    except preview.CameraUnavailable:
        assert interrupt == 'camera_error'
    assert published[:4] == [('summon', i) for i in (21, 23, 25, 27)]
    releases = [i for cmd, i in published if cmd == 'release']
    assert releases
    if interrupt == 'still':
        assert 28 < releases[0] <= 33
    elif interrupt in ('lost', 'switch', 'close', 'camera_error', 'stale', 'gap'):
        assert releases[0] == 28
    else:
        assert releases[0] == 29
    if interrupt == 'reverse':
        assert any(cmd == 'dismiss' and i > releases[0] for cmd, i in published)
        assert published[-1][0] == 'release'
    else:
        assert published[-1] == ('release', releases[0])


def test_replay_with_live_resampling_still_sends_one_discrete_request(monkeypatch):
    options = SimpleNamespace(confidence=.7, release_confidence=.45, confirm_count=2, replay=True,
                              release_count=2, cooldown=.6, headless=True, gesture_hand='right', ready=None)
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    features = np.zeros(FEATURE_SIZE, dtype=np.float32)
    features[HAND_VALID_INDICES[1]] = 1
    frames = (preview.Frame(i, image, i / 15, '') for i in range(50))
    extractor = SimpleNamespace(extract=lambda img, ms: Observation(
        features, (np.full((21, 2), 20 if ms < 1300 else 50),), None))
    monkeypatch.setattr(preview, '_predict', lambda *_: {'prediction': 'stand', 'score': .99})
    sent = []
    preview._preview(None, frames, extractor, None, options, None, 15, publish=sent.append,
                     live=True, motion_feedback=SimpleNamespace(ready=lambda: not sent))
    assert sent == ['stand']
