"""Display A-ResLSTM gesture recognition from Osmo or replay a recorded video."""

import argparse
from collections import deque
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
from itertools import count
import json
import math
from pathlib import Path
import sys
from threading import Condition, Event, Thread
import time

from .gesture_ros_feedback import HOLD_TIMEOUT_S, HOLD_TOPIC, MAX_INPUT_AGE_S, REQUEST_TOPIC
from .gesture_tap_config import CLASSES


TITLE = "ME332 - Osmo Live - A-ResLSTM"
REPLAY_TITLE = "ME332 - Recorded gesture replay - A-ResLSTM"
COMMANDS = frozenset(CLASSES) - {"background"}
SWITCH_CONFIDENCE_FLOOR = 0.95
HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),
    (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15),
    (15, 16), (17, 18), (18, 19), (19, 20),
)
POSE_EDGES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
FINGER_JOINTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


class EventGate:
    """Latch a confirmed gesture and require fresh evidence to change it."""

    def __init__(self, confidence, release_confidence, confirm_count, release_count, cooldown):
        self.confidence = confidence
        self.release_confidence = release_confidence
        self.confirm_count = confirm_count
        self.release_count = release_count
        self.cooldown = cooldown
        self.reset()

    def reset(self):
        self.active = None
        self.cooldown_until = -math.inf
        self.clear_evidence()

    def clear_evidence(self):
        self.candidate = None
        self.votes = self.release_votes = 0

    def update(self, timestamp, prediction, confidence, tracking_valid, *, allow_switch=False):
        if self.active is not None:
            released = not tracking_valid or (
                prediction == "background" and confidence >= self.release_confidence
            )
            if released:
                self.candidate = None
                self.votes = 0
                self.release_votes += 1
                if self.release_votes >= self.release_count:
                    self.active = None
                    self.clear_evidence()
                return None
            self.release_votes = 0
            if not allow_switch or prediction == self.active:
                self.clear_evidence()
                return None

        threshold = max(self.confidence, SWITCH_CONFIDENCE_FLOOR) if self.active else self.confidence
        if (not tracking_valid or prediction not in COMMANDS or not confidence >= threshold
                or timestamp < self.cooldown_until):
            self.clear_evidence()
            return None
        if prediction != self.candidate:
            self.candidate, self.votes = prediction, 0
        self.votes += 1
        confirmation = self.confirm_count + int(self.active is not None)
        if self.votes < confirmation:
            return None

        self.active = prediction
        self.cooldown_until = timestamp + self.cooldown
        self.clear_evidence()
        return prediction


class LiveGestureGate:
    """Require recent hand movement as well as the trailing model prediction."""

    def __init__(self, options, publish):
        from .gesture_areslstm_hand_motion import HandMotionEvidence

        self.confidence = options.confidence
        self.release_confidence = options.release_confidence
        self.confirm_count = options.confirm_count
        self.publish = publish
        self.motion = {side: HandMotionEvidence(continuous=True) for side in ("left", "right")}
        self.active = None
        self.reset()

    def release(self):
        self.candidate = None
        self.votes = 0
        if self.active is not None:
            self.active = None
            if self.publish is not None:
                self.publish("release")
            _log("GESTURE_RELEASE")

    def reset(self):
        self.release()
        self.moving = False
        for evidence in self.motion.values():
            evidence.clear()

    @staticmethod
    def stale(frame):
        return frame.received_at is not None and time.monotonic() - frame.received_at > MAX_INPUT_AGE_S

    def observe(self, frame, observation, gesture_hand):
        if self.stale(frame):
            self.reset()
            return
        self.moving = False
        for side, evidence in self.motion.items():
            if gesture_hand is None or gesture_hand == side:
                evidence.observe(frame.seconds, observation, side, frame.image.shape)
                self.moving |= evidence.recent(frame.seconds)
        if not self.moving:
            self.release()

    def update(self, frame, verdict, ready):
        label, score = verdict["prediction"], verdict["score"]
        if not self.moving or self.stale(frame) or label not in COMMANDS:
            self.release()
            return None
        if self.active is not None:
            if label == self.active and score >= self.release_confidence:
                if self.publish is not None:
                    self.publish(label)
                return None
            self.release()
        if not ready or score < self.confidence:
            self.release()
            return None
        if self.candidate != label:
            self.candidate, self.votes = label, 0
        self.votes += 1
        if self.votes < self.confirm_count:
            return None
        self.active = label
        if self.publish is not None:
            self.publish(label)
        return label


class FrameSampler:
    """Take the first source frame at or after each time-grid tick."""

    def __init__(self, rate_hz):
        self.rate_hz = rate_hz
        self.origin = None
        self.next_tick = 0

    def accept(self, timestamp):
        if self.origin is None:
            self.origin = timestamp
        tick = math.floor((timestamp - self.origin) * self.rate_hz + 1e-9)
        if tick < self.next_tick:
            return False
        self.next_tick = tick + 1
        return True


@dataclass(frozen=True)
class Frame:
    number: int
    image: object
    seconds: float
    wall_time: str
    received_at: float | None = None


class CameraUnavailable(RuntimeError):
    """Raised when a live camera stops supplying frames."""


def _wall_time():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _camera_frames(capture):
    """Keep draining the camera while inference consumes only the latest frame."""
    ready, stopping = Condition(), Event()
    pending = failure = None
    started = time.monotonic()

    def read():
        nonlocal pending, failure
        try:
            for number in count(1):
                if stopping.is_set():
                    return
                ok, image = capture.read()
                received = time.monotonic()
                if not ok:
                    raise CameraUnavailable("Osmo stopped returning camera frames")
                frame = Frame(number, image, received - started, _wall_time(), received)
                with ready:
                    pending = frame
                    ready.notify()
        except Exception as error:
            with ready:
                failure = error
                ready.notify()
        finally:
            capture.release()

    worker = Thread(target=read, name="areslstm-camera", daemon=True)
    try:
        worker.start()
    except RuntimeError:
        capture.release()
        raise
    try:
        while True:
            with ready:
                ready.wait_for(lambda: pending is not None or failure is not None)
                if failure is not None:
                    raise CameraUnavailable(f"Camera read failed: {failure}") from failure
                frame, pending = pending, None
            yield frame
    finally:
        stopping.set()
        worker.join(timeout=1.0)


def _video_frames(capture, cv2, paced):
    from .gesture_tap_input import video_clock

    timestamp = video_clock(capture, cv2)
    started = time.monotonic()
    for number in count(1):
        ok, image = capture.read()
        if not ok:
            return
        seconds = timestamp(number)
        if paced:
            time.sleep(max(0.0, started + seconds - time.monotonic()))
        yield Frame(number, image, seconds, _wall_time())


def _draw_landmarks(cv2, image, points, edges, color):
    height, width = image.shape[:2]
    pixels = {
        index: (round(float(x)), round(float(y))) for index, (x, y) in enumerate(points)
        if 0 <= x < width and 0 <= y < height
    }
    marks = {index for edge in edges for index in edge}
    for a, b in edges:
        if a in pixels and b in pixels:
            cv2.line(image, pixels[a], pixels[b], color, 2, cv2.LINE_AA)
    for index in marks.intersection(pixels):
        cv2.circle(image, pixels[index], 3, color, -1, cv2.LINE_AA)


def _tracked_hands(observation, gesture_hand):
    if observation is None:
        return ()
    if gesture_hand is None:
        return observation.hands

    from .gesture_areslstm import HAND_VALID_INDICES

    side = 0 if gesture_hand == "left" else 1
    if not observation.features[HAND_VALID_INDICES[side]]:
        return ()
    return observation.hands[:1] if side == 0 else observation.hands[-1:]


def _go2_status(feedback):
    if feedback.pending is not None and feedback.state in feedback.terminal_states:
        return '等待回执'
    return {
        'idle': '已就绪', 'succeeded': '动作完成', 'failed': '动作失败',
        'waiting_for_base': '等待底盘就绪', 'walking': '行走中',
        'adjusting_height': '调节高度', 'released': '已停止',
        'height_limit': '已到高度限位',
        'requesting_control': '申请控制权', 'releasing_control': '正在停止',
        'waiting_for_gait': '等待步态稳定',
        'requesting_posture': '调整姿态', 'verifying_posture': '确认姿态',
    }.get(feedback.state, '等待连接')


def _show(cv2, image, observation, verdict, gate, last_command, gesture_hand=None, controls=None,
          motion_feedback=None, replay=False, source_message=None):
    from .gesture_tap_preview import AMBER, BACKGROUND, GREEN, MUTED, WHITE, _draw_status, draw_text
    from .gesture_tap_record_ui import LABELS

    height, width = image.shape[:2]
    display_width = 960
    scale = display_width / width
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    frame = cv2.resize(image, (display_width, round(height * scale)), interpolation=method)
    hands = _tracked_hands(observation, gesture_hand)
    pose = observation.pose if observation is not None else None
    if pose is not None:
        _draw_landmarks(cv2, frame, pose * scale, POSE_EDGES, MUTED)
    for hand in hands:
        _draw_landmarks(cv2, frame, hand * scale, HAND_EDGES, GREEN)

    canvas = cv2.copyMakeBorder(frame, 76, 46, 0, 0, cv2.BORDER_CONSTANT, value=BACKGROUND)
    title = "ME332  |  Video replay  |  A-ResLSTM" if replay else "ME332  |  Osmo  |  A-ResLSTM"
    if gesture_hand is not None and controls is None:
        title += f"  |  {gesture_hand.title()} Hand"
    draw_text(canvas, title, (18, 30), WHITE, 0.76, 2)
    status, color = "Collecting landmark history", MUTED
    if source_message is not None:
        status, color = source_message, AMBER
    elif verdict is not None:
        label, score = verdict["prediction"], verdict["score"]
        status = f"Prediction  {LABELS[label]}   |   Class score  {score:.1%}"
        color = GREEN if score >= gate.confidence and hands else AMBER
    if controls is not None:
        controls.draw(canvas)
    waiting_for_hand = controls is not None and gesture_hand is None
    detail = (source_message if source_message is not None else
              "请选择左手控制或右手控制" if waiting_for_hand else f"{status}   |   Hands  {len(hands)}")
    _draw_status(canvas, detail, (18, 59), color)
    last_label = LABELS[last_command] if last_command is not None else "Waiting"
    active_label = LABELS[gate.active] if gate.active is not None else "Ready"
    footer_y = canvas.shape[0] - 17
    footer = "等待选择控制手" if waiting_for_hand else f"Last gated output  {last_label}   |   Gate  {active_label}"
    if isinstance(gate, LiveGestureGate) and not waiting_for_hand:
        footer = f"持续手势  {active_label}" if gate.active else "等待持续手势"
    footer_color = GREEN if gate.active else MUTED
    if motion_feedback is not None:
        footer += f"   |   Go2  {_go2_status(motion_feedback)}"
        if motion_feedback.state in ('failed', 'waiting_for_base'):
            footer_color = AMBER
    _draw_status(canvas, footer, (18, footer_y), footer_color)
    draw_text(canvas, "Q / Esc to close", (display_width - 151, footer_y), MUTED, 0.5)
    window = REPLAY_TITLE if replay else TITLE
    cv2.imshow(window, canvas)
    key = cv2.waitKey(1) & 0xff
    if controls is not None:
        controls.key(key)
    try:
        visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        visible = False
    return key not in (ord("q"), ord("Q"), 27) and visible


def _show_missing_camera(cv2, controls, motion_feedback, detail):
    """Keep the gesture window open with a black video area until the user closes it."""
    import numpy as np

    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    gate = EventGate(0.7, 0.45, 2, 2, 0.6)
    while _show(cv2, image, None, None, gate, None, controls=controls,
                motion_feedback=motion_feedback, source_message=detail):
        pass


def _predict(model, window, gesture_hand=None):
    import numpy as np
    import torch

    features = np.stack([item[1] for item in window], dtype=np.float32)
    if gesture_hand == "left":
        from .gesture_areslstm_right import mirror_left_as_right

        features = mirror_left_as_right(features)
    with torch.inference_mode():
        logits = model(torch.from_numpy(features).unsqueeze(0))
        probabilities = torch.softmax(logits, dim=1)[0].tolist()
    scores = dict(zip(CLASSES, probabilities, strict=True))
    if not all(math.isfinite(score) for score in scores.values()):
        raise RuntimeError("A-ResLSTM returned nonfinite probabilities")
    label = max(scores, key=scores.__getitem__)
    return {"prediction": label, "score": scores[label], "scores": scores}


def _log(message):
    print(message, flush=True)


def _write_json(file, record):
    print(json.dumps(record, allow_nan=False), file=file, flush=True)


def _motion_record(frame, observation, sample_index, timestamp_ms, tracking_ms):
    import numpy as np

    from .gesture_areslstm import HAND_VALID_INDICES, SIDE_FEATURES

    def rounded(value):
        return round(float(value), 5) if math.isfinite(value) else None

    height, width = frame.image.shape[:2]
    hands = iter(observation.hands)
    sides = {}
    rows = observation.features.reshape(2, SIDE_FEATURES)
    for index, (name, row) in enumerate(zip(("left", "right"), rows, strict=True)):
        valid = bool(observation.features[HAND_VALID_INDICES[index]] > 0.5)
        wrist = flexion = fingertips = None
        if valid:
            wrist_x, wrist_y = next(hands)[0]
            wrist = [rounded(wrist_x / width), rounded(wrist_y / height)]
            joints = row[:63].reshape(21, 3)[np.asarray(FINGER_JOINTS)]
            lengths = np.linalg.norm(np.diff(joints, axis=1), axis=2).sum(axis=1)
            spans = np.linalg.norm(joints[:, -1] - joints[:, 0], axis=1)
            flexion = {
                finger: rounded(1 - min(1, span / length)) if length > 0 else None
                for finger, span, length in zip(FINGER_NAMES, spans, lengths, strict=True)
            }
            fingertips = {finger: [rounded(axis) for axis in tip]
                          for finger, tip in zip(FINGER_NAMES, joints[:, -1], strict=True)}
        sides[name] = {
            "hand_valid": valid, "hand_wrist_norm_xy": wrist,
            "arm_wrist_xyz": [rounded(axis) for axis in row[63:66]],
            "arm_elbow_xyz": [rounded(axis) for axis in row[66:69]],
            "arm_visibility": rounded(row[69]), "palm_size_ratio": rounded(row[71]) if valid else None,
            "finger_flexion": flexion, "fingertips_palm_xyz": fingertips,
        }
    return {
        "kind": "motion_sample", "source_frame": frame.number, "sample_index": sample_index,
        "capture_time": frame.wall_time, "capture_seconds": round(frame.seconds, 6),
        "landmark_timestamp_ms": timestamp_ms, "tracking_ms": tracking_ms,
        "tracking_valid": bool(observation.hands), "pose_valid": observation.pose is not None,
        "sides": sides,
    }


def _preview(cv2, frames, extractor, model, options, trace, fps, motion_trace=None, controls=None,
             publish=None, live=False, motion_feedback=None):
    # Replay also uses live timestamp resampling, but retains one-shot dispatch.
    hold = LiveGestureGate(options, publish) if live and not getattr(options, 'replay', False) else None
    try:
        _process_frames(cv2, frames, extractor, model, options, trace, fps, motion_trace, controls,
                        publish, live, motion_feedback, hold)
    finally:
        if hold is not None:
            hold.release()


def _process_frames(cv2, frames, extractor, model, options, trace, fps, motion_trace, controls,
                    publish, live, motion_feedback, hold):
    from .gesture_areslstm import SAMPLE_HZ, WINDOW_FRAMES, WINDOW_STRIDE

    sampler = FrameSampler(SAMPLE_HZ)
    gate = hold or EventGate(options.confidence, options.release_confidence, options.confirm_count,
                             options.release_count, options.cooldown)
    window = deque(maxlen=WINDOW_FRAMES)
    live_window = None
    gap_limit = 4 / SAMPLE_HZ
    if live:
        from .gesture_areslstm_live_window import MAX_LIVE_SAMPLE_GAP, LiveLandmarkWindow

        live_window = LiveLandmarkWindow()
        gap_limit = HOLD_TIMEOUT_S if hold is not None else MAX_LIVE_SAMPLE_GAP
    last_report = time.monotonic()
    last_sample = last_prediction = -math.inf
    seen = sampled = predictions = events = source_frame = since_prediction = 0
    timestamp_ms = -1
    observation = verdict = last_command = None
    gesture_hand = options.gesture_hand
    hand_motion = None
    if motion_feedback is not None and hold is None:
        from .gesture_areslstm_hand_motion import HandMotionEvidence

        hand_motion = HandMotionEvidence()

    for frame in frames:
        seen += 1
        source_frame = frame.number
        if seen == 1:
            height, width = frame.image.shape[:2]
            _log(f"READY source={width}x{height} fps={fps:g} threshold={options.confidence:g}")
        if controls is not None and controls.selected != gesture_hand:
            gesture_hand = controls.selected
            gate.reset()
            window.clear()
            if live_window is not None:
                live_window.clear()
            if hand_motion is not None:
                hand_motion.clear()
            since_prediction = 0
            last_prediction = -math.inf
            observation = verdict = last_command = None
            _log(f"HAND_SELECTED hand={gesture_hand} capture_seconds={frame.seconds:.3f}")
        hand_ready = controls is None or gesture_hand is not None
        go2_ready = motion_feedback is None or motion_feedback.ready()
        if hand_ready and sampler.accept(frame.seconds):
            if frame.seconds - last_sample >= gap_limit:
                window.clear()
                if hold is not None:
                    hold.reset()
                    live_window.clear()
                    verdict = None
                else:
                    gate.clear_evidence()
            last_sample = frame.seconds
            sampled += 1
            since_prediction += 1
            timestamp_ms = max(timestamp_ms + 1, round(frame.seconds * 1000))
            started = time.monotonic()
            observation = extractor.extract(frame.image, timestamp_ms)
            tracking_ms = round((time.monotonic() - started) * 1000, 3)
            if hold is not None:
                hold.observe(frame, observation, gesture_hand)
            elif hand_motion is not None and go2_ready:
                hand_motion.observe(frame.seconds, observation, gesture_hand, frame.image.shape)
            prediction_window = None
            if live_window is not None:
                live_window.push(frame.seconds, observation.features)
                if frame.seconds - last_prediction >= WINDOW_STRIDE / SAMPLE_HZ - 1e-9:
                    prediction_window = live_window.clip()
            else:
                window.append((frame.seconds, observation.features))
                if len(window) == WINDOW_FRAMES and since_prediction >= WINDOW_STRIDE:
                    prediction_window = window
            motion_trace_ms = None
            if motion_trace is not None:
                trace_started = time.monotonic()
                _write_json(motion_trace, _motion_record(frame, observation, sampled, timestamp_ms, tracking_ms))
                motion_trace_ms = round((time.monotonic() - trace_started) * 1000, 3)
            if prediction_window is not None:
                inference_started = time.monotonic()
                verdict = _predict(model, prediction_window, gesture_hand)
                inference_finished = time.monotonic()
                since_prediction = 0
                last_prediction = frame.seconds
                predictions += 1
                valid = bool(_tracked_hands(observation, gesture_hand))
                fresh_motion = hand_motion is not None and hand_motion.recent(frame.seconds)
                command = None
                if hold is not None:
                    fresh_motion = hold.moving
                    command = hold.update(frame, verdict, go2_ready)
                elif go2_ready:
                    if (hand_motion is None or gesture_hand is None or fresh_motion or
                            verdict["prediction"] == "background" or not valid):
                        command = gate.update(frame.seconds, verdict["prediction"], verdict["score"], valid,
                                              allow_switch=fresh_motion)
                    else:
                        gate.clear_evidence()
                else:
                    # A release while Go2 is moving can re-arm the same gesture.
                    # Never collect votes for a new command until Go2 is ready.
                    if gate.active is not None:
                        gate.update(frame.seconds, verdict["prediction"], verdict["score"], valid)
                    else:
                        gate.clear_evidence()
                    hand_motion.clear()
                result_at = time.monotonic()
                result_time = _wall_time()
                ros_delivery = None
                if hold is not None:
                    if hold.active and publish is not None:
                        ros_delivery = "sent"
                elif command is not None and publish is not None:
                    try:
                        publish(command)
                    except RuntimeError as error:
                        ros_delivery = "unconfirmed"
                        _log(f"ROS_DELIVERY_UNCONFIRMED command={command} error={error}")
                    else:
                        ros_delivery = "acknowledged"
                        _log(f"ROS_COMMAND command={command} hand={gesture_hand} "
                             f"capture_seconds={frame.seconds:.3f}")
                record = {
                    "kind": "prediction", "source_frame": frame.number, "sample_index": sampled,
                    "capture_time": frame.wall_time, "result_time": result_time,
                    "capture_seconds": round(frame.seconds, 6),
                    "landmark_timestamp_ms": timestamp_ms,
                    "window_start_seconds": round(prediction_window[0][0], 6),
                    "clip_end_seconds": round(frame.seconds, 6),
                    "tracking_valid": valid, "hands": len(observation.hands),
                    "gesture_hand": gesture_hand,
                    "pose_valid": observation.pose is not None,
                    "tracking_ms": tracking_ms,
                    "motion_trace_ms": motion_trace_ms,
                    "inference_ms": round((inference_finished - inference_started) * 1000, 3),
                    "processing_ms": round((result_at - started) * 1000, 3),
                    "capture_to_result_ms": round((result_at - frame.received_at) * 1000, 3)
                    if frame.received_at is not None else None,
                    **verdict, "command": command, "active_command": gate.active,
                    "ros_delivery": ros_delivery,
                    "go2_ready": go2_ready if motion_feedback is not None else None,
                    "fresh_hand_motion": fresh_motion if hand_motion is not None or hold is not None else None,
                }
                if trace is not None:
                    _write_json(trace, record)
                if predictions == 1:
                    _log(f"FIRST_PREDICTION prediction={verdict['prediction']} "
                         f"score={verdict['score']:.4f} capture_seconds={frame.seconds:.3f}")
                    if options.ready is not None:
                        with options.ready.open("x", encoding="utf-8") as ready:
                            _write_json(ready, record)
                if command is not None:
                    events += 1
                    last_command = command
                    if hand_motion is not None:
                        hand_motion.clear()
                    _log(f"GESTURE command={command} score={verdict['score']:.4f} "
                         f"capture_seconds={frame.seconds:.3f}")

        # Keep the last landmarks between nearby camera frames at the preview's
        # display cadence, then hide the overlay if tracking stops updating.
        if not options.headless and not _show(
            cv2, frame.image, observation if frame.seconds - last_sample <= 1.5 / SAMPLE_HZ else None,
            verdict, gate, last_command, gesture_hand, controls, motion_feedback,
            replay=getattr(options, 'replay', False),
        ):
            if getattr(options, 'replay', False):
                raise RuntimeError('Gesture replay preview closed')
            break
        now = time.monotonic()
        if now - last_report >= 5.0:
            _log(f"LIVE frames={source_frame} samples={sampled} windows={predictions} gestures={events}")
            last_report = now

    if not seen:
        raise RuntimeError("The selected source yielded no video frames")
    _log(f"SUMMARY frames={source_frame} consumed={seen} samples={sampled} "
         f"windows={predictions} gestures={events}")


def run(options):
    import cv2
    import torch

    from .gesture_areslstm import LandmarkExtractor, load_checkpoint

    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if options.choose_hand or options.gesture_hand is not None:
        from .gesture_areslstm_right import load_right_checkpoint

        model = load_right_checkpoint(options.checkpoint)
    else:
        model = load_checkpoint(options.checkpoint)
    profile = "select-hand" if options.choose_hand else (
        f"{options.gesture_hand}-palm" if options.gesture_hand else "both-hands"
    )
    _log(f"MODEL_LOADED architecture=areslstm profile={profile} device=cpu checkpoint={options.checkpoint}")
    with ExitStack() as stack:
        publish = None
        motion_feedback = None
        if options.publish:
            from .gesture import command_publisher
            from .gesture_ros_feedback import MotionFeedback

            motion_feedback = MotionFeedback()
            continuous = options.video is None
            publish = command_publisher(stack, node_name="me332_osmo_gesture_frontend",
                                        subscriber_node="me332_gesture_motion", motion_feedback=motion_feedback,
                                        continuous=continuous)
            topic = HOLD_TOPIC if continuous else REQUEST_TOPIC
            _log(f"ROS_CONNECTED topic={topic} subscriber=me332_gesture_motion")
        extractor = stack.enter_context(LandmarkExtractor(options.hand_model, options.pose_model))
        trace = stack.enter_context(options.trace.open("x", encoding="utf-8")) if options.trace else None
        motion_trace = (stack.enter_context(options.motion_trace.open("x", encoding="utf-8"))
                        if options.motion_trace else None)
        controls = None
        if not options.headless:
            cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
            stack.callback(cv2.destroyAllWindows)
            cv2.resizeWindow(TITLE, 960, 662)
            if options.allow_missing_camera:
                try:
                    cv2.setWindowProperty(TITLE, cv2.WND_PROP_TOPMOST, 1)
                    cv2.moveWindow(TITLE, 804, 64)
                except cv2.error as error:
                    _log(f"PREVIEW_WINDOW_PLACEMENT_UNAVAILABLE error={error}")
            if options.choose_hand:
                from .gesture_areslstm_hand_controls import HandControls

                controls = HandControls(cv2)
                cv2.setMouseCallback(TITLE, controls.mouse)
        if options.video is not None:
            capture = cv2.VideoCapture(str(options.video))
            stack.callback(capture.release)
            frames = _video_frames(capture, cv2, paced=not options.headless)
        else:
            capture = cv2.VideoCapture(options.camera, cv2.CAP_V4L2)
        if not capture.isOpened():
            if options.video is None:
                capture.release()
                if options.allow_missing_camera and not options.headless:
                    detail = "未检测到摄像头，预览保持黑屏"
                    _log(f"CAMERA_UNAVAILABLE camera={options.camera}; showing black preview")
                    _show_missing_camera(cv2, controls, motion_feedback, detail)
                    return
            source = options.video if options.video is not None else f"camera {options.camera}"
            raise RuntimeError(f"Cannot open source {source}")
        if options.video is None:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            frames = stack.enter_context(closing(_camera_frames(capture)))
        try:
            _preview(cv2, frames, extractor, model, options, trace, capture.get(cv2.CAP_PROP_FPS),
                     motion_trace, controls, publish, live=options.video is None,
                     motion_feedback=motion_feedback)
        except CameraUnavailable as error:
            if options.video is None and options.allow_missing_camera and not options.headless:
                detail = "摄像头已断开，预览保持黑屏"
                _log(f"CAMERA_UNAVAILABLE camera={options.camera} error={error}; showing black preview")
                _show_missing_camera(cv2, controls, motion_feedback, detail)
            else:
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="Osmo V4L2 camera index")
    source.add_argument("--video", type=Path, help="replay a recorded video")
    parser.add_argument("--hand-model", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--pose-model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    parser.add_argument("--checkpoint", type=Path)
    hand = parser.add_mutually_exclusive_group()
    hand.add_argument("--right-hand", dest="gesture_hand", action="store_const", const="right",
                      help="recognize the right hand with the palm-profile checkpoint")
    hand.add_argument("--left-hand", dest="gesture_hand", action="store_const", const="left",
                      help="mirror the left hand into the same palm-profile checkpoint")
    hand.add_argument("--choose-hand", action="store_true", help="choose either hand in the preview window")
    parser.add_argument("--trace", type=Path, help="new JSONL file for predictions and timing")
    parser.add_argument("--motion-trace", type=Path, help="new JSONL file for sampled hand and arm motion")
    parser.add_argument("--ready", type=Path, help="new JSON file created after the first prediction")
    parser.add_argument("--publish", action="store_true",
                        help="publish continuous camera gestures or one-shot video requests")
    parser.add_argument("--headless", action="store_true", help="process without opening a display")
    parser.add_argument("--allow-missing-camera", action="store_true",
                        help="keep the GUI open with a black preview if the live camera is unavailable")
    parser.add_argument("--confidence", type=float, default=0.70)
    parser.add_argument("--release-confidence", type=float, default=0.45)
    parser.add_argument("--confirm-count", type=int, default=2)
    parser.add_argument("--release-count", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=0.60)
    options = parser.parse_args(argv)
    if options.choose_hand and options.headless:
        parser.error("--choose-hand requires a preview window")
    if options.allow_missing_camera and (options.headless or options.video is not None):
        parser.error("--allow-missing-camera requires a live camera preview window")
    if options.checkpoint is None:
        if not options.choose_hand:
            parser.error("--checkpoint is required")
        options.checkpoint = Path("models/gesture_areslstm_right.pt")
    if options.camera < 0:
        parser.error("--camera requires a nonnegative index")
    for path in (options.hand_model, options.pose_model, options.checkpoint, options.video):
        if path is not None and not path.is_file():
            parser.error(f"File not found: {path}")
    if not 0.0 < options.confidence <= 1.0 or not 0.0 < options.release_confidence <= 1.0:
        parser.error("Confidence thresholds must be greater than 0 and at most 1")
    if min(options.confirm_count, options.release_count) < 1:
        parser.error("Confirmation and release counts must be positive")
    if not math.isfinite(options.cooldown) or options.cooldown < 0:
        parser.error("Cooldown must be finite and nonnegative")
    paths = [path.resolve() for path in (options.trace, options.motion_trace, options.ready) if path is not None]
    if len(set(paths)) != len(paths) or any(path.exists() for path in paths):
        parser.error("Prediction, motion and readiness outputs must be new, separate files")
    try:
        run(options)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"A-ResLSTM preview: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
