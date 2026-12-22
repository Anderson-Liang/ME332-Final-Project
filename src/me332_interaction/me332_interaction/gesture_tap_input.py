"""Recognize gestures with a trained MobileNetV2-TAP checkpoint."""

import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
from threading import Condition, Event, Thread
import time

from .gesture_tap_config import CLASSES, CLIP_FRAMES, CLIP_SECONDS


DEFAULT_CONFIDENCE = 0.80
WINDOW_STRIDE_SAMPLES = 2
MAX_FRAME_GAP_SECONDS = 0.75
COMMANDS = frozenset(CLASSES) - {"background"}


class CommandGate:
    """Emit once per gesture after agreement, and rearm on sustained background."""

    def __init__(self, confidence=DEFAULT_CONFIDENCE):
        self.confidence = confidence
        self.previous_time = -math.inf
        self.candidate = None
        self.background_votes = 0
        self.latched = False
        self.cooldown_until = -math.inf

    def update(self, timestamp, prediction, confidence):
        if timestamp - self.previous_time >= CLIP_SECONDS:
            self.candidate = None
            self.background_votes = 0
        self.previous_time = timestamp
        confident = math.isfinite(confidence) and confidence >= self.confidence

        if self.latched:
            if confident and prediction == "background":
                self.background_votes += 1
                if self.background_votes == 2:
                    self.latched = False
            else:
                self.background_votes = 0
            return None

        if timestamp < self.cooldown_until or not confident or prediction not in COMMANDS:
            self.candidate = None
            return None
        if prediction != self.candidate:
            self.candidate = prediction
            return None

        self.candidate = None
        self.background_votes = 0
        self.latched = True
        self.cooldown_until = timestamp + 1.0
        return prediction


@dataclass(frozen=True)
class ClipWindow:
    frames: tuple
    begin_seconds: float
    end_seconds: float


class SlidingClip:
    """Sample a regular time grid from incoming frames using bounded history."""

    def __init__(self):
        self.samples = deque(maxlen=CLIP_FRAMES)
        self.interval = CLIP_SECONDS / (CLIP_FRAMES - 1)
        self.previous_time = -math.inf
        self.previous_frame = None
        self.begin_time = 0.0
        self.next_sample = 0
        self.last_window_sample = 0

    def push(self, timestamp, frame):
        if timestamp - self.previous_time > MAX_FRAME_GAP_SECONDS:
            self.samples.clear()
            self.previous_frame = None
            self.begin_time = timestamp
            self.next_sample = self.last_window_sample = 0

        sample_time = self.begin_time + self.next_sample * self.interval
        while sample_time <= timestamp + 1e-9:
            nearest = frame
            if self.previous_frame is not None and sample_time - self.previous_time < timestamp - sample_time:
                nearest = self.previous_frame
            self.samples.append(nearest)
            self.next_sample += 1
            sample_time = self.begin_time + self.next_sample * self.interval
        self.previous_time, self.previous_frame = timestamp, frame

        if len(self.samples) < CLIP_FRAMES or self.next_sample - self.last_window_sample < WINDOW_STRIDE_SAMPLES:
            return None
        self.last_window_sample = self.next_sample
        end_time = self.begin_time + (self.next_sample - 1) * self.interval
        return ClipWindow(tuple(self.samples), end_time - CLIP_SECONDS, end_time)


def read_windows(capture, clock):
    clips = SlidingClip()
    frames = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        frames += 1
        yield frames, clips.push(clock(frames), frame)


class CameraWindows:
    """Capture continuously and retain only the newest unread window."""

    def __init__(self, capture, source, clock):
        self.capture = capture
        self.source = source
        self.clock = clock
        self.frames = 0
        self.pending = None
        self.error = None
        self.finished = False
        self.ready = Condition()
        self.stopping = Event()
        self.worker = Thread(target=self._capture, name="tap-camera", daemon=True)

    def __enter__(self):
        try:
            self.worker.start()
        except RuntimeError:
            self.capture.release()
            raise
        return self

    def __exit__(self, *_):
        self.stopping.set()
        # Some camera backends block in read(). The worker owns release in that case.
        self.worker.join(timeout=1.0)

    def _capture(self):
        failure = None
        try:
            for frame, window in read_windows(self.capture, self.clock):
                if self.stopping.is_set():
                    return
                self.frames = frame
                if window is not None:
                    with self.ready:
                        self.pending = frame, window
                        self.ready.notify()
            if not self.stopping.is_set():
                failure = RuntimeError(f"Camera {self.source} stopped returning frames")
        except Exception as error:
            failure = RuntimeError(f"Camera {self.source} read failed: {error}")
        finally:
            with self.ready:
                self.error = failure
                self.pending = None
                self.finished = True
                self.ready.notify()
            self.capture.release()

    def __iter__(self):
        while True:
            with self.ready:
                self.ready.wait_for(lambda: self.pending is not None or self.finished)
                if self.error is not None:
                    raise self.error
                if self.pending is None:
                    return
                pending = self.pending
                self.pending = None
            yield pending

    def check_connected(self):
        with self.ready:
            if self.error is not None:
                raise self.error


def video_clock(capture, cv2):
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    timestamp = -math.inf

    def read_time(frame):
        nonlocal timestamp
        next_time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(next_time) or next_time < 0 or next_time <= timestamp:
            next_time = max((frame - 1) / fps, timestamp + 1 / fps)
        timestamp = next_time
        return timestamp

    return read_time


def predict(model, device, clip):
    import torch

    with torch.inference_mode():
        logits = model(clip.unsqueeze(0).to(device))
        probabilities = torch.softmax(logits, dim=1)[0].tolist()
    scores = dict(zip(CLASSES, probabilities, strict=True))
    if not all(math.isfinite(score) for score in scores.values()):
        raise RuntimeError("The TAP checkpoint returned nonfinite probabilities")
    prediction = max(scores, key=scores.__getitem__)
    return {"prediction": prediction, "confidence": scores[prediction], "scores": scores}


def result_writer(stack, path):
    results = stack.enter_context(path.open("x", encoding="utf-8")) if path else None

    def emit(record, *, stdout=True):
        line = json.dumps(record, allow_nan=False)
        if results is not None:
            print(line, file=results, flush=True)
        if stdout:
            print(line, flush=True)

    return emit


def run_stream(options, stack, infer):
    import cv2

    from .gesture_tap import clip_tensor

    camera = options.camera is not None
    source = options.camera if camera else str(options.video)
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open requested video source: {source}")
    if camera:
        try:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
        started = time.monotonic()
        camera_windows = stack.enter_context(CameraWindows(capture, source, lambda _: time.monotonic() - started))
        source_windows = camera_windows
    else:
        stack.callback(capture.release)
        source_windows = read_windows(capture, video_clock(capture, cv2))
    emit = result_writer(stack, options.results)
    publish = None
    if options.publish:
        from .gesture import command_publisher

        publish = command_publisher(stack)

    gate = CommandGate(options.confidence)
    frames = windows = events = published = 0
    completed = False
    try:
        for frames, window in source_windows:
            if window is None:
                continue
            verdict = infer(clip_tensor(window.frames))
            if camera:
                camera_windows.check_connected()
            windows += 1
            evidence = {
                "source_frame": frames,
                "begin_seconds": window.begin_seconds,
                "end_seconds": window.end_seconds,
            }
            if options.results:
                emit({"kind": "prediction", **evidence, **verdict}, stdout=False)
            command = gate.update(window.end_seconds, verdict["prediction"], verdict["confidence"])
            if command is not None:
                events += 1
                emit({"kind": "gesture", **evidence, "command": command, "confidence": verdict["confidence"]})
                if publish is not None:
                    publish(command)
                    published += 1
        if frames == 0:
            raise RuntimeError("The selected source yielded no video frames")
        completed = True
    finally:
        emit({
            "kind": "summary",
            "mode": "camera" if camera else "video",
            "frames": camera_windows.frames if camera else frames,
            "analyzed_windows": windows,
            "detected_gestures": events,
            "published_gestures": published,
            "confidence_threshold": options.confidence,
            "completed": completed,
        })


def run(options):
    if not options.checkpoint.is_file():
        raise ValueError(f"TAP checkpoint not found: {options.checkpoint}")
    source_file = options.clip or options.video
    if source_file is not None and not source_file.is_file():
        raise ValueError(f"Video file not found: {source_file}")

    import torch

    from .gesture_tap import load_checkpoint, read_clip, resolve_device

    device = resolve_device(options.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    model = load_checkpoint(options.checkpoint, device)

    def infer(clip):
        return predict(model, device, clip)

    with ExitStack() as stack:
        if options.clip is not None:
            verdict = infer(read_clip(options.clip))
            accepted = verdict["prediction"] in COMMANDS and verdict["confidence"] >= options.confidence
            emit = result_writer(stack, options.results)
            emit({
                "kind": "prediction",
                **verdict,
                "command": verdict["prediction"] if accepted else None,
            })
            emit({
                "kind": "summary",
                "mode": "clip",
                "analyzed_windows": 1,
                "detected_gestures": int(accepted),
                "published_gestures": 0,
                "confidence_threshold": options.confidence,
                "completed": True,
            })
        else:
            run_stream(options, stack, infer)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="OpenCV camera index for live recognition")
    source.add_argument("--video", type=Path, help="local video for continuous recognition")
    source.add_argument("--clip", type=Path, help="one segmented clip for offline classification")
    parser.add_argument("--checkpoint", type=Path, required=True, help="trained TAP checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--publish", action="store_true", help="send recognized commands to ROS 2")
    parser.add_argument("--results", type=Path, help="write predictions, gestures and summary to a new JSONL file")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE,
                        help="minimum probability for acceptance (default: %(default)s)")
    options = parser.parse_args(argv)
    if options.camera is not None and options.camera < 0:
        parser.error("--camera requires a nonnegative device index")
    if options.clip is not None and options.publish:
        parser.error("--clip is offline and cannot be combined with --publish")
    if not 0.0 < options.confidence <= 1.0:
        parser.error("--confidence must be greater than 0 and at most 1")
    try:
        run(options)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"TAP gesture front end: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
