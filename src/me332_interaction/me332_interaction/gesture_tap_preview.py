"""Show the local Osmo feed and classification from a trained MobileNetV2-TAP checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gesture_tap_input import DEFAULT_CONFIDENCE, CommandGate, SlidingClip, predict
from .gesture_tap_record_ui import LABELS


TITLE = "ME332 - Osmo Live - MobileNetV2-TAP"
BACKGROUND = (37, 26, 20)
WHITE = (244, 242, 235)
MUTED = (190, 176, 154)
GREEN = (149, 226, 82)
AMBER = (100, 198, 255)


def log(message):
    print(message, flush=True)


def draw_text(image, text, origin, color, scale=0.56, thickness=1):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


@lru_cache(maxsize=1)
def _status_font():
    return ImageFont.truetype("NotoSansCJK-Regular.ttc", 18, index=2)


def _draw_status(image, text, origin, color):
    x, baseline = origin
    font = _status_font()
    ascent, descent = font.getmetrics()
    bar = image[baseline - ascent:baseline + descent]
    rgb = Image.fromarray(cv2.cvtColor(bar, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(rgb).text((x, ascent), text, anchor="ls", font=font, fill=color[::-1])
    bar[:] = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


def draw_preview(frame, verdict, threshold, last_command, events, now, crop_fraction, segments):
    height, width = frame.shape[:2]
    display_width = 960
    if width != display_width:
        method = cv2.INTER_AREA if width > display_width else cv2.INTER_LINEAR
        frame = cv2.resize(frame, (display_width, round(height * display_width / width)), interpolation=method)
    else:
        frame = frame.copy()
    half = round(min(frame.shape[:2]) * crop_fraction / 2)
    x, y = frame.shape[1] // 2, frame.shape[0] // 2
    cv2.rectangle(frame, (x - half, y - half), (x + half, y + half), MUTED, 1, cv2.LINE_AA)
    canvas = cv2.copyMakeBorder(frame, 76, 46, 0, 0, cv2.BORDER_CONSTANT, value=BACKGROUND)
    draw_text(canvas, f"Osmo Live  |  MobileNetV2-TAP  |  {segments} temporal segments",
              (18, 30), WHITE, 0.76, 2)
    score = "Sampling video for the first prediction"
    color = MUTED
    if verdict is not None:
        label, confidence = verdict["prediction"], verdict["confidence"]
        score = f"Prediction  {LABELS[label]}   |   Class score  {confidence:.1%}"
        color = GREEN if confidence >= threshold else AMBER
    _draw_status(canvas, f"{score}   |   Gate threshold  {threshold:.0%}", (18, 59), color)
    command = "Gated output  Waiting"
    color = MUTED
    if last_command is not None:
        label, timestamp = last_command
        command = f"Last gated output  {LABELS[label]}   |   Events  {events}"
        if now - timestamp <= 2.5:
            color = GREEN
    footer_y = canvas.shape[0] - 17
    _draw_status(canvas, command, (18, footer_y), color)
    draw_text(canvas, "Q / Esc to close", (display_width - 151, footer_y), MUTED, 0.5)
    return canvas


def window_is_open():
    try:
        return cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def live_preview(capture, infer, confidence, crop_fraction, trace, segments):
    clips = SlidingClip()
    gate = CommandGate(confidence)
    started = last_report = time.monotonic()
    frames = windows = events = 0
    pending = future = None
    verdict = last_command = None
    fps = capture.get(cv2.CAP_PROP_FPS)
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow(TITLE, 960, 662)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tap-preview") as worker:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Osmo stopped returning camera frames")
            frames += 1
            now = time.monotonic()
            newest = clips.push(now - started, frame)
            if newest is not None:
                pending = newest

            if future is not None and future.done():
                window, verdict = future.result()
                future = None
                windows += 1
                prediction, score = verdict["prediction"], verdict["confidence"]
                if windows == 1:
                    log(f"FIRST_PREDICTION prediction={prediction} score={score:.4f} "
                        f"clip_end={window.end_seconds:.2f}")
                command = gate.update(window.end_seconds, prediction, score)
                if trace is not None:
                    print(json.dumps({
                        "time": datetime.now().isoformat(timespec="milliseconds"),
                        "clip_end_seconds": round(window.end_seconds, 3),
                        "prediction": prediction, "score": score, "command": command,
                        "scores": verdict["scores"],
                    }), file=trace, flush=True)
                if command is not None:
                    events += 1
                    last_command = command, now
                    log(f"GESTURE command={command} score={score:.4f} "
                        f"clip_end={window.end_seconds:.2f}")

            if future is None and pending is not None:
                future = worker.submit(infer, pending)
                pending = None

            canvas = draw_preview(
                frame, verdict, confidence, last_command, events, now, crop_fraction, segments,
            )
            cv2.imshow(TITLE, canvas)
            key = cv2.waitKey(1) & 0xff
            if frames == 1:
                height, width = frame.shape[:2]
                log(f"READY source={width}x{height} fps={fps:g} threshold={confidence:g}")
            if now - last_report >= 5:
                status = "prediction=pending"
                if verdict is not None:
                    status = f"prediction={verdict['prediction']} score={verdict['confidence']:.4f}"
                log(f"LIVE frames={frames} windows={windows} gestures={events} {status}")
                last_report = now
            if key in (ord("q"), ord("Q"), 27) or not window_is_open():
                break


def run(options):
    import torch

    from .gesture_tap import (
        IMAGE_SIZE, RESIZE_SIZE, clip_tensor, load_checkpoint, resolve_device,
    )

    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = resolve_device("cpu")
    model = load_checkpoint(options.checkpoint, device)
    log(f"MODEL_LOADED architecture=mobilenet_v2_tap segments={model.temporal_segments} "
        f"device={device} checkpoint={options.checkpoint}")

    def infer(window):
        return window, predict(model, device, clip_tensor(window.frames))

    with ExitStack() as stack:
        trace = stack.enter_context(options.trace.open("x", encoding="utf-8")) if options.trace else None
        capture = cv2.VideoCapture(options.camera, cv2.CAP_V4L2)
        stack.callback(capture.release)
        stack.callback(cv2.destroyAllWindows)
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open the Osmo camera at index {options.camera}")
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        live_preview(
            capture, infer, options.confidence, IMAGE_SIZE / RESIZE_SIZE,
            trace, model.temporal_segments,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="V4L2 camera index (default 0)")
    parser.add_argument("--checkpoint", type=Path, required=True, help="trained RGB-NHG TAP checkpoint")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE,
                        help="minimum class score for gated output (default %(default)s)")
    parser.add_argument("--trace", type=Path, help="new JSONL file for scores and commands")
    options = parser.parse_args(argv)
    if options.camera < 0:
        parser.error("--camera requires a nonnegative index")
    if not options.checkpoint.is_file():
        parser.error(f"Checkpoint file not found: {options.checkpoint}")
    if not 0.0 < options.confidence <= 1.0:
        parser.error("--confidence must be greater than 0 and at most 1")
    try:
        run(options)
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"TAP preview: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
