"""Record or import one labeled RGB clip for MobileNetV2-TAP training."""

import argparse
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from .gesture_tap_config import CLASSES, CLIP_SECONDS


def _countdown(capture, seconds):
    end = monotonic() + seconds
    last_tick = None
    while (remaining := end - monotonic()) > 0:
        tick = math.ceil(remaining)
        if tick != last_tick:
            print(f'Recording in {tick}…', file=sys.stderr, flush=True)
            last_tick = tick
        if not capture.grab():
            raise RuntimeError('Camera stopped during the countdown')


def _camera_frames(capture, fps, seconds):
    start = monotonic()
    frame_count = max(1, round(fps * seconds))
    written = 0
    previous = None
    while monotonic() - start < seconds:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError('Camera stopped while recording')
        elapsed = monotonic() - start
        if elapsed >= seconds:
            break

        # Regular playback timestamps keep the measured recording duration even
        # when a camera delivers frames at a different rate than it advertises.
        due = min(frame_count, int(elapsed * fps) + 1)
        while written < due - 1:
            yield frame if previous is None else previous
            written += 1
        if written < due:
            yield frame
            written += 1
        previous = frame

    if previous is not None:
        for _ in range(written, frame_count):
            yield previous


def _video_frames(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def _write_mp4(cv2, path, fps, frames):
    first = next(frames, None)
    if first is None:
        raise RuntimeError('The source delivered no video frames')
    height, width, _ = first.shape
    if width % 2 or height % 2:
        raise RuntimeError(f'MP4 encoding would crop the source dimensions ({width}×{height})')

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    try:
        if not writer.isOpened():
            raise RuntimeError('OpenCV could not start the MP4 encoder')
        writer.write(first)
        count = 1
        for frame in frames:
            if frame.shape != first.shape:
                raise RuntimeError('The source frame dimensions changed during capture')
            writer.write(frame)
            count += 1
        return count
    finally:
        writer.release()


def _record_clip(cv2, source, path, seconds, countdown):
    camera = isinstance(source, int)
    capture = cv2.VideoCapture(source if camera else str(source))
    try:
        if not capture.isOpened():
            raise RuntimeError(f'Could not open {"camera" if camera else "video"} {source}')
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            if not camera:
                raise RuntimeError('The prerecorded video has no valid frame rate')
            fps = 30.0

        if camera:
            _countdown(capture, countdown)
            print('Recording now', file=sys.stderr, flush=True)
            frames = _camera_frames(capture, fps, seconds)
            expected_frames = max(1, round(fps * seconds))
        else:
            expected_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            frames = _video_frames(capture)
        count = _write_mp4(cv2, path, fps, frames)
        if count < expected_frames:
            raise RuntimeError('The source stopped before the clip was complete')
    finally:
        capture.release()

    encoded = cv2.VideoCapture(str(path))
    try:
        if not encoded.read()[0] or encoded.get(cv2.CAP_PROP_FRAME_COUNT) != count:
            raise RuntimeError('The generated MP4 is incomplete or unreadable')
    finally:
        encoded.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--camera', type=int, metavar='N', help='Camera index, typically 0')
    source.add_argument('--video', type=Path, metavar='FILE', help='Import a complete, already-cut video')
    parser.add_argument('--output', required=True, type=Path, metavar='DIR', help='Training clip root')
    parser.add_argument('--participant', required=True, metavar='ID', help='Participant ID for grouped splits')
    parser.add_argument('--label', required=True, choices=CLASSES, help='Gesture shown in the clip')
    parser.add_argument('--seconds', type=float, help=f'Camera recording duration (default {CLIP_SECONDS:g} s)')
    parser.add_argument('--countdown', type=float, help='Camera countdown before recording (default 3 s)')
    args = parser.parse_args(argv)

    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.participant):
        parser.error('--participant must start with a letter or digit and use only letters, digits, _ or -')
    if args.video is not None and (args.seconds is not None or args.countdown is not None):
        parser.error('--seconds and --countdown require --camera')
    if args.camera is not None and args.camera < 0:
        parser.error('--camera must be a nonnegative index')
    seconds = CLIP_SECONDS if args.seconds is None else args.seconds
    countdown = 3.0 if args.countdown is None else args.countdown
    if not math.isfinite(seconds) or seconds <= 0:
        parser.error('--seconds must be a positive number')
    if not math.isfinite(countdown) or countdown < 0:
        parser.error('--countdown must be a nonnegative number')

    try:
        import cv2
    except ImportError as exc:
        print(f'Could not capture: OpenCV is required ({exc})', file=sys.stderr)
        return 1

    try:
        if args.video is not None and not args.video.is_file():
            raise RuntimeError(f'Video file does not exist: {args.video}')
        directory = args.output / args.participant / args.label
        if not directory.resolve().is_relative_to(args.output.resolve()):
            raise RuntimeError('Participant and label directories must stay within the output directory')
        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.capture-', dir=args.output) as staging:
            staged = Path(staging) / 'clip.mp4'
            _record_clip(cv2, args.video if args.video is not None else args.camera, staged, seconds, countdown)
            directory.mkdir(parents=True, exist_ok=True)
            sample = directory / f'{uuid4().hex}.mp4'
            sample.hardlink_to(staged)
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        print(f'Could not capture: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('Capture interrupted', file=sys.stderr)
        return 130

    print(sample)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
