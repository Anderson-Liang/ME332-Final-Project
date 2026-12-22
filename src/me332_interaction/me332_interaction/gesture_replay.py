"""Replay previously recorded right-hand clips through the live gesture pipeline."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
from types import SimpleNamespace
import urllib.error
import urllib.request


GESTURES = ('summon', 'dismiss', 'crouch', 'stand')


def find_clips(directory):
    clips = {}
    for gesture in GESTURES:
        matches = sorted(directory.glob(f'*/{gesture}/*.mp4'))
        if not matches:
            raise FileNotFoundError(f'No recording for {gesture} under {directory}')
        clips[gesture] = matches[0]
    return clips


def heldout_clips(report):
    """Select one real right-hand recording per gesture from the training split."""
    data = json.loads(report.read_text(encoding='utf-8'))
    if data.get('heldout_source') != 'new_right_hand':
        raise ValueError('Expected a real right-hand held-out split')
    clips = {}
    for item in data['heldout']['clips']:
        label = item['label']
        if label not in GESTURES or label in clips:
            continue
        video = Path(item['video']).resolve()
        if not video.is_file() or video.suffix.lower() != '.mp4' or video.parent.name != label:
            raise ValueError(f'Invalid held-out recording for {label}: {video}')
        clips[label] = video
    if set(clips) != set(GESTURES):
        raise ValueError('Each gesture requires a held-out recording')
    return {gesture: clips[gesture] for gesture in GESTURES}


def wait_simulator(port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/state', timeout=2) as response:
                state = json.load(response)
            if (state.get('phase') == 'idle' and state.get('busy') is False
                    and state.get('pose') and state.get('gait') == 'idle'):
                return
        except (OSError, ValueError):
            pass
        time.sleep(.25)
    raise TimeoutError('Timed out waiting for the unified simulator to become ready')


def wait_feedback(feedback, timeout, pump=None):
    deadline = time.monotonic() + timeout
    while not feedback.ready():
        if time.monotonic() >= deadline:
            raise TimeoutError(f'Gesture controller did not become ready: {feedback.state}, {feedback.pending}')
        if pump is not None:
            pump()
        time.sleep(.02)


def open_preview(cv2, stack):
    """Keep the original frames and predictions beside the Gazebo view."""
    from .gesture_areslstm_preview import REPLAY_TITLE

    cv2.namedWindow(REPLAY_TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    stack.callback(cv2.destroyAllWindows)
    cv2.resizeWindow(REPLAY_TITLE, 544, 375)
    cv2.moveWindow(REPLAY_TITLE, 804, 64)

    def pump():
        if cv2.waitKey(1) & 0xff in (ord('q'), ord('Q'), 27):
            raise RuntimeError('Gesture replay preview closed')
    return pump


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('directory', type=Path, nargs='?')
    source.add_argument('--heldout-report', type=Path)
    parser.add_argument('--trace-dir', type=Path, help='New directory for prediction JSONL files')
    parser.add_argument('--preview', action='store_true', help='Display paced recordings and live predictions')
    parser.add_argument('--port', type=int, default=18765)
    parser.add_argument('--timeout', type=float, default=180.)
    options = parser.parse_args(argv)
    if options.timeout <= 0 or not 1 <= options.port <= 65535:
        parser.error('timeout must be positive and port must be between 1 and 65535')
    clips = (heldout_clips(options.heldout_report) if options.heldout_report else
             find_clips(options.directory))
    if options.trace_dir:
        options.trace_dir.mkdir(parents=True, exist_ok=False)
    import cv2
    import torch
    from . import gesture_areslstm_preview as preview
    from .gesture_areslstm import LandmarkExtractor
    from .gesture_areslstm_right import load_right_checkpoint
    from .gesture import command_publisher
    from .gesture_ros_feedback import MotionFeedback

    cv2.setNumThreads(1)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_right_checkpoint(Path('models/gesture_areslstm_right.pt'))
    settings = SimpleNamespace(gesture_hand='right', headless=not options.preview, replay=True, confidence=.7,
                               release_confidence=.45, confirm_count=2, release_count=2,
                               cooldown=.6, ready=None)
    wait_simulator(options.port, options.timeout)
    with ExitStack() as stack:
        feedback = MotionFeedback()
        publish = command_publisher(stack, node_name='me332_osmo_gesture_frontend',
                                    subscriber_node='me332_gesture_motion', motion_feedback=feedback,
                                    connection_timeout=options.timeout)
        wait_feedback(feedback, options.timeout)
        pump = open_preview(cv2, stack) if options.preview else None
        for gesture, clip in clips.items():
            sent = []

            def send(command):
                if command != gesture or sent:
                    raise ValueError(f'Unexpected recognition while replaying {gesture}: {command}')
                publish(command)
                sent.append(command)

            with LandmarkExtractor(Path('models/hand_landmarker.task'),
                                   Path('models/pose_landmarker_lite.task')) as extractor:
                capture = cv2.VideoCapture(str(clip))
                if not capture.isOpened():
                    capture.release()
                    raise RuntimeError(f'Cannot open video {clip}')
                try:
                    trace = stack.enter_context((options.trace_dir / f'{gesture}.jsonl').open(
                        'x', encoding='utf-8')) if options.trace_dir else None
                    frames = preview._video_frames(capture, cv2, paced=options.preview)
                    preview._preview(cv2, frames, extractor, model, settings, trace,
                                     capture.get(cv2.CAP_PROP_FPS), publish=send, live=True,
                                     motion_feedback=feedback)
                finally:
                    capture.release()
            if sent != [gesture]:
                raise RuntimeError(f'No successful ROS dispatch for {gesture} from {clip}')
            wait_feedback(feedback, options.timeout, pump=pump)
            if feedback.state != 'succeeded':
                raise RuntimeError(f'{gesture} ended in {feedback.state}')
            print(f'GESTURE_REPLAY gesture={gesture} state=succeeded clip={clip}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
