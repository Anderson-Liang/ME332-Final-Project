"""Tests for recorded gesture replay coordination."""

from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from me332_interaction.gesture_replay import (
    GESTURES, find_clips, heldout_clips, wait_feedback, wait_simulator,
)


@pytest.mark.parametrize('initial_busy', [True, None, 0])
def test_replay_waits_for_reset_to_release_semantic_control(initial_busy):
    state = dict(phase='idle', gait='idle', pose={'z': .245})
    replies = [BytesIO(json.dumps(dict(state, busy=busy)).encode())
               for busy in (initial_busy, False)]
    with patch('urllib.request.urlopen', side_effect=replies) as request, \
         patch('me332_interaction.gesture_replay.time.sleep'):
        wait_simulator(18765, 1.)
    assert request.call_count == 2


def test_find_clips_requires_each_gesture_and_selects_sorted_recording(tmp_path):
    for gesture in GESTURES:
        directory = tmp_path / 'session' / gesture
        directory.mkdir(parents=True)
        (directory / 'b.mp4').touch()
        (directory / 'a.mp4').touch()
    clips = find_clips(tmp_path)
    assert list(clips) == list(GESTURES)
    assert all(clip.name == 'a.mp4' for clip in clips.values())
    clips['stand'].unlink()
    (tmp_path / 'session/stand/b.mp4').unlink()
    with pytest.raises(FileNotFoundError, match='stand'):
        find_clips(tmp_path)


def test_wait_feedback_rejects_timeout():
    feedback = SimpleNamespace(state='waiting_for_base', pending='stand', ready=lambda: False)
    with patch('me332_interaction.gesture_replay.time.monotonic', side_effect=[0, 2]), \
         patch('me332_interaction.gesture_replay.time.sleep'):
        with pytest.raises(TimeoutError, match='waiting_for_base'):
            wait_feedback(feedback, 1)


def test_gui_keeps_processing_display_events_until_robot_finishes():
    updates = []
    feedback = SimpleNamespace(ready=lambda: len(updates) == 3)
    with patch('me332_interaction.gesture_replay.time.sleep'):
        wait_feedback(feedback, 1, pump=lambda: updates.append(1))
    assert len(updates) == 3


def test_replay_preview_marks_the_source_and_does_not_open_a_live_camera():
    from contextlib import ExitStack
    from unittest.mock import Mock
    from me332_interaction.gesture_replay import open_preview
    from me332_interaction.gesture_areslstm_preview import REPLAY_TITLE
    cv2 = Mock(WINDOW_NORMAL=0, WINDOW_KEEPRATIO=0, WINDOW_GUI_NORMAL=16)
    cv2.waitKey.return_value = -1
    with ExitStack() as stack:
        pump = open_preview(cv2, stack)
        pump()
        cv2.namedWindow.assert_called_once_with(REPLAY_TITLE, 16)
        assert 'replay' in REPLAY_TITLE.lower() and 'live' not in REPLAY_TITLE.lower()
        cv2.VideoCapture.assert_not_called()
        cv2.waitKey.return_value = 27
        with pytest.raises(RuntimeError, match='closed'):
            pump()
    cv2.destroyAllWindows.assert_called_once()


def test_heldout_split_skips_training_examples_and_preserves_motion_order(tmp_path):
    rows = []
    for name in reversed(GESTURES):
        path = tmp_path / name / 'b.mp4'
        path.parent.mkdir()
        path.touch()
        (path.parent / 'a.mp4').touch()
        rows.append(dict(label=name, video=str(path)))
    report = tmp_path / 'training.json'
    data = dict(heldout_source='new_right_hand', heldout=dict(clips=rows))
    report.write_text(json.dumps(data))
    clips = heldout_clips(report)
    assert tuple(clips) == GESTURES
    assert all(clip.name == 'b.mp4' for clip in clips.values())
    rows.pop()
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='Each gesture'):
        heldout_clips(report)
    data['heldout_source'] = 'reflected_left_hand'
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='real right-hand'):
        heldout_clips(report)
