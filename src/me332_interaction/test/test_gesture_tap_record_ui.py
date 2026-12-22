import json
from types import SimpleNamespace

import pytest


def test_recording_publishes_unmodified_source_geometry_in_labeled_mp4(tmp_path):
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    from me332_interaction.gesture_tap_record_ui import Recording

    recording = Recording(cv2, tmp_path, 'alice', 'summon', 20.0)
    frame = np.full((48, 64, 3), (30, 80, 150), dtype=np.uint8)
    for index in range(16):
        recording.append(frame, index / 20)
    assert not list((tmp_path / 'alice').rglob('*.mp4'))

    sample = recording.save(0.8)
    path = tmp_path / sample['path']
    assert path.parent == tmp_path / 'alice' / 'summon'
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(20.0)
        assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 16
        ok, decoded = capture.read()
        assert ok
        assert decoded.shape == frame.shape
        assert decoded.mean(axis=(0, 1)) == pytest.approx([30, 80, 150], abs=5)
    finally:
        capture.release()


def test_short_recording_never_leaves_a_training_file(tmp_path):
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    from me332_interaction.gesture_tap_record_ui import Recording

    recording = Recording(cv2, tmp_path, 'alice', 'stand', 20.0)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    for index in range(5):
        recording.append(frame, index / 20)
    assert recording.save(0.25) is None
    assert not list(tmp_path.rglob('*.mp4'))


def test_session_manifest_distinguishes_window_close_and_finish(tmp_path):
    from me332_interaction.gesture_tap_record_ui import write_session

    samples = [{'label': 'dismiss', 'path': 'alice/dismiss/example.mp4'}]
    for status in ('aborted', 'finished'):
        path = tmp_path / status / 'session.json'
        write_session(path, tmp_path, 'alice', status, samples)
        session = json.loads(path.read_text())
        assert session['status'] == status
        assert session['counts'] == {'background': 0, 'summon': 0, 'dismiss': 1, 'stand': 0, 'crouch': 0}
        assert session['samples'] == samples
        assert list(path.parent.iterdir()) == [path]


def test_existing_session_is_rejected_before_camera_access(tmp_path, monkeypatch, capsys):
    cv2 = pytest.importorskip('cv2')
    from me332_interaction.gesture_tap_record_ui import main

    path = tmp_path / 'session.json'
    path.write_text('old session')
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *_args: pytest.fail('opened camera'))

    with pytest.raises(SystemExit) as caught:
        main(['--output', str(tmp_path), '--participant', 'alice', '--session-file', str(path)])

    assert caught.value.code == 2
    assert '--session-file' in capsys.readouterr().err
    assert path.read_text() == 'old session'


def test_manifest_publication_never_overwrites_an_existing_file(tmp_path):
    from me332_interaction.gesture_tap_record_ui import write_session

    path = tmp_path / 'session.json'
    path.write_text('old session')

    with pytest.raises(FileExistsError):
        write_session(path, tmp_path, 'alice', 'finished', [])

    assert path.read_text() == 'old session'
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('closed_by_user', [False, True])
def test_stop_saves_locked_label_and_only_finish_or_close_ends_session(tmp_path, monkeypatch, closed_by_user):
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    from me332_interaction import gesture_tap_record_ui as ui

    released, destroyed = [], []
    window = ui.RecorderWindow.__new__(ui.RecorderWindow)
    window.root = SimpleNamespace(destroy=lambda: destroyed.append(True))
    window.capture = SimpleNamespace(release=lambda: released.append(True))
    window.status = SimpleNamespace(configure=lambda **_options: None)
    window.cv2 = cv2
    window.args = SimpleNamespace(output=tmp_path, participant='alice', session_file=tmp_path / 'session.json')
    window.closed = False
    window.deadline = None
    window.recording = None
    window.started = 0.0
    window.samples = []
    window.counts = dict.fromkeys(ui.LABELS, 0)
    window.update_controls = lambda: None
    monkeypatch.setattr(ui, 'monotonic', lambda: 0.8)

    def record_selected_label():
        window.recording = ui.Recording(cv2, tmp_path, 'alice', window.label, 20.0)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        for index in range(16):
            window.recording.append(frame, index / 20)

    window.select('stand')
    record_selected_label()
    window.select('dismiss')
    window.stop()
    assert len(list(tmp_path.glob('alice/stand/*.mp4'))) == 1
    assert window.counts['stand'] == 1
    assert not window.args.session_file.exists()
    assert released == destroyed == []

    if closed_by_user:
        window.select('dismiss')
        record_selected_label()
        window.close()
    else:
        window.finish()
    session = json.loads(window.args.session_file.read_text())
    assert session['status'] == ('aborted' if closed_by_user else 'finished')
    assert session['counts']['stand'] == 1
    assert session['counts']['dismiss'] == 0
    assert not list(tmp_path.glob('alice/dismiss/*.mp4'))
    assert not list(tmp_path.glob('.capture-*'))
    assert released == destroyed == [True]
