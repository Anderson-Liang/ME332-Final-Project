from pathlib import Path
import subprocess
import sys

import pytest


def test_video_import_preserves_clip_and_uses_unique_paths(tmp_path):
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    source = tmp_path / 'source.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 8.0, (64, 48))
    assert writer.isOpened()
    for value in (30, 60, 90, 120, 150):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()

    command = [
        sys.executable, '-m', 'me332_interaction.gesture_tap_capture',
        '--video', str(source), '--output', str(tmp_path / 'training'),
        '--participant', 'alice-01', '--label', 'stand',
    ]
    samples = []
    for _ in range(2):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
        sample = Path(result.stdout.strip())
        assert sample.parent == tmp_path / 'training' / 'alice-01' / 'stand'
        assert sample.suffix == '.mp4'
        samples.append(sample)

    assert samples[0] != samples[1]
    assert set(samples[0].parent.iterdir()) == set(samples)
    for sample in samples:
        capture = cv2.VideoCapture(str(sample))
        assert capture.isOpened()
        assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(8.0)
        for expected in (30, 60, 90, 120, 150):
            ok, frame = capture.read()
            assert ok
            assert frame.shape == (48, 64, 3)
            assert frame.mean() == pytest.approx(expected, abs=5)
        assert not capture.read()[0]
        capture.release()


def test_capture_rejects_participant_path_traversal(tmp_path):
    output = tmp_path / 'training'
    result = subprocess.run([
        sys.executable, '-m', 'me332_interaction.gesture_tap_capture',
        '--video', str(tmp_path / 'missing.avi'), '--output', str(output),
        '--participant', '../escape', '--label', 'stand',
    ], capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert '--participant' in result.stderr
    assert not output.exists()


def test_empty_video_leaves_no_sample(tmp_path):
    cv2 = pytest.importorskip('cv2')
    source = tmp_path / 'empty.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 8.0, (64, 48))
    assert writer.isOpened()
    writer.release()

    output = tmp_path / 'training'
    result = subprocess.run([
        sys.executable, '-m', 'me332_interaction.gesture_tap_capture',
        '--video', str(source), '--output', str(output),
        '--participant', 'alice', '--label', 'background',
    ], capture_output=True, text=True, check=False)
    assert result.returncode == 1
    assert 'Could not capture' in result.stderr
    assert not list(output.rglob('*.mp4'))
    assert not list(output.rglob('.capture-*'))


@pytest.fixture
def simulated_camera(monkeypatch):
    cv2 = pytest.importorskip('cv2')
    np = pytest.importorskip('numpy')
    from me332_interaction import gesture_tap_capture

    class Camera:
        time = 0.0
        count = 0
        fail_on = None

        def isOpened(self):
            return True

        def get(self, prop):
            return 8.0 if prop == cv2.CAP_PROP_FPS else 0.0

        def grab(self):
            self.time += 0.25
            self.count += 1
            return True

        def read(self):
            self.grab()
            if self.count == self.fail_on:
                return False, None
            return True, np.full((48, 64, 3), 10 * self.count, dtype=np.uint8)

        def release(self):
            pass

    device = Camera()
    capture_video = cv2.VideoCapture
    monkeypatch.setattr(gesture_tap_capture, 'monotonic', lambda: device.time)
    monkeypatch.setattr(cv2, 'VideoCapture', lambda source: device if source == 0 else capture_video(source))
    return device


def test_camera_starts_after_countdown_and_preserves_clip_duration(tmp_path, simulated_camera, capsys):
    import cv2
    from me332_interaction import gesture_tap_capture

    result = gesture_tap_capture.main([
        '--camera', '0', '--output', str(tmp_path), '--participant', 'alice',
        '--label', 'summon', '--seconds', '1', '--countdown', '0.5',
    ])
    assert result == 0
    path = Path(capsys.readouterr().out.strip())
    assert path.parent == tmp_path / 'alice' / 'summon'
    assert simulated_camera.time == pytest.approx(1.5)

    capture = cv2.VideoCapture(str(path))
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(8.0)
    assert capture.get(cv2.CAP_PROP_FRAME_COUNT) == 8
    assert capture.read()[1].mean() == pytest.approx(30, abs=4)
    capture.release()


def test_camera_discards_clip_when_read_fails_after_deadline(tmp_path, simulated_camera, capsys):
    from me332_interaction import gesture_tap_capture

    # The first three reads succeed. The final read starts at 0.75 s and
    # fails at 1.0 s, after the requested 0.9-second recording deadline.
    simulated_camera.fail_on = 4
    result = gesture_tap_capture.main([
        '--camera', '0', '--output', str(tmp_path), '--participant', 'alice',
        '--label', 'summon', '--seconds', '0.9', '--countdown', '0',
    ])
    assert result == 1
    assert 'Camera stopped while recording' in capsys.readouterr().err
    assert not list(tmp_path.rglob('*.mp4'))
    assert not list(tmp_path.rglob('.capture-*'))
