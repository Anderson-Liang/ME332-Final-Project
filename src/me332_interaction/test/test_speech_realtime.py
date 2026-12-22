"""Exercise the raw PCM transcript contract used by the browser."""

import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

from me332_interaction.speech_sensevoice import SenseVoiceSession


def test_sensevoice_releases_completed_segment_and_flushes_short_pcm_tail(tmp_path, monkeypatch):
    model = tmp_path / "model.int8.onnx"
    vad_model = tmp_path / "silero_vad.onnx"
    for asset in (model, tmp_path / "tokens.txt", vad_model):
        asset.touch()

    detector = Mock()
    detector.empty.side_effect = [True, True, True, False, True, True, True, False, True]
    detector.front.samples = [0.25]
    detector.flush.side_effect = lambda: setattr(detector.front, "samples", [0.5])
    recognizer = Mock()
    first_stream = Mock()
    first_stream.result.text = "  拿起红色方块。  "
    last_stream = Mock()
    last_stream.result.text = "把它放下。"
    recognizer.create_stream.side_effect = [first_stream, last_stream]
    sherpa = SimpleNamespace(
        OfflineRecognizer=SimpleNamespace(from_sense_voice=lambda **_: recognizer),
        VadModelConfig=lambda: SimpleNamespace(silero_vad=SimpleNamespace()),
        VoiceActivityDetector=lambda *_args, **_kwargs: detector,
    )

    monkeypatch.setitem(sys.modules, "sherpa_onnx", sherpa)
    session = SenseVoiceSession(model, vad_model, 16_000)

    assert session.accept_pcm(struct.pack("<h", -32768) * 2048) == (["拿起红色方块。"], "")
    assert session.accept_pcm(struct.pack("<h", 16384) * 256) == ([], "")
    assert session.accept_pcm(struct.pack("<h", -8192) * 257) == ([], "")
    assert session.finish() == (["把它放下。"], "")

    windows = [call.args[0].tolist() for call in detector.accept_waveform.call_args_list]
    assert windows == (
        [[-1.0] * 512] * 4
        + [[0.5] * 256 + [-0.25] * 256, [-0.25] + [0.0] * 511]
    )
    first_stream.accept_waveform.assert_called_once_with(16_000, [0.25])
    last_stream.accept_waveform.assert_called_once_with(16_000, [0.5])
