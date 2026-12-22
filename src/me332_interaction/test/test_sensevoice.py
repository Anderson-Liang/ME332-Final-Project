from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from me332_interaction.speech import main, transcribe_microphone


class TestSenseVoiceInput(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.model = directory / "model.int8.onnx"
        self.vad_model = directory / "silero_vad.onnx"
        self.audio = directory / "input.wav"
        for asset in (self.model, directory / "tokens.txt", self.vad_model):
            asset.touch()
        with wave.open(str(self.audio), "wb") as output:
            output.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            output.writeframes(struct.pack("<hh", -32768, 16384) * 300)
        self.args = ["--backend", "sensevoice", "--model", str(self.model), "--dry-run"]

    def test_dry_run_joins_vad_segments_including_speech_at_end(self):
        first = SimpleNamespace(samples=[0.25])
        last = SimpleNamespace(samples=[0.5])
        detector = Mock()
        detector.empty.side_effect = [False, True, True, False, True]
        detector.front = first
        detector.flush.side_effect = lambda: setattr(detector, "front", last)
        recognizer = Mock()
        streams = [Mock(), Mock()]
        streams[0].result.text = "请把红色方块拿起来，走过台阶到对面"
        streams[1].result.text = "再把它放到地上。"
        recognizer.create_stream.side_effect = streams
        sherpa = SimpleNamespace(
            OfflineRecognizer=SimpleNamespace(from_sense_voice=Mock(return_value=recognizer)),
            VadModelConfig=lambda: SimpleNamespace(silero_vad=SimpleNamespace()),
            VoiceActivityDetector=Mock(return_value=detector),
        )

        output = StringIO()
        with (
            patch.dict("sys.modules", {"sherpa_onnx": sherpa}),
            patch("me332_interaction.speech._publish_request") as publish,
            redirect_stdout(output),
            redirect_stderr(StringIO()),
        ):
            result = main(self.args + ["--audio", str(self.audio), "--vad-model", str(self.vad_model)])

        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue()), {
            "kind": "transport", "color": "red",
            "transcript": "请把红色方块拿起来，走过台阶到对面 再把它放到地上。",
        })
        publish.assert_not_called()
        samples, tail = [call.args[0] for call in detector.accept_waveform.call_args_list]
        self.assertEqual((len(samples), len(tail)), (512, 512))
        self.assertEqual(list(samples[:2]), [-1.0, 0.5])
        self.assertEqual(list(tail[86:90]), [-1.0, 0.5, 0.0, 0.0])
        streams[0].accept_waveform.assert_called_once_with(16_000, first.samples)
        streams[1].accept_waveform.assert_called_once_with(16_000, last.samples)

    def test_cli_loads_sensevoice_and_silero_by_default(self):
        output = StringIO()
        with (
            patch("me332_interaction.speech.transcribe_wav", return_value="取红块，过台阶，到对面放下。") as decode,
            redirect_stdout(output),
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(main(["--audio", str(self.audio), "--dry-run"]), 0)
        decode.assert_called_once_with(
            self.audio,
            Path("models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx"),
            vad_model=Path("models/silero_vad.onnx"),
        )
        self.assertEqual(json.loads(output.getvalue())["color"], "red")

    def test_microphone_closes_before_offline_decoding(self):
        stream = Mock()
        stream.read.side_effect = lambda frames: (b"\0\0" * frames, False)
        active = False

        @contextmanager
        def raw_input_stream(**_):
            nonlocal active
            active = True
            try:
                yield stream
            finally:
                active = False

        def decode(blocks):
            self.assertFalse(active)
            self.assertEqual([len(block) for block in blocks], [1024, 176])
            return "取红块，过台阶，到对面放下。"

        sounddevice = SimpleNamespace(RawInputStream=raw_input_stream, PortAudioError=OSError)
        with (
            patch.dict("sys.modules", {"sounddevice": sounddevice}),
            patch("me332_interaction.speech_sensevoice.make_transcriber", return_value=decode),
            redirect_stderr(StringIO()),
        ):
            self.assertEqual(
                transcribe_microphone(self.model, 600 / 16_000, vad_model=self.vad_model),
                "取红块，过台阶，到对面放下。",
            )
