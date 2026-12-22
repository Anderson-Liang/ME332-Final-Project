"""Decode Silero VAD speech segments with an offline SenseVoice model."""

VAD_WINDOW_FRAMES = 512
_VAD_WINDOW_BYTES = VAD_WINDOW_FRAMES * 2


class SenseVoiceSession:
    """Decode each Silero speech segment once it becomes available."""

    def __init__(self, model, vad_model, sample_rate):
        tokens = model.with_name("tokens.txt")
        assets = (
            ("SenseVoice model", model),
            ("SenseVoice tokens", tokens),
            ("Silero VAD model", vad_model),
        )
        for label, path in assets:
            if not path.is_file():
                raise ValueError(f"{label} file does not exist at {path}")

        try:
            import numpy as np
            import sherpa_onnx
        except ImportError as error:
            raise RuntimeError("Install sherpa-onnx and NumPy for SenseVoice speech recognition") from error

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model), tokens=str(tokens), sample_rate=sample_rate,
            language="zh", use_itn=True, num_threads=2,
        )
        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.sample_rate = sample_rate
        vad_config.silero_vad.model = str(vad_model)
        vad_config.silero_vad.window_size = VAD_WINDOW_FRAMES
        vad_config.silero_vad.min_speech_duration = 0.25
        vad_config.silero_vad.min_silence_duration = 0.5
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=60)
        self._sample_rate = sample_rate
        self._numpy = np
        self._pending = b""

    def accept_pcm(self, block: bytes) -> tuple[list[str], str]:
        data = self._pending + block
        complete_bytes = len(data) // _VAD_WINDOW_BYTES * _VAD_WINDOW_BYTES
        self._pending = data[complete_bytes:]
        segments = []
        for offset in range(0, complete_bytes, _VAD_WINDOW_BYTES):
            segments.extend(self._accept_window(data[offset:offset + _VAD_WINDOW_BYTES]))
        return segments, ""

    def finish(self) -> tuple[list[str], str]:
        segments = []
        if self._pending:
            segments.extend(self._accept_window(self._pending.ljust(_VAD_WINDOW_BYTES, b"\0")))
            self._pending = b""
        self._vad.flush()
        segments.extend(self._decode_ready_segments())
        return segments, ""

    def _accept_window(self, window: bytes) -> list[str]:
        np = self._numpy
        samples = np.frombuffer(window, dtype="<i2").astype(np.float32) / 32768.0
        self._vad.accept_waveform(samples)
        return self._decode_ready_segments()

    def _decode_ready_segments(self) -> list[str]:
        segments = []
        while not self._vad.empty():
            stream = self._recognizer.create_stream()
            stream.accept_waveform(self._sample_rate, self._vad.front.samples)
            self._vad.pop()
            self._recognizer.decode_stream(stream)
            text = stream.result.text.strip()
            if text:
                segments.append(text)
        return segments


def make_transcriber(model, vad_model, sample_rate):
    """Load one decoder for a bounded PCM16 stream."""
    session = SenseVoiceSession(model, vad_model, sample_rate)

    def transcribe(blocks):
        segments = []
        for block in blocks:
            ready, _ = session.accept_pcm(block)
            segments.extend(ready)
        ready, _ = session.finish()
        segments.extend(ready)
        return " ".join(segments)

    return transcribe
