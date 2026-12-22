#!/usr/bin/env python3
"""Serve local microphone transcription and semantic preview."""

import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from secrets import token_hex
from subprocess import Popen, TimeoutExpired
from time import monotonic, sleep
from urllib.request import Request, urlopen

from me332_interaction.speech_http import SpeechHandler, SpeechServer as BaseSpeechServer


PROJECT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).with_suffix("")
SAMPLE = PROJECT / "evidence/interactions/synthetic-windows-huihui-mandarin-red.wav"
STATIC_FILES = {
    "/": (ASSETS / "index.html", "text/html; charset=utf-8"),
    "/app.js": (ASSETS / "app.js", "text/javascript; charset=utf-8"),
    "/pcm-worklet.js": (ASSETS / "pcm-worklet.js", "text/javascript; charset=utf-8"),
    "/styles.css": (ASSETS / "styles.css", "text/css; charset=utf-8"),
    "/sample.wav": (SAMPLE, "audio/wav"),
}


class SpeechServer(BaseSpeechServer):
    """Serve the preview window's original assets by default."""

    def __init__(self, port, recognizer_factory, semantic_parser, *, static_files=None, handler=SpeechHandler):
        super().__init__(port, recognizer_factory, semantic_parser,
                         static_files=STATIC_FILES if static_files is None else static_files, handler=handler)


@contextmanager
def running_semantic_model(binary, model, port, api_key):
    if not binary.is_file() or not model.is_file():
        raise RuntimeError("请按 README 配置本地 llama.cpp 和语义模型权重。")

    command = [
        str(binary), "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
        "--api-key", api_key, "--offline", "--reasoning", "off", "--no-webui", "--log-disable",
        "-ngl", "0", "-c", "2048", "-np", "1", "-t", "6",
    ]
    # Stop the model once through this context even when the terminal sends Ctrl-C.
    process = Popen(command, start_new_session=True)
    health = Request(f"http://127.0.0.1:{port}/health", headers={"Authorization": f"Bearer {api_key}"})
    deadline = monotonic() + 45
    try:
        while monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"本地语义模型服务启动失败（退出码 {process.returncode}）。")
            try:
                with urlopen(health, timeout=1):
                    break
            except OSError:
                sleep(0.25)
        else:
            raise RuntimeError("等待本地语义模型加载超时。")
        yield
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except TimeoutExpired:
                process.kill()
                process.wait()


def main():
    from me332_interaction.semantic import SemanticParser
    from me332_interaction.speech import DEFAULT_SENSEVOICE_MODEL, DEFAULT_VAD_MODEL, SAMPLE_RATE
    from me332_interaction.speech_sensevoice import SenseVoiceSession

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sensevoice-model", type=Path, default=PROJECT / DEFAULT_SENSEVOICE_MODEL)
    parser.add_argument("--vad-model", type=Path, default=PROJECT / DEFAULT_VAD_MODEL)
    parser.add_argument("--llama-server", type=Path, default=PROJECT / ".local/llama.cpp/llama-server")
    parser.add_argument("--semantic-model", type=Path, default=PROJECT / "models/Qwen3.5-4B-Q4_K_M.gguf")
    parser.add_argument("--semantic-port", type=int, default=8766)
    args = parser.parse_args()
    factory = partial(SenseVoiceSession, args.sensevoice_model, args.vad_model, SAMPLE_RATE)
    api_key = token_hex(32)
    semantics = SemanticParser(args.semantic_port, api_key)
    try:
        with (
            SpeechServer(args.port, factory, semantics.parse) as server,
            running_semantic_model(args.llama_server, args.semantic_model, args.semantic_port, api_key),
        ):
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
