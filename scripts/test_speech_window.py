from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from speech_window import SpeechServer, main


class TestSpeechWindowLaunch(unittest.TestCase):
    def test_selects_qwen35_4b_by_default(self):
        self.enterContext(patch("sys.argv", ["speech_window.py"]))
        self.enterContext(patch("speech_window.SpeechServer"))
        launch_model = self.enterContext(patch("speech_window.running_semantic_model"))

        main()

        launch_model.assert_called_once()
        project = Path(__file__).resolve().parents[1]
        self.assertEqual(launch_model.call_args.args[1], project / "models/Qwen3.5-4B-Q4_K_M.gguf")


class TestSpeechWindow(unittest.TestCase):
    def setUp(self):
        class Decoder:
            def accept_pcm(self, pcm):
                return [f"{len(pcm)} bytes"], ""

            def finish(self):
                return ["红块"], ""

        self.semantic = Mock(return_value={
            "kind": "transport", "color": "red",
            "actions": ["pick", "cross_stairs", "place"], "placement": "far_side_ground",
        })
        self.server = self.enterContext(SpeechServer(0, Decoder, self.semantic))
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def request(self, path, data=None):
        headers = {}
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        with urlopen(Request(self.url + path, data=data, headers=headers), timeout=5) as response:
            payload = response.read()
            if response.headers.get_content_type() == "application/json":
                return json.loads(payload)
            return payload

    def test_recording_receives_segments_and_final_text(self):
        token = self.request("/sessions", b"")["session"]
        path = f"/sessions/{token}"
        self.assertEqual(self.request(path + "/audio", b"\0\1" * 512), {
            "segments": ["1024 bytes"], "partial": "",
        })
        self.assertEqual(self.request(path + "/stop", b""), {
            "segments": ["红块"], "partial": "",
        })
        with self.assertRaises(HTTPError) as error:
            self.request(path + "/audio", b"\0\1")
        self.assertEqual(error.exception.code, 404)

    def test_invalid_pcm_is_rejected(self):
        token = self.request("/sessions?backend=sensevoice", b"")["session"]
        with self.assertRaises(HTTPError) as error:
            self.request(f"/sessions/{token}/audio", b"\1")
        self.assertEqual(error.exception.code, 400)

    def test_removed_backend_is_rejected(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/sessions?backend=vosk", b"")
        self.assertEqual(error.exception.code, 400)

    def test_sample_is_the_bundled_wave(self):
        sample = Path(__file__).resolve().parents[1] / "evidence/interactions/synthetic-windows-huihui-mandarin-red.wav"
        self.assertEqual(self.request("/sample.wav"), sample.read_bytes())

    def test_semantic_preview_receives_exact_transcript(self):
        transcript = "取红块、过台阶、到对面放下"
        self.assertEqual(self.request("/semantic", {"text": transcript}), {
            "kind": "transport", "color": "red",
            "actions": ["pick", "cross_stairs", "place"], "placement": "far_side_ground",
        })
        self.semantic.assert_called_once_with(transcript)

    def test_semantic_preview_preserves_two_steps_without_placement(self):
        self.semantic.return_value = {
            "kind": "transport", "color": "red",
            "actions": ["pick", "cross_stairs"], "placement": None,
        }
        for transcript in ("取红块过台阶。", "取红块过台阶到对面，不要放下。"):
            with self.subTest(transcript=transcript):
                self.assertEqual(self.request("/semantic", {"text": transcript}), self.semantic.return_value)
                self.semantic.assert_called_with(transcript)

    def test_empty_transcript_is_rejected_before_inference(self):
        with self.assertRaises(HTTPError) as error:
            self.request("/semantic", {"text": " "})
        self.assertEqual(error.exception.code, 400)
        self.semantic.assert_not_called()

    def test_recording_continues_while_semantic_preview_is_pending(self):
        token = self.request("/sessions", b"")["session"]
        started, release = Event(), Event()
        normal_semantics = self.semantic.return_value

        def slow_semantics(_):
            started.set()
            if not release.wait(3):
                raise RuntimeError("Test semantic preview was not released")
            return normal_semantics

        self.semantic.side_effect = slow_semantics
        with ThreadPoolExecutor() as workers:
            pending = workers.submit(self.request, "/semantic", {"text": "取红块"})
            try:
                self.assertTrue(started.wait(2))
                self.assertEqual(self.request(f"/sessions/{token}/audio", b"\0\1" * 5)["segments"], ["10 bytes"])
                self.assertFalse(pending.done())
            finally:
                release.set()
            self.assertEqual(pending.result(), normal_semantics)
