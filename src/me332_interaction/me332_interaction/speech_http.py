"""Local recording sessions and semantic preview shared by the ME332 speech windows."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from secrets import token_hex
from threading import Lock
from time import monotonic
from urllib.parse import parse_qs, urlsplit


SESSION_PATH = re.compile(r"/sessions/([0-9a-f]{32})/(audio|stop)")
MAX_AUDIO_BYTES = 16384
MAX_SEMANTIC_BYTES = 8192
SESSION_TIMEOUT = 120


class SpeechHandler(BaseHTTPRequestHandler):
    timeout = 10

    def send_data(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def send_json(self, status, body):
        self.send_data(status, "application/json", json.dumps(body, ensure_ascii=False).encode())

    def do_GET(self):
        asset = self.server.static_files.get(urlsplit(self.path).path)
        if asset and asset[0].is_file():
            self.send_data(200, asset[1], asset[0].read_bytes())
        else:
            self.send_json(404, {"error": "文件不存在。"})

    def do_POST(self):
        origin = self.headers.get("Origin")
        port = self.server.server_port
        if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
            self.send_json(403, {"error": "请从本地语音转写窗口发起录音。"})
            return

        request = urlsplit(self.path)
        if request.path == "/sessions":
            if parse_qs(request.query).get("backend", ["sensevoice"]) != ["sensevoice"]:
                self.send_json(400, {"error": "语音窗口使用 SenseVoiceSmall INT8。"})
                return
            self.start_session()
            return
        if request.path == "/semantic":
            self.parse_semantics()
            return

        match = SESSION_PATH.fullmatch(request.path)
        if match is None:
            self.send_json(404, {"error": "请求路径不存在。"})
            return
        session, action = match.groups()
        pcm = self.read_pcm() if action == "audio" else b""
        if pcm is None:
            self.send_json(400, {"error": "音频块需要是 16 位 PCM 数据。"})
            return
        self.transcribe(session, action, pcm)

    def parse_semantics(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_SEMANTIC_BYTES:
                raise ValueError
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict) or not isinstance(data.get("text"), str) or not data["text"].strip():
                raise ValueError
        except (ValueError, OSError):
            self.send_json(400, {"error": "请提供一段非空的转写文本。"})
            return

        # Semantic inference runs outside the recording session lock.
        try:
            result = self.server.semantic_parser(data["text"])
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
        except RuntimeError as error:
            self.send_json(502, {"error": str(error)})
        else:
            self.send_json(200, result)

    def read_pcm(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if 0 < length <= MAX_AUDIO_BYTES and length % 2 == 0:
                pcm = self.rfile.read(length)
                if len(pcm) == length:
                    return pcm
        except (ValueError, OSError):
            pass
        return None

    def start_session(self):
        with self.server.lock:
            now = monotonic()
            self.server.sessions = {
                token: (recognizer, last_audio)
                for token, (recognizer, last_audio) in self.server.sessions.items()
                if now - last_audio < SESSION_TIMEOUT
            }
            if len(self.server.sessions) >= 3:
                status, payload = 429, {"error": "请停止其他窗口中的转写后再重试。"}
            else:
                try:
                    recognizer = self.server.recognizer_factory()
                except (ValueError, OSError, RuntimeError) as error:
                    status, payload = 503, {"error": f"无法加载语音模型。{error}"}
                else:
                    token = token_hex(16)
                    self.server.sessions[token] = (recognizer, monotonic())
                    status, payload = 201, {"session": token}
        self.send_json(status, payload)

    def transcribe(self, token, action, pcm):
        with self.server.lock:
            session = self.server.sessions.get(token)
            if session is None or monotonic() - session[1] >= SESSION_TIMEOUT:
                self.server.sessions.pop(token, None)
                status, payload = 404, {"error": "录音会话已结束，请重新开始。"}
            else:
                recognizer = session[0]
                try:
                    if action == "stop":
                        self.server.sessions.pop(token)
                        segments, partial_text = recognizer.finish()
                    else:
                        segments, partial_text = recognizer.accept_pcm(pcm)
                        self.server.sessions[token] = (recognizer, monotonic())
                except (ValueError, RuntimeError) as error:
                    self.server.sessions.pop(token, None)
                    status, payload = 500, {"error": f"音频转写中断。{error}"}
                else:
                    status, payload = 200, {"segments": segments, "partial": partial_text}
        self.send_json(status, payload)

    def log_request(self, code="-", size="-"):
        if str(code).startswith("5"):
            super().log_request(code, size)


class SpeechServer(ThreadingHTTPServer):
    def __init__(self, port, recognizer_factory, semantic_parser, *, static_files=None, handler=SpeechHandler):
        super().__init__(("127.0.0.1", port), handler)
        self.static_files = {} if static_files is None else static_files
        self.recognizer_factory = recognizer_factory
        self.semantic_parser = semantic_parser
        self.sessions = {}
        self.lock = Lock()
