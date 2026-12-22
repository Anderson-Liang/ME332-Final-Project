"""Native-console helpers exercise the same local speech and semantic API."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import semantic_desktop as desktop
from semantic_desktop import SpeechSession, append_transcript, format_plan
from semantic_desktop import SemanticWindow, StateWorker


class ApiHandler(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        size = int(self.headers.get('Content-Length', '0'))
        body = self.rfile.read(size)
        self.seen.append((self.path, body))
        if self.path.startswith('/sessions?'):
            result = {'session': 'a'*32}
        elif self.path.endswith('/audio'):
            result = {'segments': ['请抓起红球'], 'partial': ''}
        elif self.path.endswith('/stop'):
            result = {'segments': ['跨过台阶放在对面'], 'partial': ''}
        else:
            result = {'token': 'b'*32, 'executable': True, 'label': {'intent': 'navigate'}}
        payload = json.dumps(result, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


def test_speech_session_displays_incremental_and_final_recognition_text():
    ApiHandler.seen = []
    server = ThreadingHTTPServer(('127.0.0.1', 0), ApiHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        session = SpeechSession(f'http://127.0.0.1:{server.server_port}')
        session.start()
        interim = session.send_audio(b'\x00\x01' * 512)
        final = session.stop()
        assert interim == ['请抓起红球']
        assert final == ['跨过台阶放在对面']
        assert append_transcript('', interim + final) == '请抓起红球，跨过台阶放在对面'
        assert ApiHandler.seen[1] == (f'/sessions/{"a"*32}/audio', b'\x00\x01' * 512)
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_qwen_plan_is_rendered_as_ordered_go2_actions():
    label = {
        'intent': 'transport',
        'target': {'source': 'start', 'color': 'red'},
        'actions': [
            {'action': 'pick'},
            {'action': 'move', 'via': 'corridor', 'to': 'east'},
            {'action': 'move', 'via': 'stairs', 'to': 'west'},
            {'action': 'place', 'at': 'west'},
        ],
    }
    lines, supported = format_plan(label)
    assert supported
    assert lines == [
        '抓取起点的红球', '经起点通道前往楼梯东侧',
        '经楼梯前往楼梯西侧', '在楼梯西侧放下红球',
    ]


def test_unknown_qwen_action_is_marked_unsafe_to_execute():
    lines, supported = format_plan({'intent': 'navigate', 'actions': [{'action': 'teleport'}]})
    assert lines == ['无法显示的动作，已禁止执行']
    assert not supported


def test_audio_input_list_excludes_output_only_devices_and_marks_default_input():
    class Audio:
        default = type('Default', (), {'device': (2, 0)})()

        @staticmethod
        def query_devices():
            return [
                {'name': 'Speaker', 'max_input_channels': 0, 'default_samplerate': 48000},
                {'name': 'USB microphone', 'max_input_channels': 1, 'default_samplerate': 44100},
                {'name': 'Headset mic', 'max_input_channels': 1, 'default_samplerate': 48000},
            ]

    assert desktop.input_devices(Audio) == [
        {'index': 1, 'name': 'USB microphone', 'sample_rate': 44100, 'default': False},
        {'index': 2, 'name': 'Headset mic', 'sample_rate': 48000, 'default': True},
    ]


def test_microphone_audio_is_resampled_to_sensevoice_rate_in_int16_pcm():
    import numpy as np

    source = np.arange(4800, dtype=np.int16).tobytes()
    converter = desktop.Pcm16Resampler(48000)
    converted = converter.feed(source, final=True)
    assert len(converted) == 1600 * 2
    assert len(converted) % 2 == 0
    assert isinstance(converted, bytes)


def test_microphone_worker_streams_audio_and_returns_text_without_hardware(monkeypatch):
    app = desktop.QtCore.QCoreApplication.instance() or desktop.QtCore.QCoreApplication([])
    source = b'\x34\x12' * 4096
    settings = {}
    segments = []
    worker = desktop.MicrophoneWorker('http://127.0.0.1:18765', device=7, sample_rate=16000)

    class FakeInputStream:
        def __init__(self, **kwargs):
            settings.update(kwargs)

        def __enter__(self):
            settings['callback'](source, 4096, None, None)
            return self

        def __exit__(self, *_args):
            return False

    class FakeSpeechSession:
        def __init__(self, base_url, connection_ready):
            settings['base_url'] = base_url

        def start(self):
            settings['started'] = True

        def send_audio(self, pcm):
            settings.setdefault('audio', []).append(pcm)
            worker.stop()
            return ['识别出的搬运指令']

        def stop(self):
            settings['stopped'] = True
            return ['补齐的末尾语音']

    monkeypatch.setitem(sys.modules, 'sounddevice', type('SoundDevice', (), {
        'InputStream': FakeInputStream,
    }))
    monkeypatch.setattr(desktop, 'SpeechSession', FakeSpeechSession)
    worker.segment.connect(segments.append)
    worker.start()

    assert worker.wait(2000)
    app.processEvents()
    assert settings['base_url'] == 'http://127.0.0.1:18765'
    assert settings['started'] and settings['stopped']
    assert (settings['device'], settings['samplerate'], settings['channels'], settings['dtype']) == (
        7, 16000, 1, 'int16')
    assert settings['audio'] == [source]
    assert segments == ['识别出的搬运指令', '补齐的末尾语音']


def test_desktop_request_thread_can_cancel_an_inflight_local_request(monkeypatch):
    entered, closed = Event(), Event()

    class BlockingConnection:
        def __init__(self, *_args, **_kwargs):
            pass

        def request(self, *_args, **_kwargs):
            entered.set()
            if not closed.wait(2):
                raise TimeoutError('test request did not get cancelled')
            raise OSError('test connection closed')

        def close(self):
            closed.set()

    monkeypatch.setattr(desktop, 'HTTPConnection', BlockingConnection)
    worker = desktop.RequestWorker('http://127.0.0.1:12345', '/semantic', {'text': '测试'})
    worker.start()
    assert entered.wait(1)
    worker.cancel()
    assert worker.wait(1500)
    assert '无法连接本地仿真服务' in worker.error


def test_course_console_launches_the_native_window_and_never_opens_a_browser(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager
    import course_acceptance as course

    options = course.parse_args(['console', '--gui', '--port', '18631'])
    simulator = Mock()
    simulator.poll.return_value = None
    commands = []

    @contextmanager
    def fake_launch(command, output):
        commands.append(command)
        yield simulator

    runner = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr(course, 'launch', fake_launch)
    monkeypatch.setattr(course, 'request_json', Mock(return_value={
        'phase': 'idle', 'busy': False, 'held': 'empty', 'gait': 'idle',
    }))
    monkeypatch.setattr(course, 'os', SimpleNamespace(environ={}, getpid=lambda: 12345))
    monkeypatch.setattr(course.subprocess, 'run', runner)
    assert course.console(tmp_path, options, 19765, 92) == 0
    command = runner.call_args.args[0]
    assert command[:2] == [str(course.ROOT/'.venv-perception/bin/python'),
                           str(course.ROOT/'scripts/semantic_desktop.py')]
    assert command[2:] == ['--port', '18631']
    assert commands[0][3] == 'semantic_sim.launch.py'
    assert '浏览器' not in capsys.readouterr().out


def test_native_window_shows_transcription_and_requires_reparse_after_text_changes(monkeypatch):
    os.environ['QT_QPA_PLATFORM'] = 'offscreen'
    from PyQt5 import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(StateWorker, 'start', lambda self: None)
    monkeypatch.setattr(desktop, 'input_devices', lambda: [])
    window = SemanticWindow(18631)
    requests = []
    window.request = lambda path, body, callback: requests.append((path, body))
    assert not window.record_button.isEnabled()
    assert '未检测到麦克风' in window.status_label.text()
    window.show_state({'phase': 'idle', 'busy': False, 'held': 'empty', 'gait': 'idle',
                       'message': '场景就绪，可从起点测试'})
    window.append_recognition('把起点的红球带过楼梯')
    assert '把起点的红球带过楼梯' in window.transcript.toPlainText()
    window.parse_transcript()
    assert requests == [('/semantic', {'text': '把起点的红球带过楼梯'})]
    window.parsed_plan({
        'token': 'b'*32, 'executable': True,
        'label': {'intent': 'transport', 'target': {'source': 'start', 'color': 'red'},
                  'actions': [{'action': 'pick'}, {'action': 'move', 'via': 'stairs', 'to': 'west'},
                              {'action': 'place', 'at': 'west'}]},
    })
    assert window.action_list.count() == 3
    assert window.execute_button.isEnabled()
    assert all(path != '/execute' for path, _body in requests)
    window.execute_plan()
    assert requests[-1] == ('/execute', {'token': 'b'*32})
    window.transcript.appendPlainText('请马上执行')
    assert not window.execute_button.isEnabled()
    window.close()
    app.processEvents()


def test_reset_invalidates_plan_and_replaces_pending_status_with_scene_result(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    app = desktop.QtWidgets.QApplication.instance() or desktop.QtWidgets.QApplication([])
    monkeypatch.setattr(StateWorker, 'start', lambda self: None)
    monkeypatch.setattr(desktop, 'input_devices', lambda: [])
    window = SemanticWindow(18631)
    window.request = lambda path, body, callback: None
    idle = dict(phase='idle', busy=False, held='empty', gait='idle', message='已站稳')
    try:
        window.show_state(idle)
        window.append_recognition('捡起起点处的红球')
        window.parsed_plan({
            'token': 'a'*32, 'executable': True,
            'label': {'intent': 'transport', 'target': {'source': 'start', 'color': 'red'},
                      'actions': [{'action': 'pick'}]},
        })
        assert window.execute_button.isEnabled()
        for result in (dict(phase='failed', busy=False, message='启动失败'), idle):
            window.reset_button.click()
            window.show_state(dict(phase='resetting', busy=True))
            window.show_state(result)
            assert result['message'] in window.status_label.text()
            assert not window.execute_button.isEnabled()
            assert window.action_list.count() == 0
            assert window.transcript.toPlainText() == '捡起起点处的红球'
    finally:
        window.close()
        app.processEvents()
