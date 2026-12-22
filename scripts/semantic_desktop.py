#!/usr/bin/env python3
"""Native desktop voice and Qwen control window for the standard-maze Go2."""

import argparse
from math import gcd
from http.client import HTTPConnection, HTTPException
import json
from threading import Event, Lock
from queue import Empty, Full, Queue
import sys
from urllib.parse import urlsplit

from PyQt5 import QtCore, QtWidgets


SOURCES = {'start': '起点', 'east': '楼梯东侧', 'west': '楼梯西侧', 'goal': '终点'}
OBJECTS = {
    ('start', 'red'): '红球', ('start', 'green'): '绿球', ('start', 'blue'): '蓝球',
    ('east', 'red'): '红球', ('east', 'green'): '绿色圆柱', ('east', 'blue'): '蓝色方块',
}
VIA = {'corridor': '起点通道', 'stairs': '楼梯', 'flat': '平地',
       'bypass': '绕行通道', 'south': '南侧外廊', 'central': '中部通道'}
ISSUES = {
    'source': '请说明取起点的物体，还是楼梯东侧的物体',
    'color': '请说明物体的颜色', 'destination': '请说明目的地',
    'route': '请补充通行路线', 'unsupported_task': '当前场景一次只支持一个目标',
    'unsupported_object': '场景中没有该物体', 'unsupported_location': '场景中没有该地点',
    'contradiction': '指令中包含冲突动作', 'invalid_order': '请核对动作顺序',
}


def api_request(base_url, path, body=None, *, content_type='application/json', timeout=150,
                connection_ready=None):
    """Call the loopback control service and surface its Chinese error message."""
    data = body
    headers = {}
    if isinstance(body, dict):
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        headers['Content-Type'] = content_type
    elif body is not None:
        headers['Content-Type'] = content_type
    address = urlsplit(base_url)
    if address.scheme != 'http' or address.hostname not in ('127.0.0.1', 'localhost'):
        raise RuntimeError('语音控制服务必须运行在本机回环地址')
    connection = HTTPConnection(address.hostname, address.port, timeout=timeout)
    try:
        if connection_ready is not None:
            connection_ready(connection)
        connection.request('GET' if body is None else 'POST', path, data, headers)
        response = connection.getresponse()
        payload = response.read()
        try:
            result = json.loads(payload)
        except (ValueError, UnicodeDecodeError):
            raise RuntimeError('本地服务返回了无法读取的响应') from None
        if response.status >= 400:
            message = result.get('error') if isinstance(result, dict) else None
            raise RuntimeError(message or f'本地服务返回 HTTP {response.status}')
        return result
    except (HTTPException, TimeoutError, OSError) as error:
        raise RuntimeError(f'无法连接本地仿真服务：{error}') from None
    finally:
        connection.close()


class SpeechSession:
    """Send PCM16 microphone blocks through the existing local ASR session API."""

    def __init__(self, base_url, connection_ready=None):
        self.base_url = base_url
        self.token = None
        self.connection_ready = connection_ready

    def start(self):
        result = api_request(self.base_url, '/sessions?backend=sensevoice', {},
                             connection_ready=self.connection_ready)
        token = result.get('session')
        if not isinstance(token, str) or len(token) != 32:
            raise RuntimeError('语音服务没有返回有效的识别会话')
        self.token = token
        return token

    def send_audio(self, pcm):
        if self.token is None:
            raise RuntimeError('语音识别会话尚未启动')
        result = api_request(self.base_url, f'/sessions/{self.token}/audio', pcm,
                             content_type='application/octet-stream', timeout=30,
                             connection_ready=self.connection_ready)
        return [item for item in result.get('segments', []) if isinstance(item, str) and item.strip()]

    def stop(self):
        if self.token is None:
            return []
        token, self.token = self.token, None
        result = api_request(self.base_url, f'/sessions/{token}/stop', b'',
                             content_type='application/octet-stream', timeout=30,
                             connection_ready=self.connection_ready)
        return [item for item in result.get('segments', []) if isinstance(item, str) and item.strip()]


def append_transcript(current, segments):
    """Join recognized speech segments while keeping prior user corrections."""
    pieces = [str(segment).strip().rstrip('。！？!?，,；;') for segment in segments]
    pieces = [piece for piece in pieces if piece]
    if not pieces:
        return current
    prefix = current.strip().rstrip('，,。！？!?；;')
    return '，'.join(([prefix] if prefix else []) + pieces)


def input_devices(audio_module=None):
    """Return microphone-capable devices with their native sample rates."""
    if audio_module is None:
        import sounddevice as audio_module
    default = getattr(audio_module.default, 'device', None)
    default_input = default[0] if isinstance(default, (tuple, list)) else default
    devices = []
    for index, info in enumerate(audio_module.query_devices()):
        channels = int(info.get('max_input_channels', 0) or 0)
        if channels < 1:
            continue
        rate = int(round(float(info.get('default_samplerate', 16000) or 16000)))
        devices.append(dict(index=index, name=str(info.get('name', f'输入设备 {index}')),
                            sample_rate=rate if rate > 0 else 16000,
                            default=index == default_input))
    return devices


class Pcm16Resampler:
    """Convert native microphone PCM16 chunks into SenseVoice's 16 kHz format."""

    def __init__(self, source_rate, target_rate=16000):
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError('音频采样率必须大于零')
        self.source_rate, self.target_rate = int(source_rate), int(target_rate)
        self.pending = bytearray()

    def feed(self, pcm, *, final=False):
        if self.source_rate == self.target_rate:
            return bytes(pcm)
        self.pending.extend(pcm)
        minimum_bytes = max(2, self.source_rate // 4 * 2)
        if not final and len(self.pending) < minimum_bytes:
            return b''
        if not self.pending:
            return b''
        import numpy as np
        from scipy.signal import resample_poly

        data = np.frombuffer(bytes(self.pending), dtype='<i2').astype(np.float32)
        self.pending.clear()
        common = gcd(self.source_rate, self.target_rate)
        converted = resample_poly(data, self.target_rate // common, self.source_rate // common)
        return np.clip(np.rint(converted), -32768, 32767).astype('<i2').tobytes()


def format_plan(label):
    """Render only action types understood by the current Go2 executor."""
    if not isinstance(label, dict):
        return ['语义服务没有返回有效动作'], False
    target = label.get('target')
    target_name = None
    if isinstance(target, dict):
        pair = (target.get('source'), target.get('color'))
        if all(isinstance(item, str) for item in pair) and pair in OBJECTS:
            target_name = f'{SOURCES[pair[0]]}的{OBJECTS[pair]}'
    intent = label.get('intent')
    if intent in ('clarify', 'reject'):
        issue = ISSUES.get(label.get('issue'), '请修改指令后重新解析')
        return [f'无法执行：{issue}'], False
    actions = label.get('actions')
    if intent not in ('navigate', 'transport') or not isinstance(actions, list) or not actions:
        return ['语义结果缺少可执行动作'], False

    lines = []
    for action in actions:
        if not isinstance(action, dict):
            return ['无法显示的动作，已禁止执行'], False
        kind = action.get('action')
        if kind == 'pick' and target_name:
            line = f'抓取{target_name}'
        elif kind == 'move':
            via, destination = action.get('via'), action.get('to')
            if (not isinstance(via, str) or not isinstance(destination, str)
                    or via not in VIA or destination not in SOURCES):
                return ['无法显示的动作，已禁止执行'], False
            line = f'经{VIA[via]}前往{SOURCES[destination]}'
        elif (kind == 'place' and target_name and isinstance(action.get('at'), str)
              and action['at'] in SOURCES):
            line = f'在{SOURCES[action["at"]]}放下{OBJECTS[(target["source"], target["color"])]}'
        elif (kind == 'rotate' and action.get('direction') in ('left', 'right')
              and isinstance(action.get('degrees'), (int, float))
              and not isinstance(action.get('degrees'), bool)
              and 1 <= action['degrees'] <= 360):
            direction = '左转' if action['direction'] == 'left' else '右转'
            line = f'原地{direction}{action["degrees"]:g}度'
        else:
            return ['无法显示的动作，已禁止执行'], False
        lines.append(line)
    return lines, True


class RequestWorker(QtCore.QThread):
    def __init__(self, base_url, path, body=None):
        super().__init__()
        self.base_url, self.path, self.body = base_url, path, body
        self.result = None
        self.error = None
        self.cancelled = Event()
        self.connection_lock = Lock()
        self.connection = None

    def cancel(self):
        self.cancelled.set()
        with self.connection_lock:
            if self.connection is not None:
                self.connection.close()

    def connection_ready(self, connection):
        with self.connection_lock:
            self.connection = connection
            if self.cancelled.is_set():
                connection.close()
                raise RuntimeError('窗口正在关闭，已取消本地请求')

    def run(self):
        try:
            self.result = api_request(self.base_url, self.path, self.body,
                                      connection_ready=self.connection_ready)
        except Exception as error:
            self.error = str(error)


class StateWorker(QtCore.QThread):
    observed = QtCore.pyqtSignal(object)

    def __init__(self, base_url):
        super().__init__()
        self.base_url = base_url
        self.stopping = Event()

    def stop(self):
        self.stopping.set()

    def run(self):
        while not self.stopping.is_set():
            try:
                self.observed.emit(api_request(self.base_url, '/state', timeout=3))
            except RuntimeError as error:
                self.observed.emit({'phase': 'disconnected', 'message': str(error), 'busy': True})
            self.stopping.wait(.6)


class MicrophoneWorker(QtCore.QThread):
    segment = QtCore.pyqtSignal(str)
    status = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)
    def __init__(self, base_url, device=None, sample_rate=16000):
        super().__init__()
        self.base_url, self.device, self.sample_rate = base_url, device, int(sample_rate)
        self.stopping = Event()
        self.cancelling = Event()
        self.connection_lock = Lock()
        self.connection = None

    def stop(self):
        self.stopping.set()

    def cancel(self):
        self.cancelling.set()
        self.stopping.set()
        with self.connection_lock:
            if self.connection is not None:
                self.connection.close()

    def connection_ready(self, connection):
        with self.connection_lock:
            self.connection = connection
            if self.cancelling.is_set():
                connection.close()
                raise RuntimeError('窗口正在关闭，已取消语音请求')

    def run(self):
        session = SpeechSession(self.base_url, self.connection_ready)
        audio = Queue(maxsize=64)
        overflow = Event()
        try:
            import sounddevice
            session.start()
            resampler = Pcm16Resampler(self.sample_rate)

            def capture(indata, _frames, _time_info, _status):
                try:
                    audio.put_nowait(bytes(indata))
                except Full:
                    overflow.set()
                    self.stopping.set()
                    raise sounddevice.CallbackStop

            stream = sounddevice.InputStream(device=self.device, samplerate=self.sample_rate,
                                             channels=1, dtype='int16', blocksize=4096,
                                             callback=capture)
            with stream:
                self.status.emit('正在录音，识别文字会逐段显示在下方文本框')
                while not self.stopping.is_set() or not audio.empty():
                    if overflow.is_set():
                        raise RuntimeError('音频上传积压，请停止录音后重试')
                    try:
                        pcm = audio.get(timeout=.1)
                    except Empty:
                        continue
                    converted = resampler.feed(pcm)
                    if converted:
                        for text in session.send_audio(converted):
                            self.segment.emit(text)
            converted = resampler.feed(b'', final=True)
            if converted:
                for text in session.send_audio(converted):
                    self.segment.emit(text)
            for text in session.stop():
                self.segment.emit(text)
        except Exception as error:
            self.failed.emit(f'麦克风识别失败：{error}')
            try:
                for text in session.stop():
                    self.segment.emit(text)
            except Exception:
                pass


class SemanticWindow(QtWidgets.QMainWindow):
    def __init__(self, port):
        super().__init__()
        self.base_url = f'http://127.0.0.1:{port}'
        self.audio_worker = None
        self.workers = {}
        self.plan = None
        self.scene_ready = False
        self.scene_busy = True
        self.reset_pending = False
        self._writing_transcript = False
        self._closing_requested = False
        self.setWindowTitle('Go2 中文语音语义控制')
        self.resize(980, 880)
        self.setMinimumSize(760, 680)
        self.setStyleSheet('''
            QMainWindow { background: #eef3f5; color: #19303b; }
            QLabel#title { color: #143e52; font-size: 25px; font-weight: 700; }
            QGroupBox { background: white; border: 1px solid #cbd8de; border-radius: 9px;
                        margin-top: 12px; padding: 12px; font-weight: 650; }
            QGroupBox::title { subcontrol-origin: margin; left: 14px; padding: 0 4px; }
            QPlainTextEdit, QListWidget { background: #fbfdfd; border: 1px solid #c4d2d9;
                                         border-radius: 6px; padding: 8px; }
            QPlainTextEdit { font-size: 16px; line-height: 1.5; }
            QListWidget { font-size: 15px; }
            QPushButton { min-height: 38px; border: 1px solid #9fb5bf; border-radius: 6px;
                          background: #fff; padding: 5px 13px; color: #194c62; font-weight: 650; }
            QPushButton:hover:!disabled { background: #e7f1f4; }
            QPushButton:disabled { color: #819198; }
            QPushButton#execute { background: #12647d; color: white; border-color: #12647d; }
            QPushButton#execute:hover:!disabled { background: #0c4f65; }
        ''')

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        title = QtWidgets.QLabel('Go2 标准台阶迷宫')
        title.setObjectName('title')
        subtitle = QtWidgets.QLabel('麦克风 → SenseVoice 语音识别 → Qwen 动作规划 → 确认执行到 Gazebo')
        subtitle.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(subtitle)

        scene_box = QtWidgets.QGroupBox('Gazebo 实时状态')
        scene_layout = QtWidgets.QVBoxLayout(scene_box)
        self.scene_label = QtWidgets.QLabel('正在连接仿真…')
        self.scene_label.setWordWrap(True)
        scene_layout.addWidget(self.scene_label)
        layout.addWidget(scene_box)

        voice_box = QtWidgets.QGroupBox('1. 语音输入与识别文本')
        voice_layout = QtWidgets.QVBoxLayout(voice_box)
        buttons = QtWidgets.QHBoxLayout()
        self.record_button = QtWidgets.QPushButton('开始录音')
        self.stop_button = QtWidgets.QPushButton('停止并完成识别')
        self.parse_button = QtWidgets.QPushButton('用 Qwen 解析动作')
        buttons.addWidget(self.record_button)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(self.parse_button)
        voice_layout.addLayout(buttons)
        self.transcript = QtWidgets.QPlainTextEdit()
        self.transcript.setPlaceholderText('点击“开始录音”，说出 Go2 要执行的中文指令。识别文字显示在这里，也可以手动修正。')
        self.transcript.setMinimumHeight(115)
        voice_layout.addWidget(self.transcript)
        device_row = QtWidgets.QHBoxLayout()
        device_row.addWidget(QtWidgets.QLabel('麦克风输入'))
        self.device_combo = QtWidgets.QComboBox()
        self.device_combo.setMinimumHeight(34)
        self.refresh_device_button = QtWidgets.QPushButton('刷新设备')
        device_row.addWidget(self.device_combo, 1)
        device_row.addWidget(self.refresh_device_button)
        voice_layout.addLayout(device_row)
        layout.addWidget(voice_box)

        plan_box = QtWidgets.QGroupBox('2. Qwen 拆分的动作计划')
        plan_layout = QtWidgets.QVBoxLayout(plan_box)
        self.plan_label = QtWidgets.QLabel('完成语音识别后，点击“用 Qwen 解析动作”。')
        self.plan_label.setWordWrap(True)
        plan_layout.addWidget(self.plan_label)
        self.action_list = QtWidgets.QListWidget()
        self.action_list.setMinimumHeight(165)
        plan_layout.addWidget(self.action_list)
        self.execute_button = QtWidgets.QPushButton('确认并在 Gazebo 执行')
        self.execute_button.setObjectName('execute')
        plan_layout.addWidget(self.execute_button)
        layout.addWidget(plan_box, 1)

        control_row = QtWidgets.QHBoxLayout()
        self.cancel_button = QtWidgets.QPushButton('停止机器人')
        self.reset_button = QtWidgets.QPushButton('复位仿真')
        control_row.addWidget(self.cancel_button)
        control_row.addWidget(self.reset_button)
        layout.addLayout(control_row)
        self.status_label = QtWidgets.QLabel('等待语音或文字指令')
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.setCentralWidget(central)

        self.record_button.clicked.connect(self.start_recording)
        self.stop_button.clicked.connect(self.stop_recording)
        self.parse_button.clicked.connect(self.parse_transcript)
        self.execute_button.clicked.connect(self.execute_plan)
        self.cancel_button.clicked.connect(lambda: self.send_action('/cancel', {}, '已请求停止并暂停仿真'))
        self.reset_button.clicked.connect(self.reset_scene)
        self.transcript.textChanged.connect(self.transcript_changed)
        self.refresh_device_button.clicked.connect(self.refresh_audio_devices)
        self.audio_devices = []
        self.refresh_audio_devices()

        self.state_worker = StateWorker(self.base_url)
        self.state_worker.observed.connect(self.show_state)
        self.state_worker.start()
        self.update_controls()

    def update_controls(self):
        recording = self.audio_worker is not None
        parsing = getattr(self, 'parsing', False)
        self.record_button.setEnabled(not recording and not parsing and bool(self.audio_devices))
        self.stop_button.setEnabled(recording and not getattr(self.audio_worker, 'stopping', Event()).is_set())
        self.parse_button.setEnabled(not recording and not parsing and bool(self.transcript.toPlainText().strip()))
        self.execute_button.setEnabled(self.scene_ready and not recording and not parsing
                                       and bool(self.plan and self.plan.get('executable')))
        self.cancel_button.setEnabled(self.scene_busy)
        self.reset_button.setEnabled(not self.scene_busy and not self.reset_pending)

    def transcript_changed(self):
        if self._writing_transcript:
            return
        self.plan = None
        self.action_list.clear()
        self.plan_label.setText('文本已修改，请重新解析后再执行。')
        self.update_controls()

    def append_recognition(self, text):
        current = self.transcript.toPlainText()
        updated = append_transcript(current, [text])
        self._writing_transcript = True
        self.transcript.setPlainText(updated)
        self._writing_transcript = False
        self.plan = None
        self.action_list.clear()
        self.plan_label.setText('识别文字已更新，请让 Qwen 重新解析。')
        self.update_controls()

    def start_recording(self):
        if not self.audio_devices:
            self.status_label.setText('未检测到麦克风，请连接输入设备后点击“刷新设备”。')
            return
        device, sample_rate = self.device_combo.currentData()
        self.status_label.setText('正在打开麦克风和本地 SenseVoice 识别器…')
        self.audio_worker = MicrophoneWorker(self.base_url, device, sample_rate)
        self.audio_worker.segment.connect(self.append_recognition)
        self.audio_worker.status.connect(self.status_label.setText)
        self.audio_worker.failed.connect(self.status_label.setText)
        self.audio_worker.finished.connect(self.recording_finished)
        self.audio_worker.start()
        self.update_controls()

    def refresh_audio_devices(self):
        try:
            self.audio_devices = input_devices()
        except Exception as error:
            self.audio_devices = []
            device_error = str(error)
        else:
            device_error = ''
        self.device_combo.clear()
        if not self.audio_devices:
            self.device_combo.addItem('未检测到麦克风，连接后可刷新')
            self.device_combo.setEnabled(False)
            self.status_label.setText(device_error or
                                      '未检测到麦克风。连接后点击“刷新设备”，也可先用文字测试。')
        else:
            default = next((device for device in self.audio_devices if device['default']), None)
            if default:
                self.device_combo.addItem(
                    f"系统默认：{default['name']}（{default['sample_rate']} Hz）",
                    (None, default['sample_rate']))
            for device in self.audio_devices:
                marker = '，默认' if device['default'] else ''
                self.device_combo.addItem(
                    f"{device['index']}：{device['name']}（{device['sample_rate']} Hz{marker}）",
                    (device['index'], device['sample_rate']))
            if not default:
                self.device_combo.setCurrentIndex(0)
            self.device_combo.setEnabled(True)
            self.status_label.setText(f'检测到 {len(self.audio_devices)} 个麦克风输入设备。')
        self.update_controls()

    def stop_recording(self):
        if self.audio_worker:
            self.status_label.setText('正在上传尾段并完成语音识别…')
            self.audio_worker.stop()
            self.update_controls()

    def recording_finished(self):
        self.audio_worker = None
        if not self.status_label.text().startswith('麦克风识别失败'):
            self.status_label.setText('录音识别完成，可校对文字后交给 Qwen 解析。')
        self.update_controls()

    def parse_transcript(self):
        text = self.transcript.toPlainText().strip()
        if not text:
            return
        self.plan = None
        self.action_list.clear()
        self.plan_label.setText('Qwen 正在理解整句并拆分 Go2 动作…')
        self.parsing = True
        self.update_controls()
        self.request('/semantic', {'text': text}, self.parsed_plan)

    def parsed_plan(self, result):
        self.parsing = False
        label = result.get('label')
        lines, supported = format_plan(label)
        for index, line in enumerate(lines, 1):
            self.action_list.addItem(f'{index}. {line}')
        executable = bool(result.get('executable')) and supported
        self.plan = result if executable and isinstance(result.get('token'), str) else None
        self.plan_label.setText('请检查下方动作顺序，确认后才会驱动机器人。' if self.plan
                                else '该指令需要澄清或包含当前执行器不支持的动作。机器人不会执行。')
        self.status_label.setText('Qwen 解析完成' if self.plan else '解析结果不可执行，请修改指令')
        self.update_controls()

    def execute_plan(self):
        if not self.plan or not self.scene_ready:
            return
        token = self.plan['token']
        self.plan = None
        self.update_controls()
        self.send_action('/execute', {'token': token}, '动作已提交给 Gazebo 中的 Go2')

    def reset_scene(self):
        self.reset_pending = True
        self.plan = None
        self.action_list.clear()
        self.plan_label.setText('复位后请重新解析指令。')
        self.update_controls()
        self.status_label.setText('正在复位到起点')
        self.request('/reset', {}, None)

    def send_action(self, path, body, success_text):
        self.status_label.setText(success_text)
        self.request(path, body, lambda _result: self.status_label.setText(success_text))

    def request(self, path, body, callback):
        worker = RequestWorker(self.base_url, path, body)
        self.workers[worker] = callback
        worker.finished.connect(lambda current=worker: self.request_finished(current))
        worker.start()

    def request_finished(self, worker):
        callback = self.workers.pop(worker, None)
        if worker.error:
            self.status_label.setText(worker.error)
            if worker.path == '/reset':
                self.reset_pending = False
                self.update_controls()
            if worker.path == '/semantic':
                self.parsing = False
                self.plan_label.setText('解析失败。检查 Qwen 服务和模型日志后重试。')
                self.update_controls()
        elif callback is not None:
            callback(worker.result)
        worker.deleteLater()

    @QtCore.pyqtSlot(object)
    def show_state(self, state):
        phase = state.get('phase', 'disconnected')
        self.scene_busy = bool(state.get('busy'))
        self.scene_ready = (phase == 'idle' and not self.scene_busy
                            and state.get('held') == 'empty' and state.get('gait') == 'idle')
        if self.reset_pending and phase in ('idle', 'failed', 'stopped') and not self.scene_busy:
            self.reset_pending = False
            self.status_label.setText(state.get('message', phase))
        pose = state.get('pose')
        position = '等待里程计'
        if isinstance(pose, (list, tuple)) and len(pose) >= 5:
            position = f'{pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f} m，朝向 {pose[4]*180/3.141592653589793:.1f}°'
        self.scene_label.setText(
            f"{state.get('message', phase)}\n状态：{phase}　步态：{state.get('gait', '未知')}　"
            f"夹爪：{state.get('held', '未知')}\n位置：{position}\n动作进度："
            f"{state.get('step', 0)} / {state.get('total', 0)}")
        self.update_controls()

    def closeEvent(self, event):
        if self.audio_worker is not None:
            self.audio_worker.cancel()
        self.state_worker.stop()
        for worker in list(self.workers):
            worker.cancel()
        active = ([self.audio_worker] if self.audio_worker is not None else []) + [self.state_worker]
        active += list(self.workers)
        if any(worker.isRunning() for worker in active):
            if not self._closing_requested:
                self._closing_requested = True
                self.status_label.setText('正在关闭麦克风和本地请求…')
            event.ignore()
            QtCore.QTimer.singleShot(250, self.close)
            return
        super().closeEvent(event)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, required=True, help='Local semantic simulation API port')
    args = parser.parse_args(argv)
    app = QtWidgets.QApplication(sys.argv[:1])
    window = SemanticWindow(args.port)
    window.show()
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
