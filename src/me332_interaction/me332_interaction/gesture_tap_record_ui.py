"""Preview a USB camera and collect manually segmented TAP training clips."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from uuid import uuid4

from .gesture_tap_config import CLASSES, CLIP_SECONDS


LABELS = {
    'summon': '招手',
    'dismiss': '挥手',
    'stand': '抬手',
    'crouch': '压手',
    'background': '背景',
}
COUNTDOWN_SECONDS = 2
MIN_CLIP_SECONDS = 0.6
# TAP resizes the shorter side to 256 px, then takes a 224 px center crop.
CROP_FRACTION = 224 / 256


class Recording:
    """Stage an RGB video and publish it only after a valid stop."""

    def __init__(self, cv2, output, participant, label, fps):
        self.cv2 = cv2
        self.output = output
        self.directory = output / participant / label
        if not self.directory.resolve().is_relative_to(output.resolve()):
            raise ValueError('样本目录必须位于输出目录内')
        self.label = label
        self.fps = fps
        self.output.mkdir(parents=True, exist_ok=True)
        self.staging = TemporaryDirectory(prefix='.capture-', dir=output)
        self.path = Path(self.staging.name) / 'clip.mp4'
        self.writer = None
        self.previous = None
        self.frames = 0
        self.source_frames = 0

    def append(self, frame, elapsed):
        if self.writer is None:
            height, width = frame.shape[:2]
            if width % 2 or height % 2:
                raise ValueError(f'MP4 编码需要偶数宽高，当前为 {width}×{height}')
            self.writer = self.cv2.VideoWriter(
                str(self.path), self.cv2.VideoWriter_fourcc(*'mp4v'),
                self.fps, (width, height),
            )
            if not self.writer.isOpened():
                raise RuntimeError('无法启动 MP4 编码器')
        if self.previous is not None and frame.shape != self.previous.shape:
            raise RuntimeError('摄像头分辨率在录制时发生变化')

        # Preserve elapsed time even if a camera briefly drops frames.
        due = 1 + math.floor(elapsed * self.fps + 1e-9)
        while self.frames < due - 1:
            self.writer.write(frame if self.previous is None else self.previous)
            self.frames += 1
        if self.frames < due:
            self.writer.write(frame)
            self.frames += 1
        self.previous = frame
        self.source_frames += 1

    def save(self, elapsed):
        try:
            if elapsed < MIN_CLIP_SECONDS or self.source_frames < 4:
                return None
            expected = round(self.fps * elapsed)
            while self.frames < expected:
                self.writer.write(self.previous)
                self.frames += 1
            self.writer.release()
            self.writer = None

            encoded = self.cv2.VideoCapture(str(self.path))
            try:
                if not encoded.read()[0] or encoded.get(self.cv2.CAP_PROP_FRAME_COUNT) != self.frames:
                    raise RuntimeError('生成的视频无法完整读取')
            finally:
                encoded.release()
            if not self.directory.resolve().is_relative_to(self.output.resolve()):
                raise ValueError('样本目录必须位于输出目录内')
            self.directory.mkdir(parents=True, exist_ok=True)
            final = self.directory / f'{uuid4().hex}.mp4'
            final.hardlink_to(self.path)
            height, width = self.previous.shape[:2]
            return {
                'label': self.label,
                'path': final.relative_to(self.output).as_posix(),
                'seconds': round(self.frames / self.fps, 3),
                'frames': self.frames, 'fps': self.fps, 'width': width, 'height': height,
            }
        finally:
            self.discard()

    def discard(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.staging.cleanup()


def write_session(path, output, participant, status, samples):
    counts = Counter(sample['label'] for sample in samples)
    payload = {
        'status': status,
        'participant': participant,
        'output': str(output.resolve()),
        'counts': {label: counts[label] for label in CLASSES},
        'samples': samples,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode='w', encoding='utf-8', dir=path.parent, prefix='.session-', delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.close()
            path.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


class RecorderWindow:
    def __init__(self, root, tk, cv2, image, image_tk, capture, args):
        self.root, self.tk, self.cv2 = root, tk, cv2
        self.image, self.image_tk = image, image_tk
        self.capture = capture
        self.args = args
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if math.isfinite(fps) and 1 <= fps <= 120 else 30.0
        self.label = 'summon'
        self.ready = False
        self.closed = False
        self.deadline = None
        self.started = None
        self.recording = None
        self.samples = []
        self.counts = {
            label: sum(path.is_file() for path in (args.output / args.participant / label).glob('*.mp4'))
            for label in LABELS
        }
        self.photo = None

        root.title('Osmo 手势样本采集')
        root.configure(bg='#102032')
        root.geometry('1020x740')
        root.minsize(650, 500)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        root.protocol('WM_DELETE_WINDOW', self.close)

        font = ('Noto Sans CJK SC', 14)
        small_font = ('Noto Sans CJK SC', 12)
        tk.Label(root, text='Osmo 手势样本采集', font=('Noto Sans CJK SC', 22, 'bold'),
                 bg='#102032', fg='#f3f7fb', anchor='w').grid(row=0, sticky='ew', padx=18, pady=(10, 1))
        tk.Label(root, text=f'在蓝框内完成动作。每段建议约 {CLIP_SECONDS:g} 秒，录完一个动作后停止。'
                            '  数字 1–5 选类别，F9 开始或停止。',
                 font=small_font, bg='#102032', fg='#ccd9e6',
                 anchor='w').grid(row=1, sticky='ew', padx=18, pady=(1, 8))

        self.preview = tk.Canvas(root, bg='#080f18', highlightthickness=0)
        self.preview.grid(row=2, sticky='nsew', padx=18)
        self.preview_image = self.preview.create_image(0, 0, anchor='nw')
        self.guide = self.preview.create_rectangle(0, 0, 0, 0, outline='#56e0ff', width=3)

        options = tk.Frame(root, bg='#102032')
        options.grid(row=3, sticky='ew', padx=18, pady=(10, 5))
        self.label_buttons = {}
        for index, label in enumerate(LABELS, start=1):
            options.columnconfigure(index - 1, weight=1, uniform='classes')
            button = tk.Button(options, command=lambda item=label: self.select(item),
                               font=font, relief='flat', padx=4, pady=6)
            button.grid(row=0, column=index - 1, sticky='ew', padx=3)
            self.label_buttons[label] = button
            root.bind(str(index), lambda event, item=label: self.select(item))

        actions = tk.Frame(root, bg='#102032')
        actions.grid(row=4, sticky='ew', padx=21, pady=5)
        actions.columnconfigure((0, 1, 2), weight=1, uniform='actions')
        self.start_button = tk.Button(actions, text='开始录制', command=self.start,
                                      font=font, pady=7, bg='#08705c', fg='white')
        self.stop_button = tk.Button(actions, text='停止并保存', command=self.stop,
                                     font=font, pady=7, bg='#983b37', fg='white')
        self.finish_button = tk.Button(actions, text='完成采集', command=self.finish,
                                       font=font, pady=7, bg='#24486b', fg='white')
        for index, button in enumerate((self.start_button, self.stop_button, self.finish_button)):
            button.grid(row=0, column=index, padx=3, sticky='ew')
        root.bind('<KeyRelease-F9>', self.toggle_recording)

        self.status = tk.Label(root, text='正在打开 Osmo 预览…', bg='#102032', fg='#e3edf6',
                               font=font, anchor='w')
        self.status.grid(row=5, sticky='ew', padx=18, pady=(2, 10))
        self.update_controls()
        self.root.after(10, self.tick)

    def select(self, label):
        if self.deadline is None and self.recording is None:
            self.label = label
            self.update_controls()
        return 'break'

    def update_controls(self):
        idle = self.deadline is None and self.recording is None
        for index, (label, button) in enumerate(self.label_buttons.items(), start=1):
            selected = self.label == label
            button.configure(
                text=f'{index}  {LABELS[label]}  ·  {self.counts[label]}',
                bg='#9cecff' if selected else '#243b54',
                fg='#102032' if selected else '#f3f7fb',
                disabledforeground='#839bad', state='normal' if idle else 'disabled',
            )
        self.start_button.configure(state='normal' if self.ready and idle else 'disabled')
        self.stop_button.configure(
            text='取消倒计时' if self.deadline is not None else '停止并保存',
            state='disabled' if idle else 'normal',
        )
        self.finish_button.configure(state='normal' if idle else 'disabled')

    def start(self):
        if self.ready and self.deadline is None and self.recording is None:
            self.deadline = monotonic() + COUNTDOWN_SECONDS
            self.status.configure(text=f'{LABELS[self.label]}  ·  {COUNTDOWN_SECONDS} 秒后开始')
            self.update_controls()

    def stop(self):
        if self.deadline is not None:
            self.deadline = None
            self.status.configure(text='已取消倒计时')
        elif self.recording is not None:
            recording, self.recording = self.recording, None
            try:
                sample = recording.save(monotonic() - self.started)
                if sample is None:
                    self.status.configure(text=f'这一段太短。请录制至少 {MIN_CLIP_SECONDS:g} 秒。')
                else:
                    self.samples.append(sample)
                    self.counts[self.label] += 1
                    self.status.configure(
                        text=f'已保存 {LABELS[self.label]}  ·  {sample["seconds"]:.1f} 秒  ·  本次共 {len(self.samples)} 段',
                    )
            except (OSError, RuntimeError, ValueError, self.cv2.error) as error:
                self.status.configure(text=f'无法保存视频  ·  {error}')
        self.update_controls()

    def toggle_recording(self, _event):
        if self.deadline is not None or self.recording is not None:
            self.stop()
        else:
            self.start()
        return 'break'

    def show_preview(self, frame):
        cv2 = self.cv2
        height, width = frame.shape[:2]
        available_width, available_height = self.preview.winfo_width(), self.preview.winfo_height()
        scale = min(available_width / width, available_height / height)
        display_width, display_height = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (available_width - display_width) // 2, (available_height - display_height) // 2
        rgb = cv2.cvtColor(cv2.resize(frame, (display_width, display_height)), cv2.COLOR_BGR2RGB)
        self.photo = self.image_tk.PhotoImage(self.image.fromarray(rgb))
        self.preview.itemconfigure(self.preview_image, image=self.photo)
        self.preview.coords(self.preview_image, left, top)
        side = min(display_width, display_height) * CROP_FRACTION
        x, y = left + (display_width - side) / 2, top + (display_height - side) / 2
        self.preview.coords(self.guide, x, y, x + side, y + side)

    def tick(self):
        if self.capture is None:
            return
        try:
            ok, frame = self.capture.read()
        except self.cv2.error:
            ok = False
        if not ok:
            self.release_camera()
            self.status.configure(text='摄像头画面中断。已保存的样本可以通过「完成采集」提交。')
            self.update_controls()
            return

        self.show_preview(frame)
        if not self.ready:
            self.ready = True
            self.status.configure(text=f'预览已就绪  ·  {frame.shape[1]}×{frame.shape[0]}')
            self.update_controls()

        now = monotonic()
        try:
            if self.deadline is not None:
                remaining = self.deadline - now
                if remaining <= 0:
                    self.deadline = None
                    self.recording = Recording(
                        self.cv2, self.args.output, self.args.participant, self.label, self.fps,
                    )
                    self.started = now
                    self.update_controls()
                else:
                    self.status.configure(text=f'{LABELS[self.label]}  ·  {math.ceil(remaining)} 秒后开始')
            if self.recording is not None:
                elapsed = now - self.started
                self.recording.append(frame, elapsed)
                self.status.configure(text=f'● 正在录制 {LABELS[self.label]}  ·  {elapsed:.1f} 秒')
        except (OSError, RuntimeError, ValueError, self.cv2.error) as error:
            self.discard_recording()
            self.status.configure(text=f'录制失败  ·  {error}')
            self.update_controls()

        self.root.after(1, self.tick)

    def discard_recording(self):
        self.deadline = None
        if self.recording is not None:
            self.recording.discard()
            self.recording = None

    def release_camera(self):
        self.discard_recording()
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.ready = False

    def shutdown(self, status):
        if self.closed:
            return
        self.release_camera()
        write_session(self.args.session_file, self.args.output, self.args.participant, status, self.samples)
        self.closed = True

    def finish(self):
        if self.recording is not None or self.deadline is not None:
            return
        try:
            self.shutdown('finished')
        except OSError as error:
            self.status.configure(text=f'无法保存采集清单  ·  {error}')
            self.update_controls()
            return
        self.root.destroy()

    def close(self):
        self.shutdown('aborted')
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--participant', required=True)
    parser.add_argument('--session-file', type=Path, required=True, help='Path to a new session manifest')
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error('--camera must be a nonnegative index')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', args.participant):
        parser.error('--participant must start with a letter or digit and use only letters, digits, _ or -')
    if args.session_file.exists() or args.session_file.is_symlink():
        parser.error('--session-file already exists. Choose a new path.')

    try:
        import cv2
        import tkinter as tk
        from PIL import Image, ImageTk
    except ImportError as error:
        print(f'无法启动采集窗口  ·  {error}', file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            raise RuntimeError(f'无法打开摄像头 /dev/video{args.camera}')
        cv2.setNumThreads(1)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        capture.set(cv2.CAP_PROP_FPS, 30)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        root = tk.Tk()
        window = RecorderWindow(root, tk, cv2, Image, ImageTk, capture, args)
        try:
            root.mainloop()
        finally:
            window.shutdown('aborted')
    except (OSError, RuntimeError, tk.TclError, cv2.error) as error:
        print(f'无法继续采集  ·  {error}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        capture.release()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
