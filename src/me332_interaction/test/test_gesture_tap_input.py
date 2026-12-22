from threading import Event
from types import SimpleNamespace
import unittest

from me332_interaction.gesture_tap_input import CameraWindows, CommandGate, SlidingClip


class CommandGateTest(unittest.TestCase):
    def test_commands_need_consecutive_confident_agreement(self):
        gate = CommandGate()
        verdicts = [
            ("background", 0.95), ("stand", 0.96), ("stand", 0.40),
            ("stand", 0.94), ("dismiss", 0.95), ("stand", 0.96), ("stand", 0.95),
        ]
        events = [
            gate.update(index * 0.25, prediction, confidence)
            for index, (prediction, confidence) in enumerate(verdicts)
        ]
        self.assertEqual(events, [None] * 6 + ["stand"])

    def test_holds_and_transitions_stay_latched_until_confident_background(self):
        gate = CommandGate()
        verdicts = [
            ("summon", 0.97), ("summon", 0.97), ("summon", 0.97), ("summon", 0.97),
            ("summon", 0.97), ("summon", 0.97), ("crouch", 0.95), ("crouch", 0.95),
            ("background", 0.50), ("background", 0.96), ("crouch", 0.95),
            ("background", 0.95), ("background", 0.95), ("crouch", 0.95), ("crouch", 0.95),
        ]
        events = [
            gate.update(index * 0.25, prediction, confidence)
            for index, (prediction, confidence) in enumerate(verdicts)
        ]
        self.assertEqual(
            [(index, event) for index, event in enumerate(events) if event],
            [(1, "summon"), (14, "crouch")],
        )

    def test_command_votes_during_cooldown_do_not_count(self):
        gate = CommandGate()
        verdicts = ["stand", "stand", "background", "background", "stand", "stand", "stand"]
        events = [gate.update(index * 0.25, prediction, 0.95) for index, prediction in enumerate(verdicts)]
        self.assertEqual(events, [None, "stand", None, None, None, None, "stand"])

    def test_agreement_cannot_cross_a_gap_in_predictions(self):
        gate = CommandGate()
        self.assertIsNone(gate.update(2.0, "dismiss", 0.95))
        self.assertIsNone(gate.update(5.0, "dismiss", 0.95))
        self.assertEqual(gate.update(5.25, "dismiss", 0.95), "dismiss")

    def test_overlapping_windows_can_agree_at_reduced_inference_rate(self):
        gate = CommandGate()
        self.assertIsNone(gate.update(2.0, "dismiss", 0.95))
        self.assertEqual(gate.update(3.0, "dismiss", 0.95), "dismiss")


class SlidingClipTest(unittest.TestCase):
    def test_windows_sample_sixteen_frames_over_two_seconds_and_slide(self):
        clips = SlidingClip()
        windows = [
            window
            for index in range(71)
            if (window := clips.push(index / 30, index)) is not None
        ]
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].frames, tuple(range(0, 61, 4)))
        self.assertEqual(windows[1].frames, tuple(range(8, 69, 4)))
        self.assertAlmostEqual(windows[0].begin_seconds, 0.0)
        self.assertAlmostEqual(windows[0].end_seconds, 2.0)
        self.assertAlmostEqual(windows[1].begin_seconds, 8 / 30)

    def test_camera_gap_cannot_mix_frames_from_separate_recording_intervals(self):
        clips = SlidingClip()
        for index in range(50):
            self.assertIsNone(clips.push(index / 30, "before gap"))
        after_gap = [
            window
            for index in range(61)
            if (window := clips.push(4 + index / 30, "after gap")) is not None
        ]
        self.assertEqual(len(after_gap), 1)
        self.assertEqual(after_gap[0].frames, ("after gap",) * 16)
        self.assertAlmostEqual(after_gap[0].begin_seconds, 4.0)


class CameraWindowsTest(unittest.TestCase):
    def test_slow_consumer_gets_newest_window_and_camera_disconnect(self):
        allow_capture = Event()
        last_window_ready = Event()
        allow_disconnect = Event()

        class Capture:
            next_frame = 0
            released = False

            def read(self):
                index = self.next_frame
                self.next_frame += 1
                if index == 61 and not allow_capture.wait(2):
                    raise RuntimeError("timed out waiting for first window to be consumed")
                if index == 125:
                    last_window_ready.set()
                    allow_disconnect.wait(2)
                    return False, None
                return True, index

            def release(self):
                self.released = True

        capture = Capture()
        with CameraWindows(capture, source=0, clock=lambda frame: (frame - 1) / 30) as stream:
            windows = iter(stream)
            try:
                self.assertEqual(next(windows)[0], 61)
                allow_capture.set()
                self.assertTrue(last_window_ready.wait(2))
                frame, window = next(windows)
                self.assertEqual(frame, 125)
                self.assertEqual(window.frames, tuple(range(64, 125, 4)))
            finally:
                allow_capture.set()
                allow_disconnect.set()
            with self.assertRaisesRegex(RuntimeError, "Camera 0 stopped returning frames"):
                next(windows)
        self.assertTrue(capture.released)

    def test_camera_disconnect_invalidates_a_pending_window(self):
        frames = iter(range(69))
        released = Event()

        def read():
            frame = next(frames, None)
            return frame is not None, frame

        capture = SimpleNamespace(read=read, release=released.set)
        with CameraWindows(capture, source=0, clock=lambda frame: (frame - 1) / 30) as stream:
            self.assertTrue(released.wait(2))
            with self.assertRaisesRegex(RuntimeError, "Camera 0 stopped returning frames"):
                next(iter(stream))
