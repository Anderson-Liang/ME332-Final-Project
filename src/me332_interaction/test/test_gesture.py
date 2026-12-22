from types import SimpleNamespace
import unittest

from me332_interaction.gesture import ArmMotion, GestureRecognizer, extract_arms, landmark_record


class GestureTest(unittest.TestCase):
    def run_motion(self, samples):
        recognizer = GestureRecognizer()
        events = []
        for timestamp, arms in samples:
            event = recognizer.update(timestamp, arms)
            if event is not None:
                events.append(event)
        return events

    @staticmethod
    def frames(start, end, side="right", timestamp=0.0):
        for index in range(11):
            fraction = index / 10
            values = [a + fraction * (b - a) for a, b in zip(start, end)]
            yield timestamp + index * 0.07, {side: ArmMotion(*values)}

    def test_motion_commands_and_feature_evidence(self):
        motions = (
            ("stand", (0.35, -0.75, 0.0, 145), (0.45, 0.65, 0.0, 148)),
            ("crouch", (0.38, 0.63, 0.0, 145), (0.40, -0.65, 0.0, 155)),
            ("summon", (0.75, 0.25, -0.18, 155), (0.17, 0.28, 0.24, 85)),
            ("dismiss", (0.10, 0.22, 0.0, 103), (0.97, 0.25, 0.0, 157)),
        )
        for word, start, end in motions:
            with self.subTest(word=word):
                events = self.run_motion(self.frames(start, end, side="left"))
                self.assertEqual([event.command for event in events], [word])
                self.assertEqual(events[0].arm, "left")
                self.assertGreaterEqual(events[0].duration_seconds, 0.28)
                self.assertIn("delta_elevation", events[0].features)

    def test_static_pose_and_occlusion_do_not_trigger(self):
        static = (0.5, 0.7, 0.0, 145)
        self.assertEqual(self.run_motion(self.frames(static, static)), [])
        split = list(self.frames((0.4, -0.7, 0, 140), (0.4, 0.65, 0, 140)))
        for index in range(3, 8):
            split[index] = (split[index][0], {})
        self.assertEqual(self.run_motion(split), [])

    def test_diagonal_lift_and_sweep_is_ambiguous(self):
        diagonal = self.frames((0.10, -0.78, 0, 112), (1.02, 0.61, 0, 160))
        self.assertEqual(self.run_motion(diagonal), [])

    def test_opposed_simultaneous_vertical_commands_are_ambiguous(self):
        raising = self.frames((0.3, -0.65, 0, 150), (0.3, 0.65, 0, 150), "left")
        pressing = self.frames((0.3, 0.65, 0, 150), (0.3, -0.65, 0, 150), "right")
        combined = ((a[0], a[1] | b[1]) for a, b in zip(raising, pressing))
        self.assertEqual(self.run_motion(combined), [])

    def test_cooldown_prevents_repeated_events_during_same_motion(self):
        low = (0.35, -0.75, 0.0, 145)
        high = (0.45, 0.65, 0.0, 148)
        frames = list(self.frames(low, high))
        frames.extend(self.frames(high, low, timestamp=0.78))
        frames.extend(self.frames(low, high, timestamp=1.55))
        self.assertEqual([event.command for event in self.run_motion(frames)], ["stand"])

    def test_natural_raised_wave_with_hinged_wrist(self):
        values = (0.58, 0.68, 0.82, 0.91, 0.84, 0.72, 0.60, 0.55, 0.61, 0.74, 0.87)
        frames = (
            (index * 0.07, {"right": ArmMotion(0.56, 0.64, -0.13, 103, hand_outward=value)})
            for index, value in enumerate(values)
        )
        events = self.run_motion(frames)
        self.assertEqual([event.command for event in events], ["dismiss"])
        self.assertEqual(events[0].features["wave_axis"], "hand")
        self.assertGreaterEqual(events[0].features["wave_excursions"], 2)

    def test_small_or_low_horizontal_wrist_motion_is_rejected(self):
        motions = (
            ((0.60, 0.65, 0.58, 0.63, 0.60, 0.59, 0.62, 0.60), 0.64),
            ((0.55, 0.69, 0.86, 0.88, 0.72, 0.52, 0.48, 0.60), -0.44),
        )
        for values, elevation in motions:
            frames = (
                (index * 0.07, {"right": ArmMotion(0.56, elevation, -0.1, 105, hand_outward=value)})
                for index, value in enumerate(values)
            )
            self.assertEqual(self.run_motion(frames), [])

    def test_rotating_palm_can_wave_at_shoulder_height(self):
        samples = (
            (-0.10, -31), (0.01, -15), (0.10, 2), (0.17, 14), (0.22, 23),
            (0.25, 21), (0.23, 14), (0.21, 2), (0.17, -8), (0.16, -16),
            (0.09, -19), (-0.06, -26),
        )
        frames = (
            (index * 0.09, {"right": ArmMotion(
                0.72, wrist_height, -1.0, 110, hand_outward=0.74,
                hand_elevation=wrist_height + 0.25, hand_swing_degrees=angle,
            )})
            for index, (wrist_height, angle) in enumerate(samples)
        )
        events = self.run_motion(frames)
        self.assertEqual([event.command for event in events], ["dismiss"])
        self.assertEqual(events[0].features["wave_axis"], "hand_angle")
        self.assertGreater(events[0].features["hand_swing_range_degrees"], 35)
        self.assertGreater(events[0].features["start"]["hand_elevation"], 0.08)

    def test_low_palm_rotation_does_not_wave(self):
        frames = (
            (index * 0.10, {"right": ArmMotion(
                0.72, -0.40, -1.0, 110, hand_outward=0.74,
                hand_elevation=-0.15, hand_swing_degrees=angle,
            )})
            for index, angle in enumerate((-37, -18, 1, 22, 31, 20, 14, -2, -17, -29))
        )
        self.assertEqual(self.run_motion(frames), [])

    def test_held_upright_hand_at_upper_chest_invites_stand(self):
        elevations = (-1.42, -1.39, -1.25, -1.03, -0.80, -0.65, -0.59,
                      -0.58, -0.60, -0.59, -0.59, -0.58, -0.59)
        frames = (
            (i * 0.075, {"right": ArmMotion(
                0.20, elevation, -0.40, 127,
                hand_elevation=elevation + (-0.20 if i < 4 else 0.25),
                hand_extension_ratio=0.28,
            )})
            for i, elevation in enumerate(elevations)
        )
        events = self.run_motion(frames)
        self.assertEqual([event.command for event in events], ["stand"])
        self.assertEqual(events[0].features["command_cue"], "raised_hand_hold")

    def test_short_palm_down_press_and_lowering_an_upright_hand_are_distinct(self):
        for start_finger_height, expected in ((0.06, ["crouch"]), (0.24, [])):
            with self.subTest(expected=expected):
                frames = (
                    (i * 0.065, {"left": ArmMotion(
                        0.30, -0.60 - 0.06 * i, -0.60 + 0.03 * i, 104 + 2.6 * i,
                        hand_elevation=-0.60 - 0.06 * i + max(-0.12, start_finger_height - 0.013 * i),
                        hand_extension_ratio=0.29,
                    )})
                    for i in range(11)
                )
                events = self.run_motion(frames)
                self.assertEqual([event.command for event in events], expected)
                if events:
                    self.assertEqual(events[0].features["command_cue"], "palm_down_press")

    def test_curl_and_release_of_a_held_hand_invites_approach(self):
        lengths = (0.32, 0.30, 0.26, 0.18, 0.15, 0.17, 0.22,
                   0.28, 0.31, 0.28, 0.22, 0.17)
        frames = (
            (i * 0.067, {"left": ArmMotion(
                0.32, -0.57, -0.55, 105 + i * 0.9,
                hand_elevation=-0.46,
                hand_extension_ratio=length,
            )})
            for i, length in enumerate(lengths)
        )
        events = self.run_motion(frames)
        self.assertEqual([event.command for event in events], ["summon"])
        self.assertEqual(events[0].features["command_cue"], "finger_curl")

    def test_trace_retains_frame_geometry_when_no_pose_is_visible(self):
        result = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        trace = landmark_record(7, 280, 720, 1280, result, {})
        self.assertEqual(trace["timestamp_ms"], 280)
        self.assertEqual(trace["frame_size"], [1280, 720])
        self.assertEqual(trace["pose_count"], 0)
        self.assertEqual(trace["arms"], {})

    def test_body_coordinates_are_consistent_in_mirrored_view(self):
        landmarks = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=1.0) for _ in range(17)]
        for idx, x, y in (
            (11, 0.63, 0.4), (12, 0.37, 0.4),
            (13, 0.71, 0.40), (14, 0.29, 0.40),
            (15, 0.79, 0.28), (16, 0.21, 0.28),
        ):
            landmarks[idx].x, landmarks[idx].y = x, y
        result = SimpleNamespace(pose_landmarks=[landmarks], pose_world_landmarks=[])
        normal = extract_arms(result, 720, 1280)
        for point in landmarks:
            point.x = 1.0 - point.x
        mirrored = extract_arms(result, 720, 1280)
        self.assertEqual(set(normal), {"left", "right"})
        self.assertEqual(set(mirrored), {"left", "right"})
        for arm in normal:
            self.assertAlmostEqual(normal[arm].outward, mirrored[arm].outward)
            self.assertAlmostEqual(normal[arm].elevation, mirrored[arm].elevation)
            self.assertGreater(normal[arm].outward, 0.0)
            self.assertGreater(normal[arm].elevation, 0.0)
        result.pose_landmarks.append(landmarks)
        self.assertEqual(extract_arms(result, 720, 1280), {})


if __name__ == "__main__":
    unittest.main()
