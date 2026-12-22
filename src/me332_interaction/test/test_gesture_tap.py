import importlib.util
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("cv2", "torch", "torchvision")),
    "requires the optional MobileNetV2-TAP dependencies",
)
class GestureTAPTest(unittest.TestCase):
    def test_all_frames_are_normalized_in_rgb_order(self):
        import numpy as np
        import torch

        from me332_interaction.gesture_tap import clip_tensor
        from me332_interaction.gesture_tap_config import CLIP_FRAMES

        red = np.full((20, 40, 3), (0, 0, 255), dtype=np.uint8)
        clip = clip_tensor([red] * CLIP_FRAMES)

        self.assertEqual(clip.shape, (CLIP_FRAMES, 3, 224, 224))
        expected = torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225])
        torch.testing.assert_close(clip[:, :, 0, 0], expected.expand(CLIP_FRAMES, 3))

    def test_temporal_average_and_checkpoint_round_trip(self):
        import torch

        from me332_interaction.gesture_tap import MobileNetV2TAP, load_checkpoint, save_checkpoint

        torch.set_num_threads(1)
        model = MobileNetV2TAP().eval()
        clip = torch.rand(1, 2, 3, 64, 64)
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            checkpoint = Path(directory) / "models" / "gesture.pt"
            logits = model(clip)
            save_checkpoint(model, checkpoint)
            payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(payload["version"], 1)
            self.assertNotIn("temporal_segments", payload)
            loaded = load_checkpoint(checkpoint, torch.device("cpu"))
            self.assertEqual(logits.shape, (1, 5))
            self.assertFalse(loaded.training)
            torch.testing.assert_close(loaded(clip.flip(1)), logits)

    def test_loads_a_version_one_checkpoint_without_temporal_segments(self):
        import torch

        from me332_interaction.gesture_tap import MobileNetV2TAP, load_checkpoint

        model = MobileNetV2TAP().eval()
        legacy_payload = {
            "architecture": "mobilenet_v2_tap",
            "version": 1,
            "classes": ["background", "summon", "dismiss", "stand", "crouch"],
            "clip_frames": 16,
            "clip_seconds": 2.0,
            "image_size": 224,
            "resize_size": 256,
            "state_dict": model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "legacy.pt"
            torch.save(legacy_payload, checkpoint)
            loaded = load_checkpoint(checkpoint, "cpu")

        self.assertEqual(loaded.temporal_segments, 1)
        torch.testing.assert_close(loaded.classifier.weight, model.classifier.weight)

    def test_four_segments_pool_adjacent_frames_in_chronological_order(self):
        import torch

        from me332_interaction.gesture_tap import MobileNetV2TAP

        model = MobileNetV2TAP(temporal_segments=4)
        model.features = torch.nn.Identity()
        frames = torch.arange(16, dtype=torch.float32).reshape(1, 16, 1, 1, 1)
        clip = frames.expand(1, 16, 1280, 1, 1)
        batch = torch.cat((clip, clip.flip(1)))

        actual = model.pooled_embeddings(batch)

        expected = torch.tensor([[1.5, 5.5, 9.5, 13.5], [13.5, 9.5, 5.5, 1.5]])
        self.assertEqual(actual.shape, (2, 5120))
        torch.testing.assert_close(actual, expected.repeat_interleave(1280, dim=1))

    def test_four_segment_checkpoint_round_trip(self):
        import torch

        from me332_interaction.gesture_tap import MobileNetV2TAP, load_checkpoint, save_checkpoint

        torch.set_num_threads(1)
        model = MobileNetV2TAP(temporal_segments=4).eval()
        clip = torch.rand(1, 16, 3, 64, 64)
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            checkpoint = Path(directory) / "four_segments.pt"
            save_checkpoint(model, checkpoint)
            payload = torch.load(checkpoint, weights_only=True)
            self.assertEqual(payload["version"], 2)
            self.assertEqual(payload["temporal_segments"], 4)
            loaded = load_checkpoint(checkpoint, "cpu")
            self.assertEqual(loaded.temporal_segments, 4)
            self.assertFalse(loaded.training)
            torch.testing.assert_close(loaded(clip), model(clip))

            payload["temporal_segments"] = 1
            torch.save(payload, checkpoint)
            with self.assertRaisesRegex(ValueError, "Incompatible MobileNetV2-TAP checkpoint"):
                load_checkpoint(checkpoint, "cpu")

    def test_empty_checkpoint_has_an_actionable_error(self):
        from me332_interaction.gesture_tap import load_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "empty.pt"
            checkpoint.touch()
            with self.assertRaisesRegex(ValueError, "Cannot read MobileNetV2-TAP checkpoint"):
                load_checkpoint(checkpoint, "cpu")
