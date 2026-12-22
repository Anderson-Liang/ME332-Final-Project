"""Regression tests for restoring the bundled project-trained models."""

from pathlib import Path
import tempfile
import unittest

from restore_project_models import MODELS, digest, restore


class RestoreProjectModelsTest(unittest.TestCase):
    def test_restores_all_models_and_is_idempotent(self):
        with tempfile.TemporaryDirectory(prefix="me332-models-") as temporary:
            root = Path(temporary)

            restore(root)
            for _, relative, expected in MODELS:
                self.assertEqual(digest(root / relative), expected)

            restore(root)
            for _, relative, expected in MODELS:
                self.assertEqual(digest(root / relative), expected)

    def test_conflict_preserves_existing_file_and_restores_nothing_else(self):
        with tempfile.TemporaryDirectory(prefix="me332-model-conflict-") as temporary:
            root = Path(temporary)
            first = root / MODELS[0][1]
            first.parent.mkdir(parents=True)
            original = b"user data that must not be overwritten"
            first.write_bytes(original)

            with self.assertRaisesRegex(ValueError, "Destination differs"):
                restore(root)

            self.assertEqual(first.read_bytes(), original)
            for _, relative, _ in MODELS[1:]:
                self.assertFalse((root / relative).exists())


if __name__ == "__main__":
    unittest.main()
