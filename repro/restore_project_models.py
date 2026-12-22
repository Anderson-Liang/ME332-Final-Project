#!/usr/bin/env python3
"""Restore the locally trained inference models without overwriting files."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MODELS = (
    (
        "gesture_areslstm_right.pt",
        "models/gesture_areslstm_right.pt",
        "5a7b2f4e6a2e3d66de02bc31836be92a5e02e3983ab703b2594da42f70ba47c9",
    ),
    (
        "maze.lora.gguf",
        "models/qwen3_5_4b_standard_maze_lora/20261214_epoch1/maze.lora.gguf",
        "5f0c7e5e4d35b9390618d89cf701eec9a6b5fb5f960f7648992640dc4be8c9f3",
    ),
    (
        "combined.lora.gguf",
        "models/qwen3_5_4b_combined_lora/rtx3070ti_epoch1/combined.lora.gguf",
        "df59641cfca9c3cd1b12cd95c15c70078d0e84ecd2f945d5989b7bdb55b6f222",
    ),
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def restore(target):
    assets = HERE / "project-trained-assets"
    # Validate every input and existing destination before creating any files.
    for name, dest, expected in MODELS:
        source = assets / name
        path = target / dest
        if not source.is_file() or digest(source) != expected:
            raise ValueError(f"Missing or corrupt bundled model: {source}")
        if path.exists() and (not path.is_file() or digest(path) != expected):
            raise ValueError(f"Destination differs, preserving existing file: {path}")
    for name, dest, expected in MODELS:
        source = assets / name
        path = target / dest
        if path.exists():
            print(f"OK       {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".model-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                with source.open("rb") as original:
                    shutil.copyfileobj(original, stream)
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            if digest(temporary) != expected:
                raise ValueError(f"Copy failed integrity check: {path}")
            os.link(temporary, path)  # Atomic and refuses to replace a concurrent file.
        finally:
            temporary.unlink(missing_ok=True)
        print(f"RESTORED {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-root", type=Path, default=PROJECT)
    args = parser.parse_args()
    try:
        restore(args.target_root.resolve())
    except (OSError, ValueError) as exc:
        print(f"Restore failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
