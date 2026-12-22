#!/usr/bin/env python3
"""Verify ignored runtime assets against the checked-in size and SHA-256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("assets.json")
FEATURES = ("voice", "gesture", "semantic", "rl", "rl-training")


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature",
        choices=("all", *FEATURES),
        default="all",
        help="check every listed feature or one selected feature",
    )
    args = parser.parse_args(argv)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    selected = [
        item for item in manifest["assets"]
        if args.feature == "all" or item["feature"] == args.feature
    ]
    failures = 0

    for item in selected:
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            print(f"INVALID  {item['path']}  unsafe manifest path")
            failures += 1
            continue
        path = ROOT / relative
        if not path.is_file():
            print(f"MISSING  {item['path']}")
            failures += 1
            continue
        actual_size = path.stat().st_size
        if actual_size != item["bytes"]:
            print(f"SIZE     {item['path']}  expected {item['bytes']}, got {actual_size}")
            failures += 1
            continue
        actual_digest = digest_file(path)
        if actual_digest != item["sha256"]:
            print(f"SHA256   {item['path']}  digest mismatch")
            failures += 1
            continue
        print(f"OK       {item['path']}")

    if failures:
        print(f"\nFailed {failures} of {len(selected)} asset checks.", file=sys.stderr)
        return 1
    print(f"\nVerified {len(selected)} assets for {args.feature}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
