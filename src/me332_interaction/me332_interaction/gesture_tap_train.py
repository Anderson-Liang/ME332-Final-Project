"""Train a MobileNetV2-TAP gesture classifier with RGB-NHG and optional camera clips."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile

from .gesture_tap_config import CLASSES, RGB_NHG_COMMANDS


RGB_NHG_SPLITS = {
    "train": tuple(f"p{index:02d}" for index in range(1, 17)),
    "validation": tuple(f"p{index:02d}" for index in range(17, 21)),
    "heldout": tuple(f"p{index:02d}" for index in range(21, 27)),
}
RGB_NHG_BACKGROUND = frozenset({
    "fist", "go", "ok_sign", "peace_sign", "point_left", "point_right", "stop", "thumbs_down",
    "thumbs_up",
})
MAX_SOURCE_WEIGHT_RATIO = 16


@dataclass(frozen=True)
class Clip:
    path: Path
    label: str
    participant: str

    @property
    def source(self) -> str:
        return "camera" if self.participant.startswith("camera:") else "rgb_nhg"


def _rgb_nhg_clips(root: Path):
    metadata = root / "metadata.csv"
    fields = {"gesture", "participant", "take", "modality", "video_path"}
    seen_takes = set()
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        missing = fields.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{metadata} is missing columns: {', '.join(sorted(missing))}")
        for row in rows:
            if any(not row[field] for field in fields):
                raise ValueError(f"{metadata}:{rows.line_num} is missing required data")
            if row["modality"] != "full_body":
                continue
            participant, gesture, take = row["participant"], row["gesture"], row["take"]
            if gesture not in RGB_NHG_COMMANDS and gesture not in RGB_NHG_BACKGROUND:
                raise ValueError(f"{metadata}:{rows.line_num} has unknown gesture {gesture!r}")
            take_id = (participant, gesture, take)
            if take_id in seen_takes:
                raise ValueError(f"{metadata}:{rows.line_num} has a duplicate take {take_id}")
            seen_takes.add(take_id)
            relative_path = PureWindowsPath(row["video_path"])
            if relative_path.anchor or ".." in relative_path.parts:
                raise ValueError(f"{metadata}:{rows.line_num} has an invalid relative video path")
            path = root.joinpath(*relative_path.parts)
            if not path.is_file():
                raise FileNotFoundError(f"Missing RGB-NHG video {path}")
            yield Clip(path, RGB_NHG_COMMANDS.get(gesture, "background"), participant)


def _camera_clips(root: Path):
    paths = sorted(
        path for path in root.glob("*/*/*") if path.suffix.lower() == ".mp4" and path.is_file()
    )
    if not paths:
        raise ValueError(f"No camera clips found under {root}/<participant>/<class>/*.mp4")
    for path in paths:
        participant, label, _ = path.relative_to(root).parts
        if label not in CLASSES:
            raise ValueError(
                f"Unknown camera class {label!r} in {path}. Use one of {', '.join(CLASSES)}."
            )
        yield Clip(path, label, f"camera:{participant}")


def load_splits(rgb_nhg: Path, camera_data: Path | None = None) -> dict[str, list[Clip]]:
    split_by_participant = {
        participant: split for split, participants in RGB_NHG_SPLITS.items()
        for participant in participants
    }
    splits: dict[str, list[Clip]] = {split: [] for split in RGB_NHG_SPLITS}
    for clip in _rgb_nhg_clips(rgb_nhg):
        split = split_by_participant.get(clip.participant)
        if split is None:
            raise ValueError(f"Unknown RGB-NHG participant {clip.participant!r} in {clip.path}")
        splits[split].append(clip)
    if camera_data is not None:
        splits["train"].extend(_camera_clips(camera_data))

    seen_files: dict[tuple[int, int], tuple[str, Path]] = {}
    for split, clips in splits.items():
        for clip in clips:
            stat = clip.path.stat()
            identity = (stat.st_dev, stat.st_ino)
            previous = seen_files.get(identity)
            if previous is not None:
                previous_split, previous_path = previous
                if previous_split == split:
                    raise ValueError(
                        f"Duplicate videos {previous_path} and {clip.path} in the {split} split"
                    )
                raise ValueError(
                    f"The same video appears in multiple splits "
                    f"({previous_split}: {previous_path}, {split}: {clip.path})"
                )
            seen_files[identity] = (split, clip.path)
    return splits


class ClipDataset:
    def __init__(self, clips, read_clip):
        self.clips = clips
        self.read_clip = read_clip

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        clip = self.clips[index]
        return self.read_clip(clip.path), CLASSES.index(clip.label)


class WeightedTrainingDataset:
    def __init__(self, dataset, weights):
        self.dataset = dataset
        self.weights = weights

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        clip, target = self.dataset[index]
        return clip, target, self.weights[index]


def _training_weights(clips: list[Clip]) -> list[float]:
    """Share each class's loss across sources, with a bounded per-clip weight ratio."""
    class_counts = Counter(clip.label for clip in clips)
    source_counts = Counter((clip.source, clip.label) for clip in clips)
    class_weight = len(clips) / len(CLASSES)
    weights = {}
    for (source, label), source_count in source_counts.items():
        other_count = class_counts[label] - source_count
        ratio = max(1 / MAX_SOURCE_WEIGHT_RATIO, min(MAX_SOURCE_WEIGHT_RATIO, other_count / source_count))
        weights[source, label] = class_weight * ratio / (ratio * source_count + other_count)
    return [weights[clip.source, clip.label] for clip in clips]


def summarize_epoch(loss: float, confusion: list[list[int]]) -> dict:
    """Summarize a confusion matrix whose rows are true classes."""
    per_class = {}
    correct = 0
    for index, label in enumerate(CLASSES):
        true_positives = confusion[index][index]
        support = sum(confusion[index])
        predicted = sum(row[index] for row in confusion)
        correct += true_positives
        per_class[label] = {
            "precision": true_positives / predicted if predicted else 0.0,
            "recall": true_positives / support if support else 0.0,
            "f1": 2 * true_positives / (predicted + support) if predicted + support else 0.0,
            "support": support,
        }
    return {
        "loss": loss,
        "accuracy": correct / sum(row["support"] for row in per_class.values()),
        "macro_f1": sum(row["f1"] for row in per_class.values()) / len(CLASSES),
        "per_class": per_class,
        "confusion": confusion,
    }


def _run_epoch(model, batches, criterion, device, optimizer=None):
    import torch

    training = optimizer is not None
    model.train(training)
    classes = len(CLASSES)
    loss_sum = torch.zeros((), device=device)
    confusion = torch.zeros((classes, classes), dtype=torch.int64, device=device)
    with torch.set_grad_enabled(training):
        for clips, targets, *weights in batches:
            clips = clips.to(device)
            targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(clips)
            losses = criterion(logits, targets)
            if weights:
                losses = losses * weights[0].to(device)
            if training:
                losses.mean().backward()
                optimizer.step()
            loss_sum += losses.detach().sum()
            indices = classes * targets + logits.detach().argmax(dim=1)
            confusion += torch.bincount(indices, minlength=classes ** 2).reshape(classes, classes)
    return summarize_epoch(loss_sum.item() / len(batches.dataset), confusion.tolist())


def _feature_cache_directory(root, split, batches, device, signature):
    identities = []
    for clip in batches.dataset.clips:
        path = clip.path.resolve()
        stat = path.stat()
        identities.append((str(path), stat.st_size, stat.st_mtime_ns, clip.label))
    key = json.dumps({
        "format": 1,
        "features": signature,
        "device": str(device),
        "classes": CLASSES,
        "batch_size": batches.batch_size,
        "clips": identities,
    }, sort_keys=True).encode("utf-8")
    directory = root / split / hashlib.sha256(key).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_feature_shard(path, shape, expected_labels):
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as data:
            embeddings, labels = data["embeddings"], data["labels"]
    except (OSError, EOFError, BadZipFile, KeyError, TypeError, ValueError):
        return None
    if (embeddings.dtype != np.float32 or embeddings.shape != shape
            or not np.isfinite(embeddings).all() or labels.dtype != np.int64
            or not np.array_equal(labels, expected_labels)):
        return None
    return embeddings, labels


def _write_feature_shard(path, embeddings, labels):
    import numpy as np

    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, embeddings=embeddings.numpy(), labels=labels.numpy())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _cache_embeddings(model, batches, split, device, cache_root=None, signature=None):
    import torch
    from torch.utils.data import DataLoader, Subset, TensorDataset

    model.eval()
    embeddings, labels = [], []
    total = len(batches.dataset)
    processed = 0
    directory = None
    if cache_root is not None:
        directory = _feature_cache_directory(cache_root, split, batches, device, signature)
        for start in range(0, total, batches.batch_size):
            stop = min(start + batches.batch_size, total)
            expected_labels = [
                CLASSES.index(clip.label) for clip in batches.dataset.clips[start:stop]
            ]
            shard = _read_feature_shard(
                directory / f"{start:08d}.npz",
                (stop - start, model.classifier.in_features), expected_labels,
            )
            if shard is None:
                break
            features, targets = shard
            embeddings.append(torch.from_numpy(features))
            labels.append(torch.from_numpy(targets))
            processed = stop
        if processed:
            print(json.dumps({"feature_extraction": split, "clips": processed,
                              "total": total, "cached_clips": processed}), flush=True)
            if processed == total:
                return TensorDataset(torch.cat(embeddings), torch.cat(labels))
            batches = DataLoader(
                Subset(batches.dataset, range(processed, total)), batch_size=batches.batch_size,
                num_workers=batches.num_workers, generator=batches.generator,
            )

    next_progress = (processed // 50 + 1) * 50
    with torch.no_grad():
        for clips, targets in batches:
            features = model.pooled_embeddings(clips.to(device)).cpu()
            if directory is not None:
                _write_feature_shard(directory / f"{processed:08d}.npz", features, targets)
            embeddings.append(features)
            labels.append(targets)
            processed += len(targets)
            if processed >= next_progress or processed == total:
                print(json.dumps({"feature_extraction": split, "clips": processed, "total": total}),
                      flush=True)
                next_progress += 50
    return TensorDataset(torch.cat(embeddings), torch.cat(labels))


def _train(args, splits, counts):
    import torch
    from torch.utils.data import ConcatDataset, DataLoader

    from .gesture_tap import (
        MobileNetV2TAP, checkpoint_metadata, load_checkpoint, read_clip, resolve_device,
        save_checkpoint,
    )

    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads()))
    decode_workers = 0
    if args.freeze_backbone and device.type == "cpu":
        import cv2

        cv2.setNumThreads(1)
        decode_workers = 2
    torch.manual_seed(332)
    train_sources = {
        source: [clip for clip in splits["train"] if clip.source == source]
        for source in ("rgb_nhg", "camera")
    }
    train_clips = train_sources["rgb_nhg"] + train_sources["camera"]
    source_counts = {
        split: {
            source: Counter(clip.label for clip in clips if clip.source == source)
            for source in train_sources
        }
        for split, clips in splits.items()
    }
    pretrained = not args.from_scratch
    print(json.dumps({"device": str(device), "pretrained": pretrained,
                      "frozen_backbone": args.freeze_backbone, "class_counts": counts,
                      "class_counts_by_source": source_counts,
                      "temporal_segments": args.temporal_segments}), flush=True)
    model = MobileNetV2TAP(pretrained=pretrained, temporal_segments=args.temporal_segments).to(device)
    cache_signature = None
    if args.feature_cache is not None:
        import cv2
        import torchvision

        from . import gesture_tap

        cache_signature = {
            "architecture": checkpoint_metadata(args.temporal_segments),
            "implementation": hashlib.sha256(Path(gesture_tap.__file__).read_bytes()).hexdigest(),
            "weights": gesture_tap.MobileNet_V2_Weights.IMAGENET1K_V1.url,
            "opencv": cv2.__version__,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
        }

    def extract_embeddings(backbone, split, clips):
        batches = DataLoader(
            ClipDataset(clips, read_clip), batch_size=args.batch_size, num_workers=decode_workers,
            generator=torch.Generator().manual_seed(332),
        )
        return _cache_embeddings(backbone, batches, split, device, args.feature_cache, cache_signature)

    train_dataset = ClipDataset(train_clips, read_clip)
    validation_dataset = ClipDataset(splits["validation"], read_clip)
    batch_size = args.batch_size
    epoch_model = model
    learning_rate = 1e-4 if pretrained else 1e-3
    if args.freeze_backbone:
        model.features.requires_grad_(False)
        if device.type == "cpu":
            model.features.to(memory_format=torch.channels_last)
        train_cache_splits = {
            split: clips for split, clips in (
                ("train", train_sources["rgb_nhg"]), ("train_camera", train_sources["camera"]),
            ) if clips
        }
        if args.prepare_features_only:
            for split, clips in train_cache_splits.items():
                extract_embeddings(model, split, clips)
            for split in ("validation", "heldout"):
                extract_embeddings(model, split, splits[split])
            print(json.dumps({"prepared_feature_cache": str(args.feature_cache)}), flush=True)
            return

        epoch_model = model.classifier
        learning_rate = 3e-3
        batch_size = 64
        train_dataset = ConcatDataset([
            extract_embeddings(model, split, clips) for split, clips in train_cache_splits.items()
        ])
        validation_dataset = extract_embeddings(model, "validation", splits["validation"])
    weights = torch.tensor(_training_weights(train_clips), dtype=torch.float32)
    train_batches = DataLoader(
        WeightedTrainingDataset(train_dataset, weights), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(332),
    )
    validation_batches = DataLoader(validation_dataset, batch_size=batch_size)
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.AdamW(epoch_model.parameters(), lr=learning_rate)
    best_f1 = -1.0
    best_epoch = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gesture-tap-", dir=args.output.parent) as working_dir:
        checkpoint = Path(working_dir) / "best.pt"
        for epoch in range(1, args.epochs + 1):
            train = _run_epoch(epoch_model, train_batches, criterion, device, optimizer)
            validation = _run_epoch(epoch_model, validation_batches, criterion, device)
            if validation["macro_f1"] > best_f1:
                save_checkpoint(model, checkpoint)
                best_f1 = validation["macro_f1"]
                best_epoch = epoch
            print(json.dumps({"epoch": epoch, "train": train, "validation": validation}), flush=True)

        del optimizer, epoch_model, model
        best_model = load_checkpoint(checkpoint, device)
        heldout_dataset = ClipDataset(splits["heldout"], read_clip)
        if args.freeze_backbone:
            if device.type == "cpu":
                best_model.features.to(memory_format=torch.channels_last)
            heldout_dataset = extract_embeddings(best_model, "heldout", splits["heldout"])
            best_model = best_model.classifier
        heldout_batches = DataLoader(heldout_dataset, batch_size=batch_size)
        heldout = _run_epoch(best_model, heldout_batches, criterion, device)
        checkpoint.replace(args.output)
    print(
        json.dumps({"checkpoint": str(args.output), "best_epoch": best_epoch, "heldout": heldout}),
        flush=True,
    )


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-nhg", required=True, type=Path,
                        help="extracted RGB-NHG directory containing metadata.csv")
    parser.add_argument("--output", type=Path,
                        help="path to the best .pt checkpoint")
    parser.add_argument("--camera-data", type=Path,
                        help="optional training clips in <participant>/<class>/*.mp4")
    parser.add_argument("--epochs", type=_positive_int, default=12)
    parser.add_argument("--batch-size", type=_positive_int, default=2)
    parser.add_argument("--temporal-segments", choices=(1, 4), type=int, default=4,
                        help="number of chronological frame groups to average (default: 4)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--from-scratch", action="store_true",
                        help="initialize without downloading ImageNet weights")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="cache pooled ImageNet features and train only the gesture classifier")
    parser.add_argument("--feature-cache", type=Path,
                        help="save and resume pooled features in this directory")
    parser.add_argument("--prepare-features-only", action="store_true",
                        help="cache pooled features without fitting or saving a classifier")
    args = parser.parse_args(argv)
    if args.freeze_backbone and args.from_scratch:
        parser.error("--freeze-backbone requires ImageNet initialization")
    if args.feature_cache is not None and not args.freeze_backbone:
        parser.error("--feature-cache requires --freeze-backbone")
    if args.prepare_features_only and args.feature_cache is None:
        parser.error("--prepare-features-only requires --feature-cache")
    if not args.prepare_features_only and args.output is None:
        parser.error("--output is required for training")

    try:
        splits = load_splits(args.rgb_nhg, args.camera_data)
        if not args.prepare_features_only:
            output_path = args.output.resolve()
            metadata_path = (args.rgb_nhg / "metadata.csv").resolve()
            video_paths = {clip.path.resolve() for clips in splits.values() for clip in clips}
            mp4_output = ".mp4" in {args.output.suffix.lower(), output_path.suffix.lower()}
            if output_path == metadata_path or output_path in video_paths or (
                mp4_output and output_path.is_file()
            ):
                raise ValueError(f"Checkpoint output {args.output} conflicts with a dataset file")
        counts = {split: Counter(clip.label for clip in clips) for split, clips in splits.items()}
        for split, class_counts in counts.items():
            missing = set(CLASSES).difference(class_counts)
            if missing:
                raise ValueError(
                    f"The {split} split needs clips for {', '.join(sorted(missing))}"
                )
        _train(args, splits, counts)
    except ImportError as exc:
        parser.exit(1, f"{parser.prog}: install PyTorch, torchvision and OpenCV ({exc})\n")
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
