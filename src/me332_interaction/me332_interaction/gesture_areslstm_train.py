"""Train the landmark A-ResLSTM on RGB-NHG and original camera recordings."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .gesture_tap_config import CLASSES
from .gesture_tap_train import Clip, load_splits, summarize_epoch


@dataclass(frozen=True)
class LandmarkTrack:
    features: np.ndarray
    frame_numbers: np.ndarray
    fps: float


@dataclass(frozen=True)
class WindowedClip:
    clip: Clip
    windows: np.ndarray


def _progress(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def _camera_annotations(review_path, camera_clips):
    """Read existing trims and pilot reservations keyed by their original videos."""
    by_path = {clip.path.resolve(): clip for clip in camera_clips}
    annotation = json.loads(review_path.read_text(encoding="utf-8"))
    holdouts = set()
    ranges = defaultdict(set)
    for row in annotation["evaluation"]:
        path = Path(row["source"]).resolve()
        if path not in by_path or row["label"] != by_path[path].label:
            raise ValueError(f"Review holdout does not match an original --camera-data clip: {path}")
        holdouts.add(path)
    for row in annotation["clips"]:
        path = Path(row["source"]).resolve()
        if path not in by_path or row["label"] != by_path[path].label:
            raise ValueError(f"Review row does not match an original --camera-data clip: {path}")
        frames = row.get("source_frames")
        if frames is not None:
            start, stop = frames
            if not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start < stop:
                raise ValueError(f"Invalid reviewed frame range in {path}: {frames}")
            ranges[path].add((start, stop))
    return holdouts, {path: sorted(spans) for path, spans in ranges.items()}


def training_splits(rgb_nhg, camera_data=None, camera_review=None, public_limit=None):
    splits = load_splits(rgb_nhg, camera_data)
    camera_clips = [clip for clip in splits["train"] if clip.source == "camera"]
    holdouts, ranges = set(), {}
    if camera_review is not None:
        holdouts, ranges = _camera_annotations(camera_review, camera_clips)
    elif camera_clips:
        for label in CLASSES:
            originals = sorted(clip.path.resolve() for clip in camera_clips if clip.label == label)
            if len(originals) >= 2:
                holdouts.add(originals[-1])
    splits["camera_heldout"] = [clip for clip in camera_clips if clip.path.resolve() in holdouts]
    splits["train"] = [clip for clip in splits["train"] if clip.path.resolve() not in holdouts]

    if public_limit is not None:
        for split, clips in splits.items():
            counts = Counter()
            selected = []
            for clip in clips:
                if clip.source == "camera" or counts[clip.label] < public_limit:
                    selected.append(clip)
                    counts[clip.label] += int(clip.source == "rgb_nhg")
            splits[split] = selected
    return splits, ranges


def _cache_signature(hand_model, pose_model):
    from . import gesture_areslstm

    digest = hashlib.sha256(Path(gesture_areslstm.__file__).read_bytes())
    for path in (hand_model, pose_model):
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    # Bump this version when sampling or the cache format changes.
    digest.update(b"areslstm-track-v1")
    return digest.hexdigest()


def _cache_path(root, signature, video):
    stat = video.stat()
    key = f"{video.resolve()}\n{stat.st_size}\n{stat.st_mtime_ns}"
    return root / signature / (hashlib.sha256(key.encode()).hexdigest() + ".npz")


def _read_track(path):
    from .gesture_areslstm import FEATURE_SIZE

    with np.load(path, allow_pickle=False) as content:
        features = content["features"]
        numbers = content["frame_numbers"]
        fps = float(content["fps"])
    if (features.ndim != 2 or features.shape[1] != FEATURE_SIZE or not len(features)
            or features.dtype != np.float32 or not np.isfinite(features).all()
            or numbers.shape != (len(features),) or numbers.dtype.kind != "i"
            or numbers[0] != 0 or np.any(np.diff(numbers) <= 0)
            or not math.isfinite(fps) or fps <= 0):
        raise ValueError(f"Invalid landmark cache in {path}")
    return LandmarkTrack(features, numbers, fps)


def _write_track(path, track):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, features=track.features, frame_numbers=track.frame_numbers, fps=track.fps)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _extract_track(video, hand_model, pose_model):
    import cv2

    from .gesture_areslstm import LandmarkExtractor, SAMPLE_HZ

    params = [cv2.CAP_PROP_N_THREADS, 1] if hasattr(cv2, "CAP_PROP_N_THREADS") else []
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, params)
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot decode video {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid frame rate for {video}: {fps}")
        features, frame_numbers = [], []
        frame_number, next_tick, previous_ms = -1, 0, -1
        with LandmarkExtractor(hand_model, pose_model) as extractor:
            while capture.grab():
                frame_number += 1
                timestamp = frame_number / fps
                ticks = timestamp * SAMPLE_HZ + 1e-9
                if ticks < next_tick:
                    continue
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read frame {frame_number} of {video}")
                previous_ms = max(previous_ms + 1, round(timestamp * 1000))
                observation = extractor.extract(frame, previous_ms)
                features.append(np.asarray(observation.features, dtype=np.float32).copy())
                frame_numbers.append(frame_number)
                next_tick = math.floor(ticks) + 1
        if not features:
            raise ValueError(f"No frames decoded from {video}")
        return LandmarkTrack(np.stack(features), np.asarray(frame_numbers, dtype=np.int64), fps)
    finally:
        capture.release()


def _extract_job(video, path, hand_model, pose_model):
    try:
        track = _extract_track(video, hand_model, pose_model)
        _write_track(path, track)
    except (ValueError, RuntimeError, OSError) as exc:
        raise RuntimeError(f"Landmark extraction failed for {video}: {exc}") from exc


def _initialize_extractor():
    import cv2

    cv2.setNumThreads(1)


def _tracks(clips, args):
    from zipfile import BadZipFile

    from .gesture_areslstm import HAND_VALID_INDICES

    signature = _cache_signature(args.hand_model, args.pose_model)
    tracks, pending = {}, []
    for clip in clips:
        path = _cache_path(args.cache, signature, clip.path)
        try:
            tracks[clip] = _read_track(path)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            pending.append((clip, path))
    _progress(stage="landmarks", videos=len(clips), cached=len(tracks), pending=len(pending))

    # Let camera-only runs and resumed public runs report their progress independently.
    for source in ("camera", "rgb_nhg"):
        jobs = [(clip, path) for clip, path in pending if clip.source == source]
        if jobs and args.workers == 1:
            _initialize_extractor()
            for index, (clip, path) in enumerate(jobs, start=1):
                _extract_job(clip.path, path, args.hand_model, args.pose_model)
                tracks[clip] = _read_track(path)
                if index == len(jobs) or index % 25 == 0:
                    _progress(stage="landmarks", source=source, done=index, total=len(jobs))
        elif jobs:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs)),
                                     mp_context=multiprocessing.get_context("spawn"),
                                     initializer=_initialize_extractor) as pool:
                futures = {pool.submit(_extract_job, clip.path, path, args.hand_model, args.pose_model):
                           (clip, path) for clip, path in jobs}
                try:
                    for index, future in enumerate(as_completed(futures), start=1):
                        future.result()
                        clip, path = futures[future]
                        tracks[clip] = _read_track(path)
                        if index == len(jobs) or index % 25 == 0:
                            _progress(stage="landmarks", source=source, done=index, total=len(jobs))
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise

        for label in CLASSES:
            group = [tracks[clip] for clip in clips if clip.source == source and clip.label == label]
            if group:
                frames = sum(len(track.features) for track in group)
                with_hand = sum(int(track.features[:, HAND_VALID_INDICES].any(axis=1).sum())
                                for track in group)
                _progress(stage="landmark_coverage", source=source, label=label,
                          videos=len(group), frames=frames, hand_frames=with_hand)
    return tracks


def _windows(track, spans):
    from .gesture_areslstm import WINDOW_FRAMES, WINDOW_STRIDE

    starts = set()
    if spans:
        for begin, end in spans:
            first, stop = np.searchsorted(track.frame_numbers, [begin, end])
            last = stop - WINDOW_FRAMES
            if first <= last:
                starts.update(range(first, last + 1, WINDOW_STRIDE))
                starts.add(last)
        if not starts:
            return None
    else:
        last = len(track.features) - WINDOW_FRAMES
        if last < 0:
            return np.pad(track.features, ((-last, 0), (0, 0)), mode="edge")[None]
        starts.update(range(0, last + 1, WINDOW_STRIDE))
        starts.add(last)
    return np.stack([track.features[start:start + WINDOW_FRAMES] for start in sorted(starts)])


def _window_splits(splits, tracks, ranges):
    datasets = {}
    for split, clips in splits.items():
        samples = []
        for clip in clips:
            selected = _windows(tracks[clip], ranges.get(clip.path.resolve()))
            if selected is None:
                raise ValueError(f"Reviewed ranges are shorter than a model window in {clip.path}")
            samples.append(WindowedClip(clip, selected))
        datasets[split] = samples
        _progress(stage="windows", split=split, videos=len(samples),
                  windows=sum(len(sample.windows) for sample in samples))
    return datasets


def _balanced_windows(samples, camera_weight):
    import torch

    clip_counts = Counter((sample.clip.source, sample.clip.label) for sample in samples)
    classes = defaultdict(set)
    for source, label in clip_counts:
        classes[source].add(label)
    source_weights = {source: 1.0 for source in classes}
    if len(source_weights) == 2:
        source_weights = {"camera": camera_weight, "rgb_nhg": 1 - camera_weight}

    features = torch.from_numpy(np.concatenate([sample.windows for sample in samples]))
    labels, weights = [], []
    for sample in samples:
        source, label, windows = sample.clip.source, sample.clip.label, len(sample.windows)
        labels.extend([CLASSES.index(label)] * windows)
        weight = source_weights[source] / (len(classes[source]) * clip_counts[source, label] * windows)
        weights.extend([weight] * windows)
    return torch.utils.data.TensorDataset(features, torch.tensor(labels)), weights


def _clip_metrics(model, samples, device, batch_size):
    import torch

    confusion = [[0] * len(CLASSES) for _ in CLASSES]
    predictions, loss = [], 0.0
    with torch.inference_mode():
        model.eval()
        # Batch across videos so validation does not pay per-video model overhead.
        features = torch.from_numpy(np.concatenate([sample.windows for sample in samples]))
        probabilities = torch.cat([model(batch.to(device)).softmax(dim=1).cpu()
                                   for batch in features.split(batch_size)])
        offset = 0
        for sample in samples:
            count = len(sample.windows)
            scores = probabilities[offset:offset + count].mean(dim=0)
            offset += count
            target = CLASSES.index(sample.clip.label)
            prediction = int(scores.argmax().item())
            confusion[target][prediction] += 1
            loss -= math.log(max(float(scores[target]), 1e-12))
            predictions.append({"video": str(sample.clip.path), "label": sample.clip.label,
                                "prediction": CLASSES[prediction], "confidence": float(scores[prediction])})
    return summarize_epoch(loss / len(samples), confusion), predictions


def _event_metrics(model, clips, tracks, device, batch_size):
    import torch

    from .gesture_areslstm import HAND_VALID_INDICES, SAMPLE_HZ, WINDOW_FRAMES, WINDOW_STRIDE
    from .gesture_areslstm_preview import EventGate

    settings = {"confidence": 0.70, "release_confidence": 0.45, "confirm_count": 2,
                "release_count": 2, "cooldown": 0.60}
    results, background_seconds = [], 0.0
    hand_indices = HAND_VALID_INDICES[1:] if getattr(model, "uses_right_hand", False) else HAND_VALID_INDICES
    with torch.inference_mode():
        model.eval()
        for clip in clips:
            track = tracks[clip]
            timestamps = track.frame_numbers / track.fps
            breaks = np.flatnonzero(np.diff(timestamps) > 4 / SAMPLE_HZ) + 1
            boundaries = [0, *breaks, len(timestamps)]
            gate = EventGate(**settings)
            events, evaluated_seconds = [], 0.0
            for start, end in zip(boundaries, boundaries[1:]):
                gate.clear_evidence()
                stops = range(start + WINDOW_FRAMES - 1, end, WINDOW_STRIDE)
                if not stops:
                    continue
                evaluated_seconds += timestamps[stops[-1]] - timestamps[stops[0]]
                features = torch.from_numpy(np.stack([
                    track.features[stop - WINDOW_FRAMES + 1:stop + 1] for stop in stops
                ]))
                scores = torch.cat([model(batch.to(device)).softmax(dim=1).cpu()
                                    for batch in features.split(batch_size)])
                for stop, result in zip(stops, scores):
                    confidence, predicted = result.max(dim=0)
                    timestamp = timestamps[stop]
                    valid = track.features[stop, list(hand_indices)].any()
                    command = gate.update(timestamp, CLASSES[int(predicted)], float(confidence), bool(valid))
                    if command:
                        events.append({"timestamp": float(timestamp), "command": command,
                                       "confidence": float(confidence)})
            if clip.label == "background":
                background_seconds += evaluated_seconds
            results.append({"video": str(clip.path), "label": clip.label, "events": events})

    false_events = sum(event["command"] != result["label"]
                       for result in results for event in result["events"])
    background_events = sum(len(result["events"]) for result in results if result["label"] == "background")
    commands = [result for result in results if result["label"] != "background"]
    correct = [sum(event["command"] == result["label"] for event in result["events"]) for result in commands]
    metrics = {"settings": settings, "clips": len(results), "expected_commands": len(commands),
               "commands_detected": sum(count > 0 for count in correct),
               "duplicate_commands": sum(max(0, count - 1) for count in correct),
               "wrong_or_background_events": false_events, "background_events": background_events,
               "background_evaluated_seconds": float(background_seconds),
               "background_events_per_minute": (float(60 * background_events / background_seconds)
                                                if background_seconds > 0 else None)}
    _progress(stage="event_evaluation", split="camera_heldout", **metrics)
    return {"metrics": metrics, "clips": results}


def _train(args, datasets, tracks=None):
    import torch

    from .gesture_areslstm import AResLSTM, load_checkpoint, save_checkpoint

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    dataset, weights = _balanced_windows(datasets["train"], args.camera_weight)
    sampler = torch.utils.data.WeightedRandomSampler(weights, args.samples_per_epoch, replacement=True)
    batches = torch.utils.data.DataLoader(dataset, args.batch_size, sampler=sampler)
    model = AResLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
    best, best_epoch, history = (-math.inf, -math.inf), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, labels in batches:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(features)
        validation, _ = _clip_metrics(model, datasets["validation"], device, args.batch_size)
        scheduler.step(validation["loss"])
        score = (validation["macro_f1"], -validation["loss"])
        if score > best:
            best, best_epoch = score, epoch
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(model, args.checkpoint)
        metrics = {"epoch": epoch, "train_loss": total_loss / len(sampler),
                   "validation": validation, "best_epoch": best_epoch}
        history.append(metrics)
        _progress(stage="epoch", **metrics)
        if epoch - best_epoch >= args.patience:
            break

    model = load_checkpoint(args.checkpoint).to(device)
    reports = {}
    for split in ("heldout", "camera_heldout"):
        if datasets[split]:
            metrics, predictions = _clip_metrics(model, datasets[split], device, args.batch_size)
            reports[split] = {"metrics": metrics, "clips": predictions}
            _progress(stage="clip_evaluation", split=split, **metrics)
    if datasets["camera_heldout"] and tracks is not None:
        camera_clips = [sample.clip for sample in datasets["camera_heldout"]]
        reports["camera_heldout_events"] = _event_metrics(model, camera_clips, tracks, device, args.batch_size)
    return {"checkpoint": str(args.checkpoint), "device": str(device), "best_epoch": best_epoch,
            "history": history, "evaluation": reports}


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected an integer of at least one")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb-nhg", required=True, type=Path, help="RGB-NHG Root directory")
    parser.add_argument("--camera-data", type=Path, help="original clips in <participant>/<class>/*.mp4")
    parser.add_argument("--camera-review", type=Path, help="review JSON with original frame ranges and holdouts")
    parser.add_argument("--hand-model", required=True, type=Path)
    parser.add_argument("--pose-model", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="output checkpoint")
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="write clip predictions and training metrics as JSON")
    parser.add_argument("--extract-only", action="store_true", help="populate the feature cache without training")
    parser.add_argument("--public-limit-per-class", type=_positive_int, help="limit public clips per class and split")
    parser.add_argument("--workers", type=_positive_int, default=6, help="landmark extraction worker processes")
    parser.add_argument("--torch-threads", type=_positive_int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=_positive_int, default=30)
    parser.add_argument("--patience", type=_positive_int, default=5)
    parser.add_argument("--batch-size", type=_positive_int, default=64)
    parser.add_argument("--samples-per-epoch", type=_positive_int, default=2048)
    parser.add_argument("--camera-weight", type=float, default=0.35, help="camera fraction in mixed training batches")
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=332)
    args = parser.parse_args(argv)
    if args.camera_review and not args.camera_data:
        parser.error("--camera-review requires --camera-data")
    if not args.extract_only and not args.checkpoint:
        parser.error("--checkpoint is required unless running with --extract-only")
    if not 0 < args.camera_weight < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--camera-weight must be between zero and one and --lr must be positive")
    try:
        splits, ranges = training_splits(args.rgb_nhg, args.camera_data, args.camera_review,
                                         args.public_limit_per_class)
        counts = {split: Counter(clip.label for clip in clips) for split, clips in splits.items()}
        for split in ("train", "validation", "heldout"):
            missing = set(CLASSES) - counts[split].keys()
            if missing:
                raise ValueError(f"{split} needs clips for {', '.join(sorted(missing))}")
        _progress(stage="splits", counts=counts)
        clips = [clip for members in splits.values() for clip in members]
        tracks = _tracks(clips, args)
        if args.extract_only:
            return
        report = _train(args, _window_splits(splits, tracks, ranges), tracks)
        report["counts"] = counts
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _progress(stage="done", checkpoint=str(args.checkpoint), best_epoch=report["best_epoch"])
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
