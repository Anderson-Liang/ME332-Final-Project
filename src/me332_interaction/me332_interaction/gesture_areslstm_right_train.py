"""Fit the right-palm gesture profile from newly labelled Osmo recordings."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .gesture_areslstm import HAND_VALID_INDICES, WINDOW_FRAMES
from .gesture_areslstm_right import (
    RightAResLSTM, load_right_checkpoint, mirror_left_as_right, save_right_checkpoint,
    warm_start_right_model,
)
from .gesture_areslstm_train import (
    WindowedClip, _clip_metrics, _event_metrics, _progress, _tracks, _windows,
)
from .gesture_tap_config import CLASSES
from .gesture_tap_train import _camera_clips


def mirror_left_track(track):
    return replace(track, features=mirror_left_as_right(track.features))


def split_originals(clips, seed):
    """Keep every window of an original video in one split."""
    rng = np.random.default_rng(seed)
    train, validation, heldout = [], [], []
    counts = Counter(clip.label for clip in clips)
    has_validation = all(counts[name] >= 3 for name in CLASSES)
    for label in CLASSES:
        group = sorted((clip for clip in clips if clip.label == label), key=lambda clip: clip.path)
        rng.shuffle(group)
        if len(group) >= 2:
            heldout.append(group.pop())
        if has_validation:
            validation.append(group.pop())
        train.extend(group)
    return train, validation, heldout


def training_windows(clips, tracks):
    result = []
    for clip in clips:
        windows = _windows(tracks[clip], None)
        if clip.label != 'background':
            tracked = (windows[:, :, HAND_VALID_INDICES[1]] > 0.5).sum(axis=1)
            windows = windows[tracked >= WINDOW_FRAMES // 2]
            if not len(windows):
                _progress(stage='dropped_untracked_training_clip', clip=str(clip.path), label=clip.label)
                continue
        result.append(WindowedClip(clip, windows))
    return result


def batches_for(real, mirrored, args):
    mixed = real + mirrored
    if {sample.clip.label for sample in mixed} != set(CLASSES):
        raise ValueError('Training needs a usable recording in every action class and background')
    class_counts = Counter(sample.clip.label for sample in mixed)
    real_counts = Counter(sample.clip.label for sample in real)
    weights, labels = [], []
    for group, is_real in ((real, True), (mirrored, False)):
        for sample in group:
            label = sample.clip.label
            real_count = real_counts[label]
            mirror_count = class_counts[label] - real_count
            if real_count and mirror_count:
                weight = (0.8 / real_count) if is_real else (0.2 / mirror_count)
            else:
                weight = 1 / class_counts[label]
            count = len(sample.windows)
            labels.extend([CLASSES.index(label)] * count)
            weights.extend([weight / count] * count)
    tensor = torch.from_numpy(np.concatenate([sample.windows for sample in mixed]))
    dataset = torch.utils.data.TensorDataset(tensor, torch.tensor(labels))
    sampler = torch.utils.data.WeightedRandomSampler(weights, args.samples_per_epoch, replacement=True)
    return torch.utils.data.DataLoader(dataset, batch_size=64, sampler=sampler)


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    real = list(_camera_clips(args.camera_data)) if args.camera_data else []
    old = list(_camera_clips(args.mirror_camera)) if args.mirror_camera else []
    originals = real + old
    if len({clip.path.resolve() for clip in originals}) != len(originals):
        raise ValueError('Real and mirror data must contain distinct original videos')
    if real and set(CLASSES) - {clip.label for clip in real}:
        _progress(stage='incomplete_real_labels',
                  missing=sorted(set(CLASSES) - {clip.label for clip in real}))
    real_train, real_validation, real_heldout = split_originals(real, args.seed)
    old_train, old_validation, old_heldout = split_originals(old, args.seed)
    if real:
        # The older mirrored examples are only used for fitting. All reported
        # validation and held-out accuracy comes from newly recorded right hands.
        old_train, old_validation, old_heldout = old, [], []
    clips = real_train + real_validation + real_heldout + old_train + old_validation + old_heldout
    tracks = _tracks(clips, args)
    for clip in old:
        if clip.label != 'background':
            tracks[clip] = mirror_left_track(tracks[clip])

    real_windows = training_windows(real_train, tracks)
    mirror_windows = training_windows(old_train, tracks)
    batches = batches_for(real_windows, mirror_windows, args)
    validation = [WindowedClip(c, _windows(tracks[c], None)) for c in real_validation + old_validation]
    heldout_clips = real_heldout if real else old_heldout
    heldout = [WindowedClip(c, _windows(tracks[c], None)) for c in heldout_clips]
    _progress(stage='splits', real_train=len(real_windows), mirrored_train=len(mirror_windows),
              validation=len(validation), heldout=len(heldout))

    model = warm_start_right_model(args.initialize) if args.initialize else RightAResLSTM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    history = []
    best_key, best_epoch = (-float('inf'), -float('inf')), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for features, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(features)
        train_loss = total_loss / args.samples_per_epoch
        metrics = _clip_metrics(model, validation, 'cpu', 64)[0] if validation else None
        key = (metrics['macro_f1'], -metrics['loss']) if metrics else (0, epoch)
        if key > best_key:
            best_key, best_epoch = key, epoch
            save_right_checkpoint(model, args.checkpoint)
        row = dict(epoch=epoch, train_loss=train_loss, validation=metrics, best_epoch=best_epoch)
        history.append(row)
        _progress(stage='epoch', **row)
        if epoch - best_epoch >= 5:
            break

    report = {
        'checkpoint': str(args.checkpoint), 'best_epoch': best_epoch, 'epochs': len(history),
        'real_training': Counter(sample.clip.label for sample in real_windows),
        'mirrored_training': Counter(sample.clip.label for sample in mirror_windows
                                     if sample.clip.label != 'background'),
        'reused_background': sum(sample.clip.label == 'background' for sample in mirror_windows),
        'heldout_source': 'new_right_hand' if real else 'reflected_left_hand',
        'history': history,
    }
    if heldout:
        model = load_right_checkpoint(args.checkpoint)
        metrics, predictions = _clip_metrics(model, heldout, 'cpu', 64)
        report['heldout'] = {'metrics': metrics, 'clips': predictions}
        report['events'] = _event_metrics(model, heldout_clips, tracks, 'cpu', 64)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.report.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    temporary.replace(args.report)
    _progress(stage='done', checkpoint=str(args.checkpoint), best_epoch=best_epoch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera-data', type=Path, help='new labelled right-hand Osmo originals')
    parser.add_argument('--mirror-camera', type=Path, help='reviewed left-hand originals for reflection')
    parser.add_argument('--initialize', type=Path, help='compatible earlier A-ResLSTM weights')
    parser.add_argument('--hand-model', type=Path, default=Path('models/hand_landmarker.task'))
    parser.add_argument('--pose-model', type=Path, default=Path('models/pose_landmarker_lite.task'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--samples-per-epoch', type=int, default=1024)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=332)
    parser.add_argument('--lr', type=float, default=0.00025)
    args = parser.parse_args(argv)
    if not args.camera_data and not args.mirror_camera:
        parser.error('provide --camera-data or --mirror-camera')
    if min(args.epochs, args.samples_per_epoch, args.workers, args.torch_threads) < 1:
        parser.error('epochs, samples, workers and threads must be positive')
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error('learning rate must be positive and finite')
    try:
        fit(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
