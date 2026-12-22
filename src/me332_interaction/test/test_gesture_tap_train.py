import csv
from pathlib import Path

import pytest

from me332_interaction import gesture_tap_train
from me332_interaction.gesture_tap_config import CLASSES
from me332_interaction.gesture_tap_train import (
    Clip, ClipDataset, _cache_embeddings, load_splits, main, summarize_epoch,
)


def write_rgb_nhg(root, rows):
    root.mkdir()
    with (root / "metadata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("filename", "gesture", "participant", "take", "modality",
                         "video_path", "duration_sec", "fps", "width", "height"))
        for gesture, participant, modality in rows:
            filename = f"{gesture}_{participant}_01_{modality}.mp4"
            relative_path = Path(gesture, modality, "videos", filename)
            video = root / relative_path
            video.parent.mkdir(parents=True, exist_ok=True)
            video.touch()
            writer.writerow((filename, gesture, participant, "01", modality,
                             "\\".join(relative_path.parts), 2.3, 30.0, 640, 640))


def camera_clip(root, participant, label):
    clip = root / participant / label / "01.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.touch()
    return clip


def test_rgb_nhg_windows_paths_and_full_body_modality(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [
        ("come_here", "p01", "full_body"),
        ("come_here", "p01", "hand_only"),
    ])

    split = load_splits(root)

    assert len(split["train"]) == 1
    assert split["train"][0].path == (
        root / "come_here/full_body/videos/come_here_p01_01_full_body.mp4"
    )


def test_rgb_nhg_commands_and_other_gestures_keep_disjoint_participants(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [
        ("come_here", "p16", "full_body"),
        ("wave", "p17", "full_body"),
        ("raised_hand", "p20", "full_body"),
        ("palm_down_push", "p21", "full_body"),
        ("stop", "p26", "full_body"),
        ("fist", "p26", "full_body"),
    ])

    split = load_splits(root)

    assert {
        key: [(clip.participant, clip.label) for clip in clips]
        for key, clips in split.items()
    } == {
        "train": [("p16", "summon")],
        "validation": [("p17", "dismiss"), ("p20", "stand")],
        "heldout": [("p21", "crouch"), ("p26", "background"), ("p26", "background")],
    }


def test_camera_clips_are_only_in_training_split(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("come_here", "p21", "full_body")])
    camera_root = tmp_path / "camera"
    clip = camera_clip(camera_root, "person_a", "background")

    split = load_splits(root, camera_root)

    assert [sample.path for sample in split["train"]] == [clip]
    assert split["train"][0].participant == "camera:person_a"
    assert not split["validation"]
    assert {sample.participant for sample in split["heldout"]} == {"p21"}


def test_camera_and_rgb_nhg_participants_have_separate_namespaces(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("stop", "p21", "full_body")])
    camera_root = tmp_path / "camera"
    camera_clip(camera_root, "p21", "background")

    split = load_splits(root, camera_root)

    assert [clip.participant for clip in split["train"]] == ["camera:p21"]
    assert [clip.participant for clip in split["heldout"]] == ["p21"]


def test_camera_symlink_cannot_put_a_heldout_video_in_training(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("stop", "p21", "full_body")])
    camera_root = tmp_path / "camera"
    clip = camera_clip(camera_root, "person_a", "background")
    clip.unlink()
    clip.symlink_to(root / "stop/full_body/videos/stop_p21_01_full_body.mp4")

    with pytest.raises(ValueError, match="multiple splits"):
        load_splits(root, camera_root)


def test_camera_hardlink_cannot_put_a_heldout_video_in_training(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("stop", "p21", "full_body")])
    camera_root = tmp_path / "camera"
    clip = camera_clip(camera_root, "person_a", "background")
    clip.unlink()
    clip.hardlink_to(root / "stop/full_body/videos/stop_p21_01_full_body.mp4")

    with pytest.raises(ValueError, match="multiple splits"):
        load_splits(root, camera_root)


def test_rgb_nhg_rejects_unknown_gesture(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("com_here", "p01", "full_body")])

    with pytest.raises(ValueError, match="com_here"):
        load_splits(root)


def test_rgb_nhg_rejects_duplicate_record_in_same_split(tmp_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("wave", "p01", "full_body")] * 2)

    with pytest.raises(ValueError, match="duplicate take"):
        load_splits(root)


@pytest.mark.parametrize("relative_path", [
    "metadata.csv",
    "wave/full_body/videos/wave_p01_01_full_body.mp4",
    "wave/hand_only/videos/wave_p01_01_hand_only.mp4",
])
def test_checkpoint_cannot_replace_dataset_file(tmp_path, capsys, relative_path):
    root = tmp_path / "rgb"
    write_rgb_nhg(root, [("wave", "p01", "full_body"), ("wave", "p01", "hand_only")])
    protected = root / relative_path
    original = protected.read_bytes()

    with pytest.raises(SystemExit) as error:
        main(["--rgb-nhg", str(root), "--output", str(protected)])

    assert error.value.code == 1
    assert "conflicts with a dataset file" in capsys.readouterr().err
    assert protected.read_bytes() == original


def test_frozen_training_requires_pretrained_backbone(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main([
            "--rgb-nhg", str(tmp_path), "--output", str(tmp_path / "gesture.pt"),
            "--freeze-backbone", "--from-scratch",
        ])

    assert error.value.code == 2
    assert "--freeze-backbone requires ImageNet initialization" in capsys.readouterr().err


def test_feature_cache_requires_frozen_training(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main([
            "--rgb-nhg", str(tmp_path), "--output", str(tmp_path / "gesture.pt"),
            "--feature-cache", str(tmp_path / "cache"),
        ])

    assert error.value.code == 2
    assert "--feature-cache requires --freeze-backbone" in capsys.readouterr().err


def test_camera_training_weights_balance_classes_and_bound_source_ratio():
    rgb = [Clip(Path("rgb.mp4"), "background", "p01")] * 128
    for label in CLASSES[1:]:
        rgb.extend([Clip(Path("rgb.mp4"), label, "p01")] * 10)
    camera = [Clip(Path("camera.mp4"), label, "camera:osmo") for label in CLASSES]

    clips = rgb + camera
    weights = gesture_tap_train._training_weights(clips)

    assert all(
        sum(weight for clip, weight in zip(clips, weights) if clip.label == label)
        == pytest.approx(len(clips) / len(CLASSES))
        for label in CLASSES
    )
    assert 1 < weights[len(rgb)] / weights[0] <= 16
    assert weights[len(rgb) + 1] == pytest.approx(sum(weights[128:138]))
    assert gesture_tap_train._training_weights(rgb) == pytest.approx(
        [len(rgb) / (len(CLASSES) * 128)] * 128
        + [len(rgb) / (len(CLASSES) * 10)] * 40
    )


def test_prepare_features_can_omit_output_and_defaults_to_four_segments(tmp_path, monkeypatch):
    splits = {
        split: [Clip(tmp_path / f"{split}-{label}.mp4", label, participant) for label in CLASSES]
        for split, participant in zip(("train", "validation", "heldout"), ("p01", "p17", "p21"))
    }
    monkeypatch.setattr(gesture_tap_train, "load_splits", lambda *_: splits)
    received = []
    monkeypatch.setattr(gesture_tap_train, "_train", lambda args, *_: received.append(args))

    main([
        "--rgb-nhg", str(tmp_path), "--freeze-backbone", "--feature-cache", str(tmp_path / "cache"),
        "--prepare-features-only",
    ])
    main(["--rgb-nhg", str(tmp_path), "--output", str(tmp_path / "model.pt"),
          "--temporal-segments", "1"])

    prepare_args, train_args = received
    assert prepare_args.prepare_features_only
    assert prepare_args.output is None
    assert prepare_args.temporal_segments == 4
    assert train_args.temporal_segments == 1


def test_frozen_feature_cache_resumes_after_interruption(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    class TestBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = torch.nn.Linear(2, 5)

        def pooled_embeddings(self, clips):
            return clips * 2

    labels = ("background", "summon", "dismiss", "stand", "crouch")
    clips = []
    for index, label in enumerate(labels):
        path = tmp_path / f"{index}.mp4"
        path.write_text(str(index))
        clips.append(Clip(path, label, "p01"))

    decoded = []
    interrupt = True

    def read_clip(path):
        index = int(path.stem)
        if interrupt and index == 2:
            raise RuntimeError("interrupted")
        decoded.append(index)
        number = float(path.read_text())
        return torch.tensor([number, number + 1], dtype=torch.float32)

    model = TestBackbone()
    batches = DataLoader(ClipDataset(clips, read_clip), batch_size=2)
    device = torch.device("cpu")
    cache = tmp_path / "features"

    def extract(split="train", signature="test-backbone"):
        return _cache_embeddings(model, batches, split, device, cache, signature).tensors

    with pytest.raises(RuntimeError, match="interrupted"):
        extract()
    assert decoded == [0, 1]

    interrupt = False
    decoded.clear()
    embeddings, targets = extract()
    assert decoded == [2, 3, 4]
    assert embeddings.tolist() == [[0, 2], [2, 4], [4, 6], [6, 8], [8, 10]]
    assert targets.tolist() == [0, 1, 2, 3, 4]

    decoded.clear()
    extract()
    assert decoded == []

    extract(split="heldout")
    assert decoded == [0, 1, 2, 3, 4]

    decoded.clear()
    extract(signature="changed-backbone")
    assert decoded == [0, 1, 2, 3, 4]

    decoded.clear()
    clips[0].path.write_text("10")
    embeddings, targets = extract()
    assert decoded == [0, 1, 2, 3, 4]
    assert embeddings[0].tolist() == [20, 22]
    assert targets.tolist() == [0, 1, 2, 3, 4]


def test_joint_frozen_training_reuses_prepared_rgb_features(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    from me332_interaction import gesture_tap
    from torch.utils import data

    class TestBackbone(torch.nn.Module):
        def __init__(self, pretrained=True, temporal_segments=4):
            super().__init__()
            self.features = torch.nn.Identity()
            self.classifier = torch.nn.Linear(2, len(CLASSES))

        def pooled_embeddings(self, clips):
            return clips

    def load_model(path, device):
        model = TestBackbone().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        return model

    decoded = []

    def read_clip(path):
        decoded.append(path.name)
        return torch.tensor([0.0, 1.0])

    original_loader = data.DataLoader

    def no_workers(*args, **kwargs):
        kwargs["num_workers"] = 0
        return original_loader(*args, **kwargs)

    monkeypatch.setattr(data, "DataLoader", no_workers)
    monkeypatch.setattr(gesture_tap, "MobileNetV2TAP", TestBackbone)
    monkeypatch.setattr(gesture_tap, "read_clip", read_clip)
    monkeypatch.setattr(gesture_tap, "save_checkpoint", lambda model, path: torch.save(model.state_dict(), path))
    monkeypatch.setattr(gesture_tap, "load_checkpoint", load_model)

    def clips(source, participant):
        result = []
        for label in CLASSES:
            path = tmp_path / f"{source}-{label}.mp4"
            path.touch()
            result.append(Clip(path, label, participant))
        return result

    rgb_splits = {
        "train": clips("train", "p01"),
        "validation": clips("validation", "p17"),
        "heldout": clips("heldout", "p21"),
    }
    camera = clips("camera", "camera:osmo")

    def load_splits(_, camera_data):
        if camera_data is None:
            return rgb_splits
        return rgb_splits | {"train": rgb_splits["train"] + camera}

    monkeypatch.setattr(gesture_tap_train, "load_splits", load_splits)
    options = ["--rgb-nhg", str(tmp_path), "--device", "cpu", "--freeze-backbone", "--feature-cache",
               str(tmp_path / "cache"), "--epochs", "1"]

    main([*options, "--prepare-features-only"])
    assert decoded == [sample.path.name for split in rgb_splits.values() for sample in split]

    decoded.clear()
    output = tmp_path / "model.pt"
    main([*options, "--camera-data", str(tmp_path), "--output", str(output)])
    assert decoded == [sample.path.name for sample in camera]
    assert output.is_file()


def test_epoch_summary_counts_each_class_equally_in_macro_f1():
    result = summarize_epoch(0.25, [
        [4, 1, 0, 0, 0],
        [2, 1, 0, 0, 0],
        [0, 0, 1, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 0, 1],
    ])

    assert result["loss"] == 0.25
    assert result["accuracy"] == pytest.approx(8 / 11)
    assert result["macro_f1"] == pytest.approx((8 / 11 + 2 / 5 + 3) / 5)
    assert result["per_class"]["summon"] == pytest.approx({
        "precision": 1 / 2, "recall": 1 / 3, "f1": 2 / 5, "support": 3,
    })
