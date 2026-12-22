"""Offline tests for model downloads and the installer's confirmation boundary."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import pytest

import setup_environment as setup


def asset(path, data, **extra):
    return dict(feature="gesture", path=path, bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest(), **extra)


def project(root, items, archives=None):
    (root / "repro").mkdir()
    (root / "repro/assets.json").write_text(json.dumps({
        "assets": items, "archives": archives or {},
    }))


def fake_web(monkeypatch, files):
    def fetch(request, **kwargs):
        data = files[request.full_url]
        response = io.BytesIO(data)
        response.geturl = lambda: request.full_url
        response.getcode = lambda: 200
        response.headers = {}
        return response
    monkeypatch.setattr("urllib.request.urlopen", fetch)


def test_full_and_perception_install_models_only_after_consent():
    assert set(setup.installation_plan("full").model_features) == {
        "semantic", "voice", "gesture", "rl", "rl-training"}
    assert set(setup.installation_plan("perception").model_features) == {"voice", "gesture"}
    assert not setup.installation_plan("core").model_features


def test_decline_and_dry_run_do_not_download_or_write(tmp_path, monkeypatch, capsys):
    project(tmp_path, [asset("models/task", b"data", source="https://example.com/task")])
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    fake_web(monkeypatch, {})
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert setup.main(["--models-only", "gesture", "--dry-run"]) == 0
    assert "https://example.com/task" in capsys.readouterr().out
    assert setup.main(["--models-only", "gesture"]) == 0
    assert not (tmp_path / "models").exists()


def test_models_only_restores_bundle_downloads_and_skips_verified_files(tmp_path, monkeypatch):
    url = "https://example.com/model"
    project(tmp_path, [asset("models/hand.task", b"hand", source=url),
                       asset("models/right.pt", b"right", bundled="repro/right.pt"),
                       dict(asset("models/voice", b"voice"), feature="voice")])
    (tmp_path / "repro/right.pt").write_bytes(b"right")
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    fake_web(monkeypatch, {url: b"hand"})
    monkeypatch.setattr("sys.stdin", io.StringIO("y\n"))
    assert setup.main(["--models-only", "gesture"]) == 0
    assert (tmp_path / "models/hand.task").read_bytes() == b"hand"
    assert (tmp_path / "models/right.pt").read_bytes() == b"right"
    assert not (tmp_path / "models/voice").exists()
    fake_web(monkeypatch, {})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 0


@pytest.mark.parametrize("wrong", [b"bad", b"xxxx", b"excess"])
def test_invalid_download_is_never_published(tmp_path, monkeypatch, wrong):
    url = "https://example.com/task"
    project(tmp_path, [asset("models/task", b"data", source=url)])
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    fake_web(monkeypatch, {url: wrong})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 1
    assert not (tmp_path / "models/task").exists()
    partials = list((tmp_path / "models").glob(".task.*.part"))
    assert len(partials) == 1
    assert partials[0].stat().st_size <= len(b"data")


def test_conflict_is_detected_before_writing_other_assets(tmp_path, monkeypatch):
    url = "https://example.com/task"
    project(tmp_path, [asset("models/one", b"data", source=url),
                       asset("models/two", b"good", source=url)])
    (tmp_path / "models").mkdir()
    existing = tmp_path / "models/two"
    existing.write_bytes(b"mine")
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    fake_web(monkeypatch, {})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 1
    assert existing.read_bytes() == b"mine"
    assert not (tmp_path / "models/one").exists()


@pytest.mark.parametrize("bad", ["../out", "/tmp/out", "models/link/out"])
def test_paths_cannot_escape_project(tmp_path, monkeypatch, bad):
    project(tmp_path, [asset(bad, b"x", source="https://example.com/task")])
    (tmp_path / "models").mkdir()
    (tmp_path / "models/link").symlink_to(tmp_path.parent, target_is_directory=True)
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    fake_web(monkeypatch, {})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 1


def test_archive_checks_hash_extracts_allowlist_and_creates_version_link(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:bz2") as tar:
        for name in ["pack/llama-server", "pack/lib.so.1.2", "pack/unsupported", "../out"]:
            info = tarfile.TarInfo(name)
            info.size = 3
            tar.addfile(info, io.BytesIO(b"bin"))
    url = "https://example.com/release"
    items = [
        asset(".local/llama.cpp/llama-server", b"bin", archive="pack", executable=True),
        asset(".local/llama.cpp/lib.so.1.2", b"bin", archive="pack", soname="lib.so.1"),
    ]
    metadata = asset("unused", archive.getvalue(), source=url, prefix="pack")
    project(tmp_path, items, {"pack": metadata})
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)
    fake_web(monkeypatch, {url: b"incorrect"})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 1
    target = tmp_path / ".local/llama.cpp"
    assert not (target / "llama-server").exists()
    fake_web(monkeypatch, {url: archive.getvalue()})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 0
    assert (target / "llama-server").stat().st_mode & 0o100
    assert (target / "lib.so.1").read_bytes() == b"bin"
    assert not (target / "unsupported").exists()
    assert not (tmp_path / "out").exists()
    (target / "lib.so.1").unlink()
    fake_web(monkeypatch, {})
    assert setup.main(["--models-only", "gesture", "--yes"]) == 0
    assert (target / "lib.so.1").read_bytes() == b"bin"


def test_large_download_resumes_from_checked_partial_chunk(tmp_path, monkeypatch):
    url = "https://example.com/large"
    data = b"complete-large-model"
    item = asset("models/model.gguf", data, source=url)
    (tmp_path / "models").mkdir()
    partial = tmp_path / "models" / f".model.gguf.{item['sha256'][:12]}.part"
    partial.write_bytes(data[:7])
    project(tmp_path, [item])
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)

    def fetch(request, **kwargs):
        assert request.headers.get("Range") == "bytes=7-"
        response = io.BytesIO(data[7:])
        response.geturl = lambda: url
        response.getcode = lambda: 206
        response.headers = {"Content-Range": f"bytes 7-{len(data)-1}/{len(data)}"}
        return response

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    assert setup.main(["--models-only", "gesture", "--yes"]) == 0
    assert (tmp_path / "models/model.gguf").read_bytes() == data
    assert not partial.exists()


def test_bad_range_keeps_partial_and_does_not_publish_target(tmp_path, monkeypatch):
    url = "https://example.com/model"
    data = b"correct contents"
    item = asset("models/model", data, source=url)
    (tmp_path / "models").mkdir()
    partial = tmp_path / "models" / f".model.{item['sha256'][:12]}.part"
    partial.write_bytes(b"safe existing partial")
    project(tmp_path, [item])
    monkeypatch.setattr(setup, "PROJECT_ROOT", tmp_path)

    def fetch(request, **kwargs):
        response = io.BytesIO(data)
        response.geturl = lambda: url
        response.getcode = lambda: 206
        response.headers = {"Content-Range": "bytes 999-1000/1001"}
        return response

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    assert setup.main(["--models-only", "gesture", "--yes"]) == 1
    assert partial.read_bytes() == b"safe existing partial"
    assert not (tmp_path / "models/model").exists()
