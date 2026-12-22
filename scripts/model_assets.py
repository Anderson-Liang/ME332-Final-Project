"""Prepare the selected, hash-pinned ME332 inference assets without pip or sudo."""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request


FEATURES = ("gesture", "voice", "semantic", "rl", "rl-training")
BLOCK = 1024 * 1024


def _path(root, relative):
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts or not name.name:
        raise ValueError(f"不安全的资产路径 {relative}")
    path = root / name
    if not path.parent.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError(f"拒绝写入外部目录或符号链接 {relative}")
    return path


def _verify(path, spec):
    if path.is_file() and path.stat().st_size == spec["bytes"]:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]:
                return
    raise ValueError(f"大小或 SHA-256 不符，保留原文件 {path}")


def _copy_checked(source, output, spec):
    digest = hashlib.sha256()
    size = 0
    while block := source.read(BLOCK):
        size += len(block)
        if size > spec["bytes"]:
            raise ValueError("文件超过清单大小")
        digest.update(block)
        output.write(block)
        if size % (128 * BLOCK) == 0:
            print(f"  已读取 {size // BLOCK} / {spec['bytes'] // BLOCK} MiB", flush=True)
    if size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
        raise ValueError("文件大小或 SHA-256 校验失败")


def _download(spec, output):
    url = spec["source"]
    if not url.startswith("https://"):
        raise ValueError("模型下载仅支持 HTTPS")
    print(f"下载 {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "ME332-project-setup"})
    with urllib.request.urlopen(request, timeout=90) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("拒绝非 HTTPS 重定向")
        _copy_checked(response, output, spec)


def _download_resumable(spec, partial):
    """Resume an interrupted model download with HTTP Range, then verify all bytes."""
    expected = spec["bytes"]
    offset = partial.stat().st_size if partial.is_file() else 0
    if offset > expected:
        raise ValueError(f"已有下载片段超过清单大小，保留并检查 {partial}")
    if offset == expected:
        _verify(partial, spec)
        return
    headers = {"User-Agent": "ME332-project-setup"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(spec["source"], headers=headers)
    with urllib.request.urlopen(request, timeout=90) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError("拒绝非 HTTPS 重定向")
        code = response.getcode()
        if offset and code == 206:
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(f"bytes {offset}-"):
                raise ValueError("服务器返回的续传起始字节不匹配")
            mode = "ab"
        else:
            mode = "wb"
            offset = 0
        digest = hashlib.sha256()
        size = 0
        if offset:
            with partial.open("rb") as existing:
                while block := existing.read(BLOCK):
                    size += len(block)
                    digest.update(block)
        with partial.open(mode) as output:
            while block := response.read(BLOCK):
                size += len(block)
                if size > expected:
                    raise ValueError("下载文件超过清单大小")
                output.write(block)
                digest.update(block)
                if size and size % (128 * BLOCK) < len(block):
                    print(f"  已下载 {size // BLOCK} / {expected // BLOCK} MiB", flush=True)
        if size != expected or digest.hexdigest() != spec["sha256"]:
            raise ValueError(
                f"下载校验失败，实际 {size} 字节，预计 {expected}。"
                f"校验片段保留在 {partial}，可继续续传"
            )


def _publish(root, spec, stream=None):
    """Verify a temporary file on the destination filesystem, then link without replacing."""
    target = _path(root, spec["path"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".me332-") as folder:
        temp = Path(folder) / target.name
        if stream is not None or "bundled" in spec:
            with temp.open("xb") as output:
                if stream is not None:
                    _copy_checked(stream, output, spec)
                else:
                    with _path(root, spec["bundled"]).open("rb") as source:
                        _copy_checked(source, output, spec)
        else:
            partial = target.with_name(f".{target.name}.{spec['sha256'][:12]}.part")
            if partial.is_symlink():
                raise ValueError(f"拒绝跟随下载片段符号链接 {partial}")
            _download_resumable(spec, partial)
            os.replace(partial, temp)
        if spec.get("executable"):
            temp.chmod(0o755)
        os.link(temp, target)
    print(f"已校验 {spec['path']}")


def _unpack(root, archive, items):
    """Only copy explicitly listed regular files. Never extract archive paths or symlinks."""
    wanted = {f"{archive['prefix']}/{Path(item['path']).name}": item for item in items}
    with tempfile.TemporaryFile(dir=root) as packed:
        _download(archive, packed)
        packed.seek(0)
        with tarfile.open(fileobj=packed, mode="r|*") as tar:
            for entry in tar:
                item = wanted.pop(entry.name, None)
                if item is None:
                    continue
                if not entry.isfile() or entry.size != item["bytes"]:
                    raise ValueError(f"压缩包成员异常 {entry.name}")
                with tar.extractfile(entry) as source:
                    _publish(root, item, source)
    if wanted:
        raise ValueError(f"压缩包中找不到 {', '.join(wanted)}")


class ModelPlan:
    """Read-only preflight. Nothing is written or downloaded until install()."""

    def __init__(self, root, features):
        self.root = root.resolve()
        manifest = json.loads((root / "repro/assets.json").read_text(encoding="utf-8"))
        self.archives = manifest.get("archives", {})
        self.metadata = manifest.get("models", {})
        self.features = set(features)
        self.groups = defaultdict(list)
        self.links = {}
        self.count = 0
        for spec in manifest["assets"]:
            if spec["feature"] not in features:
                continue
            self.count += 1
            target = _path(self.root, spec["path"])
            if target.exists():
                _verify(target, spec)
                if spec.get("executable") and not os.access(target, os.X_OK):
                    raise ValueError(f"缺少可执行权限，请检查 {target}")
            else:
                if "bundled" in spec:
                    _verify(_path(self.root, spec["bundled"]), spec)
                self.groups[spec.get("archive", spec["path"])].append(spec)
            for alias, destination in (
                [(spec["soname"], target.name)] if "soname" in spec else []
            ) + [
                (name, spec.get("soname", target.name))
                for name in spec.get("link_aliases", [])
            ]:
                link = target.with_name(alias)
                if link.is_symlink() and link.readlink() == Path(destination):
                    continue
                if link.exists() or link.is_symlink():
                    raise ValueError(f"保留已有的不同版本库链接 {link}")
                self.links[link] = destination
        if features and not self.count:
            raise ValueError("清单缺少所选模型，请检查 repro/assets.json")

    def describe(self):
        if not self.count:
            return
        for feature, model in self.metadata.items():
            if feature not in self.features:
                continue
            license_name = model.get(
                "license", model.get("sensevoice_license", "按官方模型条款")
            )
            license_url = model.get("license_url", model.get("sensevoice_license_url", ""))
            print(f"模型 {model['name']}，许可 {license_name}" +
                  (f"，{license_url}" if license_url else ""))
        download = 0
        missing = 0
        for key, items in self.groups.items():
            missing += len(items)
            if "bundled" in items[0]:
                print(f"从仓库恢复 {items[0]['bundled']}")
            else:
                source = self.archives.get(key, items[0])
                download += source["bytes"]
                print(f"  {source['bytes'] / 1e6:.2f} MB  {source['source']}")
        print(f"所选模型及运行文件共 {self.count} 个，已校验 {self.count - missing} 个，"
              f"待补 {missing} 个，待建库链接 {len(self.links)} 个。预计下载 {download / 1e6:.2f} MB。")

    def install(self):
        # Include the largest temporary archive, even if only one of its members is missing.
        size = sum(item["bytes"] for items in self.groups.values() for item in items)
        scratch = max((self.archives[k]["bytes"] for k in self.groups if k in self.archives), default=0)
        if size + scratch > shutil.disk_usage(self.root).free:
            raise OSError(f"模型准备所需可用空间约 {(size + scratch) / 1e9:.2f} GB，磁盘空间不足")
        for key, items in self.groups.items():
            try:
                if key in self.archives:
                    _unpack(self.root, self.archives[key], items)
                else:
                    _publish(self.root, items[0])
            except (OSError, ValueError, tarfile.TarError, EOFError) as error:
                raise RuntimeError(f"{key} 准备失败，{error}。解决后可重新运行以补齐缺项。") from error
        for link, filename in self.links.items():
            link.symlink_to(filename)
