#!/usr/bin/env python3
"""检查并准备 ME332 Go2 项目的 Ubuntu 24.04 环境。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from http.client import HTTPException
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Iterable, TextIO
import urllib.error
import urllib.request

from model_assets import FEATURES, ModelPlan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("core", "perception", "rl", "full")
ENVIRONMENT_CONFIG = json.loads(
    (PROJECT_ROOT / "repro/environment.json").read_text(encoding="utf-8")
)
INSTALLER_CONFIG = ENVIRONMENT_CONFIG["installer"]
SUPPORTED_PLATFORM = INSTALLER_CONFIG["supported_platform"]
RECOMMENDED_HARDWARE = INSTALLER_CONFIG["recommended_hardware"]
CORE_APT_PACKAGES = tuple(INSTALLER_CONFIG["apt_packages"])


@dataclass(frozen=True)
class InstallationPlan:
    profile: str
    apt_packages: tuple[str, ...]
    build_workspace: bool = True
    install_perception: bool = False
    install_rl: bool = False
    model_features: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlatformSupport:
    supported: bool
    reason: str


def missing_packages(required: Iterable[str], installed: Iterable[str]) -> list[str]:
    installed_set = set(installed)
    return list(dict.fromkeys(package for package in required if package not in installed_set))


def installation_plan(profile: str) -> InstallationPlan:
    if profile not in PROFILES:
        raise ValueError(f"未知配置档案 {profile!r}，可选值为 {', '.join(PROFILES)}")
    return InstallationPlan(
        profile=profile,
        apt_packages=CORE_APT_PACKAGES,
        install_perception=profile in ("perception", "full"),
        install_rl=profile in ("rl", "full"),
        model_features={
            "core": (),
            "perception": ("gesture", "voice"),
            "rl": ("rl", "rl-training"),
            "full": FEATURES,
        }[profile],
    )


def resource_warnings(
    architecture: str, cpu_cores: int, ram_gib: float, disk_gib: float
) -> list[str]:
    warnings = []
    cpu_target = RECOMMENDED_HARDWARE["cpu_cores"]
    ram_target = RECOMMENDED_HARDWARE["ram_gib"]
    semantic_ram_target = RECOMMENDED_HARDWARE["semantic_model_ram_gib"]
    disk_target = RECOMMENDED_HARDWARE["free_disk_gib"]
    if cpu_cores < cpu_target:
        warnings.append(f"CPU 为 {cpu_cores} 核，建议至少 {cpu_target} 核以改善 Gazebo 仿真和编译速度。")
    if ram_gib < ram_target:
        warnings.append(
            f"内存为 {ram_gib:.1f} GiB，建议至少 {ram_target} GiB。"
            f"运行本地语义大模型建议 {semantic_ram_target} GiB。"
        )
    if disk_gib < disk_target:
        warnings.append(f"项目所在磁盘剩余 {disk_gib:.1f} GiB，建议预留至少 {disk_target} GiB 给构建文件和模型。")
    if architecture not in ("x86_64", "amd64"):
        warnings.append(f"当前架构为 {architecture}，项目参考环境为 x86_64。")
    return warnings


def platform_support(os_id: str, os_version: str, architecture: str) -> PlatformSupport:
    problems = []
    if (
        os_id.lower() != SUPPORTED_PLATFORM["os_id"]
        or os_version != SUPPORTED_PLATFORM["os_version"]
    ):
        problems.append(
            f"自动安装仅支持 {SUPPORTED_PLATFORM['os_id'].title()} "
            f"{SUPPORTED_PLATFORM['os_version']}。"
        )
    if architecture not in SUPPORTED_PLATFORM["architectures"]:
        problems.append("自动安装仅支持 x86_64 架构。")
    if problems:
        return PlatformSupport(False, "".join(problems))
    return PlatformSupport(
        True,
        f"{SUPPORTED_PLATFORM['os_id'].title()} {SUPPORTED_PLATFORM['os_version']} "
        f"{architecture} 与项目验证基线一致。",
    )


def confirm_install(stream: TextIO) -> bool:
    answer = stream.readline().strip().lower()
    return answer in {"y", "yes"}


def parse_os_release(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value.strip().strip('"').strip("'")
    return values


def read_os_release(path: Path = Path("/etc/os-release")) -> dict[str, str]:
    try:
        return parse_os_release(path.read_text(encoding="utf-8"))
    except OSError:
        return {}


def cpu_memory_disk(root: Path = PROJECT_ROOT) -> tuple[int, float, float]:
    cpu_cores = os.cpu_count() or 1
    ram_bytes = 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_bytes = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        pass
    try:
        disk_bytes = shutil.disk_usage(root).free
    except OSError:
        disk_bytes = 0
    gib = 1024**3
    return cpu_cores, ram_bytes / gib, disk_bytes / gib


def package_is_installed(package: str) -> bool:
    if not shutil.which("dpkg-query"):
        return False
    result = subprocess.run(
        ["dpkg-query", "-W", "-f=${db:Status-Status}", package],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return result.returncode == 0 and result.stdout.strip() == "installed"


def get_installed_packages(packages: Iterable[str]) -> set[str]:
    return {package for package in packages if package_is_installed(package)}


def command_exists(command: str) -> bool:
    return shutil.which(command) is not None


def normalize_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def parse_pinned_requirements(text: str) -> dict[str, str]:
    requirements = {}
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*==\s*([^\s;]+)(?:\s*;.*)?", line)
        if match:
            requirements[normalize_package_name(match.group(1))] = match.group(2)
    return requirements


def missing_python_requirements(
    required: dict[str, str], installed: dict[str, str]
) -> list[str]:
    installed_by_name = {
        normalize_package_name(name): version for name, version in installed.items()
    }
    missing = []
    for name, expected in required.items():
        actual = installed_by_name.get(normalize_package_name(name))
        if actual is None:
            missing.append(f"{name} (缺少，要求 {expected})")
        elif actual != expected:
            missing.append(f"{name} (已安装 {actual}，要求 {expected})")
    return missing


def preferred_python_versions(distributions: Iterable[tuple[str, str]]) -> dict[str, str]:
    versions = {}
    for name, version in distributions:
        versions.setdefault(normalize_package_name(name), version)
    return versions


def installed_python_versions(python_executable: str | Path) -> dict[str, str]:
    executable = str(python_executable)
    if not Path(executable).is_file() and not shutil.which(executable):
        return {}
    code = (
        "import importlib.metadata as m, json; "
        "print(json.dumps([(d.metadata.get('Name', ''), d.version) for d in m.distributions()]))"
    )
    result = subprocess.run(
        [executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return {}
    try:
        return preferred_python_versions(json.loads(result.stdout))
    except json.JSONDecodeError:
        return {}


def missing_python_modules(python_executable: str | Path, modules: Iterable[str]) -> list[str]:
    required = list(modules)
    executable = str(python_executable)
    if not Path(executable).is_file() and not shutil.which(executable):
        return required
    code = (
        "import importlib, json, sys; missing=[]; "
        "\nfor name in sys.argv[1:]:\n"
        " try: importlib.import_module(name)\n"
        " except Exception: missing.append(name)\n"
        "print(json.dumps(missing))"
    )
    result = subprocess.run(
        [executable, "-c", code, *required],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return required
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return required


def check_python_environment(name: str) -> tuple[list[str], list[str]]:
    environment = ENVIRONMENT_CONFIG["python_environments"][name]
    python_executable = PROJECT_ROOT / environment["path"] / "bin/python"
    if not python_executable.is_file():
        return [f"Python 环境不存在：{environment['path']}"], list(environment.get("required_modules", []))
    lock_file = PROJECT_ROOT / environment["lock_file"]
    try:
        required = parse_pinned_requirements(lock_file.read_text(encoding="utf-8"))
    except OSError:
        required = environment.get("packages", {})
    installed = installed_python_versions(python_executable)
    mismatched = missing_python_requirements(required, installed)
    missing_modules = missing_python_modules(
        python_executable, environment.get("required_modules", [])
    )
    return mismatched, missing_modules


def read_asset_status() -> tuple[int, int, list[str]]:
    manifest_path = PROJECT_ROOT / "repro/assets.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return 0, 0, [f"无法读取资产清单：{exc}"]
    assets = manifest.get("assets", [])
    present = []
    missing = []
    for asset in assets:
        path = PROJECT_ROOT / asset["path"]
        (present if path.is_file() else missing).append(asset["path"])
    return len(present), len(assets), missing


def print_audit(output: TextIO = sys.stdout) -> bool:
    release = read_os_release()
    os_id = release.get("ID", "unknown")
    os_version = release.get("VERSION_ID", "unknown")
    architecture = platform.machine()
    support = platform_support(os_id, os_version, architecture)
    cpu_cores, ram_gib, disk_gib = cpu_memory_disk()

    print("ME332 Go2 项目环境检查", file=output)
    print(f"操作系统：{release.get('PRETTY_NAME', os_id + ' ' + os_version)}", file=output)
    print(f"CPU 架构：{architecture}", file=output)
    print(f"CPU 核数：{cpu_cores}", file=output)
    print(f"内存：{ram_gib:.1f} GiB", file=output)
    print(f"项目磁盘剩余空间：{disk_gib:.1f} GiB", file=output)
    if support.supported:
        print(f"安装支持：支持。{support.reason}", file=output)
    else:
        print(f"安装支持：不支持。{support.reason}", file=output)

    warnings = resource_warnings(architecture, cpu_cores, ram_gib, disk_gib)
    if warnings:
        print("性能提示：", file=output)
        for warning in warnings:
            print(f"  - {warning}", file=output)
    else:
        print("性能提示：CPU、内存和磁盘满足建议值。", file=output)

    ros_setup = Path("/opt/ros/jazzy/setup.bash").is_file()
    print(f"ROS 2 Jazzy：{'已安装' if ros_setup else '缺失'}", file=output)
    missing_apt = missing_packages(
        CORE_APT_PACKAGES, get_installed_packages(CORE_APT_PACKAGES)
    )
    print(f"项目系统依赖包：缺少 {len(missing_apt)}/{len(CORE_APT_PACKAGES)} 个。", file=output)
    if missing_apt:
        print("  缺少：" + ", ".join(missing_apt), file=output)
    print(f"Git：{'已安装' if command_exists('git') else '缺失'}", file=output)
    print(f"colcon：{'已安装' if command_exists('colcon') else '缺失'}", file=output)
    print(f"rosdep：{'已安装' if command_exists('rosdep') else '缺失'}", file=output)
    print(
        f"项目工作区：{'已构建' if (PROJECT_ROOT / 'install/setup.bash').is_file() else '尚未构建'}",
        file=output,
    )
    python_executable = shutil.which("python3") or "python3"
    missing_system_modules = missing_python_modules(
        python_executable, INSTALLER_CONFIG["system_python_modules"]
    )
    if missing_system_modules:
        print("系统 Python 模块缺失或无法导入：" + ", ".join(missing_system_modules), file=output)
    else:
        print(
            "系统 Python 模块：" + ", ".join(INSTALLER_CONFIG["system_python_modules"]),
            file=output,
        )
    for name, label in (("perception", "感知/语音"), ("rl", "RL")):
        package_issues, module_issues = check_python_environment(name)
        if package_issues or module_issues:
            print(f"{label} Python 环境：发现依赖缺失或版本不符。", file=output)
            for issue in package_issues:
                print(f"  - {issue}", file=output)
            if module_issues:
                print("  无法导入：" + ", ".join(module_issues), file=output)
        else:
            print(f"{label} Python 环境：依赖版本及模块导入检查通过。", file=output)
    if command_exists("nvidia-smi"):
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if gpu.returncode == 0 and gpu.stdout.strip():
            print(f"NVIDIA GPU：{gpu.stdout.strip()}", file=output)
        else:
            print("NVIDIA GPU：检测到管理工具，但驱动未正常工作或没有可用设备。GPU 为可选项。", file=output)
    else:
        print("GPU：未检测到 NVIDIA 管理工具。基础仿真和 CPU 推理无需独立 GPU。", file=output)

    present, total, missing = read_asset_status()
    print(f"清单资产：发现 {present}/{total} 个文件。", file=output)
    if missing:
        print("缺少的可选模型/运行资产：", file=output)
        for path in missing:
            print(f"  - {path}", file=output)
        print("请参阅 repro/README.md 和 repro/SCENES_AND_LOCAL_MODELS.md。", file=output)
    print("", file=output)
    return support.supported


def run_command(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def apt_source_available() -> bool:
    result = subprocess.run(
        ["apt-cache", "show", "ros-jazzy-desktop"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def download_official_ros_apt_source() -> Path:
    """Download the .deb named by the official ROS apt-source GitHub release."""
    api_url = "https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest"
    request = urllib.request.Request(
        api_url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "ME332-project-setup",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        release = json.load(response)
    version = release.get("tag_name", "")
    if not version or any(character not in "0123456789.-" for character in version):
        raise RuntimeError("无法验证 ROS 官方 apt-source 版本号。")
    codename = read_os_release().get("UBUNTU_CODENAME", "noble")
    if codename != "noble":
        raise RuntimeError(f"预期 Ubuntu noble，检测到 {codename}。")
    filename = f"ros2-apt-source_{version}.{codename}_all.deb"
    asset = next((item for item in release.get("assets", []) if item.get("name") == filename), None)
    if asset is None:
        raise RuntimeError(f"ROS 官方 release 中没有找到 {filename}。")
    url = asset.get("browser_download_url", "")
    if not url.startswith("https://github.com/ros-infrastructure/ros-apt-source/releases/"):
        raise RuntimeError("ROS apt-source 下载地址不是预期的官方 HTTPS 地址。")
    request = urllib.request.Request(url, headers={"Accept": "application/octet-stream"})
    with tempfile.NamedTemporaryFile(prefix="ros2-apt-source-", suffix=".deb", delete=False) as stream:
        destination = Path(stream.name)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, stream)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    digest = asset.get("digest", "")
    if digest.startswith("sha256:"):
        import hashlib

        actual = hashlib.sha256(destination.read_bytes()).hexdigest()
        if actual != digest.split(":", 1)[1]:
            destination.unlink(missing_ok=True)
            raise RuntimeError("ROS apt-source 安装包 SHA-256 校验失败。")
    return destination


def install_ros_repository(runner: Callable[[list[str]], None]) -> None:
    runner(["sudo", "apt-get", "install", "-y", "curl", "software-properties-common"])
    runner(["sudo", "add-apt-repository", "-y", "universe"])
    package = download_official_ros_apt_source()
    try:
        runner(["sudo", "dpkg", "-i", str(package)])
    finally:
        package.unlink(missing_ok=True)
    runner(["sudo", "apt-get", "update"])


def run_installation(
    profile: str,
    confirmed: bool,
    runner: Callable[[list[str]], None] = run_command,
    build_workspace: bool = True,
    models: ModelPlan | None = None,
) -> bool:
    if not confirmed:
        print("未获得确认，未运行任何安装命令。")
        return False

    plan = installation_plan(profile)
    os_data = read_os_release()
    support = platform_support(os_data.get("ID", ""), os_data.get("VERSION_ID", ""), platform.machine())
    if not support.supported:
        print(f"停止安装。{support.reason}", file=sys.stderr)
        return False

    if plan.model_features:
        (models or ModelPlan(PROJECT_ROOT, plan.model_features)).install()

    runner(["sudo", "-v"])
    runner(["sudo", "apt-get", "update"])
    if not Path("/opt/ros/jazzy/setup.bash").is_file() and not apt_source_available():
        install_ros_repository(runner)

    missing = missing_packages(plan.apt_packages, get_installed_packages(plan.apt_packages))
    if missing:
        runner(["sudo", "apt-get", "install", "-y", *missing])

    if build_workspace:
        runner(["bash", "scripts/build_ubuntu.sh"])
    if plan.install_perception:
        venv_python = PROJECT_ROOT / ".venv-perception/bin/python"
        if not venv_python.is_file():
            runner(["python3", "-m", "venv", "--system-site-packages", ".venv-perception"])
        runner(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "-r",
                "repro/requirements-perception.txt",
            ]
        )
    if plan.install_rl:
        runner(["bash", "scripts/rl/prepare.sh"])
        runner(
            [
                ".local/rl/env/bin/python",
                "-m",
                "pip",
                "install",
                "-r",
                "repro/requirements-rl.txt",
            ]
        )
    return True


def print_plan(plan: InstallationPlan, output: TextIO = sys.stdout, build_workspace: bool = True) -> None:
    print(f"将准备配置档案：{plan.profile}", file=output)
    print("将检查并补齐以下系统软件包，只安装尚未安装的项目：", file=output)
    for package in plan.apt_packages:
        print(f"  - {package}", file=output)
    if build_workspace:
        print("  - 通过 rosdep 获取项目依赖，并编译 ROS 工作区。", file=output)
        print("  - 从上游仓库获取锁定版本的 Go2 和 CHAMP 源码。", file=output)
    if plan.install_perception:
        print("  - 创建 .venv-perception 并安装感知/语音 Python 依赖。", file=output)
    if plan.install_rl:
        print("  - 准备 RL 环境并下载校验过的 RL 推理权重。", file=output)
    print("不会删除已有模型。不会读取或上传摄像头、麦克风录制。", file=output)


def choose_profile(stream: TextIO = sys.stdin, output: TextIO = sys.stdout) -> str | None:
    print("请选择要准备的环境：", file=output)
    print("  1) core       ROS 2 仿真、项目依赖和编译", file=output)
    print("  2) perception core + 手势、语音依赖与模型", file=output)
    print("  3) rl         core + RL 仿真环境与推理权重", file=output)
    print("  4) full       全部环境与模型，含 Qwen、迷宫 LoRA 和 llama.cpp CPU 版", file=output)
    print("输入 1–4，直接回车默认 core：", end="", file=output, flush=True)
    answer = stream.readline().strip().lower()
    return {"": "core", "1": "core", "2": "perception", "3": "rl", "4": "full"}.get(answer)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="只检查环境，不进入安装流程")
    parser.add_argument("--profile", choices=PROFILES, help="选定要安装的配置档案")
    parser.add_argument("--models-only", choices=("all", "semantic", "voice", "gesture", "rl"),
                        help="只准备模型及配套文件，跳过 sudo、ROS、编译和 Python 依赖安装")
    parser.add_argument("--yes", action="store_true", help="确认安装，适用于自动化调用")
    parser.add_argument("--dry-run", action="store_true", help="显示安装计划但不执行")
    parser.add_argument("--no-build", action="store_true", help="只安装依赖，不编译 ROS 工作区")
    args = parser.parse_args(argv)

    if args.check_only and (args.profile or args.yes or args.dry_run or args.no_build or args.models_only):
        parser.error("--check-only 不能与安装选项同时使用。")
    if args.models_only and (args.profile or args.no_build):
        parser.error("--models-only 不能与 --profile 或 --no-build 一起使用。")
    if args.yes and not (args.profile or args.models_only):
        parser.error("--yes 需要明确指定 --profile 或 --models-only。")

    if args.models_only:
        features = {"all": FEATURES, "rl": ("rl", "rl-training")}.get(
            args.models_only, (args.models_only,))
        if "semantic" in features and (
            platform.system() != "Linux" or platform.machine() not in SUPPORTED_PLATFORM["architectures"]
        ):
            print("语义包包含 Linux x86_64 版 llama.cpp，当前平台不支持。", file=sys.stderr)
            return 2
    else:
        supported = print_audit()
        if args.check_only:
            return 0
        if not supported:
            print("当前系统不在自动安装支持范围内，请按 repro/README.md 手动配置。", file=sys.stderr)
            return 2
        profile = args.profile
        if profile is None:
            if not sys.stdin.isatty():
                print("非交互模式请使用 --check-only 或显式指定 --profile。", file=sys.stderr)
                return 2
            profile = choose_profile()
            if profile is None:
                print("无效选项，未安装任何内容。", file=sys.stderr)
                return 2
        plan = installation_plan(profile)
        print_plan(plan, build_workspace=not args.no_build)
        features = plan.model_features

    try:
        models = ModelPlan(PROJECT_ROOT, features) if features else None
        if models:
            print("模型组 " + ", ".join(features))
            models.describe()
        if args.dry_run:
            print("试运行结束，没有下载或安装。")
            return 0
        if not args.yes:
            if not args.models_only:
                print("此操作会使用 sudo 安装系统软件，并可能从 GitHub/PyPI 下载依赖。")
            print("确认继续下载或安装吗？[y/N] ", end="", flush=True)
            if not confirm_install(sys.stdin):
                print("已取消，没有下载或安装。")
                return 0
        if args.models_only:
            models.install()
            print("所选模型已就绪。")
            return 0
        if not run_installation(profile, confirmed=True, build_workspace=not args.no_build, models=models):
            return 1
    except (OSError, ValueError, KeyError, HTTPException, urllib.error.URLError,
            subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"准备中断，{exc}", file=sys.stderr)
        return 1
    print("环境准备流程已完成。建议重新运行 --check-only 检查结果。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
