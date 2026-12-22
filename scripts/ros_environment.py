"""Load the workspace's supported ROS environment into a Python process."""

import os
from pathlib import Path
import subprocess
import sys


def find_workspace_root(start=None):
    """Find the project root from a source, install, or executable path."""
    configured = os.environ.get("ME332_WORKSPACE_ROOT")
    if configured:
        root = Path(configured).expanduser().resolve()
        if (root / "scripts/use_workspace.bash").is_file():
            return root

    path = Path(start or __file__).expanduser().resolve()
    candidates = (path, *path.parents)
    for candidate in candidates:
        if (candidate / "scripts/use_workspace.bash").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find scripts/use_workspace.bash above {path}. "
        "Set ME332_WORKSPACE_ROOT to the project root."
    )


def load_workspace_environment(workspace_root):
    """Source scripts/use_workspace.bash and merge its environment here."""
    workspace = Path(workspace_root).resolve()
    if os.environ.get("ME332_WORKSPACE_ENV_LOADED") == str(workspace):
        return
    setup = workspace / "scripts/use_workspace.bash"
    if not setup.is_file():
        raise FileNotFoundError(f"ROS workspace setup script is missing: {setup}")
    result = subprocess.run(
        ["bash", "-c", 'source "$1" && env -0', "me332_ros_environment", str(setup)],
        cwd=workspace,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        check=True,
    )
    for entry in result.stdout.split(b"\0"):
        if not entry:
            continue
        key, separator, value = entry.partition(b"=")
        if separator:
            os.environ[key.decode()] = value.decode()
    python_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    sys.path[:0] = [path for path in python_paths if path and path not in sys.path]
    os.environ["ME332_WORKSPACE_ROOT"] = str(workspace)
