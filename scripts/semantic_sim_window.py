#!/usr/bin/env python3
"""Compatibility entry point for the packaged semantic-maze window."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from ros_environment import load_workspace_environment

load_workspace_environment(ROOT)

from me332_project.semantic_robot import make_robot
from me332_project.semantic_sim_window import main


if __name__ == '__main__':
    main()
