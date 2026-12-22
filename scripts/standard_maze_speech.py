"""Source-tree paths and dataset metadata for the shared standard maze."""

import sys

from prepare_speech_sft import PROJECT, artifact_path

sys.path.insert(0, str(PROJECT / "src/me332_interaction"))
from me332_interaction.standard_maze import (
    COLORS, CORRIDORS, EDGES, COMMAND_PROMPT, NAMES, OBJECTS, POINTS, PROMPT, SHAPES,
    VIA_NAMES, boxes, check_scene as _check_scene, coordinates, command_messages,
)

WORLD = PROJECT / "标准迷宫台阶仿真/标准迷宫台阶仿真.sdf"
DATASET = PROJECT / "data/speech_semantics/qwen3_5_4b_standard_maze_sft"


def check_scene():
    # Preserve the project-relative filename in existing training manifests.
    return {**_check_scene(WORLD), "file": artifact_path(WORLD)}
