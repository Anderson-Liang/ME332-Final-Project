"""Compatibility imports for the original standard maze simulation scripts."""

from pathlib import Path
import sys

_SOURCE = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(_SOURCE / "me332_interaction"), str(_SOURCE / "me332_nav")]

from me332_interaction.maze_semantics import (
    STANDARD, check_cargo, check_start, compile_plan, label_violations,
    parse_command, pickup_dock, route_points, schema_matches,
)
from me332_interaction.standard_maze import CORRIDORS, OBJECTS, POINTS
