"""Controller-independent stair phases and foot support safety checks.

The three mission entry points use different ROS adapters, but the physical
crossing requires measured support before ownership changes. Standard maze
trials keep RL across the entire staircase with or without cargo.
"""

from dataclasses import dataclass
import math


CONTROLLER_SEQUENCE = ("rl", "champ", "rl", "champ")


def _finite_foot(foot):
    return all(math.isfinite(float(getattr(foot, name))) for name in ("x", "y", "z"))


def feet_on_surface(feet, *, left, right, surface_z, edge_clearance=0.05,
                    height_tolerance=0.04, lane=None, lane_tolerance=None):
    """Return true only when every measured foot is safely supported.

    Both platform edges are guarded. This keeps a controller handoff from
    being authorized while one foot is still spanning an adjacent riser.
    """
    if not feet or left >= right:
        return False
    for foot in feet:
        if not _finite_foot(foot):
            return False
        if not left + edge_clearance <= foot.x <= right - edge_clearance:
            return False
        if abs(foot.z - surface_z) > height_tolerance:
            return False
        if lane is not None and lane_tolerance is not None:
            if abs(foot.y - lane) > lane_tolerance:
                return False
    return True


def feet_clear_of_surface(feet, *, edge, direction, clearance=0.05):
    """Return true when every foot is beyond a riser in travel direction."""
    if not feet or direction not in (-1, 1):
        return False
    return all(_finite_foot(foot) and direction * (foot.x - edge) >= clearance
               for foot in feet)


@dataclass
class StairTraversal:
    """Pure phase gate shared by empty-load, semantic and speech routes."""

    mode: str = "champ"
    phase: str = "approach"
    transitions: tuple[str, ...] = ()
    stopped: bool = False
    continuous_rl: bool = False

    @property
    def sequence(self):
        return ("rl", "champ") if self.continuous_rl else CONTROLLER_SEQUENCE

    def _transition(self, target, phase):
        if self.stopped:
            raise RuntimeError("stair traversal is stopped")
        expected = self.sequence[len(self.transitions)] if len(self.transitions) < len(self.sequence) else None
        if target != expected:
            raise ValueError(f"cannot enter {phase} from {self.mode}")
        transition = f"{self.mode}->{target}"
        self.mode = target
        self.phase = phase
        self.transitions = (*self.transitions, transition)
        return target

    def enter_ascent(self):
        self._ensure_running()
        if self.phase != "approach":
            raise ValueError("ascent requires the CHAMP approach phase")
        return self._transition("rl", "ascent")

    def enter_crest(self):
        self._ensure_running()
        if self.continuous_rl or self.phase != "ascent":
            raise ValueError("crest requires the RL ascent phase")
        return self._transition("champ", "crest")

    def enter_descent(self):
        self._ensure_running()
        if self.continuous_rl:
            if self.phase != "ascent" or self.mode != "rl":
                raise ValueError("continuous descent requires the RL ascent phase")
            self.phase = "descent"
            return self.mode
        if self.phase != "crest":
            raise ValueError("descent requires the CHAMP crest phase")
        return self._transition("rl", "descent")

    def enter_landing(self):
        self._ensure_running()
        if self.phase != "descent":
            raise ValueError("landing requires the RL descent phase")
        return self._transition("champ", "landing")

    def stop(self):
        self.stopped = True
        self.phase = "stopped"

    def _ensure_running(self):
        if self.stopped:
            raise RuntimeError("stair traversal is stopped")

    @property
    def complete(self):
        return (self.phase == "landing" and self.mode == "champ"
                and len(self.transitions) == len(self.sequence))
