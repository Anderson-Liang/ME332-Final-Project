"""Stair geometry and sequential evidence from the measured base pose."""

from dataclasses import dataclass
from statistics import median


LANE_Y = 0.80
WIDTH = 1.45
FIRST_EDGE_X = 1.80
LAST_EDGE_X = 5.53
FINISH_X = 6.08
CUBES = (("red", 1.25, 1.43), ("green", 1.29, 1.58), ("blue", 1.29, 1.28))
CARGO_CUBES = (("red", 1.25, 1.09), ("green", 1.25, 0.51), ("blue", 1.12, 1.18))


@dataclass(frozen=True)
class Surface:
    name: str
    left: float
    right: float
    height: float
    direction: int

    @property
    def window(self):
        if self.name == "descending_3":
            return FINISH_X, FINISH_X + 0.28
        # Sample farther onto the crest so the prior ascent does not bias the
        # height reference for the first measured drop.
        lead = 0.32 if self.name == "ascending_3" else 0.18
        return self.left + lead, self.right - 0.14


SURFACES = (
    Surface("ascending_1", 1.80, 2.52, 0.10, 1),
    Surface("ascending_2", 2.52, 3.24, 0.20, 1),
    Surface("ascending_3", 3.24, 4.09, 0.30, 1),
    Surface("descending_1", 4.09, 4.81, 0.20, -1),
    Surface("descending_2", 4.81, 5.53, 0.10, -1),
    Surface("descending_3", LAST_EDGE_X, FINISH_X + 0.28, 0.0, -1),
)


@dataclass(frozen=True)
class StairSample:
    sim_time: float
    x: float
    y: float
    z: float
    yaw: float


@dataclass(frozen=True)
class StairEvidence:
    surface: str
    x_window: tuple
    nominal_height: float
    initial_ground_z: float
    measured_z: float
    measured_delta: float
    pose: StairSample


class HeadingRecovery:
    def __init__(self):
        self.held_since = None

    def update(self, seconds, yaw, gait_idle):
        magnitude = abs(yaw)
        if magnitude > 0.95:
            return 'failed'
        if self.held_since is None and magnitude > 0.55:
            self.held_since = seconds
        if self.held_since is None:
            return 'advance'
        if seconds - self.held_since >= 3.0:
            return 'failed'
        if gait_idle and magnitude <= 0.28:
            self.held_since = None
            return 'advance'
        return 'hold'


class StairWitness:
    def __init__(self, ground_z, stable_time=0.30, height_tolerance=0.060):
        self.ground_z = ground_z
        self.stable_time = stable_time
        self.height_tolerance = height_tolerance
        self.index = 0
        self.previous_z = ground_z
        self.last_seen_time = None
        self.window_samples = []

    @property
    def done(self):
        return self.index == len(SURFACES)

    @property
    def next_surface(self):
        return None if self.done else SURFACES[self.index]

    def observe(self, pose):
        if self.done:
            return None
        if self.last_seen_time is not None:
            if pose.sim_time < self.last_seen_time:
                raise ValueError("simulation time moved backwards")
            if pose.sim_time == self.last_seen_time:
                return None
        self.last_seen_time = pose.sim_time

        surface = self.next_surface
        lower, upper = surface.window
        if pose.x > upper:
            raise ValueError(
                f"{surface.name} was not verified by x={upper:.3f}; observed "
                f"base ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}), "
                f"relative z={pose.z - self.ground_z:+.3f} m"
            )
        if (
            pose.x < lower
            or abs(pose.y - LANE_Y) > 0.26
            or abs(pose.z - self.ground_z - surface.height) > self.height_tolerance
            or surface.direction * (pose.z - self.previous_z) < 0.045
        ):
            self.window_samples.clear()
            return None

        self.window_samples.append(pose)
        if pose.sim_time - self.window_samples[0].sim_time < self.stable_time:
            return None
        if len(self.window_samples) < 3:
            return None
        measured_z = median(sample.z for sample in self.window_samples)
        evidence = StairEvidence(
            surface.name, surface.window, surface.height, self.ground_z, measured_z,
            measured_z - self.previous_z, pose,
        )
        self.previous_z = measured_z
        self.index += 1
        self.window_samples.clear()
        return evidence
