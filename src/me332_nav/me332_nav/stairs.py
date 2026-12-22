"""Stair geometry and sequential measured height or loaded-foot evidence."""

from dataclasses import dataclass
import math
from statistics import median

from me332_go2.stairs import FOOT_RADIUS, LEGS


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
    observation_window: tuple[float, float] | None = None

    @property
    def window(self):
        if self.observation_window is not None:
            return self.observation_window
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


# Short treads do not have a static stance window for the whole body.
# Their acceptance uses ordered loaded foot contacts on the measured surfaces.
ISOLATED_SURFACES = (
    Surface("ascending_1", 0.00, 0.15, 0.10, 1, (0.00, 0.32)),
    Surface("ascending_2", 0.15, 0.35, 0.20, 1, (0.15, 0.53)),
    Surface("ascending_3", 0.35, 0.95, 0.30, 1, (0.55, 0.95)),
    Surface("descending_1", 0.95, 1.15, 0.20, -1, (1.00, 1.33)),
    Surface("descending_2", 1.15, 1.30, 0.10, -1, (1.14, 1.58)),
    Surface("descending_3", 1.30, 2.18, 0.00, -1, (1.70, 2.18)),
)


@dataclass(frozen=True)
class StairCourse:
    surfaces: tuple[Surface, ...] = SURFACES
    first_edge: float = FIRST_EDGE_X
    lane: float = LANE_Y
    ready_min: float = 0.35
    finish: float = FINISH_X
    rl_brake: float = FINISH_X + 0.16
    origin: tuple[float, float] = (0.0, 0.0)
    direction: int = 1
    lane_limit: float = 0.46
    foot_contact_evidence: bool = False
    landing_reserve: float = .15

    def project(self, sample):
        x, y = self.origin
        heading = sample.yaw - (math.pi if self.direction == -1 else 0.0)
        return StairSample(sample.sim_time, self.direction * (sample.x - x),
                           self.direction * (sample.y - y), sample.z,
                           math.atan2(math.sin(heading), math.cos(heading)))


STAIR_COURSES = {
    "long": StairCourse(),
    "isolated_east": StairCourse(ISOLATED_SURFACES, 0.0, 0.0, -1.2, 1.70, 1.90,
                                (-2.885, -3.60), lane_limit=0.34, foot_contact_evidence=True,
                                landing_reserve=.24),
    "isolated_west": StairCourse(ISOLATED_SURFACES, 0.0, 0.0, -1.2, 1.70, 1.90,
                                (-1.585, -3.60), direction=-1, lane_limit=0.34,
                                foot_contact_evidence=True, landing_reserve=.24),
}


@dataclass(frozen=True)
class StairEvidence:
    surface: str
    x_window: tuple
    nominal_height: float
    initial_ground_z: float
    measured_z: float
    measured_delta: float
    pose: StairSample


@dataclass(frozen=True)
class FootContactEvidence:
    surface: str
    surface_bounds: tuple
    nominal_height: float
    measured_support_height: float
    pose: StairSample
    supporting_legs: tuple
    world_feet: tuple
    foot_loads: tuple
    evidence_method: str = 'loaded_foot_contact'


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
    def __init__(self, ground_z, stable_time=0.30, height_tolerance=0.060, course=STAIR_COURSES["long"]):
        self.ground_z = ground_z
        self.stable_time = stable_time
        self.height_tolerance = height_tolerance
        self.course = course
        self.index = 0
        self.previous_z = ground_z
        self.last_seen_time = None
        self.window_samples = []
        self.last_contact_time = None

    @property
    def done(self):
        return self.index == len(self.course.surfaces)

    @property
    def next_surface(self):
        return None if self.done else self.course.surfaces[self.index]

    def observe(self, pose, *, foot_support=None):
        if self.done:
            return None
        if self.last_seen_time is not None:
            if pose.sim_time < self.last_seen_time:
                raise ValueError("simulation time moved backwards")
            if pose.sim_time == self.last_seen_time and (
                    not self.course.foot_contact_evidence or self.last_contact_time == pose.sim_time):
                return None
        self.last_seen_time = pose.sim_time
        if self.course.foot_contact_evidence:
            return self._observe_contacts(pose, foot_support)

        surface = self.next_surface
        lower, upper = surface.window
        # Odometry is sampled at the stair-control period. Permit a small
        # forward sample overshoot while the body is still on the measured
        # tread. Larger skips remain a hard evidence failure.
        if pose.x > upper + 0.035:
            raise ValueError(
                f"{surface.name} was not verified by x={upper:.3f}; observed "
                f"base ({pose.x:.3f}, {pose.y:.3f}, {pose.z:.3f}), "
                f"relative z={pose.z - self.ground_z:+.3f} m"
            )
        if (
            pose.x < lower
            or abs(pose.y - self.course.lane) > 0.26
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


    def _observe_contacts(self, pose, support):
        """Verify each short tread from loaded feet, independent of body height."""
        if support is None:
            # Callback delivery can lag odometry. Preserve at most one short
            # feedback interval, without counting or authorizing this sample.
            if self.last_contact_time is None or pose.sim_time-self.last_contact_time > .12:
                self.window_samples.clear()
            return None
        feet, loads = support
        if (len(feet) != 4 or len(loads) != 4
                or not all(math.isfinite(value) for foot in feet for value in (foot.x, foot.y, foot.z))
                or not all(math.isfinite(value) for value in loads)):
            self.window_samples.clear()
            return None
        surface = self.next_surface
        progress = tuple(self.course.direction*(foot.x-self.course.origin[0]) for foot in feet)
        if min(progress) > surface.right + FOOT_RADIUS:
            raise ValueError(f'{surface.name} was not verified by loaded foot contact '
                             f'before all feet passed x={surface.right:.3f}')
        lane = self.course.origin[1] + self.course.direction*self.course.lane
        half_width = .725 if self.course.lane_limit > .4 else .5
        matching = tuple(index for index, (foot, x, force) in enumerate(zip(feet, progress, loads))
                         if surface.left+FOOT_RADIUS <= x <= surface.right-FOOT_RADIUS
                         and abs(foot.y-lane) <= half_width-FOOT_RADIUS
                         and abs(foot.z-(surface.height+FOOT_RADIUS)) <= .025
                         and force >= 3.)
        if not matching or abs(pose.y-self.course.lane) > self.course.lane_limit:
            self.window_samples.clear()
            return None
        if self.last_contact_time is not None and pose.sim_time-self.last_contact_time > .15:
            self.window_samples.clear()
        self.last_contact_time = pose.sim_time
        self.window_samples.append((pose, matching, tuple(feet[index].z-FOOT_RADIUS for index in matching)))
        if pose.sim_time-self.window_samples[0][0].sim_time < self.stable_time or len(self.window_samples) < 3:
            return None
        evidence = FootContactEvidence(
            surface.name, (surface.left, surface.right), surface.height,
            median(height for _, _, heights in self.window_samples for height in heights), pose,
            tuple(LEGS[index] for index in sorted({index for _, indices, _ in self.window_samples for index in indices})),
            tuple(feet), tuple(loads))
        self.index += 1
        self.window_samples.clear()
        return evidence
