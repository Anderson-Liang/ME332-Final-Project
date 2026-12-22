"""Quasi-static crawl for a known world-aligned Gazebo staircase."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import cache
from itertools import product
import math


LEGS = ("FR", "FL", "RR", "RL")
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
HIP_X = (0.1934, 0.1934, -0.1934, -0.1934)
SIDE = (-1, 1, -1, 1)
HIP_OFFSET = 0.0465
ABAD_LENGTH = 0.0955
LEG_LENGTH = 0.213
FOOT_RADIUS = 0.020
EDGE_CLEARANCE = 0.055
TOUCHDOWN_EDGE_CLEARANCE = FOOT_RADIUS + 0.006
TOUCHDOWN_PROBE = 0.018


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    z: float

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other):
        return Point(self.x - other.x, self.y - other.y, self.z - other.z)


@dataclass(frozen=True)
class Quaternion:
    x: float
    y: float
    z: float
    w: float

    def rotate(self, point):
        a = 2 * (self.y * point.z - self.z * point.y)
        b = 2 * (self.z * point.x - self.x * point.z)
        c = 2 * (self.x * point.y - self.y * point.x)
        return Point(point.x + self.w*a + self.y*c - self.z*b,
                     point.y + self.w*b + self.z*a - self.x*c,
                     point.z + self.w*c + self.x*b - self.y*a)

    def inverse(self):
        return Quaternion(-self.x, -self.y, -self.z, self.w)

    def yaw(self):
        return math.atan2(2 * (self.w*self.z + self.x*self.y),
                          1 - 2 * (self.y*self.y + self.z*self.z))


@dataclass(frozen=True)
class Touchdown:
    leg: int
    foot: Point
    goal: Point
    body: Point
    body_goal: Point
    force: float | None

    @property
    def error(self):
        return self.foot - self.goal


@dataclass(frozen=True)
class SupportPoseCorrection:
    started_at: float
    start: Point
    goal: Point
    angles: tuple | None
    feet: tuple[Point, ...] = ()


def interpolate(start, finish, proportion):
    fraction = min(1.0, max(0.0, proportion))
    smooth = fraction * fraction * (3.0 - 2.0 * fraction)
    return Point(start.x + smooth * (finish.x - start.x),
                 start.y + smooth * (finish.y - start.y),
                 start.z + smooth * (finish.z - start.z))


def convex_support_hull(feet):
    def half(points):
        side = []
        for foot in points:
            while len(side) >= 2:
                a, b = side[-2:]
                if (b.x - a.x) * (foot.y - b.y) > (b.y - a.y) * (foot.x - b.x):
                    break
                side.pop()
            side.append(foot)
        return side[:-1]

    ordered = sorted(feet, key=lambda foot: (foot.x, foot.y))
    return half(ordered) + half(reversed(ordered))


def leg_points(index, joints):
    hip, thigh, knee = joints
    side = SIDE[index]

    def point(forward, sagittal_z):
        lateral = ABAD_LENGTH * side
        return Point(
            HIP_X[index] + forward,
            HIP_OFFSET * side + lateral * math.cos(hip) - sagittal_z * math.sin(hip),
            lateral * math.sin(hip) + sagittal_z * math.cos(hip),
        )

    knee_x = -LEG_LENGTH * math.sin(thigh)
    knee_z = -LEG_LENGTH * math.cos(thigh)
    ankle_x = knee_x - LEG_LENGTH * math.sin(thigh + knee)
    ankle_z = knee_z - LEG_LENGTH * math.cos(thigh + knee)
    return point(knee_x, knee_z), point(ankle_x, ankle_z)


def feet_from_joints(joints):
    return tuple(leg_points(index, joints[3*index:3*index+3])[1] for index in range(4))


def inverse_leg(index, foot):
    side = SIDE[index]
    lateral = foot.y - HIP_OFFSET * side
    sagittal_z = -math.sqrt(max(lateral*lateral + foot.z*foot.z - ABAD_LENGTH**2, 0.002**2))
    hip = math.remainder(math.atan2(foot.z, lateral)
                         - math.atan2(sagittal_z, ABAD_LENGTH * side), math.tau)
    forward = foot.x - HIP_X[index]
    dot = (forward*forward + sagittal_z*sagittal_z) / (2 * LEG_LENGTH**2) - 1
    knee = -math.acos(min(math.cos(0.84), max(math.cos(2.72), dot)))
    thigh = math.atan2(-forward, -sagittal_z) - math.atan2(math.sin(knee), 1 + math.cos(knee))
    return (max(-1.047, min(1.047, hip)), max(-1.570, min(3.490, thigh)), knee)


def descending_lip_clearance(leg, body, goal, lip, upper_height, orientation=None):
    local = goal - body
    if orientation is not None:
        local = orientation.inverse().rotate(local)
    local_knee, local_ankle = leg_points(leg, inverse_leg(leg, local))
    if orientation is not None:
        local_knee, local_ankle = orientation.rotate(local_knee), orientation.rotate(local_ankle)
    knee, ankle = body + local_knee, body + local_ankle
    error = ankle - goal
    if math.hypot(error.x, error.y, error.z) > .008:
        return -math.inf
    # Include the vendor 16 mm calf box and allowance for tracking error.
    guarded_edge = lip + .010
    if min(knee.x, ankle.x) >= guarded_edge:
        return math.inf
    if ankle.x <= guarded_edge:
        return -math.inf
    fraction = (guarded_edge - knee.x) / (ankle.x - knee.x)
    shin_z = knee.z + fraction * (ankle.z - knee.z)
    return shin_z - (upper_height + .017)


def clears_descending_lip(leg, body, goal, lip, upper_height, orientation=None):
    return descending_lip_clearance(leg, body, goal, lip, upper_height, orientation) >= 0.0


def stance_frame(planned, measured, yaw, yaw_rate, yaw_trim, lateral_velocity=None, forward_lead=0.0,
                 planned_lateral=False):
    error = planned - measured
    correction = math.hypot(error.x, error.y)
    xy_ratio = min(1.0, .095 / max(correction, .001))
    forward = max(-.095, min(.095, xy_ratio * error.x + forward_lead))
    lateral = xy_ratio * error.y
    if lateral_velocity is not None and not planned_lateral:
        lead = max(-.032, min(.032, .38 * error.y))
        lateral_limit = math.sqrt(max(0.0, .095**2 - forward**2))
        lateral = max(-lateral_limit, min(lateral_limit, lateral + lead - .26 * lateral_velocity))
    body = Point(measured.x + forward, planned.y if planned_lateral else measured.y + lateral,
                 measured.z + max(-.065, min(.065, error.z)))
    yaw_error = -math.remainder(yaw, math.tau)
    trim = max(-.22, min(.22, yaw_trim))
    yaw_correction = max(-.145, min(.145, .9*yaw_error - .06*yaw_rate + .15*trim))
    return body, yaw + yaw_correction


class Terrain:
    def __init__(self, edges, heights):
        self.edges = tuple(edges)
        self.heights = (0.0, *heights)
        if (len(self.heights) != len(self.edges) + 1
                or any(not math.isfinite(value) for value in (*self.edges, *self.heights))
                or any(b-a <= 2 * EDGE_CLEARANCE for a, b in zip(self.edges, self.edges[1:]))):
            raise ValueError("Stair edges and heights must describe ordered reachable foothold surfaces")
        self.first_descent = next((edge for edge, upper, lower in
                                   zip(self.edges, self.heights, self.heights[1:]) if upper > lower), None)

    def height(self, x):
        return self.heights[bisect_right(self.edges, x)]

    def same_tread(self, x, other_x):
        return bisect_right(self.edges, x) == bisect_right(self.edges, other_x)

    def safe_landing(self, measured_x, goal_x):
        return (
            self.same_tread(measured_x, goal_x)
            and all(abs(measured_x - edge) >= TOUCHDOWN_EDGE_CLEARANCE for edge in self.edges)
        )

    def foothold(self, foot, stride, y):
        x = foot.x + stride
        for edge in self.edges:
            if abs(x - edge) < EDGE_CLEARANCE:
                before = edge - EDGE_CLEARANCE
                # Approach a lip from a safe position before crossing it.
                x = before if x < edge and before - foot.x >= 0.045 else edge + EDGE_CLEARANCE
                break
        return Point(x, y, self.height(x) + FOOT_RADIUS)

    def descending_lip(self, foot, goal):
        start = bisect_right(self.edges, foot.x)
        end = bisect_right(self.edges, goal.x)
        return next((self.edges[i] for i in range(start, end)
                     if self.heights[i] > self.heights[i + 1]), None)

    def near_descent(self, low_x, high_x):
        return any(low_x <= edge <= high_x and upper > lower
                   for edge, upper, lower in zip(self.edges, self.heights, self.heights[1:]))


class Crawl:
    """Transfer weight, move one foot through clearance, and verify touchdown."""

    order = (0, 3, 1, 2)
    shift_duration = 0.38
    swing_duration = 0.65
    swing_lift_fraction = .30
    swing_lower_fraction = .72
    contact_minimum = 3.0
    support_minimum = 2.0
    support_probe_limit = .018
    rebalance_limit = .043
    rebalance_speed = .055
    rebalance_extra_time = 1.0
    lateral_speed_limit = .13
    hind_drop_lag = .040
    hind_drop_x_tolerance = .032
    rear_approach_clearance = .090
    retarget_duration = .40
    front_correction_duration = .55
    reanchor_limit = .105

    def __init__(self, terrain, lane_y, stride=0.155, *, late_lateral_feedback=True):
        self.terrain = terrain
        self.lane_y = lane_y
        self.stride = stride
        self.late_lateral_feedback = late_lateral_feedback
        self.anchors = []
        self.body = None
        self.phase = "idle"
        self.order_index = 0
        self.leg = 0
        self.phase_start = 0.0
        self.contact_since = None
        self.last_angles = None
        self.last_touchdown = None
        self.final_landed_front = None
        self.floor_release_feet = None
        self.floor_contact_hold = None
        self.stance_handoff = None
        self.touchdown_attempt = None
        self.short_landing_tried = False
        self.short_landing_from = None
        self.transfer_duration = self.shift_duration
        self.descent_transfer = False
        self.late_transfer = False
        self.shift_progress = 0.0
        self.settle_since = None
        self.settle_lift = None
        self.grounded_angles = None
        self.rear_handoff = None
        self.previous_up = None
        self.grounded_release = None
        self.grounded_release_since = None
        self.grounded_release_tried = False
        self.support_since = None
        self.support_preload = [0.0] * 4
        self.sagittal_bias = [0.0] * 4
        self.rebalance_leg = None
        self.rebalance_offset = Point(0.0, 0.0, 0.0)
        self.hind_drop_lip = None
        self.hind_retargeted = False
        self.hind_nominal_target = None
        self.front_drop_lip = None
        self.front_drop_verified = False
        self.front_correction = None
        self.front_correction_since = None
        self.front_correction_tried = False
        self.forward_lead = 0.0
        self.retarget_at = None
        self.reanchor_attempted = False
        self.first_descent_prepared = False
        self.prep_return_order = None
        self.late_prep_lip = None
        self.late_prep_forward_reserve = False
        self.late_prep_attempts = set()
        self.reordered_front_lip = None
        self.last_update = None

    @property
    def status(self):
        if self.phase in ("shift", "swing", "land"):
            return f"{self.phase}:{LEGS[self.leg]}"
        return self.phase

    def fronts_below_rear(self):
        return max(foot.z for foot in self.anchors[:2]) + .055 < max(
            foot.z for foot in self.anchors[2:]
        )

    def center(self):
        x = sum(foot.x for foot in self.anchors) / 4 - 0.012
        y = sum(foot.y for foot in self.anchors) / 4
        heights = [foot.z for foot in self.anchors]
        z = (min(heights) + max(heights)) / 2 + .286
        if self.fronts_below_rear():
            # Both front feet are already on the new, lower tread. Holding
            # the first-front-crossing height can overextend these supports.
            z = min(z, max(foot.z for foot in self.anchors[:2]) + .307)
        return Point(x, y, z)

    def downhill_plan(self, center, support, default_x, default_y, lip, anchor, release_clear=None, *, refine=False):
        shifts = [(default_x, default_y)]
        preferred_x = min(default_x, center.x - .02)
        late_hind_drop = self.leg >= 2 and self.past_first_descent()
        if late_hind_drop:
            preferred_x = default_x + .018
        if self.leg < 2:
            # Move toward the other front leg while sharing the remainder
            # with both hind feet. The center-of-mass target stays inside
            # the three supporting contacts instead of retreating uphill.
            opposite = self.anchors[self.leg ^ 1]
            same_side_rear = self.anchors[self.leg + 2]
            other_rear = self.anchors[(self.leg ^ 1) + 2]
            shifts = []
            for weight in (.60, .65, .70, .75, .80, .84):
                for rear_mix in (.26, .38):
                    rear = interpolate(same_side_rear, other_rear, rear_mix)
                    shifts.append((rear.x + weight * (opposite.x - rear.x) - .012,
                                   rear.y + weight * (opposite.y - rear.y)))
        else:
            opposite_rear = self.anchors[self.leg ^ 1]
            same_front = self.anchors[self.leg - 2]
            opposite_front = self.anchors[(self.leg ^ 1) - 2]
            rear_weights = (.30, .20, .10, .40, .45)
            same_weights = (.35, .40, .45, .50, .55, .25, .30)
            if refine:
                # Intermediate barycentric positions in the original support triangle.
                rear_weights = tuple(i / 40 for i in range(4, 19))
                same_weights = tuple(i / 40 for i in range(10, 23))
                shifts = []
            for rear_weight in rear_weights:
                for same_weight in same_weights:
                    opposite_weight = 1.0 - rear_weight - same_weight
                    if opposite_weight < .10:
                        continue
                    shifts.append((
                        rear_weight * opposite_rear.x + same_weight * same_front.x
                        + opposite_weight * opposite_front.x - .012,
                        rear_weight * opposite_rear.y + same_weight * same_front.y
                        + opposite_weight * opposite_front.y,
                    ))

        if refine:
            shifts = [(x, y) for x, y in shifts if self.hind_support_reserve(Point(x, y, center.z), support)]
            shifts.sort(key=lambda shift: math.hypot(shift[0] - preferred_x, shift[1] - center.y))
        clearance = .20 if self.leg >= 2 and self.fronts_below_rear() else .23
        minimum_z = max(foot.z for foot in support) + clearance
        side = SIDE[self.leg]
        best_plan = None
        best_cost = math.inf
        reachable = {}
        # Check actual knee-to-ankle clearance as the landing moves farther
        # past the lip. A slight inward foothold can recover abduction reach.
        distances = (.080, .100, .125, .150, .175)
        for distance in (reversed(distances) if refine else distances):
            for inward in (0.0, .025, .050):
                foot = Point(lip + distance, self.target.y - side * inward, self.target.z)
                for x, y in shifts:
                    cost = math.hypot(x - preferred_x, y - center.y)
                    if cost >= best_cost:
                        continue
                    fore_aft = foot.x - x - HIP_X[self.leg]
                    if self.leg < 2 and abs(fore_aft) > .160:
                        continue
                    lateral = foot.y - y - HIP_OFFSET * side
                    vertical_sq = .385**2 - fore_aft**2 - lateral**2 + ABAD_LENGTH**2
                    maximum_z = foot.z + math.sqrt(max(0.0, vertical_sq))
                    if maximum_z < minimum_z:
                        continue
                    nominal_z = max(minimum_z, min(center.z, maximum_z))
                    for height in dict.fromkeys((nominal_z, .75 * nominal_z + .25 * minimum_z, minimum_z)):
                        body = Point(x, y, height)
                        if body not in reachable:
                            reachable[body] = self.anchors_reachable(body, 0., .012)
                        if not reachable[body] or (late_hind_drop and not clears_descending_lip(
                                self.leg, Point(x - self.hind_drop_lag, y, height), foot,
                                lip, anchor.z - FOOT_RADIUS)):
                            continue
                        if not clears_descending_lip(self.leg, body, foot, lip, anchor.z - FOOT_RADIUS):
                            continue
                        if self.leg < 2:
                            return foot, body
                        # A longer foot reach can avoid a body lunge during mixed-height support.
                        if release_clear is None or release_clear(foot, body):
                            if refine:
                                return foot, body
                            best_cost = cost
                            best_plan = foot, body
                            break
        return best_plan

    def past_first_descent(self):
        lip = self.terrain.first_descent
        return lip is not None and all(foot.x > lip for foot in self.anchors)

    def start_step(self, now, measured_body, measured_feet, measured_orientation=None, loads=None):
        self.floor_release_feet = self.floor_contact_hold = None
        self.reordered_front_lip = None
        self.grounded_release = None
        self.grounded_release_since = None
        self.grounded_release_tried = False
        self.leg = self.order[self.order_index]
        self.from_foot = measured_feet[self.leg]
        retry_lip = self.late_prep_lip
        self.late_prep_lip = None
        if retry_lip is None:
            self.late_prep_forward_reserve = False
        if retry_lip is not None:
            contacts = self.loaded_support(measured_feet, loads, include_moving=True)
            if contacts is None:
                self.phase = f"blocked:reach:{LEGS[self.leg]}"
                return
            self.anchors = [Point(foot.x, foot.y, anchor.z) for foot, anchor in zip(contacts, self.anchors)]
        self.target = self.terrain.foothold(
            self.anchors[self.leg], self.stride, self.lane_y + SIDE[self.leg] * 0.142,
        )
        center = self.center()
        support = [foot for i, foot in enumerate(self.anchors) if i != self.leg]
        support_x = sum(foot.x for foot in support) / 3 - 0.012
        support_y = sum(foot.y for foot in support) / 3
        # Bias toward the three-foot support triangle before lifting its complement.
        shift_x = 0.26 * center.x + 0.74 * support_x
        shift_y = 0.26 * center.y + 0.74 * support_y
        self.shift_to = Point(shift_x, shift_y, center.z)
        anchor = self.anchors[self.leg]
        self.reserve_first_tread_approach(anchor, measured_body, measured_orientation)
        rear_lip = self.late_rear_approach_lip(anchor)
        if rear_lip is not None and rear_lip - self.rear_approach_clearance < self.target.x < rear_lip:
            approach = self.reserve_rear_approach(rear_lip, measured_body, measured_feet, measured_orientation)
            if approach is not None:
                self.target = approach
            else:
                x = rear_lip + EDGE_CLEARANCE
                self.target = Point(x, self.target.y, self.terrain.height(x) + FOOT_RADIUS)
        lip = self.terrain.descending_lip(anchor, self.target)
        self.hind_drop_lip = None
        self.hind_retargeted = False
        self.hind_nominal_target = None
        self.front_drop_lip = None
        self.front_drop_verified = False
        self.front_correction = None
        self.front_correction_since = None
        self.front_correction_tried = False
        self.forward_lead = 0.0
        if retry_lip is not None and lip != retry_lip:
            self.phase = f"blocked:reach:{LEGS[self.leg]}"
            return
        if lip is not None:
            if retry_lip is not None:
                descent, _ = self.prepared_rear_plan(
                    lip, (measured_body,), measured_feet, measured_orientation,
                    refine_retry=self.late_prep_forward_reserve and all(math.isfinite(load) for load in loads),
                )
                if descent is None:
                    self.phase = f"blocked:reach:{LEGS[self.leg]}"
                    return
                self.hind_retargeted = True
            else:
                descent = self.downhill_plan(center, support, shift_x, shift_y, lip, anchor)
                if (descent is not None and self.leg >= 2 and self.past_first_descent()
                        and self.terrain.height(self.target.x) > 0.):
                    observed = self.loaded_support(measured_feet, loads)
                    if observed is not None and not self.hind_support_reserve(descent[1], observed):
                        # Try another body/foot pair before asking the front foot for more room.
                        descent = self.downhill_plan(center, support, shift_x, shift_y, lip, anchor,
                                                     lambda _, pose: self.hind_support_reserve(pose, observed))
                        self.late_prep_forward_reserve = descent is None
            approach = None
            if descent is None and lip - EDGE_CLEARANCE >= anchor.x + .020:
                if lip == rear_lip:
                    approach = self.reserve_rear_approach(lip, measured_body, measured_feet, measured_orientation)
                else:
                    approach = Point(lip - EDGE_CLEARANCE, self.target.y, anchor.z)
            if descent is not None:
                self.target, self.shift_to = descent
                if self.leg >= 2 and self.past_first_descent():
                    self.hind_drop_lip = lip
                # Apply the extra forward-motion gate to the final transition onto the floor.
                elif (self.leg < 2 and self.terrain.height(self.target.x) == 0.0
                      and self.past_first_descent()
                      and self.terrain.same_tread(self.anchors[self.leg ^ 1].x, self.target.x)):
                    self.front_drop_lip = lip
            elif approach is not None:
                self.target = approach
            else:
                prep = self.prepare_first_rear_drop(lip, measured_body, measured_feet,
                                                    measured_orientation, loads)
                if prep is not None:
                    self.first_descent_prepared = True
                    prep_leg = self.leg ^ 1
                elif self.leg >= 2 and self.past_first_descent():
                    prep = self.prepare_late_rear_drop(lip, measured_body, measured_feet,
                                                      measured_orientation, loads)
                    if prep is not None:
                        self.late_prep_lip = lip
                        self.late_prep_attempts.add((lip, self.leg))
                        prep_leg = self.leg - 2
                if prep is None:
                    self.phase = f"blocked:reach:{LEGS[self.leg]}"
                    return
                self.prep_return_order = self.order_index
                self.leg = prep_leg
                self.from_foot = measured_feet[self.leg]
                self.target, self.shift_to = prep
        elif self.leg < 2 and self.past_first_descent():
            self.choose_upper_front(measured_body, measured_feet, measured_orientation, loads)
        if self.floor_hind_drop() and measured_orientation is not None:
            self.reserve_floor_hind_height(measured_feet, measured_orientation)
        grounded = (measured_body, measured_feet) if self.grounded_angles is not None else None
        if grounded is not None or self.terrain.same_tread(self.anchors[self.leg].x, self.target.x):
            self.shift_to = self.protect_retained_rear(
                self.shift_to, measured_orientation, grounded=grounded
            )
            if self.shift_to is None:
                self.phase = f"blocked:reach:{LEGS[self.leg]}"
                return
        self.shift_from = self.body
        low_x = min(foot.x for foot in self.anchors)
        high_x = max(self.target.x, max(foot.x for foot in self.anchors))
        past_first_descent = self.past_first_descent()
        # After the first descent, an upcoming lip alone does not make a same-tread step downhill.
        self.descent_transfer = self.terrain.near_descent(low_x, high_x + .18) and not (
            past_first_descent
            and all(self.terrain.same_tread(foot.x, self.target.x) for foot in self.anchors)
        )
        if not self.descent_transfer and grounded is None and self.prep_return_order is None:
            self.shift_to = self.same_tread_front_shift(
                self.shift_to, measured_body, measured_feet, measured_orientation, loads
            )
        self.late_transfer = self.descent_transfer and past_first_descent
        if self.late_transfer or self.prep_return_order is not None:
            # The preceding stance target may lag the settled trunk by several centimeters.
            # Rebase the planar shift on live odometry, with a bounded change in reference.
            offset = measured_body - self.body
            ratio = min(1.0, .125 / max(math.hypot(offset.x, offset.y), .001))
            self.shift_from = Point(self.body.x + ratio * offset.x, self.body.y + ratio * offset.y,
                                    self.body.z + max(-.045, min(.045, offset.z)))
        displacement = math.hypot(self.shift_to.x - self.shift_from.x,
                                  self.shift_to.y - self.shift_from.y)
        self.transfer_duration = self.shift_duration
        if self.late_transfer or self.prep_return_order is not None:
            self.transfer_duration = max(.85, min(1.45, .55 + displacement / .30))
        elif self.descent_transfer:
            self.transfer_duration = max(.64, min(.92, .32 + displacement / .45))
        self.shift_progress = 0.0
        self.support_since = None
        self.rebalance_leg = None
        self.rebalance_offset = Point(0.0, 0.0, 0.0)
        self.retarget_at = None
        self.reanchor_attempted = False
        self.sagittal_bias = [0.0] * 4
        self.short_landing_tried = False
        self.short_landing_from = None
        if not self.descent_transfer:
            self.support_preload = [0.0] * 4
        self.phase = "shift"
        self.phase_start = now

    def choose_upper_front(self, body, feet, orientation, loads):
        lower = self.leg
        upper = lower ^ 1
        if (self.grounded_angles is not None or self.prep_return_order is not None or orientation is None
                or loads is None or not all(math.isfinite(load) and load >= self.support_minimum for load in loads)
                or orientation.rotate(Point(0., 0., 1.)).z < .97
                or not self.terrain.same_tread(self.anchors[lower].x, self.target.x)
                or self.terrain.height(self.target.x) <= 0.
                or self.prep_swing_reachable(lower, feet[lower], self.target, self.shift_to, orientation)):
            return
        anchor = self.anchors[upper]
        y = self.lane_y + SIDE[upper] * .142
        next_toe = self.terrain.foothold(anchor, self.stride, y)
        lip = self.terrain.descending_lip(anchor, next_toe)
        if (lip is None or not self.terrain.same_tread(lip, self.target.x)
                or not self.terrain.same_tread(feet[upper].x, anchor.x)
                or math.hypot(feet[upper].x - anchor.x, feet[upper].y - anchor.y) > self.reanchor_limit):
            return

        # The lower front is already ahead. Use the measured tripod without
        # counting the upper toe near the lip as a support for the transfer.
        self.leg = upper
        support = self.loaded_support(feet, loads, max_xy_drift=self.reanchor_limit)
        if (support is not None and self.prep_support_clear(body, support)
                and self.prep_shift_clear(lip, body, body, feet, orientation)):
            for distance in (.080, .100, .125, .150, .175):
                goal = Point(lip + distance, y, next_toe.z)
                if (self.terrain.safe_landing(goal.x, next_toe.x)
                        and self.upper_front_swing_clear(lip, body, feet[upper], goal, orientation)):
                    self.anchors = [Point(f.x, f.y, a.z) for f, a in zip(feet, self.anchors)]
                    self.order_index = self.order.index(upper)
                    self.reordered_front_lip = lip
                    self.from_foot, self.target = feet[upper], goal
                    self.body = self.shift_to = body
                    return
        self.leg = lower

    def upper_front_swing_clear(self, lip, body, start, goal, orientation):
        upper = self.terrain.heights[self.terrain.edges.index(lip)]
        if start.x >= lip or abs(start.z - (upper + FOOT_RADIUS)) > .004:
            return False
        probe = goal - Point(0., 0., TOUCHDOWN_PROBE)
        if not all(clears_descending_lip(self.leg, pose, toe, lip + .003, upper + .003, orientation)
                   for pose in (body, body - Point(.015, 0., .004)) for toe in (goal, probe)):
            return False
        frame = orientation.inverse()
        for sample in range(17):
            toe = self.swing_point(self.swing_time(start, goal) * sample / 16, start, goal)
            local = frame.rotate(toe - body)
            knee, end = leg_points(self.leg, inverse_leg(self.leg, local))
            error = end - local
            if math.hypot(error.x, error.y, error.z) > .008:
                return False
            if toe.x < lip + .013:
                # The toe lifts vertically from the upper surface before it
                # travels across the lip. Both ends of the calf stay above it.
                if (min(toe.z, (body + orientation.rotate(knee)).z) < upper + .017
                        or (toe.x > start.x and toe.z < upper + FOOT_RADIUS + .003)):
                    return False
            elif not clears_descending_lip(self.leg, body, toe, lip + .003, upper + .003, orientation):
                return False
        return True

    def same_tread_front_shift(self, nominal, body, feet, orientation, loads):
        if self.leg >= 2 or orientation is None or loads is None:
            return nominal
        anchor = self.anchors[self.leg]
        forward = min(.030, body.x - nominal.x)
        if (forward <= 0. or not all(math.isfinite(load) for load in loads)
                or not self.terrain.same_tread(anchor.x, self.target.x)
                or not self.terrain.safe_landing(self.from_foot.x, anchor.x)
                or abs(self.from_foot.z - anchor.z) > .031):
            return nominal
        support = self.loaded_support(feet, loads, max_xy_drift=.045)
        if support is None or len(support) != 3:
            return nominal

        # Keep some forward progress while the opposite front foot is loaded.
        for fraction in (1., .5, .25):
            candidate = nominal + Point(forward * fraction, 0., 0.)
            if (self.prep_support_clear(candidate, support)
                    and self.anchors_reachable(candidate, 0., .012, include_moving=True)
                    and self.prep_swing_reachable(self.leg, self.from_foot, self.target, candidate, orientation)):
                return candidate
        return nominal

    def swing_time(self, start, target):
        return self.swing_duration + (.080 if start.z - target.z > .050 else 0.0)

    def swing_point(self, elapsed, start=None, target=None):
        start = self.from_foot if start is None else start
        target = self.target if target is None else target
        lift_end = self.swing_lift_fraction * self.swing_duration
        lower_start = self.swing_lower_fraction * self.swing_duration
        peak_z = max(start.z, target.z) + 0.055
        lift = Point(start.x, start.y, peak_z)
        above = Point(target.x, target.y, peak_z)
        if elapsed < lift_end:
            return interpolate(start, lift, elapsed / lift_end)
        if elapsed < lower_start:
            return interpolate(lift, above, (elapsed - lift_end) / (lower_start - lift_end))
        # Spend the additional time lowering the foot after it has cleared the lip.
        return interpolate(above, target, (elapsed - lower_start) / (self.swing_time(start, target) - lower_start))

    def prep_support_clear(self, body, support, *, forward_bias=.012, margin=.008):
        sides = [((b.x - a.x) * (body.y - a.y) - (b.y - a.y) * (body.x + forward_bias - a.x))
                 / max(math.hypot(b.x - a.x, b.y - a.y), 1e-6)
                 for a, b in zip(support, support[1:] + support[:1])]
        return max(min(sides), -max(sides)) >= margin

    def prep_swing_reachable(self, leg, start, target, body, orientation):
        frame = orientation.inverse()
        lift_end = self.swing_point(self.swing_lift_fraction * self.swing_duration, start, target)
        lower_start = self.swing_point(self.swing_lower_fraction * self.swing_duration, start, target)
        for point in (lift_end, lower_start, target):
            local = frame.rotate(point - body)
            error = leg_points(leg, inverse_leg(leg, local))[1] - local
            if math.hypot(error.x, error.y, error.z) > .020:
                return False
        return True

    def reserve_first_tread_approach(self, anchor, measured, orientation):
        level = bisect_right(self.terrain.edges, anchor.x)
        if (self.leg >= 2 or orientation is None or level != 1 or level >= len(self.terrain.edges)
                or not self.terrain.same_tread(self.target.x, anchor.x)
                or self.terrain.heights[level + 1] <= self.terrain.heights[level]):
            return
        edge = self.terrain.edges[level]
        setback = edge - .075
        if (self.target.x <= setback or setback - anchor.x < .045 or setback - self.from_foot.x < .015
                or not self.terrain.same_tread(self.anchors[self.leg ^ 1].x, edge)
                or not self.terrain.safe_landing(self.from_foot.x, anchor.x)
                or not self.terrain.safe_landing(setback, anchor.x)):
            return

        # Leave room for toe drift as the other front leg supports on the higher tread.
        candidate = Point(setback, self.target.y, self.target.z)
        probe = candidate - Point(0., 0., TOUCHDOWN_PROBE)
        frame = orientation.inverse()
        for body in (measured, self.shift_to):
            local = frame.rotate(probe - body)
            error = leg_points(self.leg, inverse_leg(self.leg, local))[1] - local
            if (math.hypot(error.x, error.y, error.z) > .008
                    or not self.prep_swing_reachable(self.leg, self.from_foot, candidate, body, orientation)):
                return
        self.target = candidate

    def shorter_front_landing(self, body, feet, loads, orientation, yaw_rate, velocity):
        if not self.late_transfer or self.leg >= 2 or self.short_landing_tried or loads is None:
            return None
        foot = feet[self.leg]
        anchor = self.anchors[self.leg]
        if (loads[self.leg] < self.contact_minimum or not self.terrain.safe_landing(foot.x, anchor.x)
                or not self.terrain.same_tread(self.target.x, anchor.x)):
            return None
        up = orientation.rotate(Point(0., 0., 1.)).z
        support = self.stationary_support(feet, loads, up, yaw_rate, velocity)
        if support is None or not self.prep_support_clear(body, support):
            return None

        self.short_landing_tried = True
        world_to_body = orientation.inverse()

        def landing_error(goal):
            local = world_to_body.rotate(goal - body)
            error = leg_points(self.leg, inverse_leg(self.leg, local))[1] - local
            return math.hypot(error.x, error.y, error.z)

        if landing_error(self.target) <= .025:
            return None
        probe = Point(0., 0., TOUCHDOWN_PROBE)
        for setback in (.030, .045, .060, .075, .090, .105, .115):
            x = self.target.x - setback
            if x - anchor.x < .030 or not self.terrain.safe_landing(x, anchor.x):
                continue
            for inward in (0., .015, .030):
                candidate = Point(x, self.target.y - SIDE[self.leg] * inward, self.target.z)
                offset = candidate - foot
                if (math.hypot(offset.x, offset.y) >= .030 and landing_error(candidate) <= .008
                        and landing_error(candidate - probe) <= .008
                        and self.prep_swing_reachable(self.leg, foot, candidate, body, orientation)):
                    return candidate
        return None

    def late_rear_approach_lip(self, anchor):
        level = bisect_right(self.terrain.edges, anchor.x)
        if (self.leg >= 2 and self.past_first_descent() and level < len(self.terrain.edges)
                and self.terrain.heights[level + 1] < self.terrain.heights[level]
                and all(foot.z < anchor.z - .045 for foot in self.anchors[:2])):
            return self.terrain.edges[level]
        return None

    def reserve_rear_approach(self, lip, measured, feet, orientation):
        if orientation is None:
            return None
        leg = self.leg
        anchor = self.anchors[leg]
        goal = Point(lip - self.rear_approach_clearance, self.target.y, anchor.z)
        if (goal.x - max(anchor.x, feet[leg].x) < .045
                or not self.terrain.safe_landing(goal.x, anchor.x)
                or self.terrain.descending_lip(goal, self.terrain.foothold(goal, self.stride, goal.y)) != lip
                or not all(self.prep_swing_reachable(leg, feet[leg], goal, pose, orientation)
                           for pose in (measured, self.shift_to))):
            return None

        # Check the next leg's nominal step with this foothold already planted.
        next_leg = self.order[(self.order_index + 1) % len(self.order)]
        self.anchors[leg] = goal
        self.leg = next_leg
        try:
            center = self.center()
            support = [foot for index, foot in enumerate(self.anchors) if index != next_leg]
            next_body = Point(.26 * center.x + .74 * (sum(foot.x for foot in support) / 3 - .012),
                              .26 * center.y + .74 * sum(foot.y for foot in support) / 3, center.z)
            toe = self.terrain.foothold(self.anchors[next_leg], self.stride,
                                        self.lane_y + SIDE[next_leg] * .142)
            if (self.anchors_reachable(next_body, 0., .025)
                    and self.prep_swing_reachable(next_leg, feet[next_leg], toe, next_body, orientation)):
                return goal
        finally:
            self.leg = leg
            self.anchors[leg] = anchor
        return None

    def prepare_first_rear_drop(self, lip, measured, feet, orientation, loads):
        if (self.first_descent_prepared or lip != self.terrain.first_descent or self.leg < 2
                or orientation is None or loads is None or any(load < self.support_minimum for load in loads)
                or min(self.anchors[0].x, self.anchors[1].x) <= lip):
            return None
        for foot, anchor in zip(feet, self.anchors):
            error = foot - anchor
            if (not self.terrain.safe_landing(foot.x, anchor.x)
                    or math.hypot(error.x, error.y) > .075 or abs(error.z) > .031):
                return None

        waiting_leg = self.leg
        other = waiting_leg ^ 1
        other_anchor = self.anchors[other]
        toe = self.terrain.foothold(other_anchor, self.stride, self.lane_y + SIDE[other] * .142)
        if (not self.terrain.safe_landing(toe.x, other_anchor.x)
                or not self.terrain.same_tread(other_anchor.x, self.anchors[waiting_leg].x)
                or toe.x - other_anchor.x < .045):
            return None

        # Predict only the one preparatory landing before checking the original descent again.
        self.anchors[other] = toe
        try:
            center = self.center()
            following_support = [foot for index, foot in enumerate(self.anchors) if index != waiting_leg]
            x = .26 * center.x + .74 * (sum(foot.x for foot in following_support) / 3 - .012)
            y = .26 * center.y + .74 * sum(foot.y for foot in following_support) / 3
            following = self.downhill_plan(center, following_support, x, y, lip, self.anchors[waiting_leg])
        finally:
            self.anchors[other] = other_anchor
        if following is None or not clears_descending_lip(
                waiting_leg, following[1] - Point(.020, 0.0, .008), following[0], lip,
                self.anchors[waiting_leg].z - FOOT_RADIUS, orientation):
            return None

        support = [foot for index, foot in enumerate(feet) if index != other]
        best, best_cost = None, math.inf
        height = self.center().z
        self.leg = other
        try:
            for first in (.2, .3, .4, .5):
                for second in (.2, .3, .4, .5):
                    third = 1.0 - first - second
                    if third < .15:
                        continue
                    weights = (first, second, third)
                    candidate = Point(sum(w * p.x for w, p in zip(weights, support)) - .012,
                                      sum(w * p.y for w, p in zip(weights, support)), height)
                    cost = math.hypot(candidate.x - measured.x, candidate.y - measured.y)
                    if (cost < min(best_cost, .165) and self.prep_support_clear(candidate, support)
                            and self.anchors_reachable(candidate, 0.0, .022)
                            and self.prep_swing_reachable(other, feet[other], toe, candidate, orientation)):
                        best, best_cost = candidate, cost
        finally:
            self.leg = waiting_leg
        return (toe, best) if best is not None else None

    def prep_shift_clear(self, lip, start, end, feet, orientation):
        footprint = convex_support_hull(feet)
        frame = orientation.inverse()
        upper = self.terrain.heights[self.terrain.edges.index(lip)]
        for sample in range(9):
            pose = interpolate(start, end, sample / 8)
            if not self.prep_support_clear(pose, footprint):
                return False
            for leg, foot in enumerate(feet):
                local = frame.rotate(foot - pose)
                error = leg_points(leg, inverse_leg(leg, local))[1] - local
                if (math.hypot(error.x, error.y, error.z) > .012
                        or (foot.x > lip and not clears_descending_lip(leg, pose, foot, lip, upper, orientation))):
                    return False
        return True

    def prep_front_swing_clear(self, leg, lip, body, start, goal, orientation):
        upper = self.terrain.heights[self.terrain.edges.index(lip)]
        return all(clears_descending_lip(leg, body, self.swing_point(self.swing_duration * sample / 16,
                                                                   start, goal), lip, upper, orientation)
                   for sample in range(17))

    def prepared_rear_plan(self, lip, starts, feet, orientation, start_clear=None, *, refine_retry=False):
        anchor = self.anchors[self.leg]
        support = [foot for index, foot in enumerate(self.anchors) if index != self.leg]
        center = self.center()
        x = .26 * center.x + .74 * (sum(foot.x for foot in support) / 3 - .012)
        y = .26 * center.y + .74 * (sum(foot.y for foot in support) / 3)
        upper = anchor.z - FOOT_RADIUS
        selected_start = None

        def release_clear(goal, pose):
            nonlocal selected_start
            if (not self.prep_support_clear(pose, support)
                    or (self.late_prep_forward_reserve and not self.hind_support_reserve(pose, support))
                    or not all(clears_descending_lip(self.leg, pose - Point(.020, 0., .008), toe, lip,
                                                     upper, orientation)
                               for toe in (goal, goal - Point(0., 0., TOUCHDOWN_PROBE)))
                    or not self.hind_goal_and_probe_clear(pose, goal, orientation)
                    or not self.hind_swing_clear(pose, feet[self.leg], goal, orientation, reserve=.003)):
                return False
            for start in starts:
                if ((start_clear is None or start_clear(start))
                        and self.prep_shift_clear(lip, start, pose, feet, orientation)):
                    selected_start = start
                    return True
            return False

        original_lip = self.hind_drop_lip
        self.hind_drop_lip = lip
        try:
            plan = self.downhill_plan(center, support, x, y, lip, anchor, release_clear)
            if plan is None and refine_retry:
                plan = self.downhill_plan(center, support, x, y, lip, anchor, release_clear, refine=True)
            return plan, selected_start
        finally:
            self.hind_drop_lip = original_lip

    def prepare_late_rear_drop(self, lip, measured, feet, orientation, loads):
        waiting_leg = self.leg
        if ((lip, waiting_leg) in self.late_prep_attempts or orientation is None
                or any(not self.terrain.same_tread(foot.x, lip) for foot in feet[:2])
                or self.loaded_support(feet, loads, include_moving=True) is None):
            return None
        front = waiting_leg - 2
        support = [foot for index, foot in enumerate(feet) if index != front]
        anchors = [Point(foot.x, foot.y, anchor.z) for foot, anchor in zip(feet, self.anchors)]
        original_anchors = self.anchors
        try:
            self.anchors = anchors
            height = self.center().z
            for distance in (.065, .085, .105):
                toe = anchors[front] + Point(distance, 0., 0.)
                if not self.terrain.safe_landing(toe.x, anchors[front].x):
                    continue
                poses = []
                for first, second in product((.2, .3, .4, .5), repeat=2):
                    third = 1.0 - first - second
                    if third < .15:
                        continue
                    weights = (first, second, third)
                    pose = Point(sum(w * foot.x for w, foot in zip(weights, support)) - .012,
                                 sum(w * foot.y for w, foot in zip(weights, support)), height)
                    cost = math.hypot(pose.x - measured.x, pose.y - measured.y)
                    if cost < .165 and self.prep_support_clear(pose, support):
                        poses.append((cost, pose))
                predicted = list(feet)
                predicted[front] = toe
                starts = [pose for _, pose in sorted(poses, key=lambda item: item[0])]
                if not starts:
                    continue

                @cache
                def front_shift_clear(pose):
                    return (self.prep_shift_clear(lip, measured, pose, feet, orientation)
                            and self.prep_front_swing_clear(front, lip, pose, feet[front], toe, orientation))

                self.anchors = list(anchors)
                self.anchors[front] = toe
                _, pose = self.prepared_rear_plan(lip, starts, predicted, orientation, front_shift_clear)
                if pose is not None:
                    return toe, pose
                self.anchors = anchors
        finally:
            self.anchors = original_anchors
            self.leg = waiting_leg
        return None

    def anchors_reachable(self, body, heading, max_error, include_moving=False):
        frame = Quaternion(0.0, 0.0, -math.sin(heading / 2), math.cos(heading / 2))
        for index, anchor in enumerate(self.anchors):
            if index == self.leg and not include_moving:
                continue
            local = frame.rotate(anchor - body)
            _, achieved = leg_points(index, inverse_leg(index, local))
            error = achieved - local
            if math.hypot(error.x, error.y, error.z) > max_error:
                return False
        return True

    def retained_rear_contacts(self, include_moving=False):
        if not self.past_first_descent():
            return ()
        retained = []
        # Keep the planted lower front calf off the final lip through settling
        # and the following same-tread hind step while its mate remains above.
        for index in (0, 1, 2, 3):
            if index < 2 and index != self.final_landed_front:
                continue
            if index == self.leg and not include_moving:
                continue
            anchor = self.anchors[index]
            level = bisect_right(self.terrain.edges, anchor.x)
            if level > 0:
                lip = self.terrain.edges[level - 1]
                upper = self.terrain.heights[level - 1]
                if upper > self.terrain.heights[level] and any(
                        foot.x < lip and foot.z > anchor.z + .045 for foot in self.anchors):
                    retained.append((index, lip, upper))
        return tuple(retained)

    def retained_rear_clear(self, body, orientation, retained):
        # Test current tilt and the upright pose approached by the stance controller.
        postures = (orientation, None) if orientation is not None else (None,)
        poses = (body, body - Point(.010, 0.0, .008))
        return all(clears_descending_lip(index, pose, self.anchors[index], lip, upper, attitude)
                   for index, lip, upper in retained for attitude in postures for pose in poses)

    def grounded_shift_clear(self, grounded, goal, orientation, retained):
        start, feet = grounded
        if not self.prep_swing_reachable(self.leg, self.from_foot, self.target, goal, orientation):
            return False
        for fraction in (0., .15, .30, .45, .60, .75, .90, 1.):
            pose = interpolate(start, goal, fraction)
            if (not self.anchors_reachable(pose, 0., .022, True)
                    or not all(clears_descending_lip(index, pose, feet[index], lip, upper, orientation)
                               for index, lip, upper in retained)):
                return False
        return True

    def protect_retained_rear(self, nominal, orientation, include_moving=False, recenter_from=None,
                              grounded=None):
        retained = self.retained_rear_contacts(include_moving)
        if not retained:
            return nominal
        support = [self.anchors[index] for index in (0, 1, 3, 2)
                   if include_moving or index != self.leg]
        if self.retained_rear_clear(nominal, orientation, retained) and (
                grounded is None or (self.prep_support_clear(nominal, support)
                and self.grounded_shift_clear(grounded, nominal, orientation, retained))):
            return nominal
        floor_z = max(foot.z for foot in support) + .185
        best = None
        best_cost = math.inf
        grids = [((0., .015, .030, .045, .060, .075),
                  (0., -.012, .012, -.024, .024, -.036, .036), (0., .010, .020, .030))]
        if (grounded is not None and self.leg < 2
                and self.terrain.same_tread(self.anchors[self.leg].x, self.target.x)):
            grids.append((tuple(i * .005 for i in range(16)), tuple(i * .005 for i in range(-7, 8)),
                          tuple(i * .005 for i in range(7))))
        for grid in grids:
            for dx, dy, dz in product(*grid):
                cost = math.hypot(dx, dy, 1.5 * dz)
                if cost >= best_cost or math.hypot(dx, dy) > .075:
                    continue
                candidate = nominal + Point(dx, dy, dz)
                sides = [(b.x - a.x) * (candidate.y - a.y) - (b.y - a.y) * (candidate.x + .012 - a.x)
                         for a, b in zip(support, support[1:] + support[:1])]
                if (candidate.z < floor_z or min(sides) < 0.0 < max(sides)
                        or not self.anchors_reachable(candidate, 0.0, .022, include_moving)
                        or not self.retained_rear_clear(candidate, orientation, retained)):
                    continue
                if recenter_from is not None:
                    lift = Point(recenter_from.x, recenter_from.y, max(candidate.z, recenter_from.z))
                    if not all(self.anchors_reachable(pose, 0.0, .025, True)
                               and self.retained_rear_clear(pose, orientation, retained)
                               for pose in (lift, interpolate(lift, candidate, .5))):
                        continue
                if grounded is not None and (not self.prep_support_clear(candidate, support)
                        or not self.grounded_shift_clear(grounded, candidate, orientation, retained)):
                    continue
                best, best_cost = candidate, cost
            if best is not None:
                return best
        return best

    def retained_rear_on_tread(self, measured_feet, include_moving=False):
        return all(self.terrain.safe_landing(measured_feet[index].x, self.anchors[index].x)
                   and abs(measured_feet[index].z - self.anchors[index].z) <= .031
                   for index, _, _ in self.retained_rear_contacts(include_moving))

    def measured_retained_clear(self, body, feet, orientation, include_moving=False):
        return self.retained_rear_on_tread(feet, include_moving) and all(
            clears_descending_lip(index, body, feet[index], lip, upper, orientation)
            for index, lip, upper in self.retained_rear_contacts(include_moving)
        )

    def loaded_support(self, feet, loads, include_moving=False, *, max_xy_drift=.075, anchors=None):
        if loads is None:
            return None
        support = []
        for index, (anchor, foot, load) in enumerate(zip(self.anchors if anchors is None else anchors, feet, loads)):
            if index == self.leg and not include_moving:
                continue
            error = foot - anchor
            if (not math.isfinite(load) or load < self.support_minimum
                    or not self.terrain.safe_landing(foot.x, anchor.x)
                    or math.hypot(error.x, error.y) > max_xy_drift or abs(error.z) > .031):
                return None
            support.append(foot)
        return support

    def stationary_support(self, feet, loads, up, yaw_rate, velocity, include_moving=False, *, max_xy_drift=.075):
        if (up < .97 or abs(yaw_rate) > .08 or math.hypot(velocity.x, velocity.y) > .025
                or abs(velocity.z) > .030):
            return None
        return self.loaded_support(feet, loads, include_moving, max_xy_drift=max_xy_drift)

    def rear_handoff_stance(self, body, feet, orientation, retained):
        if not all(clears_descending_lip(index, body, feet[index], lip, upper, orientation)
                   for index, lip, upper in retained):
            return None
        frame = orientation.inverse()
        angles = []
        for index, foot in enumerate(feet):
            local = frame.rotate(foot - body)
            leg_angles = inverse_leg(index, local)
            error = leg_points(index, leg_angles)[1] - local
            if math.hypot(error.x, error.y, error.z) > .008:
                return None
            angles.extend(leg_angles)
        return tuple(angles)

    def start_rear_handoff(self, now, body, feet, orientation, loads, retained, stationary):
        if (not stationary or self.loaded_support(feet, loads, True, max_xy_drift=.090) is None):
            return None
        footprint = convex_support_hull(feet)
        if len(footprint) < 3 or not self.prep_support_clear(body, footprint, forward_bias=0., margin=-.004):
            return None
        hold = self.rear_handoff_stance(body, feet, orientation, retained)
        if hold is None:
            return None
        for rise in (.008, .015):
            goal = body + Point(-.025, 0., rise)
            if (self.prep_support_clear(goal, footprint) and all(
                    self.rear_handoff_stance(interpolate(body, goal, sample / 8), feet, orientation, retained)
                    is not None for sample in range(1, 9))):
                return SupportPoseCorrection(now, body, goal, hold, tuple(feet))
        return None

    def update_rear_handoff(self, now, body, feet, orientation, loads, stationary):
        correction = self.rear_handoff
        elapsed = now - correction.started_at
        retained = self.retained_rear_contacts(True)
        footprint = convex_support_hull(feet)
        pose = interpolate(correction.start, correction.goal, elapsed / .50)
        angles = self.rear_handoff_stance(pose, correction.feet, orientation, retained)
        if (elapsed > 1.50 or not retained or angles is None or len(footprint) < 3
                or not self.prep_support_clear(body, footprint, forward_bias=0., margin=-.004)
                or self.loaded_support(feet, loads, True, max_xy_drift=.090) is None
                or not self.measured_retained_clear(body, feet, orientation, True)
                or any(math.hypot(foot.x - start.x, foot.y - start.y, foot.z - start.z) > .020
                       for foot, start in zip(feet, correction.feet))):
            self.phase = f"blocked:settling:{LEGS[self.leg]}"
            self.rear_handoff = None
            return self.last_angles

        self.last_angles = angles
        self.body = pose
        moved = correction.start - body
        if (elapsed >= .50 and stationary and moved.x >= .020 and moved.z <= -.004
                and math.hypot(body.x - correction.goal.x, body.y - correction.goal.y) <= .012
                and abs(body.z - correction.goal.z) <= .010
                and self.prep_support_clear(body, footprint)):
            if self.settle_since is None:
                self.settle_since = now
            elif now - self.settle_since >= .125:
                self.anchors = [Point(foot.x, foot.y, anchor.z) for foot, anchor in zip(feet, self.anchors)]
                self.body = body
                self.support_preload = [0.0] * 4
                self.grounded_angles = self.last_angles
                self.rear_handoff = None
                self.phase = "idle"
        else:
            self.settle_since = None
        return self.last_angles

    def retarget_mixed_shift(self, measured, orientation, heading, support):
        nominal = self.shift_to
        anchor = self.anchors[self.leg]
        if (not self.terrain.same_tread(anchor.x, self.target.x)
                or all(self.terrain.same_tread(anchor.x, foot.x) for foot in support)):
            return None
        if math.hypot(nominal.x - measured.x, nominal.y - measured.y) > .075:
            return None

        world_to_body = orientation.inverse()
        swing_targets = (self.swing_point(self.swing_lift_fraction * self.swing_duration),
                         self.swing_point(self.swing_lower_fraction * self.swing_duration), self.target)
        minimum_z = max(foot.z for foot in support) + .185
        best = None
        best_cost = math.inf
        for fraction in (.50, .75, 1.0):
            center = interpolate(nominal, measured, fraction)
            for lower in (0.0, .008, .016):
                candidate = Point(center.x, center.y, center.z - lower)
                if candidate.z < minimum_z or abs(candidate.z - nominal.z) > .030:
                    continue
                # Keep the trunk projection inside the triangle of confirmed physical contacts.
                sides = [(b.x - a.x) * (candidate.y - a.y) - (b.y - a.y) * (candidate.x + .012 - a.x)
                         for a, b in zip(support, support[1:] + support[:1])]
                if min(sides) < 0.0 < max(sides) or not self.anchors_reachable(candidate, heading, .022):
                    continue
                reachable = True
                for target in swing_targets:
                    local = world_to_body.rotate(target - candidate)
                    error = leg_points(self.leg, inverse_leg(self.leg, local))[1] - local
                    if math.hypot(error.x, error.y, error.z) > .020:
                        reachable = False
                        break
                offset = candidate - nominal
                cost = math.hypot(offset.x, offset.y, 2.0 * offset.z)
                if reachable and cost < best_cost:
                    best, best_cost = candidate, cost
        return best

    def reanchor_mixed_shift(self, measured, orientation, heading, feet, loads):
        if loads is None or any(not math.isfinite(load) or load < self.support_minimum for load in loads):
            return None
        if not self.terrain.safe_landing(self.target.x, self.anchors[self.leg].x):
            return None
        offset = measured - self.shift_to
        planar_offset = math.hypot(offset.x, offset.y)
        if planar_offset > .150 or abs(offset.z) > .035:
            return None
        drifts = []
        for foot, anchor in zip(feet, self.anchors):
            error = foot - anchor
            if (not self.terrain.safe_landing(foot.x, anchor.x) or abs(foot.y - self.lane_y) > .40
                    or math.hypot(error.x, error.y) > .145 or abs(error.z) > .031):
                return None
            drifts.append(error)
        translated_footprint = planar_offset > .110
        if translated_footprint:
            # Compare both measured-minus-planned shifts in the world frame.
            shift_x = sum(drift.x for drift in drifts) / len(drifts)
            shift_y = sum(drift.y for drift in drifts) / len(drifts)
            footprint = convex_support_hull(feet)
            if (math.hypot(offset.x - shift_x, offset.y - shift_y) > .035
                    or any(math.hypot(drift.x - shift_x, drift.y - shift_y) > .025 for drift in drifts)
                    or len(footprint) < 3 or not self.prep_support_clear(measured, footprint)):
                return None
        indices = tuple(index for index in range(4) if index != self.leg)
        if (all(self.terrain.same_tread(feet[index].x, self.target.x) for index in indices)
                or not any(math.hypot(drifts[index].x, drifts[index].y) > .075 for index in indices)):
            return None
        self.reanchor_attempted = True

        # Freeze the physically observed footprint only after its existing treads are confirmed.
        observed = [Point(foot.x, foot.y, anchor.z) for foot, anchor in zip(feet, self.anchors)]
        support = [observed[index] for index in indices]
        old_anchors = self.anchors
        self.anchors = observed
        try:
            center = self.center()
            support_x = sum(foot.x for foot in support) / 3 - .012
            support_y = sum(foot.y for foot in support) / 3
            preferred = Point(.26 * center.x + .74 * support_x, .26 * center.y + .74 * support_y, center.z)
            start = feet[self.leg]
            lift_z = max(start.z, self.target.z) + .055
            swing = (Point(start.x, start.y, lift_z),
                     Point(self.target.x, self.target.y, lift_z), self.target)
            if translated_footprint:
                duration = self.swing_time(start, self.target)
                swing += tuple(self.swing_point(duration * sample / 16, start, self.target) for sample in range(17))
            inverse = orientation.inverse()
            retained = self.retained_rear_contacts()
            for candidate in (preferred, Point(preferred.x, preferred.y, measured.z), measured):
                distances = [((b.x - a.x) * (candidate.y - a.y) - (b.y - a.y) * (candidate.x + .012 - a.x))
                             / max(math.hypot(b.x - a.x, b.y - a.y), 1e-6)
                             for a, b in zip(support, support[1:] + support[:1])]
                delta = candidate - measured
                if (min(distances) < .008 and max(distances) > -.008
                        or math.hypot(delta.x, delta.y) > .050 or abs(delta.z) > .030
                        or not self.anchors_reachable(candidate, heading, .022)
                        or not self.retained_rear_clear(candidate, orientation, retained)):
                    continue
                errors = []
                for goal in swing:
                    local = inverse.rotate(goal - candidate)
                    error = leg_points(self.leg, inverse_leg(self.leg, local))[1] - local
                    errors.append(math.hypot(error.x, error.y, error.z))
                if max(errors) <= .020:
                    return observed, candidate
        finally:
            self.anchors = old_anchors
        return None

    def support_ready(self, body, heading, loads, vertical, yaw_rate, measured, lateral_velocity):
        # With a fixed lateral target, accept a small static tracking offset
        # only after the body comes to rest on the measured support feet.
        stationary_nominal = (not self.late_lateral_feedback and lateral_velocity is not None
                              and abs(lateral_velocity) <= .025)
        lateral_tolerance = .075 if stationary_nominal else .055
        return (
            vertical >= .86 and abs(yaw_rate) <= .70
            and (lateral_velocity is None or
                 (abs(self.body.y - measured.y) <= lateral_tolerance
                  and abs(lateral_velocity) <= self.lateral_speed_limit))
            and (loads is None or all(load >= self.support_minimum
                                      for index, load in enumerate(loads) if index != self.leg))
            and self.anchors_reachable(body, heading, .025)
        )

    def trailing_rear_guards(self):
        if (not self.late_transfer or self.phase not in ("shift", "swing", "land", "settling")
                or max(foot.z for foot in self.anchors) - min(foot.z for foot in self.anchors) < .045):
            return {}
        guards = {}
        for index in (2, 3):
            if (index == self.leg and self.phase != "settling"
                    and not (self.phase == "shift" and self.floor_hind_drop())):
                continue
            anchor = self.anchors[index]
            surface = bisect_right(self.terrain.edges, anchor.x)
            if (surface < len(self.terrain.edges)
                    and self.terrain.heights[surface] > self.terrain.heights[surface + 1]
                    and self.terrain.edges[surface] - anchor.x <= .115):
                guards[index] = self.terrain.edges[surface]
        return guards

    def probe_support(self, elapsed, dt, loads, excluded=()):
        if not self.descent_transfer or loads is None:
            return
        if self.phase == "shift" and elapsed < self.transfer_duration:
            return
        if self.phase not in ("shift", "swing", "land", "settling"):
            return
        moving_leg = None if self.phase == "settling" else self.leg
        for index, load in enumerate(loads):
            if index != moving_leg and index not in excluded and load < self.support_minimum:
                self.support_preload[index] = min(self.support_probe_limit,
                                                  self.support_preload[index] + .045 * dt)

    def rebalance_support(self, dt, loads, excluded=()):
        if loads is None:
            return
        if self.rebalance_leg is None:
            unloaded = (index for index, load in enumerate(loads)
                        if index != self.leg and index not in excluded and load < self.support_minimum
                        and self.support_preload[index] >= self.support_probe_limit)
            self.rebalance_leg = min(unloaded, key=loads.__getitem__, default=None)
        if (self.rebalance_leg is None or self.rebalance_leg in excluded
                or loads[self.rebalance_leg] >= self.support_minimum):
            return
        direction = self.anchors[self.rebalance_leg] - self.shift_to
        distance = math.hypot(direction.x, direction.y)
        if distance > 1e-6:
            moved = math.hypot(self.rebalance_offset.x, self.rebalance_offset.y)
            proportion = min(moved + self.rebalance_speed * dt, self.rebalance_limit, distance) / distance
            self.rebalance_offset = Point(proportion * direction.x, proportion * direction.y, 0.0)

    def hind_support_reserve(self, pose, support):
        return (self.prep_support_clear(pose, support)
                and self.prep_support_clear(pose + Point(.040, 0., 0.), support))

    def hind_approach_brake(self, body, feet, velocity):
        # The leading boundary is the segment between the two planted front feet.
        right, left = feet[:2]
        width = left.y - right.y
        if width <= 0. or not right.y <= body.y <= left.y:
            return 0.
        front_x = right.x + (left.x - right.x) * (body.y - right.y) / width
        closing = max(0., velocity.x - (left.x - right.x) * velocity.y / width)
        gap = front_x - (body.x + .012)
        return -min(.045, .24 * closing, max(0., .040 + .24 * closing - gap))

    def hind_drop_ready(self, measured, orientation, dt):
        lag = self.shift_to.x - measured.x
        # Fore-aft error is asymmetric: a rearward body can catch its calf on
        # the lip, whereas a modest lead can increase clearance.
        ready = -.085 <= lag <= self.hind_drop_x_tolerance and clears_descending_lip(
            self.leg, measured, self.target, self.hind_drop_lip,
            self.anchors[self.leg].z - FOOT_RADIUS, orientation,
        )
        if not ready and lag > .005:
            support = [foot for index, foot in enumerate(self.anchors) if index != self.leg]
            # Limit the extra stance command to the forward edge of the support triangle.
            edge_x = []
            for a, b in zip(support, support[1:] + support[:1]):
                if a.y != b.y and min(a.y, b.y) <= self.body.y <= max(a.y, b.y):
                    edge_x.append(a.x + (self.body.y - a.y) / (b.y - a.y) * (b.x - a.x))
            margin = max(0.0, max(edge_x, default=self.body.x) - self.body.x - .012)
            self.forward_lead = min(.024, margin, self.forward_lead + .035 * dt)
        return ready

    def stationary_hind_support(self, body, feet, orientation, loads, yaw_rate, velocity):
        up = orientation.rotate(Point(0., 0., 1.)).z
        loaded = self.stationary_support(feet, loads, up, yaw_rate, velocity, include_moving=True)
        if loaded is None:
            return False
        return self.prep_support_clear(body, [foot for index, foot in enumerate(loaded) if index != self.leg])

    def hind_goal_and_probe_clear(self, body, goal, orientation):
        lip = self.hind_drop_lip + .003
        upper = self.anchors[self.leg].z - FOOT_RADIUS + .003
        return all(clears_descending_lip(self.leg, pose, toe, lip, upper, orientation)
                   for pose in (body, body - Point(.003, 0., .002))
                   for toe in (goal, goal - Point(0., 0., TOUCHDOWN_PROBE)))

    def hind_swing_clear(self, body, start, goal, orientation, reserve=0.):
        lip = self.hind_drop_lip
        upper = self.anchors[self.leg].z - FOOT_RADIUS
        frame = orientation.inverse()
        extension = self.swing_time(start, goal) - self.swing_duration
        for sample in range(17):
            fraction = sample / 16
            # Keep the original spatial samples through the longer lowering phase.
            lowering = max(0.0, (fraction - self.swing_lower_fraction) / (1.0 - self.swing_lower_fraction))
            toe = self.swing_point(self.swing_duration * fraction + extension * lowering, start, goal)
            local = frame.rotate(toe - body)
            error = leg_points(self.leg, inverse_leg(self.leg, local))[1] - local
            if (math.hypot(error.x, error.y, error.z) > .008
                    or (abs(toe.x - lip) < FOOT_RADIUS + reserve and toe.z < upper + FOOT_RADIUS + reserve)
                    or (toe.x >= lip + .010 + reserve and not clears_descending_lip(
                        self.leg, body, toe, lip + reserve, upper + reserve, orientation))):
                return False
        return True

    def floor_hind_drop(self):
        return self.hind_drop_lip is not None and self.terrain.height(self.target.x) == 0.0

    def final_floor_stance_clear(self, body, feet, orientation):
        lip = self.terrain.edges[-1]
        upper = self.terrain.heights[-2]
        lower = [(index, lip, upper) for index, foot in enumerate(feet) if foot.x > lip]
        angles = self.rear_handoff_stance(body, feet, orientation, lower)
        if angles is None:
            return False
        for index, foot in enumerate(feet):
            if foot.x < lip:
                knee, ankle = leg_points(index, angles[index*3:index*3+3])
                if max((body + orientation.rotate(p)).x for p in (knee, ankle)) > lip - .010:
                    return False
        support = [f for index, f in enumerate(feet) if index != self.leg]
        hull = convex_support_hull(feet)
        return (len(hull) >= 3 and self.prep_support_clear(body, support)
                and self.prep_support_clear(body, hull))

    def confirm_floor_contact(self, now, body, feet, loads, orientation, stationary, landing_close):
        # The three contacts were verified at lift, and their measured positions
        # and loads have remained inside the ordinary support checks since then.
        if (not landing_close or not stationary or self.last_angles is None
                or loads is None or len(loads) != 4 or not all(math.isfinite(load) for load in loads)
                or self.loaded_support(feet, loads, max_xy_drift=.090) is None
                or not self.final_floor_stance_clear(body, feet, orientation)):
            self.floor_contact_hold = None
            return False
        return self.floor_contacts_still(now, feet)

    def floor_contacts_still(self, now, feet):
        if (self.floor_contact_hold is None or any(
                math.dist((f.x, f.y, f.z), (old.x, old.y, old.z)) > .003
                for f, old in zip(feet, self.floor_contact_hold[1]))):
            self.floor_contact_hold = (now, tuple(feet))
        return now - self.floor_contact_hold[0] >= .125

    def hind_release_clear(self, body, toe, orientation):
        if self.hind_retargeted:
            # Recheck the release with the same reserve used to select the
            # revised foothold. A changed pose may need another candidate.
            return (self.hind_goal_and_probe_clear(body, self.target, orientation)
                    and self.hind_swing_clear(body, toe, self.target, orientation, reserve=.003))
        if not self.floor_hind_drop():
            return True
        upper = self.anchors[self.leg].z - FOOT_RADIUS
        probe = self.target - Point(0., 0., TOUCHDOWN_PROBE)
        return (clears_descending_lip(self.leg, body, probe, self.hind_drop_lip, upper, orientation)
                and self.hind_swing_clear(body, toe, self.target, orientation))

    def reserve_floor_hind_height(self, feet, orientation):
        support = [foot for index, foot in enumerate(feet) if index != self.leg]
        for rise in (0., .004, .008, .012):
            candidate = self.shift_to + Point(0., 0., rise)
            if (self.prep_support_clear(candidate, support)
                    and self.anchors_reachable(candidate, 0., .012, include_moving=True)
                    and all(self.hind_release_clear(pose, feet[self.leg], orientation)
                            for pose in (candidate, candidate - Point(0., 0., .010)))):
                self.shift_to = candidate
                return

    def hind_retarget(self, body, feet, orientation, loads, yaw_rate, velocity):
        lag = self.shift_to.x - body.x
        if not -.085 <= lag <= self.hind_drop_x_tolerance:
            return
        if not self.stationary_hind_support(body, feet, orientation, loads, yaw_rate, velocity):
            return

        if self.hind_nominal_target is None:
            self.hind_nominal_target = self.target
        # Bound repeated clearance corrections relative to the original
        # foothold, even if the trunk settles several times before lift-off.
        offsets = (.005, .010, .015, .020, .025, .030, .035, .040, .045)
        if (self.floor_hind_drop() and self.hind_drop_lip == self.terrain.edges[-1]
                and abs(body.z - self.shift_to.z) <= .030):
            # The far floor extends beyond the last lip. A longer landing
            # can clear the calf through the swing as the trunk settles.
            offsets += (.050, .055, .060)
        start = feet[self.leg]
        for extra in offsets:
            goal = self.hind_nominal_target + Point(extra, 0., 0.)
            if (goal.x <= self.target.x or not self.terrain.safe_landing(goal.x, self.target.x)
                    or not self.hind_goal_and_probe_clear(body, goal, orientation)):
                continue
            if self.hind_swing_clear(body, start, goal, orientation, reserve=.003):
                self.target = goal
                self.from_foot = start
                self.hind_retargeted = True
                self.support_since = None
                return

    def front_drop_goal(self, body, feet, orientation, support):
        nominal = self.shift_to
        upper = self.anchors[self.leg].z - FOOT_RADIUS
        forward_reserve = min(.025, max(0., nominal.x - body.x))
        stopped_x = min(nominal.x, body.x + .035)
        rearward = (Point(stopped_x - dx, nominal.y, nominal.z) for dx in (0., .012, .024, .036, .048))
        # The nominal pose may just exceed the support triangle, while the
        # shorter shift leaves the shin against the lip. Check the gap too.
        gap = nominal.x - stopped_x
        intermediate = (nominal - Point(gap * fraction, 0., 0.)
                        for fraction in (.25, .5, .75) if gap > .004)
        for candidate in (nominal, *rearward, *intermediate):
            if (nominal.x - candidate.x <= .085
                    and self.prep_support_clear(candidate + Point(forward_reserve, 0., 0.), support)
                    and self.prep_support_clear(candidate, support)
                    and self.anchors_reachable(candidate, 0., .022, include_moving=True)
                    and clears_descending_lip(self.leg, candidate, self.target,
                                              self.front_drop_lip, upper, orientation)
                    and clears_descending_lip(self.leg, candidate - Point(.025, 0., .008), self.target,
                                              self.front_drop_lip, upper, orientation)
                    and self.prep_swing_reachable(self.leg, feet[self.leg], self.target, candidate, orientation)):
                return candidate
        return None

    def front_correction_goal(self, body, feet, orientation, support):
        upper = self.anchors[self.leg].z - FOOT_RADIUS
        frame = orientation.inverse()
        for distance in (.018, .024, .030, .036):
            goal = body - Point(distance, 0., 0.)
            if (not self.prep_support_clear(goal + Point(.006, 0., 0.), support)
                    or not self.prep_support_clear(goal, support)
                    or not self.prep_swing_reachable(self.leg, feet[self.leg], self.target, goal, orientation)
                    or not all(clears_descending_lip(self.leg, pose, toe, self.front_drop_lip, upper, orientation)
                               for pose in (goal, goal - Point(.015, 0., .004))
                               for toe in (self.target, self.target - Point(0., 0., TOUCHDOWN_PROBE)))):
                continue
            errors = []
            for fraction in (0., .5, 1.):
                pose = interpolate(body, goal, fraction)
                for index, foot in enumerate(feet):
                    local = frame.rotate(foot - pose)
                    error = leg_points(index, inverse_leg(index, local))[1] - local
                    errors.append(math.hypot(error.x, error.y, error.z))
            if max(errors) <= .008:
                return goal
        return None

    def floor_front_stance_clear(self, body, feet, orientation):
        support = [foot for index, foot in enumerate(feet) if index != self.leg]
        return (self.prep_support_clear(body + Point(.025, 0., 0.), support)
                and self.final_floor_stance_clear(body, feet, orientation)
                and self.upper_front_swing_clear(self.front_drop_lip, body, feet[self.leg], self.target, orientation)
                and all(clears_descending_lip(self.leg, body - Point(.025, 0., .008), toe,
                                              self.front_drop_lip, self.anchors[self.leg].z - FOOT_RADIUS, orientation)
                        for toe in (self.target, self.target - Point(0., 0., TOUCHDOWN_PROBE))))

    def consider_front_correction(self, now, body, feet, orientation, loads, yaw_rate, velocity, *, hold=False):
        if self.front_correction_tried:
            return
        up = orientation.rotate(Point(0., 0., 1.)).z
        grounded = (loads is not None and all(load >= self.support_minimum for load in loads)
                    and up >= .97 and abs(yaw_rate) <= .08 and abs(velocity.z) <= .030
                    and math.hypot(velocity.x, velocity.y) <= .040)
        if grounded:
            for foot, anchor in zip(feet, self.anchors):
                error = foot - anchor
                if (not self.terrain.safe_landing(foot.x, anchor.x) or abs(error.z) > .025
                        or math.hypot(error.x, error.y) > self.reanchor_limit):
                    grounded = False
                    break
        footprint = convex_support_hull(feet) if grounded else []
        if len(footprint) < 3 or not self.prep_support_clear(body, footprint):
            self.front_correction_since = None
            if hold:
                self.floor_contact_hold = None
            return
        if self.front_correction_since is None:
            self.front_correction_since = now
            return
        if now - self.front_correction_since < .08:
            return
        support = [foot for index, foot in enumerate(feet) if index != self.leg]
        if hold:
            if not self.floor_front_stance_clear(body, feet, orientation):
                self.floor_contact_hold = None
                return
            if not self.floor_contacts_still(now, feet):
                return
            goal = body
        else:
            goal = self.front_correction_goal(body, feet, orientation, support)
        if goal is None:
            return

        self.front_correction_tried = True
        self.front_correction = SupportPoseCorrection(now, body, goal, self.last_angles)
        self.anchors = [Point(foot.x, foot.y, anchor.z) for foot, anchor in zip(feet, self.anchors)]
        self.from_foot = feet[self.leg]
        self.shift_to = goal
        self.support_since = None
        self.support_preload = [0.0] * 4
        self.rebalance_leg = None
        self.rebalance_offset = Point(0., 0., 0.)

    def grounded_release_goal(self, body, feet, orientation, native_anchors, retained):
        goal = body + Point(0., 0., .012)
        if not self.prep_swing_reachable(self.leg, feet[self.leg], self.target, goal, orientation):
            return None
        if not all(clears_descending_lip(index, pose, toe, lip, upper, orientation)
                   for index, lip, upper in retained
                   for pose in (goal, goal - Point(.006, 0., .003))
                   for toe in (feet[index], native_anchors[index])):
            return None

        frame = orientation.inverse()
        margins = [-math.inf] * len(retained)
        for sample in range(9):
            fraction = sample / 8
            pose = interpolate(body, goal, fraction)
            toes = [interpolate(foot, anchor, fraction) for foot, anchor in zip(feet, native_anchors)]
            for index, toe in enumerate(toes):
                local = frame.rotate(toe - pose)
                error = leg_points(index, inverse_leg(index, local))[1] - local
                if math.hypot(error.x, error.y, error.z) > .008:
                    return None
            for j, (index, lip, upper) in enumerate(retained):
                clearance = descending_lip_clearance(index, pose, toes[index], lip, upper, orientation)
                if clearance < margins[j] - 1e-6:
                    return None
                margins[j] = clearance
        return goal

    def consider_grounded_release(self, now, body, feet, orientation, loads, yaw_rate, velocity):
        if (self.grounded_release_tried or self.leg >= 2
                or (self.shift_progress < self.transfer_duration - .10
                    and now - self.phase_start < self.transfer_duration)):
            return
        retained = self.retained_rear_contacts()
        up = orientation.rotate(Point(0., 0., 1.)).z
        loaded = self.stationary_support(feet, loads, up, yaw_rate, velocity, include_moving=True,
                                         max_xy_drift=self.reanchor_limit)
        offset = body - self.shift_to
        support = [foot for index, foot in enumerate(feet) if index != self.leg]
        if (not retained or loaded is None or not self.prep_support_clear(body, support)
                or math.hypot(offset.x, offset.y) > .045 or abs(offset.z) > .025):
            self.grounded_release_since = None
            return
        if self.grounded_release_since is None:
            self.grounded_release_since = now
            return
        if now - self.grounded_release_since < .08:
            return

        observed = [Point(foot.x, foot.y, anchor.z) for foot, anchor in zip(feet, self.anchors)]
        goal = self.grounded_release_goal(body, feet, orientation, observed, retained)
        if goal is None:
            return

        self.grounded_release_tried = True
        self.grounded_release = SupportPoseCorrection(now, body, goal, self.last_angles, tuple(feet))
        self.anchors = observed
        self.from_foot = feet[self.leg]
        self.shift_to = goal
        self.support_since = None
        self.support_preload = [0.0] * 4
        self.sagittal_bias = [0.0] * 4

    def update(self, now, measured_body, measured_feet, advance, loads=None,
               measured_orientation=Quaternion(0.0, 0.0, 0.0, 1.0),
               measured_yaw_rate=0.0, yaw_trim=0.0, measured_velocity=Point(0, 0, 0)):
        if self.phase.startswith("blocked:"):
            return self.last_angles
        up = measured_orientation.rotate(Point(0., 0., 1.))
        since_update = 0.0 if self.last_update is None else now - self.last_update
        steady_tilt = (0.0 < since_update <= .25 and self.previous_up is not None
                       and math.hypot(up.x - self.previous_up.x, up.y - self.previous_up.y)
                       <= .12 * since_update)
        self.previous_up = up
        stationary = (steady_tilt and up.z >= .97 and abs(measured_yaw_rate) <= .08
                      and math.hypot(measured_velocity.x, measured_velocity.y) <= .025
                      and abs(measured_velocity.z) <= .030)
        dt = 0.0 if self.last_update is None else max(0.0, min(.05, now - self.last_update))
        self.last_update = now
        if self.rear_handoff is not None:
            return self.update_rear_handoff(now, measured_body, measured_feet, measured_orientation,
                                            loads, stationary)
        if not self.anchors:
            self.anchors = [
                Point(foot.x, foot.y, self.terrain.height(foot.x) + FOOT_RADIUS)
                for foot in measured_feet
            ]
            self.body = measured_body
        if self.grounded_angles is not None and self.phase in ("settling", "idle"):
            vertical = measured_orientation.rotate(Point(0., 0., 1.)).z
            grounded = self.stationary_support(measured_feet, loads, vertical, measured_yaw_rate,
                                               measured_velocity, include_moving=True)
            clear = grounded is not None and self.measured_retained_clear(
                measured_body, measured_feet, measured_orientation, include_moving=True
            )
            if self.phase == "settling":
                if now - self.phase_start > 2.0:
                    self.phase = f"blocked:settling:{LEGS[self.leg]}"
                elif not clear:
                    self.settle_since = None
                elif self.settle_since is None:
                    self.settle_since = now
                elif now - self.settle_since >= .125:
                    self.anchors = [Point(foot.x, foot.y, anchor.z)
                                    for foot, anchor in zip(grounded, self.anchors)]
                    self.body = measured_body
                    self.support_preload = [0.0] * 4
                    self.phase = "idle"
                return self.grounded_angles
            if not advance:
                return self.grounded_angles
            if not clear:
                self.phase = f"blocked:settling:{LEGS[self.leg]}"
                return self.grounded_angles
        if self.phase == "idle" and advance:
            self.start_step(now, measured_body, measured_feet, measured_orientation, loads)
            if self.grounded_angles is not None and self.phase.startswith("blocked:"):
                return self.last_angles
        rear_guards = self.trailing_rear_guards()
        settling_rear = self.phase == "settling"
        world_to_measured = measured_orientation.inverse()
        sagittal = {}
        excluded = set()
        for index, lip in rear_guards.items():
            anchor, foot = self.anchors[index], measured_feet[index]
            if not self.terrain.same_tread(foot.x, anchor.x):
                # A direct return to the old, low probe target would strike the riser.
                self.support_preload[index] = 0.0
                self.phase = f"blocked:support_tread:{LEGS[index]}"
                self.last_angles = tuple(angle for leg, current in enumerate(measured_feet)
                                         for angle in inverse_leg(leg, world_to_measured.rotate(current - measured_body)))
                return self.last_angles
            drift = foot.x - anchor.x
            wanted = min(.018, max(0.0, drift)) if drift > .008 else 0.0
            rate = .060 * dt
            bias = self.sagittal_bias[index]
            self.sagittal_bias[index] = max(bias - rate, min(bias + rate, wanted))
            if foot.x >= lip - .060:
                self.support_preload[index] = 0.0
                excluded.add(index)
            if abs(foot.z - anchor.z) <= .031:
                if settling_rear:
                    if (foot.x >= lip - self.rear_approach_clearance and drift > .008 and loads is not None
                            and loads[index] >= self.support_minimum):
                        limit = lip - TOUCHDOWN_EDGE_CLEARANCE - .010
                        if self.last_angles is not None:
                            offset = index * 3
                            _, ankle = leg_points(index, self.last_angles[offset:offset + 3])
                            previous = measured_body + measured_orientation.rotate(ankle)
                            limit = max(limit, min(previous.x, foot.x) - .10 * dt)
                        sagittal[index] = min(foot.x, limit)
                elif index == self.leg:
                    # Preserve a tracking margin until the last rear foot is
                    # actually lifted. It is still a support during transfer.
                    sagittal[index] = lip - TOUCHDOWN_EDGE_CLEARANCE - .010
                elif self.sagittal_bias[index] > 0.0:
                    sagittal[index] = min(lip - TOUCHDOWN_EDGE_CLEARANCE, foot.x - self.sagittal_bias[index])
        elapsed = now - self.phase_start
        grounded_shift = self.grounded_angles if self.phase == "shift" else None
        if grounded_shift is not None and self.grounded_release is None:
            calf_clear = self.measured_retained_clear(measured_body, measured_feet, measured_orientation)
            if not calf_clear and elapsed < self.transfer_duration + 1.95:
                self.consider_grounded_release(now, measured_body, measured_feet, measured_orientation,
                                               loads, measured_yaw_rate, measured_velocity)
            elif calf_clear:
                self.grounded_release_since = None
            if self.grounded_release is None and (not calf_clear or abs(measured_velocity.x) > self.lateral_speed_limit):
                self.support_since = None
                if elapsed >= self.transfer_duration + 1.95:
                    self.phase = f"blocked:transfer:{LEGS[self.leg]}"
                return self.last_angles
        release = self.grounded_release if self.phase in ("shift", "swing", "land") else None
        release_time = now - release.started_at if release is not None else 0.0
        if release is not None and self.phase == "shift" and (
                abs(measured_velocity.x) > self.lateral_speed_limit
                or self.loaded_support(measured_feet, loads, include_moving=True) is None):
            self.support_since = None
            if elapsed >= self.transfer_duration + 2.60:
                self.phase = f"blocked:transfer:{LEGS[self.leg]}"
            return self.last_angles
        front_drop = self.front_drop_lip is not None and self.phase in ("shift", "swing", "land")
        floor_hind = self.floor_hind_drop() and self.phase in ("shift", "swing", "land")
        drop_brake = max(-.030, min(.030, -.20 * measured_velocity.x)) if front_drop or floor_hind else 0.0
        tread_hind = self.hind_drop_lip is not None and not floor_hind and self.phase in ("shift", "swing", "land")
        if tread_hind:
            drop_brake = self.hind_approach_brake(measured_body, measured_feet, measured_velocity)
        shift_elapsed = elapsed
        if (self.floor_release_feet is not None and self.phase in ("swing", "land")
                and self.loaded_support(measured_feet, loads, anchors=self.floor_release_feet) is None):
            self.floor_release_feet = self.floor_contact_hold = None
        if self.phase == "shift" and self.late_transfer:
            # Keep all four feet down and let the existing stance damping arrest a slide.
            can_shift = abs(measured_velocity.y) <= self.lateral_speed_limit
            if front_drop:
                support = self.loaded_support(measured_feet, loads)
                if not self.front_drop_verified:
                    candidate = None if support is None else self.front_drop_goal(
                        measured_body, measured_feet, measured_orientation, support
                    )
                    if (candidate is None and self.final_landed_front == (self.leg ^ 1)
                            and stationary and self.loaded_support(measured_feet, loads, include_moving=True) is not None):
                        # The retained front can leave the pelvis above the ordinary planning
                        # height. Finish the small shift from its verified current stance.
                        for rise, lead in ((0., 0.), (.006, 0.), (.006, .006), (.010, 0.), (.010, .006), (.015, 0.)):
                            goal = measured_body + Point(lead, 0., rise)
                            if (self.floor_front_stance_clear(goal, measured_feet, measured_orientation)
                                    and all(self.final_floor_stance_clear(interpolate(measured_body, goal, j / 4),
                                                                          measured_feet, measured_orientation)
                                            for j in range(5))):
                                candidate = goal
                                break
                    if candidate is None:
                        if elapsed >= self.transfer_duration + 1.95:
                            self.phase = f"blocked:transfer:{LEGS[self.leg]}"
                        return self.last_angles
                    self.shift_to = candidate
                    self.shift_from = self.body = measured_body
                    self.front_drop_verified = True
                projected = measured_body + Point(.22 * measured_velocity.x, .22 * measured_velocity.y, 0.)
                can_shift = (can_shift and abs(measured_velocity.x) <= .080
                             and support is not None and self.prep_support_clear(projected, support))
                stalled_at_edge = (not can_shift and elapsed >= self.transfer_duration + .32
                                   and measured_body.x - self.shift_to.x >= .025)
                # A planted foot can drift past the usual anchor radius before
                # the trunk comes to rest inside the actual support triangle.
                stopped_on_floor_transfer = (not stalled_at_edge and support is None and stationary
                    and elapsed >= self.transfer_duration + .32 and self.last_angles is not None
                    and self.front_drop_lip == self.terrain.edges[-1]
                    and self.target.z <= FOOT_RADIUS + .001
                    and self.terrain.same_tread(measured_feet[self.leg ^ 1].x, self.target.x)
                    and self.loaded_support(measured_feet, loads, True, max_xy_drift=.090) is not None)
                if not stopped_on_floor_transfer:
                    self.floor_contact_hold = None
                if stalled_at_edge or stopped_on_floor_transfer:
                    self.consider_front_correction(now, measured_body, measured_feet, measured_orientation,
                                                   loads, measured_yaw_rate, measured_velocity,
                                                   hold=stopped_on_floor_transfer)
                elif not self.front_correction_tried:
                    self.front_correction_since = None
            if floor_hind:
                loaded = self.loaded_support(measured_feet, loads, include_moving=True)
                footprint = convex_support_hull(loaded) if loaded is not None else []
                projected = measured_body + Point(.22 * measured_velocity.x, .22 * measured_velocity.y, 0.)
                can_shift = (can_shift and abs(measured_velocity.x) <= .080 and len(footprint) >= 3
                             and self.prep_support_clear(projected, footprint))
            if can_shift:
                self.shift_progress = min(elapsed, self.shift_progress + dt)
            shift_elapsed = self.shift_progress
        correction = self.front_correction if front_drop else None
        if (correction is not None and self.phase == "shift"
                and self.loaded_support(measured_feet, loads, include_moving=True) is None):
            self.support_since = None
            if elapsed >= self.transfer_duration + 2.60:
                self.phase = f"blocked:transfer:{LEGS[self.leg]}"
            return self.last_angles
        # A final front transfer can stop advancing when a support foot
        # unloads. Start its bounded probe on elapsed time so it can reload.
        self.probe_support(elapsed if front_drop else shift_elapsed, dt, loads, excluded)
        targets = list(self.anchors)
        if release is not None and release_time < .50:
            targets = [interpolate(foot, anchor, release_time / .50)
                       for foot, anchor in zip(release.feet, self.anchors)]
        working_leg = self.leg if self.phase in ("swing", "land") else None
        recovering_support = self.phase in ("shift", "swing", "land")
        yaw = measured_orientation.yaw()
        # A leading foot may already be down while the rest of the body is still on the crest.
        past_first_descent = self.past_first_descent()
        lateral_velocity = measured_velocity.y if past_first_descent else None
        planned_lateral = past_first_descent and not self.late_lateral_feedback
        if self.phase == "shift":
            self.body = interpolate(self.shift_from, self.shift_to, shift_elapsed / self.transfer_duration)
            if self.retarget_at is not None:
                self.body = interpolate(self.retarget_from, self.shift_to,
                                        (now - self.retarget_at) / self.retarget_duration)
            ready = shift_elapsed >= self.transfer_duration
            if correction is not None:
                correction_elapsed = now - correction.started_at
                self.body = interpolate(correction.start, correction.goal,
                                        correction_elapsed / self.front_correction_duration)
                ready = (correction_elapsed >= self.front_correction_duration
                         and correction.start.x - measured_body.x >= .010)
                if correction.start == correction.goal:
                    delta = measured_body - correction.goal
                    ready = (correction_elapsed >= self.front_correction_duration and stationary
                             and math.hypot(delta.x, delta.y, delta.z) <= .008
                             and self.floor_front_stance_clear(measured_body, measured_feet, measured_orientation))
            if release is not None:
                self.body = interpolate(release.start, release.goal, release_time / .50)
                ready = (release_time >= .50 and measured_body.z - release.start.z >= .008
                         and self.measured_retained_clear(measured_body, measured_feet, measured_orientation))
            if ready and self.descent_transfer:
                if past_first_descent and grounded_shift is None:
                    if abs(lateral_velocity) <= self.lateral_speed_limit:
                        self.rebalance_support(dt, loads, excluded)
                    self.body += self.rebalance_offset
                hind_ready = self.hind_drop_lip is None or self.hind_drop_ready(
                    measured_body, measured_orientation, dt
                )
                if self.hind_drop_lip is not None and hind_ready:
                    hind_ready = self.hind_release_clear(measured_body, measured_feet[self.leg],
                                                        measured_orientation)
                if not hind_ready and elapsed >= self.transfer_duration + .20:
                    self.hind_retarget(measured_body, measured_feet, measured_orientation, loads,
                                       measured_yaw_rate, measured_velocity)
                    hind_ready = self.hind_drop_ready(measured_body, measured_orientation, 0.0)
                    if hind_ready:
                        hind_ready = self.hind_release_clear(measured_body, measured_feet[self.leg],
                                                            measured_orientation)
                if hind_ready and (floor_hind or self.hind_retargeted):
                    hind_ready = (self.stationary_hind_support(measured_body, measured_feet, measured_orientation,
                                                               loads, measured_yaw_rate, measured_velocity))
                if hind_ready and tread_hind and loads is not None:
                    actual = self.loaded_support(measured_feet, loads)
                    projected = measured_body + Point(.24 * measured_velocity.x, .24 * measured_velocity.y, 0.)
                    hind_ready = (actual is not None and self.prep_support_clear(measured_body, actual)
                                  and self.prep_support_clear(projected, actual))
                body, heading = stance_frame(
                    self.body, measured_body, yaw, measured_yaw_rate, yaw_trim,
                    lateral_velocity, self.forward_lead + drop_brake, planned_lateral=planned_lateral,
                )
                vertical = measured_orientation.rotate(Point(0.0, 0.0, 1.0)).z
                ready = hind_ready and self.support_ready(
                    body, heading, loads, vertical, measured_yaw_rate, measured_body, lateral_velocity
                )
                ready = ready and all(self.terrain.safe_landing(measured_feet[index].x, self.anchors[index].x)
                                      and abs(measured_feet[index].z - self.anchors[index].z) <= .031
                                      for index in rear_guards)
                if self.prep_return_order is not None:
                    actual = self.stationary_support(
                        measured_feet, loads, vertical, measured_yaw_rate, measured_velocity
                    )
                    ready = (ready and actual is not None and self.prep_support_clear(measured_body, actual)
                             and self.prep_swing_reachable(self.leg, measured_feet[self.leg], self.target,
                                                           measured_body, measured_orientation))
                    if ready and self.late_prep_lip is not None:
                        ready = (self.loaded_support(measured_feet, loads, include_moving=True) is not None
                                 and self.prep_front_swing_clear(self.leg, self.late_prep_lip, measured_body,
                                                               measured_feet[self.leg], self.target,
                                                               measured_orientation))
                if front_drop:
                    actual = self.stationary_support(measured_feet, loads, vertical, measured_yaw_rate,
                                                     measured_velocity)
                    ready = (ready and actual is not None and self.prep_support_clear(measured_body, actual)
                             and clears_descending_lip(self.leg, measured_body, self.target, self.front_drop_lip,
                                                       self.anchors[self.leg].z - FOOT_RADIUS, measured_orientation)
                             and self.prep_swing_reachable(self.leg, measured_feet[self.leg], self.target,
                                                           measured_body, measured_orientation))
                if self.reordered_front_lip is not None:
                    actual = self.stationary_support(measured_feet, loads, vertical, measured_yaw_rate,
                                                     measured_velocity)
                    start = measured_feet[self.leg]
                    drift = start - self.anchors[self.leg]
                    ready = (ready and actual is not None and all(math.isfinite(load) for load in loads)
                             and math.hypot(drift.x, drift.y) <= .075
                             and self.prep_support_clear(measured_body, actual)
                             and self.measured_retained_clear(measured_body, measured_feet, measured_orientation)
                             and self.upper_front_swing_clear(self.reordered_front_lip, measured_body, start,
                                                             self.target, measured_orientation))
                if self.late_transfer and self.terrain.same_tread(self.anchors[self.leg].x, self.target.x):
                    ready = ready and self.retained_rear_on_tread(measured_feet)
                if grounded_shift is not None:
                    actual = self.stationary_support(measured_feet, loads, vertical, measured_yaw_rate,
                                                     measured_velocity)
                    ready = (ready and actual is not None and self.prep_support_clear(measured_body, actual)
                             and self.prep_swing_reachable(self.leg, measured_feet[self.leg], self.target,
                                                           measured_body, measured_orientation))
                if (not ready and grounded_shift is None and self.retarget_at is None
                        and (not past_first_descent or planned_lateral)
                        and elapsed >= self.transfer_duration + .225
                        and not self.anchors_reachable(body, heading, .025)):
                    support = self.stationary_support(
                        measured_feet, loads, vertical, measured_yaw_rate, measured_velocity
                    )
                    if support is not None:
                        candidate = self.retarget_mixed_shift(measured_body, measured_orientation, heading, support)
                        if candidate is not None:
                            self.retarget_at = now
                            self.retarget_from, self.shift_to = self.body, candidate
                if (not ready and grounded_shift is None and self.late_transfer and self.retarget_at is None
                        and not self.reanchor_attempted
                        and elapsed >= self.transfer_duration + .40 and vertical >= .97
                        and abs(measured_yaw_rate) <= .08 and abs(measured_velocity.z) <= .030
                        and math.hypot(measured_velocity.x, measured_velocity.y) <= .025
                        and abs(self.body.y - measured_body.y) > (.075 if planned_lateral else .055)):
                    recovery = self.reanchor_mixed_shift(measured_body, measured_orientation, heading,
                                                        measured_feet, loads)
                    if recovery is not None:
                        self.anchors, self.shift_to = recovery
                        self.from_foot = measured_feet[self.leg]
                        self.retarget_at = now
                        self.retarget_from = self.body = measured_body
                        targets = list(self.anchors)
                if ready and self.retarget_at is not None:
                    error = self.shift_to - measured_body
                    ready = (now - self.retarget_at >= self.retarget_duration
                             and math.hypot(error.x, error.y) <= .050 and abs(error.z) <= .030
                             and self.stationary_support(measured_feet, loads, vertical, measured_yaw_rate,
                                                         measured_velocity) is not None)
                if not ready:
                    self.support_since = None
                elif self.support_since is None:
                    self.support_since = now
                dwell = .12 if self.late_transfer else .075
                ready = ready and now - self.support_since >= dwell
            elif not ready:
                self.support_since = None
            if ready:
                if (front_drop or floor_hind or self.hind_retargeted or self.late_prep_lip is not None
                        or self.reordered_front_lip is not None):
                    self.from_foot = measured_feet[self.leg]
                if (floor_hind and self.hind_drop_lip == self.terrain.edges[-1] and stationary
                        and self.loaded_support(measured_feet, loads, include_moving=True) is not None
                        and self.final_floor_stance_clear(measured_body, measured_feet, measured_orientation)):
                    self.floor_release_feet = tuple(measured_feet)
                self.phase = "swing"
                self.phase_start = now
                self.grounded_angles = None
            else:
                extra = .65 if self.late_transfer else 0.0
                if self.rebalance_leg is not None:
                    extra += self.rebalance_extra_time
                if self.forward_lead > 0.0:
                    extra += .75
                if self.retarget_at is not None:
                    extra += self.retarget_duration
                if correction is not None or release is not None:
                    extra += .65
                if elapsed >= self.transfer_duration + 1.3 + extra:
                    self.phase = f"blocked:transfer:{LEGS[self.leg]}"
        elif self.phase == "swing":
            self.support_preload[self.leg] = 0.0
            targets[self.leg] = self.swing_point(elapsed)
            if elapsed >= self.swing_time(self.from_foot, self.target):
                self.phase = "land"
                self.phase_start = now
                self.contact_since = None
        elif self.phase == "land":
            if self.short_landing_from is not None and elapsed > 1.35:
                self.phase = f"blocked:touchdown:{LEGS[self.leg]}"
                return self.last_angles
            # Push by up to 18 mm to press on the tread before using it for weight transfer.
            targets[self.leg] = Point(self.target.x, self.target.y,
                                      self.target.z - min(TOUCHDOWN_PROBE, 0.07 * elapsed))
            foot = measured_feet[self.leg]
            force = None if loads is None else loads[self.leg]
            self.touchdown_attempt = Touchdown(
                self.leg, foot, self.target, measured_body, self.body, force
            )
            error = self.touchdown_attempt.error
            loaded = force is None or force >= self.contact_minimum
            # Once a foot is bearing weight on its current tread, a modest
            # forward slide can be adopted as the next support anchor. Across
            # an actual riser crossing retain the tighter nominal landing gate.
            on_current_tread = self.terrain.same_tread(self.anchors[self.leg].x, self.target.x)
            forward_slip = on_current_tread and 0 <= error.x <= .120 and abs(error.y) <= .045
            close = (
                (math.hypot(error.x, error.y) < .052 or forward_slip) and abs(error.z) < .031
                and self.terrain.safe_landing(foot.x, self.target.x)
            )
            confirmed_floor = False
            if front_drop or floor_hind or self.reordered_front_lip is not None:
                support = self.loaded_support(measured_feet, loads)
                up = measured_orientation.rotate(Point(0., 0., 1.)).z
                if floor_hind and self.floor_release_feet is not None and support is None:
                    confirmed_floor = self.confirm_floor_contact(now, measured_body, measured_feet, loads,
                                                                measured_orientation, stationary, close and loaded)
                    if confirmed_floor:
                        support = [f for index, f in enumerate(measured_feet) if index != self.leg]
                else:
                    self.floor_contact_hold = None
                close = (close and support is not None and up >= .90
                         and measured_body.z >= max(anchor.z for anchor in support) + .185)
            if self.short_landing_from is not None:
                movement = foot - self.short_landing_from
                up = measured_orientation.rotate(Point(0., 0., 1.)).z
                support = self.stationary_support(measured_feet, loads, up, measured_yaw_rate, measured_velocity)
                close = (close and math.hypot(error.x, error.y) <= .026 and abs(error.z) <= .020
                         and math.hypot(movement.x, movement.y) >= .020
                         and support is not None and self.prep_support_clear(measured_body, support))
            if close and loaded:
                if self.contact_since is None:
                    self.contact_since = now
                elif now - self.contact_since >= 0.075:
                    self.last_touchdown = self.touchdown_attempt
                    dropped = self.anchors[self.leg].z - self.target.z > .050
                    self.anchors[self.leg] = Point(foot.x, foot.y, self.target.z)
                    if dropped and self.leg < 2 and self.target.x > self.terrain.edges[-1]:
                        self.final_landed_front = (self.leg if self.anchors[self.leg ^ 1].x < self.terrain.edges[-1]
                                                   else None)
                    if self.prep_return_order is None:
                        self.order_index = (self.order_index + 1) % len(self.order)
                    else:
                        self.order_index = self.prep_return_order
                        self.prep_return_order = None
                    heavy = force is not None and force >= 65.0
                    if confirmed_floor:
                        self.anchors = [Point(f.x, f.y, a.z) for f, a in zip(measured_feet, self.anchors)]
                        self.body = measured_body
                        self.grounded_angles = self.last_angles
                        self.settle_since = None
                        self.phase, self.phase_start = "settling", now
                        return self.grounded_angles
                    if self.descent_transfer and (dropped or heavy):
                        self.settle_from = self.body
                        self.settle_to = self.center()
                        self.settle_lift = None
                        retained = self.retained_rear_contacts(True)
                        if not self.retained_rear_clear(self.settle_to, measured_orientation, retained):
                            self.settle_from = measured_body
                            if (dropped and self.last_angles is not None
                                    and any(index == self.leg for index, _, _ in retained)
                                    and self.loaded_support(measured_feet, loads, include_moving=True) is not None
                                    and self.measured_retained_clear(measured_body, measured_feet,
                                                                     measured_orientation, include_moving=True)):
                                # Keep the loaded joint targets while a truly grounded base settles.
                                self.settle_to = self.body = measured_body
                                self.grounded_angles = self.last_angles
                            else:
                                if dropped and any(index == self.leg for index, _, _ in retained):
                                    self.rear_handoff = self.start_rear_handoff(
                                        now, measured_body, measured_feet, measured_orientation, loads,
                                        retained, stationary,
                                    )
                                    if self.rear_handoff is not None:
                                        self.settle_since = None
                                        self.phase = "settling"
                                        self.phase_start = now
                                        self.last_angles = self.rear_handoff.angles
                                        return self.last_angles
                                guarded = self.protect_retained_rear(
                                    self.settle_to, measured_orientation, True, recenter_from=measured_body
                                )
                                self.settle_to = guarded or measured_body
                                if guarded is not None:
                                    self.settle_lift = Point(measured_body.x, measured_body.y,
                                                             max(guarded.z, measured_body.z))
                        self.settle_since = None
                        self.phase = "settling"
                        self.phase_start = now
                        if self.grounded_angles is not None:
                            return self.grounded_angles
                    else:
                        self.phase = "idle"
            else:
                self.contact_since = None
                if self.short_landing_from is None and .60 <= elapsed < 2.0:
                    candidate = self.shorter_front_landing(measured_body, measured_feet, loads,
                                                          measured_orientation, measured_yaw_rate, measured_velocity)
                    if candidate is not None:
                        self.short_landing_from = self.from_foot = foot
                        targets[self.leg] = foot
                        self.target = candidate
                        self.phase = "swing"
                        self.phase_start = now
                if elapsed > 2.0:
                    self.phase = f"blocked:touchdown:{LEGS[self.leg]}"
        elif self.phase == "settling":
            settle_time = .36
            if self.settle_lift is None:
                self.body = interpolate(self.settle_from, self.settle_to, elapsed / settle_time)
            else:
                # Raise in place before the trunk moves back across the retaining knee.
                settle_time = .82
                if elapsed < .27:
                    self.body = interpolate(self.settle_from, self.settle_lift, elapsed / .27)
                else:
                    self.body = interpolate(self.settle_lift, self.settle_to, (elapsed - .27) / .55)
            supported = loads is None or all(load >= self.support_minimum for load in loads)
            vertical = measured_orientation.rotate(Point(0.0, 0.0, 1.0)).z
            stable = (supported and vertical >= .86 and abs(measured_yaw_rate) <= .45
                      and (lateral_velocity is None or abs(lateral_velocity) <= self.lateral_speed_limit)
                      and self.retained_rear_on_tread(measured_feet, True)
                      and all(self.terrain.safe_landing(measured_feet[index].x, self.anchors[index].x)
                              for index in rear_guards))
            if elapsed >= settle_time and stable:
                if self.settle_since is None:
                    self.settle_since = now
                elif now - self.settle_since >= .075:
                    self.phase = "idle"
            else:
                self.settle_since = None
            if elapsed > 2.0 and self.phase == "settling":
                self.phase = f"blocked:settling:{LEGS[self.leg]}"
        if self.phase == "idle" and not advance:
            self.body = interpolate(self.body, self.center(), 0.08)
        stance_body = self.body
        world_to_stance = None
        if self.descent_transfer:
            stance_body, heading = stance_frame(
                self.body, measured_body, yaw, measured_yaw_rate, yaw_trim,
                lateral_velocity, self.forward_lead + drop_brake, planned_lateral=planned_lateral,
            )
            world_to_stance = Quaternion(0.0, 0.0, -math.sin(heading / 2), math.cos(heading / 2))
        if correction is not None or release is not None:
            stance_body = self.body + Point(drop_brake, 0., 0.)
            world_to_stance = world_to_measured
        if self.phase == "idle":
            # Save the effective stance only at a direct rear touchdown. The
            # other three legs were already supporting the trunk in this frame.
            self.stance_handoff = None
            if (advance and working_leg in (2, 3) and self.late_transfer
                    and self.rebalance_leg is None and self.retarget_at is None and not rear_guards
                    and loads is not None and all(load >= self.support_minimum for load in loads)):
                self.stance_handoff = (stance_body, world_to_stance)
        elif self.stance_handoff is not None and (
                self.phase != "shift" or elapsed >= .20 or not self.late_transfer or self.leg >= 2
                or self.target.z <= FOOT_RADIUS + .050 or self.anchors[self.leg].z - self.target.z < .050
                or grounded_shift is not None or self.prep_return_order is not None
                or self.reordered_front_lip is not None or rear_guards):
            self.stance_handoff = None
        handoff = self.stance_handoff if self.phase == "shift" else None
        angles = []
        for index, foot in enumerate(targets):
            if index == working_leg:
                local = world_to_measured.rotate(foot - measured_body)
            else:
                stance_target = Point(foot.x, foot.y, foot.z - self.support_preload[index])
                measured_foot = measured_feet[index]
                if (front_drop and self.phase == "shift" and self.support_preload[index] > 0.
                        and index not in excluded and self.terrain.safe_landing(measured_foot.x, foot.x)
                        and abs(measured_foot.z - foot.z) <= .031
                        and math.hypot(measured_foot.x - foot.x, measured_foot.y - foot.y)
                        <= self.reanchor_limit):
                    # Restore pressure at the contact before trying to move the trunk.
                    local = world_to_measured.rotate(
                        Point(measured_foot.x, measured_foot.y, stance_target.z) - measured_body
                    )
                elif recovering_support and index == self.rebalance_leg and index not in excluded:
                    # Place this unloading support foot in the world from the real trunk pose.
                    local = world_to_measured.rotate(stance_target - measured_body)
                else:
                    local = stance_target - stance_body
                    if world_to_stance is not None:
                        local = world_to_stance.rotate(local)
                    if handoff is not None and index != self.last_touchdown.leg:
                        previous_body, previous_frame = handoff
                        previous = previous_frame.rotate(stance_target - previous_body)
                        local = interpolate(previous, local, elapsed / .20)
                    if index in sagittal:
                        nominal = measured_body + measured_orientation.rotate(local)
                        x = (min(nominal.x, sagittal[index]) if index == self.leg or settling_rear
                             else sagittal[index])
                        safe = Point(x, nominal.y, max(nominal.z, self.anchors[index].z))
                        local = world_to_measured.rotate(safe - measured_body)
            angles.extend(inverse_leg(index, local))
        if grounded_shift is not None:
            fraction = min(1.0, shift_elapsed / .20)
            blend = fraction * fraction * (3.0 - 2.0 * fraction)
            angles = [start + blend * (finish - start) for start, finish in zip(grounded_shift, angles)]
        pose_correction = release or correction
        if pose_correction is not None and pose_correction.angles is not None and now - pose_correction.started_at < .15:
            fraction = (now - pose_correction.started_at) / .15
            blend = fraction * fraction * (3.0 - 2.0 * fraction)
            angles = [start + blend * (finish - start) for start, finish in zip(pose_correction.angles, angles)]
        self.last_angles = tuple(angles)
        return self.last_angles
