"""Recover mild measured calf interference with all four toes planted."""
import math

from .measured_plan import stance_clear, support_margin
from .stairs import FOOT_RADIUS, Point, descending_lip_clearance, interpolate, inverse_leg, leg_points


MAX_DEFICIT = .018
END_CLEARANCE = .005
SUPPORT_MARGIN = .040
MAX_RISE = .035


def _clearances(crawl, pose, feet, q):
    """Return one clearance per nearby descending lip, or None for an unreachable toe."""
    frame = q.inverse()
    gaps = []
    for leg, foot in enumerate(feet):
        local = frame.rotate(foot - pose)
        error = leg_points(leg, inverse_leg(leg, local))[1] - local
        if math.hypot(error.x, error.y, error.z) > .008:
            return None
        for lip, upper, lower in zip(crawl.terrain.edges, crawl.terrain.heights, crawl.terrain.heights[1:]):
            if upper > lower and lip < foot.x <= lip + .36:
                gaps.append(descending_lip_clearance(leg, pose, foot, lip + .002, upper + .002, q))
    return gaps


def path_improves(crawl, start, goal, feet, q):
    """Check partial live motion or a full lift without requiring that a partial lift already clear the lip."""
    if len(feet) != 4 or q is None:
        return False
    coords = [start, goal, *feet]
    if (not all(math.isfinite(v) for p in coords for v in (p.x, p.y, p.z))
            or not all(math.isfinite(v) for v in (q.x, q.y, q.z, q.w))
            or not .98 <= q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w <= 1.02
            or q.rotate(Point(0., 0., 1.)).z < .97):
        return False
    rise = goal.z - start.z
    if (rise < -1e-9 or rise > MAX_RISE + 1e-9 or math.hypot(goal.x-start.x, goal.y-start.y) > .015
            or min(support_margin(start, feet), support_margin(goal, feet)) < SUPPORT_MARGIN):
        return False
    if any(not crawl.terrain.safe_landing(foot.x, foot.x)
           or abs(foot.z - crawl.terrain.height(foot.x) - FOOT_RADIUS) > .025 for foot in feet):
        return False
    original = _clearances(crawl, start, feet, q)
    if original is None or any(v < -MAX_DEFICIT for v in original):
        return False
    previous = original
    # Holds and submillimetre servo increments are valid. Recheck at intervals
    # no farther than 1 mm even when validating a new full-length candidate.
    distance = math.hypot(goal.x-start.x, goal.y-start.y, rise)
    samples = max(1, math.ceil(1.5 * distance/.001))
    for index in range(1, samples+1):
        pose = interpolate(start, goal, index/samples)
        current = _clearances(crawl, pose, feet, q)
        if current is None:
            return False
        for initial, old, new in zip(original, previous, current):
            if initial < END_CLEARANCE:
                if new < old-1e-8:
                    return False
            elif new < END_CLEARANCE:
                return False
        previous = current
    return True


def safe_relief(crawl, body, feet, q, loads):
    """Select the smallest verified vertical lift that leaves positive clearance at every nearby lip."""
    if (q is None or len(feet) != 4 or loads is None or len(loads) != 4
            or any(not math.isfinite(v) or v < crawl.support_minimum for v in loads)
            or stance_clear(crawl, body, feet, q)):
        return None
    for rise in (.020, .025, .030, MAX_RISE):
        goal = body + Point(0., 0., rise)
        if not path_improves(crawl, body, goal, feet, q):
            continue
        final = _clearances(crawl, goal, feet, q)
        if final and min(final) >= END_CLEARANCE and stance_clear(crawl, goal, feet, q):
            return goal
    return None
