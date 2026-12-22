"""Choose one forward foothold and a supporting body pose from measured contacts."""
import math
from bisect import bisect_right

from .stairs import (FOOT_RADIUS, HIP_X, SIDE, TOUCHDOWN_EDGE_CLEARANCE, TOUCHDOWN_PROBE,
                     Point, convex_support_hull, descending_lip_clearance, interpolate,
                     inverse_leg, leg_points)


def support_margin(body, feet):
    hull = convex_support_hull(feet)
    if len(hull) < 3:
        return -math.inf
    return min(((b.x-a.x)*(body.y-a.y) - (b.y-a.y)*(body.x+.012-a.x))
               / math.hypot(b.x-a.x, b.y-a.y) for a, b in zip(hull, hull[1:] + hull[:1]))


def leg_clear(crawl, leg, toe, body, q):
    local = q.inverse().rotate(toe - body)
    knee, ankle = leg_points(leg, inverse_leg(leg, local))
    error = ankle - local
    if math.hypot(error.x, error.y, error.z) > .008:
        return False
    knee = body + q.rotate(knee)
    for lip, upper, lower in zip(crawl.terrain.edges, crawl.terrain.heights, crawl.terrain.heights[1:]):
        if lower >= upper or not lip-.025 <= toe.x <= lip+.36:
            continue
        if toe.z > upper+.024 and knee.z > upper+.024:
            continue
        if toe.x <= lip+.012:
            if toe.x > lip and toe.z < upper+.017:
                return False
        elif descending_lip_clearance(leg, body, toe, lip+.002, upper+.002, q) < 0.:
            return False
    return True


def post_stance_reserve(crawl,body,feet,i,goal,q):
    landed = list(feet)
    landed[i] = goal
    # The actual trunk settles lower when the touchdown leg accepts its share of the load.
    for delta in (Point(-.008, 0., -.012), Point(.010, 0., -.005)):
        projected = body + delta
        if not stance_clear(crawl,projected,landed,q):
            return False
    return True


def stance_clear(crawl, body, feet, q):
    return all(leg_clear(crawl, i, f, body, q) for i, f in enumerate(feet))


def swing_clear(crawl, leg, start, goal, body, q):
    if not crawl.terrain.safe_landing(goal.x, goal.x):
        return False
    probe = goal - Point(0., 0., TOUCHDOWN_PROBE)
    if not leg_clear(crawl, leg, probe, body, q):
        return False
    total = crawl.swing_time(start, goal)
    for n in range(17):
        toe = crawl.swing_point(total*n/16, start, goal)
        for lip, a, b in zip(crawl.terrain.edges, crawl.terrain.heights, crawl.terrain.heights[1:]):
            if abs(toe.x-lip) < FOOT_RADIUS and toe.z < max(a, b)+FOOT_RADIUS:
                return False
        if not leg_clear(crawl, leg, toe, body, q):
            return False
    return True


def footholds(crawl, i, feet):
    foot = feet[i]
    terrain = crawl.terrain
    level = bisect_right(terrain.edges, foot.x)
    xs = [foot.x+d for d in (.137, .11, .155, .085, .065)]
    if level < len(terrain.edges) and terrain.heights[level] > terrain.heights[level+1]:
        lip = terrain.edges[level]
        gap = lip-foot.x
        if gap <= (.18 if i < 2 else .20):
            lower = [lip + d for d in ((.11,.085,.14,.175,.20) if i < 2
                                      else (.18,.155,.20,.135,.225,.11,.25))]
            xs = lower + [min(x, lip-.052) for x in xs]
        else:
            xs = [min(x, lip-(.065 if i < 2 else .14)) for x in xs] + [lip-.095]
    lane = getattr(crawl, 'lane_y', .8)
    desired_y = lane+SIDE[i]*.142
    ys = [foot.y + max(-.030, min(.030, desired_y-foot.y)), foot.y]
    for x in dict.fromkeys(xs):
        if x < foot.x+.032 or x > foot.x+.43 or not terrain.safe_landing(x,x):
            continue
        for y in dict.fromkeys(ys):
            yield Point(x,y,terrain.height(x)+FOOT_RADIUS)


def body_candidates(body, feet, i, goal):
    tri = [f for j,f in enumerate(feet) if i != j]
    # Favor nominal hip extension while keeping the measured COM inside the new tripod.
    desired_x = sum(f.x-HIP_X[j] for j,f in enumerate(feet))/4 + .25*(goal.x-feet[i].x)
    pts = {(body.x,body.y)}
    for a in range(1,10):
        for b in range(1,11-a):
            c = 10-a-b
            if c < 1:
                continue
            pts.add(((a*tri[0].x+b*tri[1].x+c*tri[2].x)/10-.012,
                     (a*tri[0].y+b*tri[1].y+c*tri[2].y)/10))
    pts.update((body.x+dx,body.y+dy) for dx in (-.035,0.,.035,.065) for dy in (-.04,-.02,0.,.02,.04))
    feasible = []
    for x,y in pts:
        drift = math.hypot(x-body.x,y-body.y)
        if drift > .168:
            continue
        margin = support_margin(Point(x,y,body.z),tri)
        if margin < .021:
            continue
        # Typical 28 cm body clearance, between the upper and lower planted feet.
        nominal_z = (min(f.z for f in feet)+max(f.z for f in feet))*.5 + .268
        for z in dict.fromkeys((body.z,nominal_z,body.z-.018,body.z+.018,body.z+.032,body.z+.045,body.z-.036)):
            if abs(z-body.z) > .055:
                continue
            cost = (.55*drift + .8*abs(x-desired_x) + .6*abs(z-nominal_z)
                    + .46*abs(z-body.z) + max(0., .036-margin))
            feasible.append((cost,Point(x,y,z)))
    return (p for _,p in sorted(feasible,key=lambda option:option[0]))


def next_step(crawl, body, feet, q, loads, preferred_leg):
    if (len(feet) != 4 or loads is None or len(loads) != 4
            or any(not math.isfinite(v) or v<crawl.support_minimum for v in loads)
            or any(not crawl.terrain.safe_landing(f.x,f.x)
                   or abs(f.z-crawl.terrain.height(f.x)-FOOT_RADIUS)>.025 for f in feet)
            or not stance_clear(crawl,body,feet,q) or support_margin(body,feet)<.008):
        return None
    lag = [f.x-HIP_X[i] for i,f in enumerate(feet)]
    order = sorted(range(4),key=lambda i: (lag[i]+(0 if i==preferred_leg else .12),i))
    if preferred_leg in (2,3):
        hind = feet[preferred_leg]
        front = preferred_leg ^ 3
        level = bisect_right(crawl.terrain.edges,hind.x)
        if level < len(crawl.terrain.edges):
            lip = crawl.terrain.edges[level]
            if (0.<lip-hind.x<=.20 and all(f.x>lip for f in feet[:2])
                    and feet[front].x<lip+.32):
                order.remove(front)
                order.insert(0,front)
    for i in order:
        if lag[i]>min(lag)+.32:
            continue
        checked = {}
        for goal in footholds(crawl,i,feet):
            for target_body in body_candidates(body,feet,i,goal):
                if target_body not in checked:
                    checked[target_body] = all(stance_clear(crawl,p,feet,q) for p in
                                                (target_body,interpolate(body,target_body,.5)))
                if (checked[target_body] and post_stance_reserve(crawl,target_body,feet,i,goal,q)
                        and swing_clear(crawl,i,feet[i],goal,target_body,q)):
                    return i,goal,target_body
    return None
