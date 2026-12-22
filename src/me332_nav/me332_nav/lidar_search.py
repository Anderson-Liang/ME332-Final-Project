"""Prior-free, bounded 2-D lidar mapping and frontier/A* planning."""
from heapq import heappop, heappush
import math
import numpy as np
from scipy.ndimage import binary_opening, distance_transform_edt, label
from scipy.spatial import cKDTree

from me332_go2.front_lidar import MAX_RANGE, MIN_RANGE, OFFSET

RES=.075
SIZE=320
ORIGIN=-SIZE*RES/2
# Normal flat-maze planning distances in metres, also shown in RViz.
WALL_MARGIN = .30
WALL_COST_RADIUS = .53
MOUNT=np.array(OFFSET[:2])
STEPS=((-1,0,1),(1,0,1),(0,-1,1),(0,1,1),(-1,-1,1.414),(-1,1,1.414),(1,-1,1.414),(1,1,1.414))
def angle(x):
    return math.atan2(math.sin(x),math.cos(x))
def rot(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s],[s,c]])
def cell(xy):
    return tuple(np.floor((np.asarray(xy)-ORIGIN)/RES).astype(int))
def xy(c):
    return ORIGIN+(np.asarray(c)+.5)*RES

def returns(angles, ranges):
    # No rear-mounted sensor or fixed gripper silhouette: near walls in
    # front of the chin must survive both mapping and the motion guard.
    return np.isfinite(angles) & np.isfinite(ranges) & (ranges > MIN_RANGE) & (ranges < MAX_RANGE)


def mark_footprint(grid, position, yaw):
    """Connect the forward scan origin to the robot's known footprint.

    Only previously unknown cells under the body become free. Never overwrite
    obstacle evidence or infer free space beyond the robot in its blind sector.
    """
    local = np.mgrid[-.30:.31:RES/2, -.18:.19:RES/2].reshape(2, -1).T
    indices = np.floor((local @ rot(yaw).T + position - ORIGIN) / RES).astype(int)
    x, y = indices[np.all((indices >= 0) & (indices < SIZE), axis=1)].T
    unknown = grid[x, y] == 0
    grid[x[unknown], y[unknown]] = -1


def scan_match(local, reference, guess):
    """Robust ICP. Estimate pose using point-to-line constraints on scan returns."""
    if len(local)<40 or len(reference)<40: return np.asarray(guess).copy(),False
    tree=cKDTree(reference)
    _,jj=tree.query(reference,k=9)
    around=reference[jj]; diff=around-around.mean(axis=1,keepdims=True)
    _,axes=np.linalg.eigh(np.einsum('nki,nkj->nij',diff,diff))
    normals=axes[:,:,0]
    pos=np.asarray(guess,dtype=float).copy()
    for _ in range(11):
        v=local@rot(pos[2]).T
        world=v+pos[:2]
        d,i=tree.query(world)
        which=d<.20
        if which.sum()<max(30,len(local)*.39): return np.asarray(guess).copy(),False
        w,n=v[which],normals[i[which]]
        residual=np.einsum('ij,ij->i',reference[i[which]]-world[which],n)
        valid=abs(residual)<.09
        if valid.sum()<30: return np.asarray(guess).copy(),False
        A=np.c_[n, -n[:,0]*w[:,1]+n[:,1]*w[:,0]][valid]
        b=residual[valid]
        weights=np.minimum(1,.025/np.maximum(abs(b),.001))**.5
        A=A*weights[:,None];b=b*weights
        step=np.linalg.solve(A.T@A+np.diag([.55,.55,.16]),A.T@b)
        pos+=step
        if np.linalg.norm(step)<.0006: break
    pos[2]=angle(pos[2])
    good=np.linalg.norm(pos[:2]-guess[:2])<.16 and abs(angle(pos[2]-guess[2]))<.24
    return (pos if good else np.asarray(guess).copy()),good

class Mapping:
    def __init__(self):
        self.grid=np.zeros((SIZE,SIZE),np.int16)
        self.pose=np.zeros(3)
        self.reference=None
        self.key=None
        self.scans=0
        self.rejected=0
    def update(self, theta, ranges, predict=(0.,0.,0.), range_max=MAX_RANGE, mount=MOUNT):
        ranges = np.asarray(ranges, dtype=float)
        good = returns(theta, ranges)
        usable_range_max = (range_max is not None and np.isfinite(range_max)
                            and range_max > .20)
        if usable_range_max:
            # ROS LaserScan publishers encode a clear beam as either +Inf or
            # the configured maximum range. Neither value represents an obstacle.
            max_reading = np.isfinite(ranges) & (ranges >= range_max - 1e-6)
            good &= ~max_reading
            no_return = np.isposinf(ranges) | max_reading
        else:
            no_return = np.zeros(ranges.shape, bool)
        rays = good | no_return
        unit=np.column_stack((np.cos(theta),np.sin(theta)))
        ray=unit[good]; d=ranges[good]
        if len(ray)<50:
            self.rejected+=1
            return False
        local=ray*d[:,None]+mount
        if self.reference is not None:
            guess=self.pose+np.asarray(predict)
            p,ok=scan_match(local[::2],self.reference,guess)
            if not ok:
                self.rejected+=1
                return False
            self.pose=p
        if self.key is None or np.linalg.norm(self.pose[:2]-self.key[:2])>.17 or abs(angle(self.pose[2]-self.key[2]))>.16:
            self.key=self.pose.copy()
            self.reference=local@rot(self.pose[2]).T+self.pose[:2]
        self.scans+=1
        if self.scans % 2 == 0: return True
        mapray=unit[rays][::2]
        mapdist=np.where(good[rays], ranges[rays], float(range_max) if usable_range_max else MAX_RANGE)[::2]
        map_hit=good[rays][::2]
        worldray=mapray@rot(self.pose[2]).T
        start=mount@rot(self.pose[2]).T+self.pose[:2]
        mark_footprint(self.grid, self.pose[:2], self.pose[2])
        return integrate_beams(self.grid, start, worldray, mapdist, map_hit)


def integrate_beams(grid, start, worldray, mapdist, map_hit):
    """Ray-trace registered returns, leaving occluded and unseen cells unknown."""
    ts=np.arange(0., float(mapdist.max()), RES*.67)
    free=ts[None,:]<mapdist[:,None]-.095
    indices=np.floor((start+worldray[:,None,:]*ts[None,:,None]-ORIGIN)/RES).astype(int)
    fr=indices[free]
    hit=np.floor((start+worldray[map_hit]*mapdist[map_hit,None]-ORIGIN)/RES).astype(int)
    def flat(a):
        a=a[np.all((a>=0)&(a<SIZE),axis=1)]
        return np.unique(a[:,0]*SIZE+a[:,1])
    f,h=flat(fr),flat(hit)
    arr=grid.ravel()
    f=np.setdiff1d(f,h,assume_unique=True)
    arr[f]=np.maximum(-24,arr[f]-2)
    arr[h]=np.minimum(30,arr[h]+5)
    return True


def astar(allowed, start, goal, clearance=None):
    if not allowed[goal] or not allowed[start]: return None
    costs={start:0.}; prev={}; open_=[(math.dist(start,goal),0.,start)]
    while open_:
        _,g,p=heappop(open_)
        if g!=costs[p]:continue
        if p==goal:
            path=[p]
            while path[-1]!=start:path.append(prev[path[-1]])
            return path[::-1]
        for i,j,w in STEPS:
            q=(p[0]+i,p[1]+j)
            if not (0<=q[0]<allowed.shape[0] and 0<=q[1]<allowed.shape[1] and allowed[q]):continue
            if i and j and not (allowed[p[0]+i,p[1]] and allowed[p[0],p[1]+j]):continue
            penalty = 0. if clearance is None else 4. * max(0., WALL_COST_RADIUS - clearance[q])
            score = g + w * (1. + penalty)
            if score<costs.get(q,math.inf):
                costs[q]=score;prev[q]=p
                heappush(open_,(score+math.dist(q,goal),score,q))
    return None

def route_costs(allowed,start,clearance,revisit=None):
    """One pass prices all reachable frontiers by actual safe walking distance."""
    cost=np.full(allowed.shape,np.inf)
    cost[start]=0.
    heap=[(0.,start)]
    while heap:
        g,p=heappop(heap)
        if g!=cost[p]:continue
        for i,j,w in STEPS:
            q=(p[0]+i,p[1]+j)
            if not (0<=q[0]<allowed.shape[0] and 0<=q[1]<allowed.shape[1] and allowed[q]):continue
            if i and j and not (allowed[p[0]+i,p[1]] and allowed[p[0],p[1]+j]):continue
            extra = 0. if revisit is None else revisit[q]
            next_g = g + w * (1. + 4. * max(0., WALL_COST_RADIUS - clearance[q]) + extra)
            if next_g<cost[q]:
                cost[q]=next_g
                heappush(heap,(next_g,q))
    return cost

def nearest(mask,c,maxdist):
    z=np.argwhere(mask)
    if not len(z):return None
    delta=np.sum((z-c)**2,axis=1)
    i=delta.argmin()
    return tuple(z[i]) if delta[i]<=(maxdist/RES)**2 else None

class ProgressWatch:
    """Sideways motion and repeatedly driving the same segment do not reset the clock."""
    def __init__(self, polyline, started, horizon=7.0, increment=.10):
        points=np.asarray(polyline,float)
        self.points=points[:-1]
        self.delta=np.diff(points,axis=0)
        self.length=np.linalg.norm(self.delta,axis=1)
        self.prefix=np.r_[0.,np.cumsum(self.length)]
        self.horizon=horizon
        self.increment=increment
        self.best=None
        self.last=started

    def remaining(self, point):
        if not len(self.points):return 0.
        delta=np.asarray(point)-self.points
        u=np.clip(np.sum(delta*self.delta,axis=1)/np.maximum(self.length**2,1e-12),0.,1.)
        off=np.linalg.norm(delta-u[:,None]*self.delta,axis=1)
        k=int(np.argmin(off))
        return self.prefix[-1]-(self.prefix[k]+u[k]*self.length[k])+off[k]

    def stalled(self,point,now):
        remain=self.remaining(point)
        if self.best is None or remain<self.best-self.increment:
            self.best=remain
            self.last=now
        return now-self.last>=self.horizon

def excluded_frontiers(points,failed,radius=.50):
    mask=np.zeros(len(points),dtype=bool)
    for c in failed:
        mask |= np.sum((points-np.asarray(c))**2,axis=1)<=(radius/RES)**2
    return mask

def corridor_heading(points, path_heading):
    """Estimate centerline from two parallel lidar walls in the path frame."""
    if abs(path_heading)>.50:
        return None
    p=np.asarray(points)@rot(path_heading)
    x,y=p.T
    # A headwall/corner wins over a centerline correction.
    front=y[(x>.10)&(x<.66)&(abs(y)<.23)]
    # A transverse wall spans the corridor, unlike a compact cluster.
    # This affects only centering, not the independent near-obstacle guard.
    if len(front)>=4 and np.ptp(front)>.24:
        return None
    fits=[]
    for sign in (1,-1):
        bins=[]
        # The chin cannot see both corridor walls behind the shoulders.
        for lo,hi in ((.25,.50),(.50,.75),(.75,1.),(1.,1.25)):
            segment=p[(x>=lo)&(x<hi)&(sign*y>.19)&(sign*y<1.1)]
            if len(segment)<3:
                break
            bins.append(np.median(segment,axis=0))
        if len(bins)<3:
            return None
        bx,by=np.asarray(bins).T
        slope,offset=np.polyfit(bx,by,1)
        if abs(slope)>.35 or max(abs(slope*bx+offset-by))>.075:
            return None
        fits.append((slope,offset))
    (ml,bl),(mr,br)=fits
    if abs(ml-mr)>.19 or not .65<bl-br<1.75:
        return None
    return angle(path_heading+math.atan((ml+mr)/2+(bl+br)/1.30))


def opening_path(allowed, clearance, start, yaw):
    """Follow a wide known opening on startup, instead of chasing a tiny frontier."""
    length=np.arange(1,33)
    best_score=-np.inf
    best=None
    for heading in yaw+np.arange(72)*(math.pi/36):
        pts=np.rint(np.asarray(start)+length[:,None]*np.array([math.cos(heading),math.sin(heading)])).astype(int)
        prev=start
        free=[]
        for q in map(tuple,pts):
            if q==prev:continue
            i,j=q
            if not(0<=i<allowed.shape[0] and 0<=j<allowed.shape[1] and allowed[q]):
                break
            if i!=prev[0] and j!=prev[1] and not(allowed[i,prev[1]] and allowed[prev[0],j]):
                break
            free.append(q)
            prev=q
        if not free or math.dist(start,free[-1])*RES<1.0:
            continue
        for k,q in enumerate(free):
            if math.dist(start,q)*RES>=.95:break
        score=math.dist(start,free[-1])*RES + .72*min(clearance[p] for p in free[:k+1])+.12*math.cos(heading-yaw)
        if score>best_score:
            best_score=score
            best=[start,*free[:k+1]]
    return best


def obstacle_distance(occupied, resolution=RES):
    """Distance in metres to the nearest occupied cell in the lidar grid."""
    return (distance_transform_edt(~occupied) * resolution if occupied.any()
            else np.full(occupied.shape, np.inf))


def traversable(grid, clear=WALL_MARGIN):
    dist = obstacle_distance(grid >= 4)
    return (grid < 0) & (dist >= clear), dist


def line_cells(start, end):
    delta = np.subtract(end, start)
    n = int(np.max(np.abs(delta)))
    return [tuple(c) for c in np.rint(np.linspace(start, end, n + 1)).astype(int)]


def path_clear(grid, path, clear=WALL_MARGIN):
    """Validate against the latest map, including both sides of diagonal steps."""
    if not path:
        return False
    cells = np.asarray(path)
    if (cells < 0).any() or (cells >= grid.shape).any():
        return False
    # Only the route and its inflation margin can affect this check.
    margin = math.ceil(clear / RES)
    lo = np.maximum(cells.min(axis=0) - margin, 0)
    hi = cells.max(axis=0) + margin + 1
    safe, _ = traversable(grid[lo[0]:hi[0], lo[1]:hi[1]], clear)
    i, j = (cells - lo).T
    return bool(safe[i, j].all() and safe[i[:-1], j[1:]].all()
                and safe[i[1:], j[:-1]].all())


def lookahead(grid, path, index, steps=3):
    """Do not let a tracking shortcut cut across a blocked corner."""
    end = min(index + steps, len(path) - 1)
    while end > index + 1 and not path_clear(grid, line_cells(path[index], path[end])):
        end -= 1
    return xy(path[end])


def known_route(grid, origin, dest, previous=()):
    """Repair a route without switching destinations or traversing unknown cells."""
    safe, dist = traversable(grid)
    start = nearest(safe, origin, .12)
    if start is None or not path_clear(grid, line_cells(origin, start), clear=0.):
        return None
    target = nearest(safe, dest, .18)
    route = astar(safe, start, target, dist) if target is not None else None
    if route or not previous:
        return route
    # If the far end disappeared, retain a verified stretch of the same branch
    # as an observation point. Never bridge a newly blocked gap.
    section = []
    for point in previous[:21]:
        if not safe[point]:
            break
        if section and (not safe[section[-1][0], point[1]] or
                        not safe[point[0], section[-1][1]]):
            break
        section.append(point)
    if section and math.dist(section[-1], start) * RES >= .90:
        return astar(safe, start, section[-1], dist)
    return None


def visual_waypoint(grid, position, goal):
    """Steer straight when safe, otherwise replan to the visible disc or a known prefix."""
    origin, dest = cell(position), cell(goal)
    direct = line_cells(origin, dest)
    if path_clear(grid, direct):
        return goal
    path = known_route(grid, origin, dest)
    if path and len(path) > 1:
        return lookahead(grid, path, 0, steps=4)
    # A camera can see farther than the current connected, mapped region.
    # Advance only if the next stretch is fully observed, then check again.
    if len(direct) > 12 and path_clear(grid, direct[:12]):
        return xy(direct[10])
    return None


# Sample 1.8 m in every direction. Sub-cell spacing avoids jumping over thin walls.
_BEARINGS = np.arange(72) * math.tau / 72
_RAYS = np.rint(np.c_[np.cos(_BEARINGS), np.sin(_BEARINGS)][:, None, :]
                * np.arange(.5, 24.5, .5)[None, :, None]).astype(int)


def visible_gain(grid, point, unknown=None):
    """Fraction of sampled ray length in unknown space before the first wall."""
    if unknown is None:
        unknown = grid == 0
    points = _RAYS + point
    inside = ((points >= 0) & (points < grid.shape)).all(axis=2)
    x, y = points.clip(0, np.subtract(grid.shape, 1)).transpose(2, 0, 1)
    visible = np.logical_and.accumulate(inside & (grid[x, y] < 4), axis=1)
    return float(np.mean(visible & unknown[x, y]))


def frontier_goal(grid, allowed, dist, start, yaw, visits, failed, trail):
    # Opening removes isolated scan holes without marking unknown cells walkable.
    neighbors = np.ones((3, 3), dtype=bool)
    unknown = binary_opening(grid == 0, structure=neighbors)
    if not unknown.any():
        return None
    front = allowed & (distance_transform_edt(~unknown) * RES < .30)
    revisit = None
    if len(trail):
        walked = np.zeros(grid.shape, bool)
        walked[tuple(np.asarray(trail[-80:]).T)] = True
        revisit = .38 * np.maximum(0., 1. - distance_transform_edt(~walked) * RES / .45)
    cost = route_costs(allowed, start, dist, revisit)
    front &= np.isfinite(cost)
    groups, count = label(front, structure=neighbors)
    if not count:
        return None
    idx = np.argwhere(front)
    ids = groups[front]
    delta = idx - start
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    score = .49 * cost[front] + 3.5 * (1. - np.cos(heading - yaw))
    score += 12. * np.maximum(0., .40 - dist[front])
    for v in visits[-30:]:
        score += 16. * np.maximum(0., 1. - np.linalg.norm(idx - v, axis=1) / 8)
    score[excluded_frontiers(idx, failed) | (np.linalg.norm(delta, axis=1) < 3)] = np.inf
    # Compare a few separated viewpoints per region. A small remaining opening
    # can still be the only exit, so keep it as a fallback.
    choices = []
    for group in range(1, count + 1):
        members = np.flatnonzero(ids == group)
        selected = []
        for k in members[np.argsort(score[members])]:
            if not np.isfinite(score[k]):
                break
            point = tuple(idx[k])
            if any(math.dist(point, prev) < 5 for prev in selected):
                continue
            selected.append(point)
            gain = visible_gain(grid, point, unknown)
            if gain > 0:
                choices.append((len(members) < 4, score[k] - 11. * gain, point))
            if len(selected) == 4:
                break
    return min(choices)[2] if choices else None


def plan(grid, pose, goal, visits, clear=.31, search_goal=True, failed=(),
         startup=False, trail=()):
    allowed, dist = traversable(grid, clear)
    start = nearest(allowed, cell(pose[:2]), .32)
    if start is None:
        return None, None
    if search_goal and goal is not None:
        target = nearest(allowed, cell(goal), .18)
        if target is not None:
            path = astar(allowed, start, target, dist)
            if path:
                return 'goal', path
    if startup:
        opening = opening_path(allowed, dist, start, pose[2])
        if opening:
            return 'opening', opening
    target = frontier_goal(grid, allowed, dist, start, pose[2], visits, failed, trail)
    if target is None:
        return None, None
    return 'frontier', astar(allowed, start, target, dist)
