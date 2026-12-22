"""Explore observed passages with A*. No maze bounds, wall list or destination."""
import math

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.qos import DurabilityPolicy, QoSProfile

from .controller import Command, WaypointFollower
from .goal_gait import RimHold
from .lidar_explore import stamp
from .lidar_search import (
    ORIGIN, RES, SIZE, WALL_MARGIN, angle, astar, cell, line_cells, path_clear, rot, traversable, xy,
)


def clear_segment(grid, p, q):
    return path_clear(grid, line_cells(cell(p), cell(q)))


class Openings:
    """Unvisited viewpoints in an orthogonal maze, sampled at the course cell pitch."""
    pitch = 1.20
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def __init__(self, origin):
        self.origin = np.asarray(origin, dtype=float)
        self.visited = {(0, 0)}

    def index(self, point):
        return tuple(np.rint((point-self.origin)/self.pitch).astype(int))

    def center(self, index):
        return self.origin + self.pitch*np.asarray(index)

    def visit(self, position):
        index = self.index(position)
        if math.dist(self.center(index), position) < .28:
            self.visited.add(index)

    def plan(self, grid, position, yaw):
        """Rank scans into unvisited branches. Revisit a junction if a branch ends."""
        self.return_via = None
        self.alternatives = 0
        current = self.index(position)
        # Use the corridor axis for tie-breaking. A few degrees of gait sway
        # must not flip the choice between two symmetric openings.
        heading = round(yaw/(math.pi/2))*(math.pi/2)
        self.visit(position)
        safe, clearance = traversable(grid)
        start = cell(position)
        if not safe[start]:
            return []
        choices = []
        for node in sorted(self.visited, key=lambda p: math.dist(current, p)):
            for dx, dy in self.directions:
                tip = node
                length = 0
                while True:
                    nxt = tip[0]+dx, tip[1]+dy
                    if nxt in self.visited or not clear_segment(grid, self.center(tip), self.center(nxt)):
                        break
                    tip, length = nxt, length+1
                if not length:
                    continue
                turn = angle(math.atan2(dy, dx)-heading)
                novelty = min(math.dist(tip, seen) for seen in self.visited)
                score = length + novelty + .75*math.cos(turn) - 2.*math.dist(node, current)
                choices.append((round(score, 5), -turn, tip, node))
            if node == current and choices:
                break
        for _, _, tip, source in sorted(choices, reverse=True):
            goal = self.center(tip)
            path = astar(safe, start, cell(goal), clearance)
            if not path:
                continue
            self.alternatives = sum(node == source for _, _, _, node in choices)
            if source != current:
                self.return_via = tuple(self.center(source))
            # Shortcuts are allowed only when the entire swept segment is observed.
            route = [tuple(position)]
            index = 0
            while index < len(path)-1:
                end = len(path)-1
                while end > index+1 and not path_clear(grid, line_cells(path[index], path[end])):
                    end -= 1
                route.append(tuple(xy(path[end])))
                index = end
            route[-1] = tuple(goal)
            return route
        return []


class OnlineMaze:
    """Follow the measured pickup and then explore towards the visual marker."""

    def __init__(self, node, *, speed=.22, turn=.46, notify=None):
        self.node = node
        self.notify = notify or node.get_logger().info
        self.speed, self.turn = speed, turn
        self.openings = self.grid = self.map_time = None
        self.pickup = self.goal = None
        self.docking = False
        self.rim = RimHold()
        self.follower = self.stop_since = None
        self.route = []
        self.last_plan = -math.inf
        self.goal_time = -math.inf
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(OccupancyGrid, '/map', self.on_map, latched)
        for key in ('goal', 'pickup'):
            node.create_subscription(PoseStamped, '/maze/'+key,
                                     lambda m, key=key: self.on_landmark(key, m), latched)
        self.plans = node.create_publisher(Path, '/plan', latched)

    def on_map(self, msg):
        if (msg.header.frame_id != 'odom' or msg.info.width != SIZE or msg.info.height != SIZE
                or abs(msg.info.resolution-RES) > 1.e-6 or len(msg.data) != SIZE*SIZE
                or msg.info.origin.position.x != ORIGIN or msg.info.origin.position.y != ORIGIN
                or (self.map_time is not None and stamp(msg) <= self.map_time)):
            return
        a = np.frombuffer(msg.data, np.int8).reshape(SIZE, SIZE).T
        self.grid = np.where(a == 0, -1, np.where(a >= 50, 10, 0)).astype(np.int8)
        self.map_time = stamp(msg)
        self.header = msg.header

    def on_landmark(self, key, msg):
        p, q = msg.pose.position, msg.pose.orientation
        if msg.header.frame_id != 'odom' or not all(map(math.isfinite, (p.x, p.y, q.z, q.w))):
            return
        yaw = 2*math.atan2(q.z, q.w)
        if key == 'pickup':
            ball = np.array([p.x, p.y])
            self.pickup = (tuple(ball - rot(yaw) @ [.57, 0.]), yaw)
        elif key == 'goal' and stamp(msg) > self.goal_time:
            self.goal, self.goal_time = (p.x, p.y), stamp(msg)

    def ready(self, t):
        return self.map_time is not None and -.15 <= t-self.map_time < .60

    def begin(self, pose):
        self.openings = Openings((pose.x, pose.y))
        self.leaving_pickup = True
        self.return_to_origin = None

    def publish(self, route):
        msg = Path(header=self.header)
        for x, y in route:
            point = PoseStamped(header=msg.header)
            point.pose.position.x, point.pose.position.y = float(x), float(y)
            point.pose.orientation.w = 1.
            msg.poses.append(point)
        self.plans.publish(msg)

    def approach_goal(self, pose, point):
        """Hold the corridor heading when the disc moves underneath the camera."""
        if not self.docking:
            self.docking = True
            bearing = math.atan2(self.goal[1]-pose.y, self.goal[0]-pose.x)
            heading = round(bearing/(math.pi/2))*(math.pi/2)
            self.follower = WaypointFollower([self.goal], heading, max_linear=self.speed,
                                             max_angular=self.turn, dock_tolerance=.034)
            self.follower.initial_yaw = heading
            self.notify('机载相机已确认终点紫圈，开始向圆心停靠')
        self.follower.waypoints = (self.goal,)
        self.publish([point, self.goal])
        return self.follower.step(pose)

    def recover_dock(self, pose, point):
        """Leave an inflated wall margin after a slip, never traverse it along a wall."""
        path = line_cells(cell(point), cell(self.goal))
        # Only the current cell may be inside the planning margin. The very
        # next centre must be clear, including the rest of the observed path.
        if (math.dist(point, self.goal) > .65 or len(path) < 2
                or not path_clear(self.grid, path[1:])
                or not path_clear(self.grid, path[:2], clear=.20)):
            return Command(0., 0.)
        _, clearance = traversable(self.grid)
        initial = clearance[path[0]]
        if initial >= WALL_MARGIN or not path_clear(self.grid, path[:2], clear=initial):
            return Command(0., 0.)
        # Translate away without rotating the extended arm towards the wall.
        delta = self.goal - point
        vx, vy = rot(-pose.yaw) @ delta * (min(.14, self.speed)/np.linalg.norm(delta))
        self.publish([point, self.goal])
        return Command(float(vx), 0., lateral=float(vy))

    def step(self, pose, t, *, tilt=0.):
        point = np.array([pose.x, pose.y])
        self.openings.visit(point)
        if not self.ready(t):
            if self.map_time is None or t-self.map_time > 4.:
                raise RuntimeError('No fresh lidar grid')
            return Command(0., 0.)
        if self.docking:
            if self.rim.waiting(t, math.dist(point, self.goal), tilt, self.node.get_logger()):
                return Command(0., 0.)
            if not clear_segment(self.grid, point, self.goal):
                return self.recover_dock(pose, point)
            return self.approach_goal(pose, point)
        if (self.goal is not None and 0. <= t-self.goal_time <= .8
                and clear_segment(self.grid, point, self.goal)):
            return self.approach_goal(pose, point)
        if self.route and (math.dist(point, self.route[0]) < .14
                           or not path_clear(self.grid, line_cells(cell(point), cell(self.route[0])), clear=.24)):
            self.route = []
            self.follower = None
        if not self.route:
            # The chin sensor cannot look behind the pickup dock. Return
            # along the observed approach before turning on the start disc.
            # Once a scan starts, gait drift must not restart the retreat
            # and command the robot back to the original pickup heading.
            if (self.leaving_pickup and self.stop_since is None
                    and math.dist(point, self.openings.origin) > .12):
                if not clear_segment(self.grid, point, self.openings.origin):
                    return Command(0., 0.)
                if self.return_to_origin is None:
                    self.return_to_origin = WaypointFollower(
                        [self.openings.origin], pose.yaw, max_linear=self.speed, max_angular=self.turn)
                    self.publish([point, self.openings.origin])
                return self.return_to_origin.step(pose)
            # Keep turning between planning ticks, otherwise the gait gets
            # a single pulse followed by a stop and never scans a blind side.
            if t-self.last_plan < .35:
                return Command(0., -self.turn if self.stop_since is not None else 0.)
            self.last_plan = t
            start = self.openings.origin if self.leaving_pickup else point
            plan = self.openings.plan(self.grid, start, pose.yaw)
            if len(plan) < 2:
                if self.stop_since is None:
                    self.stop_since = t
                    self.node.get_logger().info('Scanning for an open branch')
                if t-self.stop_since > 18.:
                    raise RuntimeError('No reachable unexplored branch or confirmed goal')
                return Command(0., -self.turn)
            self.stop_since = None
            via = self.openings.return_via
            if via is not None:
                self.notify(f'当前支路已探索完，A* 规划返回岔口 ({via[0]:.2f}, {via[1]:.2f}) m')
            elif self.openings.alternatives > 1:
                distance = math.dist(start, plan[-1])
                self.notify(f'发现 {self.openings.alternatives} 个探索方向，选择 {distance:.1f} m 外的观察点')
            if self.leaving_pickup:
                # Clear the raised starting disc while holding the arm heading.
                # The first measured opening determines the exit direction.
                delta = np.subtract(plan[1], start)
                join = start + delta*min(1., .68/np.linalg.norm(delta))
                if not clear_segment(self.grid, point, join):
                    if not clear_segment(self.grid, point, start):
                        return Command(0., 0.)
                    join = start
                plan = [tuple(point), tuple(join), *plan[1:]]
                self.leaving_pickup = False
                self.publish(plan)
                self.route = plan[1:]
                self.follower = WaypointFollower([join], pose.yaw, max_linear=self.speed, max_angular=self.turn)
                self.node.get_logger().info(f'Leaving pickup towards lidar opening {tuple(join)}')
                return self.follower.step(pose)
            self.publish(plan)
            self.route = plan[1:]
            end = self.route[0]
            self.node.get_logger().info(
                f'A* on {np.count_nonzero(self.grid)} observed cells to ({end[0]:.3f}, {end[1]:.3f})')
            yaw = math.atan2(end[1]-pose.y, end[0]-pose.x)
            self.follower = WaypointFollower([point, end], yaw, max_linear=self.speed, max_angular=self.turn)
            self.follower.step(pose)
        return self.follower.step(pose)
