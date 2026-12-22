"""Explore from an empty lidar map and stop at a camera-detected floor disc."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image, Imu, PointCloud2

from me332_go2.front_camera import IMAGE_TOPIC, OFFSET, focal_length
from me332_go2.front_lidar import CLOUD_TOPIC, MIN_RANGE, OFFSET as LIDAR_OFFSET, RATE as LIDAR_RATE

from .controller import Pose, WaypointFollower
from .go2_lidar import LidarProjection
from .goal_gait import GoalGait, RimHold
from .lidar_search import (
    MOUNT, Mapping, ProgressWatch, angle, cell, corridor_heading, known_route, line_cells, lookahead,
    path_clear, plan, returns, rot, visual_waypoint, xy,
)

PARK_TOLERANCE = .065
BODY_HEIGHT = .24
PIVOT_ANGLE = .58
ODOM_RATE = 40


def clip(x, a, b):
    return max(a, min(x, b))


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_at(history, t):
    """Interpolate at exposure time. Never bridge a long localization outage."""
    previous = None
    for ts, pose in history:
        if abs(ts - t) < 1e-6:
            return pose
        if ts > t:
            if previous is None or ts - previous[0] > .22:
                return None
            start, p = previous
            delta = pose - p
            delta[2] = angle(delta[2])
            return p + delta * ((t - start) / (ts - start))
        previous = ts, pose
    return None


def magenta(image):
    if image.ndim != 3 or image.shape[2] != 3:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (137, 120, 105), (167, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arcs = [c for c in contours if cv2.contourArea(c) >= 28
            and cv2.boundingRect(c)[1] >= image.shape[0] * .22]
    if not arcs:
        return None
    # A projected disc is convex. Hull vertices keep the outer arcs without
    # fitting the internal edges of the palm and fingers as part of the disc.
    hull = cv2.convexHull(np.vstack(arcs))
    x, y, w, h = cv2.boundingRect(hull)
    if not .12 < h / w < 1.5 or sum(map(cv2.contourArea, arcs)) < .12 * w * h:
        return None
    m = cv2.moments(hull)
    return m['m10'] / m['m00'], m['m01'] / m['m00'], m['m00'], (x, y, w, h), hull.reshape(-1, 2)


def _circle_fit(points):
    a = np.c_[2 * points, np.ones(len(points))]
    center = np.linalg.lstsq(a, np.sum(points**2, axis=1), rcond=None)[0][:2]
    return center, np.linalg.norm(points - center, axis=1)


def floor_center(contour, width, height, *, pitch=0., roll=0., body_height=None):
    """Fit the disc in a level frame. Body height is relative to the disc top."""
    p = np.asarray(contour, dtype=float)
    p = p[(p[:, 0] > 2) & (p[:, 0] < width - 3) & (p[:, 1] > 2) & (p[:, 1] < height - 3)]
    if len(p) < 9:
        return None
    fx = focal_length(width)
    rays = np.c_[np.ones(len(p)), (width / 2 - p[:, 0]) / fx, (height / 2 - p[:, 1]) / fx]
    attitude = Rotation.from_euler('xy', [roll, pitch])
    offset = attitude.apply(OFFSET)
    anchor = offset[:2]
    # IMU-only exploration and goal gait have no measured body height.
    camera_height = (.22 if body_height is None else body_height) + offset[2]
    if camera_height <= 0:
        return None
    rays = attitude.apply(rays)
    rays = rays[rays[:, 2] < -.10]
    if len(rays) < 9:
        return None
    ground = -camera_height * rays[:, :2] / rays[:, 2:]
    c, radii = _circle_fit(ground)
    # At a shallow viewing angle the outline may include the bottom of
    # the 20 mm rim on the camera-facing side. Back-project those rays
    # to the lower plane only when that makes the outline more circular.
    facing = np.sum((ground - c) * ground, axis=1) < 0
    if facing.any():
        rim = ground.copy()
        rim[facing] *= (camera_height + .020) / camera_height
        corrected, distances = _circle_fit(rim)
        if np.std(distances) < np.std(radii):
            ground, c, radii = rim, corrected, distances
    radius = np.median(radii)
    if not (.27 < radius < .53 and np.std(radii) < .065
            and np.ptp(ground[:, 0]) > .16 and np.ptp(ground[:, 1]) > .24):
        return None
    if np.ptp(ground[:, 1]) < .60:
        # A partial arc does not reliably determine both radius and scale.
        # Refine the center at the known physical radius instead.
        for _ in range(4):
            delta = ground - c
            d = np.maximum(1e-6, np.linalg.norm(delta, axis=1))
            c += np.linalg.lstsq(delta / d[:, None], d - .40, rcond=None)[0]
        if np.median(abs(np.linalg.norm(ground - c, axis=1) - .40)) > .04:
            return None
    elif body_height is None:
        # Use the physical radius to recover scale only without odometry Z.
        c *= .40 / radius
    center = anchor + c
    if .29 < center[0] < 3.2 and abs(center[1]) < 2.:
        return center
    return None


class Explorer(Node):
    def __init__(self, out):
        super().__init__('me332_lidar_explorer')
        self.map = Mapping()
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 1)
        self.od = self.create_publisher(Odometry, '/odom', 10)
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / 'trace.jsonl').open('w', buffering=1)
        self.lidar = LidarProjection(self)
        self.goal_gait = GoalGait.for_controller(self, normal_height=.04)
        self.rim = RimHold()
        self.dock = None
        self.tilt = Rotation.identity()
        self.mount = MOUNT
        self.create_subscription(PointCloud2, CLOUD_TOPIC, self.cloud, qos_profile_sensor_data)
        self.create_subscription(Image, IMAGE_TOPIC, self.camera, qos_profile_sensor_data)
        self.create_subscription(Imu, '/imu_sensor_broadcaster/imu', self.imu, qos_profile_sensor_data)
        self.timer = self.create_timer(.10, self.tick)
        self.odom_tick = 0
        self.odom_timer = self.create_timer(1./ODOM_RATE, self.publish_odom)
        self.scan_t = self.t0 = self.frame_t = None
        self.wall = time.monotonic()
        self.last_log = self.last_frame = 0.
        self.motion_v = np.zeros(3)
        self.safety = None
        self.poses = deque(maxlen=15)
        self.attitudes = deque(maxlen=300)
        self.pending = deque(maxlen=6)
        self.blocked_since = None
        self.guard_stops = 0
        self.cam_count = 0
        self.image = None
        self.targets = deque(maxlen=8)
        self.target = self.target_t = self.near_t = None
        self.last_range = 0.
        self.retry_visual_after = 0.
        self.park_since = self.park_pose = self.visual_watch = None
        self.path = []
        self.visits = []
        self.trail = []
        self.failed = []
        self.phase = 'ready'
        self.deadline = self.plan_since = 0.
        self.watch = None
        self.repair = None
        self.repairs = 0
        self.last_replan = -10.
        self.result = None
        self.explore_started = self.center_guidance = False

    def note(self, event, **kwargs):
        msg = dict(event=event, t=self.scan_t, pose=self.map.pose.tolist(), **kwargs)
        self.f.write(json.dumps(msg) + '\n')
        if event not in ('sample', 'circle_fit'):
            self.get_logger().info(str(msg))

    def cloud(self, msg):
        t = stamp(msg)
        if self.scan_t is not None and t <= self.scan_t:
            return
        attitude = min(self.attitudes, key=lambda a: abs(a[0]-t), default=None)
        if attitude is None or abs(attitude[0]-t) > .10:
            self.safety = None
            return self.drive()
        _, pitch, roll = attitude
        tilt = Rotation.from_euler('xy', [roll, pitch])
        scan = self.lidar.convert(msg, tilt, BODY_HEIGHT)
        if scan is None:
            self.safety = None
            return self.drive()
        self.tilt = tilt
        self.mount = tilt.apply(LIDAR_OFFSET)[:2]
        self.scan(scan)

    def scan(self, msg):
        t = stamp(msg)
        if self.scan_t is not None and t <= self.scan_t:
            return
        a = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
        z = np.asarray(msg.ranges, dtype=float)
        self.safety = a, z
        prev = self.map.pose.copy()
        dt = .1 if self.scan_t is None else t - self.scan_t
        # Reacquire against the last good keyframe after a gap, without extrapolating.
        if dt > .25:
            self.motion_v[:] = 0.
        if not self.map.update(a, z, self.motion_v * dt * .55, range_max=msg.range_max, mount=self.mount):
            self.safety = None
            self.park_since = None
            self.drive()
            return
        self.scan_t = t
        self.odom_tick = 0
        self.wall = time.monotonic()
        if self.t0 is None:
            self.t0 = t
            self.note('first_scan', prior_cells=0)
        p = self.map.pose
        self.poses.append((t, p.copy()))
        d = p - prev
        d[2] = angle(d[2])
        self.motion_v = .64 * self.motion_v + .36 * d / dt
        self.process_frames()

    def localized(self, now):
        return (self.safety is not None and self.scan_t is not None and -.10 <= now - self.scan_t <= .25
                and time.monotonic() - self.wall <= .70)

    def publish_odom(self):
        now = self.get_clock().now()
        if not self.localized(now.nanoseconds * 1e-9) or self.odom_tick >= ODOM_RATE // LIDAR_RATE:
            return
        p = self.map.pose
        # Anchor the first TF sample at acquisition, before holding this
        # estimate for CHAMP's intervening 40 Hz ticks. Never stamp a held
        # pose at the next lidar acquisition, even if the cloud arrives late.
        m = Odometry()
        stamp_ns = round(self.scan_t*1e9) + self.odom_tick*(1_000_000_000 // ODOM_RATE)
        m.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
        self.odom_tick += 1
        m.header.frame_id = 'odom'
        m.child_frame_id = 'base'
        m.pose.pose.position.x = float(p[0])
        m.pose.pose.position.y = float(p[1])
        m.pose.pose.position.z = BODY_HEIGHT
        # The projected scan's TF cancels this same tilt at the physical lens.
        q = m.pose.pose.orientation
        q.x, q.y, q.z, q.w = (Rotation.from_euler('z', p[2]) * self.tilt).as_quat().tolist()
        local = rot(-p[2]) @ self.motion_v[:2]
        m.twist.twist.linear.x = float(local[0])
        m.twist.twist.linear.y = float(local[1])
        m.twist.twist.angular.z = float(self.motion_v[2])
        self.od.publish(m)

    def imu(self, msg):
        q = msg.orientation
        if .95 < q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w < 1.05:
            pitch = math.asin(clip(2*(q.w*q.y - q.z*q.x), -1., 1.))
            roll = math.atan2(2*(q.w*q.x + q.y*q.z), 1. - 2*(q.x*q.x + q.y*q.y))
            self.attitudes.append((stamp(msg), pitch, roll))

    def camera(self, msg):
        ts = stamp(msg)
        if msg.encoding not in ('rgb8', 'bgr8') or (self.frame_t is not None and ts <= self.frame_t):
            return
        self.frame_t = ts
        self.last_frame = time.monotonic()
        self.cam_count += 1
        data = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
        img = data[:, :3 * msg.width].reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            img = img[:, :, ::-1]
        candidate = magenta(img)
        if candidate is not None:
            self.pending.append((ts, img.copy(), candidate[-1]))
            self.process_frames()

    def process_frames(self):
        while self.pending and self.scan_t is not None and self.pending[0][0] <= self.scan_t:
            ts, img, contour = self.pending.popleft()
            p = pose_at(self.poses, ts)
            if p is None or self.scan_t - ts > .35:
                continue
            attitude = min(self.attitudes, key=lambda a: abs(a[0] - ts), default=None)
            if attitude is None or abs(attitude[0] - ts) > .10:
                continue
            _, pitch, roll = attitude
            h, w = img.shape[:2]
            ctr = floor_center(contour, w, h, pitch=pitch, roll=roll)
            if ctr is not None:
                point = p[:2] + rot(p[2]) @ ctr
                accepted = self.observe_center(ts, point, np.linalg.norm(ctr))
                if accepted:
                    self.image = img
                self.note('circle_fit', exposure=ts, center=point.tolist(), accepted=accepted,
                          target=self.target.tolist() if self.target is not None else None)

    def observe_center(self, ts, point, distance):
        """Reject isolated jumps, but allow a consistent cluster to correct a bad lock."""
        if ts < self.retry_visual_after:
            return False
        self.targets.append((ts, point, distance))
        recent = [(p, d) for t, p, d in self.targets if 0 <= ts - t <= .95]
        if len(recent) < 4:
            return False
        points = np.array([p for p, _ in recent])
        center = np.median(points, axis=0)
        inliers = np.linalg.norm(points - center, axis=1) < (.065 if distance < 1.4 else .115)
        shifting = self.target is not None and np.linalg.norm(center - self.target) >= .20
        if not inliers[-1] or inliers.sum() < (5 if shifting else 4):
            return False
        center = np.median(points[inliers], axis=0)
        close = sum(ok and d < 1.25 for ok, (_, d) in zip(inliers, recent)) >= 4
        if self.near_t is not None and not close:
            return False
        self.target, self.target_t = center, ts
        self.last_range = distance
        if close:
            self.near_t = ts
            self.goal_gait.disc.observe_range(ts, distance)
        return True

    def drive(self, v=0., w=0., lateral=0.):
        m = Twist()
        m.linear.x = float(v)
        m.linear.y = float(lateral)
        m.angular.z = float(w)
        self.cmd.publish(m)

    def report(self, outcome):
        if self.result:
            return
        self.drive()
        self.result = dict(outcome=outcome, accepted_scans=self.map.scans,
                           rejected_scans=self.map.rejected, camera_frames=self.cam_count,
                           final_estimate=self.map.pose.tolist(), sim=self.scan_t,
                           visual_center=None if self.target is None else self.target.tolist(),
                           sensors=[CLOUD_TOPIC, IMAGE_TOPIC, '/imu_sensor_broadcaster/imu'],
                           goal='magenta_floor_circle', prior_waypoints=0,
                           prior_goal_coordinates=False, guard_stops=self.guard_stops)
        self.note('result', detail=outcome)
        np.save(self.out / 'occupancy.npy', self.map.grid)
        (self.out / 'result.json').write_text(json.dumps(self.result, indent=2))

    def release_target(self, reason):
        self.note('visual_lost', reason=reason)
        if reason in ('no_progress', 'obstacle'):
            self.retry_visual_after = self.scan_t + 3.
        if reason == 'no_near_confirmation':
            self.deadline = self.scan_t + 2.
        self.target = self.target_t = self.near_t = None
        self.last_range = 0.
        self.park_since = self.park_pose = self.visual_watch = None
        self.targets.clear()
        self.dock = None
        self.path = []
        self.repair = None
        self.phase = 'explore'
        self.drive()

    def guard(self, t):
        """Brake on the first close scan. Only persistent obstacles invalidate a path."""
        a, z = self.safety
        near = (np.abs(a) < .49) & (z > MIN_RANGE) & (z < .34)
        # The front sensor sees very close speckles. Require a contiguous
        # cluster at short range, or broad support across the braking cone.
        dense = np.convolve(near, np.ones(6, int), mode='valid').max() >= 4
        if not dense and np.count_nonzero(near & (z > .20)) <= 12:
            self.blocked_since = None
            return False
        if self.blocked_since is None:
            self.blocked_since = t
            self.guard_stops += 1
            self.note('guard_stop', phase=self.phase, beams=int(near.sum()),
                      closest=float(z[near].min()))
            np.savez_compressed(self.out / f'guard-{self.guard_stops:03d}.npz',
                                stamp=t, angles=a, ranges=z)
        p = self.map.pose
        confirmed_goal = (self.target is not None and self.near_t is not None
                          and 0. <= t - self.near_t <= 12.
                          and np.linalg.norm(self.target - p[:2]) <= PARK_TOLERANCE)
        if confirmed_goal:
            self.drive()
            self.settle_at_goal(t, p)
            return True
        self.park_since = self.park_pose = None
        if t - self.blocked_since >= .35:
            # A side wall 0.60 m from the body passes only 0.31 m from
            # the lens mid-turn. Keep the planned pivot if the return
            # lies outside the body's turning radius. Never translate here.
            if self.path and np.min(z[near]) > .18:
                _, error = self.route_heading(p)
                if abs(error) >= PIVOT_ANGLE and not self.watch.stalled(p[:2], t):
                    self.drive(0., math.copysign(.49, error))
                    return True
            if self.path:
                self.abandon('obstacle', t)
            if self.target is not None:
                self.release_target('obstacle')
            # Rotate away from the blocked sector without driving into it.
            self.drive(0., -.34 if np.mean(a[near]) > 0 else .34)
        else:
            self.drive()
        return True

    def settle_at_goal(self, t, p):
        """Confirm a stationary camera goal even if its floor disc trips lidar."""
        if self.park_since is None or self.park_pose is None:
            self.park_since = t
            self.park_pose = p[:2].copy()
        elif np.linalg.norm(p[:2] - self.park_pose) > .02:
            self.park_since = t
            self.park_pose = p[:2].copy()
        if t - self.park_since >= 1.5 and np.linalg.norm(self.motion_v[:2]) < .04:
            if self.image is not None:
                cv2.imwrite(str(self.out/'last-circle-view.png'), cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR))
            self.report('goal_center_stopped')
            return True
        return False

    def tick(self):
        if self.result:
            return self.drive()
        now = self.get_clock().now().nanoseconds * 1e-9
        if not self.localized(now):
            self.park_since = None
            if (self.scan_t is not None and (now - self.scan_t > 5. or now < self.scan_t - 1.)) or (
                    self.scan_t is None and now > 18.):
                return self.report('localization_lost')
            return self.drive()
        t, p = self.scan_t, self.map.pose
        if t - self.t0 < 5.:
            return self.drive()
        if now - self.t0 > 320:
            return self.report('exploration_timeout')
        if self.frame_t is None or now - self.frame_t > .6 or time.monotonic() - self.last_frame > 2.:
            self.park_since = None
            if (self.frame_t is None and now - self.t0 > 18.) or (
                    self.frame_t is not None and now - self.frame_t > 5.):
                return self.report('no_fresh_camera')
            return self.drive()
        if not self.trail or math.dist(self.trail[-1], cell(p[:2])) >= 3:
            self.trail.append(cell(p[:2]))
        if t - self.last_log > .18:
            self.last_log = t
            self.note('sample', phase=self.phase, known=int(np.count_nonzero(self.map.grid)),
                      camera_frames=self.cam_count, center_guidance=self.center_guidance,
                      target=None if self.target is None else self.target.tolist())
        self.center_guidance = False
        distance = None if self.target is None else float(np.linalg.norm(self.target - p[:2]))
        self.goal_gait.update(distance, t)
        if self.guard(t):
            return
        if self.target is not None:
            return self.approach(t, p)
        self.explore(t, p)

    def approach(self, t, p):
        delta = self.target - p[:2]
        dist = float(np.linalg.norm(delta))
        # After a confirmed near view the disc leaves the forward camera's FOV.
        near = self.near_t is not None and t - self.near_t <= 12.
        age = t - self.target_t if self.target_t is not None else math.inf
        # The centered palm can hide the disc at intermediate range. Require
        # forward progress, a centered bearing, a clear path and a bounded gap.
        behind_palm = (age <= 7. and .85 < dist < 2.7 and self.last_range - dist > .15
                       and abs(angle(math.atan2(delta[1], delta[0]) - p[2])) < .30)
        if age > 1.8 and not behind_palm and not (near and dist < 1.1):
            return self.release_target('expired')
        if dist < .40 and not near:
            return self.release_target('no_near_confirmation')
        if self.phase != 'visual_goal':
            self.note('visual_center_locked', target=self.target.tolist())
            if self.image is not None:
                cv2.imwrite(str(self.out/'first-detection.png'), cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR))
            self.phase = 'visual_goal'
            self.path = []
            self.visual_watch = ProgressWatch([p[:2], self.target], t, horizon=8., increment=.05)
        # In clear space keep closing on the visual center. A close lidar
        # guard may already have started the separate safe settling path.
        if dist <= PARK_TOLERANCE or self.park_since is not None:
            self.drive()
            if dist > PARK_TOLERANCE:
                self.park_since = self.park_pose = None
            else:
                self.settle_at_goal(t, p)
            return
        if self.visual_watch and self.visual_watch.stalled(p[:2], t):
            return self.release_target('no_progress')
        if near and self.rim.waiting(t, dist, self.tilt.magnitude(), self.get_logger()):
            return self.drive()
        waypoint = visual_waypoint(self.map.grid, p[:2], self.target)
        if waypoint is None:
            # Keep the last good observation while the next scans update the map.
            # Progress and freshness checks above bound this wait.
            return self.drive()
        delta = waypoint - p[:2]
        e = angle(math.atan2(delta[1], delta[0]) - p[2])
        if near and dist < .80 and np.array_equal(waypoint, self.target):
            # Capture the measured approach direction before the camera
            # passes the centre. A few cm of gait sway then require a small
            # lateral correction instead of a large yaw change on the rim.
            if self.dock is None and dist > .40 and abs(e) < .32:
                heading = angle(p[2]+e)
                self.dock = WaypointFollower([self.target], heading, max_linear=.21, max_angular=.40)
                self.dock.initial_yaw = heading
            if self.dock is not None:
                self.dock.waypoints = (self.target,)
                cmd = self.dock.step(Pose(*p))
                return self.drive(cmd.linear, cmd.angular, cmd.lateral)
        if near and age > .35 and dist < .40 and abs(e) < .55:
            # After the disc leaves view use the last close fit and lidar
            # pose. Short, yawing steps can stall on the raised rim.
            return self.drive(.14*math.cos(e), lateral=.14*math.sin(e))
        speed = clip(dist * .55, .035, .17) if abs(e) < .32 else 0.
        self.drive(speed, clip(2. * e, -.40, .40))

    def abandon(self, reason, t, index=0):
        seen = self.path[-1]
        if reason == 'map_changed' and self.repairs < 4:
            self.repair = (t, self.path[index:])
        if reason == 'reached':
            self.visits.append(seen)
        else:
            if reason == 'no_progress' or (reason == 'obstacle' and
                    np.linalg.norm(xy(seen) - self.map.pose[:2]) < .85):
                self.failed.append((t, seen))
                self.visits.append(seen)
            self.note('replan_' + reason, target=xy(seen).tolist(),
                      seconds_without_progress=round(t - self.watch.last, 2),
                      path_age=round(t - self.plan_since, 2))
        self.path = []
        self.watch = None
        self.deadline = t + .30

    def route_heading(self, p):
        ix = int(np.argmin(np.sum((xy(self.path) - p[:2])**2, axis=1)))
        dx, dy = lookahead(self.map.grid, self.path, ix) - p[:2]
        return ix, angle(math.atan2(dy, dx) - p[2])

    def explore(self, t, p):
        self.phase = 'explore'
        if self.path:
            if np.linalg.norm(xy(self.path[-1]) - p[:2]) < .14:
                self.abandon('reached', t)
            elif self.watch.stalled(p[:2], t):
                self.abandon('no_progress', t)
        if t < self.deadline:
            return self.drive()
        if not self.path and self.repair is not None:
            since, previous = self.repair
            self.path = known_route(self.map.grid, cell(p[:2]), previous[-1], previous)
            if not self.path and t - since < 1.2:
                return self.drive()
            self.repair = None
            if self.path:
                self.repairs += 1
                self.start_route('route_repaired', t, p)
        if not self.path:
            if t - self.last_replan < .8:
                return self.drive(0., .44)
            self.last_replan = t
            self.failed = [(ts, c) for ts, c in self.failed if t - ts < 65.]
            mode, self.path = plan(self.map.grid, p, None, self.visits, clear=.30,
                                   search_goal=False, failed=[c for _, c in self.failed],
                                   startup=not self.explore_started, trail=self.trail)
            if not self.path:
                return self.drive(0., .44)
            self.repairs = 0
            self.start_route(mode, t, p)
        ix, error = self.route_heading(p)
        connector = line_cells(cell(p[:2]), self.path[ix])
        if not path_clear(self.map.grid, self.path[ix:]) or not path_clear(
                self.map.grid, connector, clear=0.):
            self.abandon('map_changed', t, ix)
            return self.drive()
        a, z = self.safety
        mask = returns(a, z)
        local = np.c_[z[mask] * np.cos(a[mask]), z[mask] * np.sin(a[mask])] + self.mount
        center = corridor_heading(local, error)
        if center is not None:
            self.center_guidance = True
            error = .30 * error + .70 * center
        speed = .21 * math.cos(error) if abs(error) < PIVOT_ANGLE else 0.
        self.drive(speed, clip(2. * error, -.49, .49))

    def start_route(self, mode, t, p):
        self.plan_since = t
        self.watch = ProgressWatch(xy(self.path), t)
        self.watch.stalled(p[:2], t)
        self.explore_started = True
        self.note(mode, target=xy(self.path[-1]).tolist(), cells=len(self.path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    args, ros = parser.parse_known_args()
    rclpy.init(args=ros)
    n = Explorer(args.out)
    try:
        while rclpy.ok() and n.result is None:
            rclpy.spin_once(n, timeout_sec=.1)
        until = time.monotonic() + 1.
        while rclpy.ok() and time.monotonic() < until:
            rclpy.spin_once(n, timeout_sec=.1)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            n.drive()
        n.f.close()
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
