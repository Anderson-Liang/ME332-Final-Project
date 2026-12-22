"""Guarded transfer from the nominal stair gait to a local measured-contact crawl."""
import math

from .stairs import (Crawl, FOOT_RADIUS, LEGS, Point, Quaternion, Touchdown,
                     descending_lip_clearance, interpolate, inverse_leg, leg_points)


def planner():
    from . import measured_plan
    return measured_plan


def relief_planner():
    from . import relief
    return relief


def magnitude(p):
    return math.hypot(p.x, p.y, p.z)


def four_leg_ik(body, feet, q):
    inverse = q.inverse()
    return tuple(angle for i, foot in enumerate(feet)
                 for angle in inverse_leg(i, inverse.rotate(foot - body)))


class MeasuredCrawl(Crawl):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = None
        self.good_since = None
        self.last_tick = None
        self.candidate_feet = None
        self.candidate_up = None
        self.local_steps = 0
        self.relief_used = False
        self.lost_since = None

    def _phase(self, mode, phase, now):
        self.mode, self.phase, self.phase_start = mode, phase, now
        self.watchdog_start = now
        self.lost_since = None
        self.good_since = None

    def _continuous(self, condition, now, duration):
        if not condition:
            self.good_since = None
            return False
        if self.good_since is None:
            self.good_since = now
        return now - self.good_since >= duration

    def _blocked(self, reason, now):
        self._phase('blocked', f'blocked:measured_{reason}:{LEGS[self.leg]}', now)
        return self.last_angles

    def _on_anchor(self, foot, anchor, drift=None):
        return (self.terrain.safe_landing(foot.x, anchor.x)
                and abs(foot.z - self.terrain.height(anchor.x) - FOOT_RADIUS) <= .025
                and (drift is None or math.hypot(foot.x - anchor.x, foot.y - anchor.y) <= drift))

    def _plant(self, body, feet, q):
        self.locals = tuple(feet)
        self.stance_q = q
        self.body = body
        measured = four_leg_ik(body, feet, q)
        self.static_bias = tuple(max(-.15, min(.15, a - m))
                                 for a, m in zip(self.last_angles, measured))
        self.previous_command = self.last_angles
        self.last_reference = body

    def _command(self, body, q, moving=None, blend=1.):
        target = self.body
        if self.mode in ('shift','swing','land'):
            dt = max(.016, min(.045,self.tick_dt))
            error = self.body-body
            desired_velocity = self.body-self.last_reference
            def correct(err, delta, velocity, bound):
                return max(-bound,min(bound, .6*err+.035*(delta/dt-velocity)))
            offset = Point(correct(error.x, desired_velocity.x, self.velocity.x,.018),
                           correct(error.y, desired_velocity.y, self.velocity.y,.018),
                           correct(error.z, desired_velocity.z, self.velocity.z,.014))
            for scale in (1.,.5):
                adjusted = self.body+Point(offset.x*scale,offset.y*scale,offset.z*scale)
                if planner().stance_clear(self,adjusted,self.locals,self.stance_q):
                    target = adjusted
                    break
        self.last_reference = self.body
        angles = list(four_leg_ik(target, self.locals, self.stance_q))
        for i in range(len(angles)):
            angles[i] += self.static_bias[i]
        if moving is not None:
            local = q.inverse().rotate(moving - body)
            angles[3*self.leg:3*self.leg+3] = inverse_leg(self.leg, local)
        u = min(1., max(0., blend))
        u = u * u * (3. - 2. * u)
        self.last_angles = tuple(a + u * (b - a) for a, b in zip(self.previous_command, angles))
        return self.last_angles

    def _quiet(self, body, feet, q, loads, yaw_rate, velocity, now):
        up = q.rotate(Point(0., 0., 1.))
        ok = (up.z >= .97 and abs(yaw_rate) <= .08 and math.hypot(velocity.x, velocity.y) <= .025
              and abs(velocity.z) <= .030 and loads is not None
              and all(math.isfinite(n) and n >= self.support_minimum for n in loads)
              and all(self._on_anchor(f, a) for f, a in zip(feet, self.anchors))
              and planner().support_margin(body, feet) >= .008)
        if not ok:
            self.candidate_feet = self.candidate_up = None
        elif (self.candidate_feet is None
              or max(magnitude(a-b) for a, b in zip(feet, self.candidate_feet)) > .006
              or magnitude(up-self.candidate_up) > .014):
            self.candidate_feet, self.candidate_up = tuple(feet), up
            self.good_since = None
        return self._continuous(ok, now, .125)

    def _begin_step(self, body, feet, q, loads, now):
        if self.local_steps >= 120 or now - self.recovery_start > 160.:
            return self._blocked('timeout', now)
        preferred = self.order[self.order_index] if self.local_steps else self.leg
        next_plan = planner().next_step(self, body, tuple(feet), q, loads, preferred)
        if next_plan is None:
            return self._blocked('reach', now)
        self.leg, self.target, self.shift_to = next_plan
        self._plant(body, feet, q)
        self.anchors = list(feet)
        self.from_foot = feet[self.leg]
        self.shift_from = body
        self.transfer_duration = min(1.8, max(.60, magnitude(self.shift_to - body) / .095))
        self.shift_progress = 0.
        self._phase('shift', 'shift', now)
        return self.last_angles

    def update(self, now, measured_body, measured_feet, advance, loads=None,
               measured_orientation=Quaternion(0., 0., 0., 1.), measured_yaw_rate=0.,
               yaw_trim=0., measured_velocity=Point(0., 0., 0.)):
        self.tick_dt = now-self.last_tick if self.last_tick is not None else .025
        self.velocity = measured_velocity
        body, feet, q = measured_body, tuple(measured_feet), measured_orientation
        if self.mode == 'flat':
            command = super().update(now, body, feet, advance, loads, q, measured_yaw_rate,
                                     yaw_trim, measured_velocity)
            t = min(1.,max(0.,(now-self.flat_start)/.22))
            w = t*t*(3.-2.*t)
            self.last_angles = tuple(a+w*(b-a) for a,b in zip(self.flat_angles,command))
            return self.last_angles
        if self.mode is None:
            before = self.last_angles
            result = super().update(now, body, feet, advance, loads, q, measured_yaw_rate,
                                    yaw_trim, measured_velocity)
            edges, heights = self.terrain.edges, self.terrain.heights
            if (before is None or len(self.anchors) != 4 or not edges or heights[-1] >= heights[-2]
                    or max(f.x for f in feet[:2]) < edges[-1] - .20
                    or (len(edges) > 1 and min(f.x for f in feet) <= edges[-2])
                    or not self.phase.startswith(('blocked:transfer:', 'blocked:reach:', 'blocked:settling:'))):
                return result
            self.last_angles = before
            self.recovery_start = now
            self._phase('candidate', 'measured_contact_check', now)
        if self.mode == 'blocked':
            return self.last_angles
        if self.last_tick is not None and now - self.last_tick > .12:
            self.good_since = None
        self.last_tick = now
        elapsed = now - self.phase_start
        if self.mode in ('candidate', 'stand', 'idle'):
            quiet = self._quiet(body, feet, q, loads, measured_yaw_rate, measured_velocity, now)
            if quiet and not planner().stance_clear(self, body, feet, q):
                if self.mode in ('candidate', 'stand') and not self.relief_used and advance:
                    self.relief_used = True
                    relief = relief_planner()
                    goal = relief.safe_relief(self, body, feet, q, loads)
                    if goal is not None and relief.path_improves(self, body, goal, feet, q):
                        self._plant(body, feet, q)
                        self.relief_start, self.relief_goal = body, goal
                        self.relief_progress = 0.
                        self.relief_time = max(.65, magnitude(goal-body) / .034)
                        self._phase('relief', 'measured_relief', now)
                        return self.last_angles
                quiet = False
            if quiet:
                if not advance:
                    if self.mode != 'idle':
                        self._plant(body, feet, q)
                        self.anchors = list(feet)
                        self._phase('idle', 'idle', now)
                    return self.last_angles
                if (self.local_steps and self.terrain.edges
                        and all(f.x > self.terrain.edges[-1]+.055
                                and abs(f.z-FOOT_RADIUS)<.012 for f in feet)):
                    ordinal, last = self.order_index, self.last_touchdown
                    self.flat_start, self.flat_angles = now, self.last_angles
                    Crawl.__init__(self, self.terrain, self.lane_y, self.stride,
                                   late_lateral_feedback=self.late_lateral_feedback)
                    self.mode, self.last_update = 'flat', now
                    self.order_index, self.last_touchdown = ordinal, last
                    self.body = body
                    self.anchors = [Point(f.x,f.y,FOOT_RADIUS) for f in feet]
                    self.last_angles = self.flat_angles
                    return self.last_angles
                return self._begin_step(body, feet, q, loads, now)
            if elapsed > (.80 if self.mode == 'candidate' else 1.65):
                return self._blocked('stand', now)
            return self.last_angles

        if self.mode == 'relief':
            all_contacts = (loads is not None and all(math.isfinite(n) and n >= self.support_minimum
                            for n in loads) and all(self._on_anchor(f, a, .010)
                            for f, a in zip(feet, self.locals)))
            if not all_contacts or planner().support_margin(body, feet) < .008:
                return self._blocked('relief_support', now)
            if (q.rotate(Point(0., 0., 1.)).z < .97 or abs(measured_yaw_rate) > .10
                    or math.hypot(measured_velocity.x, measured_velocity.y) > .055
                    or abs(measured_velocity.z) > .070):
                return self._blocked('relief_motion', now)
            if not advance:
                self._phase('stand', 'settling', now)
                return self.last_angles
            delta = self.relief_goal - self.relief_start
            length = magnitude(delta)
            moved = body - self.relief_start
            along = (moved.x * delta.x + moved.y * delta.y + moved.z * delta.z) / max(length, 1e-9)
            error = math.sqrt(max(0., magnitude(moved)**2 - along**2))
            # Measured load can lift the trunk marginally above the frozen goal.
            # Verify the remaining upward segment and hold without commanding descent.
            if (elapsed >= self.relief_time and 0. <= body.z - self.relief_goal.z <= .005
                    and error <= .007 and planner().stance_clear(self, body, feet, q)
                    and relief_planner().path_improves(self, self.relief_goal, body, feet, q)):
                self._phase('stand', 'settling', now)
                return self.last_angles
            command = interpolate(self.relief_start, self.relief_goal, elapsed / self.relief_time)
            path_safe = relief_planner().path_improves
            if (error > .007 or along < self.relief_progress - .003 or along > length + .005
                    or not path_safe(self, self.body, command, feet, q)
                    or not path_safe(self, body, self.relief_goal, feet, q)):
                return self._blocked('relief_path', now)
            self.relief_progress = max(self.relief_progress, along)
            self.body = command
            self._command(body, q, blend=elapsed / .18)
            if (elapsed >= self.relief_time and magnitude(body-self.relief_goal) <= .009
                    and planner().stance_clear(self, body, feet, q)):
                self._phase('stand', 'settling', now)
            elif elapsed > self.relief_time + .85:
                return self._blocked('relief_timeout', now)
            return self.last_angles

        if loads is None or q.rotate(Point(0., 0., 1.)).z < .94:
            return self._blocked('posture', now)
        supports = [i for i in range(4) if i != self.leg]
        supported = (all(math.isfinite(loads[i]) and loads[i] >= self.support_minimum
                         and self._on_anchor(feet[i], self.locals[i], .075) for i in supports))
        three = [feet[i] for i in supports]
        projected = body + Point(.18 * measured_velocity.x, .18 * measured_velocity.y, 0.)
        tripod = supported and min(planner().support_margin(body, three),
                                   planner().support_margin(projected, three)) >= .008
        if self.mode == 'shift':
            if not advance:
                self._phase('stand', 'settling', now)
                return self.last_angles
            contacts = [foot for i, foot in enumerate(feet) if math.isfinite(loads[i])
                        and loads[i] >= self.support_minimum and self._on_anchor(foot, self.locals[i], .075)]
            if len(contacts) < 3 or planner().support_margin(body, contacts) < .008:
                if self.lost_since is None:
                    self.lost_since = now
                if now - self.lost_since > .15 or now - self.watchdog_start > self.transfer_duration + 1.80:
                    return self._blocked('support', now)
                return self.last_angles
            if self.lost_since is not None:
                self.phase_start += now - self.lost_since
                self.lost_since = None
                elapsed = now - self.phase_start
            self.shift_progress = min(elapsed, self.transfer_duration)
            self.body = interpolate(self.shift_from, self.shift_to, elapsed / self.transfer_duration)
            if (not planner().stance_clear(self, self.body, self.locals, self.stance_q)
                    or not self._on_anchor(feet[self.leg], self.locals[self.leg], .075)):
                return self._blocked('stance', now)
            self._command(body, q, blend=elapsed / .18)
            arrived = (magnitude(body - self.shift_to) <= .040 and math.hypot(
                measured_velocity.x, measured_velocity.y) <= .040 and abs(measured_velocity.z) <= .035
                and abs(measured_yaw_rate) <= .12)
            if self._continuous(elapsed >= self.transfer_duration and tripod and arrived, now, .10):
                if not planner().swing_clear(self, self.leg, feet[self.leg], self.target, body, q):
                    return self._blocked('swing_clearance', now)
                self.from_foot = feet[self.leg]
                self.previous_command = self.last_angles
                self._phase('swing', 'swing', now)
            elif now - self.watchdog_start > self.transfer_duration + 1.80:
                return self._blocked('transfer', now)
            return self.last_angles

        if now - self.watchdog_start > 1.7:
            return self._blocked('timeout', now)
        if not tripod:
            if self.lost_since is None:
                self.lost_since = now
            if now - self.lost_since > .15:
                return self._blocked('support', now)
            return self.last_angles
        if self.lost_since is not None:
            self.phase_start += now - self.lost_since
            self.lost_since = None
            elapsed = now - self.phase_start
        if not planner().swing_clear(self, self.leg, self.from_foot, self.target, body, q):
            return self._blocked('swing_clearance', now)
        if self.mode == 'swing':
            total = self.swing_time(self.from_foot, self.target)
            moving = self.swing_point(elapsed, self.from_foot, self.target)
            self._command(body, q, moving, elapsed / .12)
            if elapsed >= total:
                self._phase('land', 'land', now)
            return self.last_angles

        foot = feet[self.leg]
        contact = (loads[self.leg] >= self.contact_minimum and math.isfinite(loads[self.leg])
                   and math.hypot(foot.x-self.target.x, foot.y-self.target.y) <= .026
                   and abs(foot.z-self.target.z) <= .020 and self.terrain.safe_landing(foot.x, self.target.x))
        if self._continuous(contact, now, .075):
            self.last_touchdown = Touchdown(self.leg, foot, self.target, body, self.shift_to, loads[self.leg])
            self.anchors[self.leg] = Point(foot.x, foot.y, self.target.z)
            self.local_steps += 1
            self.relief_used = False
            self.order_index = (self.order.index(self.leg) + 1) % 4
            self._phase('stand', 'settling', now)
            return self.last_angles
        if contact:
            return self.last_angles
        if elapsed > 1.20:
            return self._blocked('touchdown', now)
        probe = min(.014, elapsed * .025)
        toe = Point(self.target.x, self.target.y, self.target.z - probe)
        lip = self.terrain.descending_lip(self.from_foot, self.target)
        local = q.inverse().rotate(toe - body)
        if (magnitude(leg_points(self.leg, inverse_leg(self.leg, local))[1] - local) > .008
                or (lip is not None and descending_lip_clearance(self.leg, body, toe, lip,
                    self.terrain.height(self.from_foot.x), q) < 0.)):
            return self._blocked('probe_clearance', now)
        return self._command(body, q, toe)
