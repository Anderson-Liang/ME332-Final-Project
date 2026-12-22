"""Shared measured ascent, platform, descent and landing control."""
from dataclasses import dataclass
import math

from me332_go2.handoff import LandingHandoff
from me332_go2.stairs import Point, Quaternion, feet_from_joints
from me332_nav.stair_traversal import StairTraversal


@dataclass(frozen=True)
class CrossingDecision:
    phase: str
    linear: float = 0.
    lateral: float = 0.
    angular: float = 0.
    switch: str | None = None
    done: bool = False
    reason: str = ''


class StairCrossing:
    """One physical crossing for the standard and long stair courses.

    The caller publishes the returned velocity, performs a verified controller
    switch when requested, and acknowledges it with ``switched``. Failures
    retain current ownership. Controller state is never changed in a cleanup
    block while the robot might still be on a riser.
    """

    def __init__(self, course, speed=.12, *, continuous_rl=False, max_speed=.20,
                 max_approach_speed=None):
        self.course = course
        if (not math.isfinite(speed) or not math.isfinite(max_speed)
                or not .04 <= max_speed <= .90):
            raise ValueError('stair speed must be finite and max_speed must be in [.04, .90] m/s')
        self.speed = max(.04, min(max_speed, speed))
        if max_approach_speed is not None and not (0. < max_approach_speed <= .90):
            raise ValueError('approach speed must be in (0, .90] m/s')
        self.approach_limit = (self.speed if max_approach_speed is None
                               else min(self.speed, max_approach_speed))
        self.traversal = StairTraversal(continuous_rl=continuous_rl)
        self.pending = None
        self.approach_braking = False
        self.top_braking = False
        self.landing_braking = False
        self.last_time = None
        self.last_decision = None
        self.body = None
        self.feet = ()
        self.handoff_invalid_since = None
        self.handoff_invalid_reason = None
        half_width = .725 if course.lane_limit > .4 else .5
        lane = course.origin[1] + course.direction*course.lane
        world = lambda x: course.origin[0] + course.direction*x
        top = course.surfaces[2]
        self.guards = {
            'approach': LandingHandoff(world(course.first_edge), -course.direction,
                                       lane, half_width),
            'crest': LandingHandoff(world(top.left), course.direction, lane, half_width,
                                    near_edge=world(top.right), surface_z=top.height),
            'landing': LandingHandoff(world(course.surfaces[5].left), course.direction,
                                      lane, half_width),
        }

    def receive_joints(self, message):
        for guard in self.guards.values():
            guard.receive_joints(message)

    def receive_loads(self, message):
        for guard in self.guards.values():
            guard.receive_loads(message)

    def waiting_for_feedback(self, now):
        """Defer a stopped support check until both streams reach odometry time."""
        if not self.last_decision or not self.last_decision.reason:
            return False
        guard = self.guards['approach']
        return any(sample is None or sample[0] < now-1.e-8
                   for sample in (guard.joints, guard.loads))

    def measured_support(self, now, body, orientation):
        """Return foot positions and loads aligned to this odometry sample."""
        guard = self.guards['approach']
        joints = guard._aligned(guard.joint_history, now)
        loads = guard._aligned(guard.load_history, now, forces=True)
        values = (now, body.x, body.y, body.z, orientation.x, orientation.y,
                  orientation.z, orientation.w)
        norm = math.hypot(orientation.x, orientation.y, orientation.z, orientation.w)
        if (joints is None or loads is None or not .95 < norm < 1.05
                or not all(math.isfinite(value) for value in (*values, *joints, *loads))):
            return None
        rotation = Quaternion(orientation.x/norm, orientation.y/norm,
                              orientation.z/norm, orientation.w/norm)
        return tuple(body+rotation.rotate(foot) for foot in feet_from_joints(joints)), loads

    def progress(self, x):
        return self.course.direction*(x-self.course.origin[0])

    def _command(self, phase, body, orientation, speed):
        yaw = orientation.yaw() - (math.pi if self.course.direction == -1 else 0.)
        yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        lateral = self.course.direction*(body.y-self.course.origin[1])-self.course.lane
        if abs(lateral) > self.course.lane_limit or abs(yaw) > .50:
            raise RuntimeError('stair alignment exceeded the safe lane or heading')
        return CrossingDecision(phase, speed, max(-.08, min(.08, -1.1*lateral)),
                                max(-.22, min(.22, -1.5*yaw)))

    def _continuous_rl_speed(self, body_progress):
        """Keep a loaded-foot observation window on short isolated treads."""
        if not self.traversal.continuous_rl or not self.course.foot_contact_evidence:
            return self.speed
        for surface in self.course.surfaces[:2]:
            if surface.left-.10 <= body_progress <= surface.right+.10:
                return min(self.speed, .50)
        return self.speed

    def _handoff(self, target, guard, now, body, orientation, speed, angular, idle):
        ready = guard.update(now, body, orientation, speed, angular, idle)
        if guard.failure:
            raise RuntimeError(guard.failure)
        if ready:
            self.pending = target
        return CrossingDecision(self.traversal.phase, switch=self.pending, reason=guard.reason)

    def update(self, now, body, orientation, speed, angular, idle):
        if self.traversal.stopped:
            return CrossingDecision('stopped', reason='crossing has been stopped')
        if self.last_time is not None and now < self.last_time:
            raise RuntimeError('simulation time moved backwards during stair crossing')
        if now == self.last_time and self.last_decision is not None:
            return self.last_decision
        self.last_time, self.body = now, body
        if self.pending:
            return CrossingDecision(self.traversal.phase, switch=self.pending)
        joint = self.guards['approach'].joints
        if (joint is None or abs(now-joint[0]) > .12
                or not all(math.isfinite(value) for value in joint[1])):
            self.last_decision = CrossingDecision(self.traversal.phase, reason='waiting for measured feet')
            return self.last_decision
        self.feet = tuple(body+orientation.rotate(foot) for foot in feet_from_joints(joint[1]))
        progress = [self.progress(foot.x) for foot in self.feet]
        phase = self.traversal.phase
        top = self.course.surfaces[2]
        if phase == 'approach':
            clearance = self.course.first_edge - max(progress)
            if self.traversal.continuous_rl:
                # Leave space for the actor to establish a stride on the floor.
                # A swinging toe can recede several cm after the stop command.
                # Do not let that start a new CHAMP step during the support check.
                run_up = .26
                self.approach_braking |= clearance <= run_up
                # Taper from the body position, independent of the swing phase.
                # The leading feet are about .23 m ahead of the body at braking.
                remaining = self.course.first_edge - self.progress(body.x) - run_up - .23
                approach_speed = .14 + .5*max(0., remaining)
            else:
                self.approach_braking = clearance <= .12
                approach_speed = .12
            if self.approach_braking:
                decision = self._handoff('rl', self.guards['approach'], now, body,
                                         orientation, speed, angular, idle)
            else:
                decision = self._command(phase, body, orientation, min(approach_speed, self.approach_limit))
        elif phase == 'ascent' and self.traversal.continuous_rl:
            # Passing the top is a change of terrain only. Keep the actor
            # running without a zero command, stance reset or ownership change.
            if self.progress(body.x) >= (top.left+top.right)/2:
                self.traversal.enter_descent()
            decision = self._command(
                self.traversal.phase, body, orientation,
                self._continuous_rl_speed(self.progress(body.x)))
        elif phase == 'ascent':
            # Longer platforms provide room for the measured rear-foot
            # retraction during the loaded posture transition. Preserve the
            # shorter platform trajectory and the separate .05 m hard guard.
            reserve = .105 if top.right - top.left >= .8 else .075
            self.top_braking |= (min(progress) >= top.left+reserve
                                 and max(progress) <= top.right-reserve
                                 and all(abs(f.z-(top.height+.02)) <= .04 for f in self.feet))
            if self.top_braking:
                decision = self._handoff('champ', self.guards['crest'], now, body,
                                         orientation, speed, angular, idle)
            elif max(progress) >= top.right-.03:
                raise RuntimeError('no safe four-foot support on crest before descending edge')
            else:
                # The trained actor can converge to a fixed climbing stance
                # below about .10 m/s after ascent trim. Keep the climbing
                # request while the rear feet are on the lower treads. Begin
                # the crest approach at the trailing feet, with a request that
                # still produces swing motion, then brake to zero as soon as
                # all four feet are inside the unchanged .05 m edge margins.
                velocity = min(.14, self.speed) if min(progress) >= top.left-.10 else self.speed
                decision = self._command(phase, body, orientation, velocity)
        elif phase == 'crest':
            # Continue physical boundary monitoring after ownership changes.
            # A previously safe handoff does not guarantee that a later CHAMP
            # step remains on this short platform.
            guard = self.guards['crest']
            guard.update(now, body, orientation, speed, angular, idle)
            if guard.failure:
                raise RuntimeError(guard.failure)
            if max(progress) < top.right-.12:
                decision = self._command(phase, body, orientation, min(.14, self.speed))
            else:
                decision = self._handoff('rl', self.guards['crest'], now, body,
                                         orientation, speed, angular, idle)
        elif phase == 'descent':
            # On the short stairs the body moves back about 5 cm as CHAMP
            # lowers it. Allow another 19 cm for the folded rear shanks.
            edge = self.course.surfaces[5].left
            self.landing_braking |= min(progress) >= edge + self.course.landing_reserve
            if self.landing_braking:
                decision = self._handoff('champ', self.guards['landing'], now, body,
                                         orientation, speed, angular, idle)
            else:
                decision = self._command(phase, body, orientation, self.speed)
        elif phase == 'landing':
            decision = CrossingDecision(phase, done=self.traversal.complete)
        else:
            raise RuntimeError(f'unsupported stair phase {phase}')
        self.last_decision = decision
        return decision

    def switched(self, mode):
        advance = {'approach': self.traversal.enter_ascent,
                   'ascent': self.traversal.enter_crest,
                   'crest': self.traversal.enter_descent,
                   'descent': self.traversal.enter_landing}
        expected = {'approach': 'rl', 'ascent': 'champ', 'crest': 'rl', 'descent': 'champ'}
        if expected.get(self.traversal.phase) != mode:
            raise ValueError(f'unexpected {mode} acknowledgement in {self.traversal.phase}')
        advance[self.traversal.phase]()
        self.pending = self.last_decision = None
        self.handoff_invalid_since = None
        self.handoff_invalid_reason = None

    @staticmethod
    def handoff_diagnostics(guard, now):
        """Describe measured foot positions and margins at a failed handoff."""
        feet = guard.feet
        loads = guard._aligned(guard.load_history, now, forces=True)
        rounded = lambda values: [round(value, 4) for value in values]
        details = {
            'foot_xyz': [tuple(round(value, 4) for value in (foot.x, foot.y, foot.z))
                         for foot in feet],
            'edge_clearance_m': rounded(guard.direction*(foot.x-guard.edge_x) for foot in feet),
            'lane_clearance_m': rounded(guard.half_width-abs(foot.y-guard.lane_y) for foot in feet),
            'loads_n': None if loads is None else rounded(loads),
        }
        if guard.near_edge is not None:
            details['other_edge_clearance_m'] = rounded(
                guard.direction*(guard.near_edge-foot.x) for foot in feet)
        return details

    def validate_handoff(self, target, now, body, orientation, speed, angular, idle):
        """Recheck the same measured support while a controller switch is pending."""
        if self.pending != target:
            raise RuntimeError('controller switch does not match the measured crossing phase')
        guard_by_phase = {
            ('approach', 'rl'): 'approach',
            ('ascent', 'champ'): 'crest',
            ('crest', 'rl'): 'crest',
            ('descent', 'champ'): 'landing',
        }
        guard_name = guard_by_phase.get((self.traversal.phase, target))
        if guard_name is None:
            raise RuntimeError('no measured support surface is defined for this controller switch')
        guard = self.guards[guard_name]
        ready = guard.update(now, body, orientation, speed, angular, idle)
        if guard.failure:
            raise RuntimeError(f'measured support became unsafe during controller switch: {guard.failure}; '
                               f'diagnostics={self.handoff_diagnostics(guard, now)}')
        if ready or guard.reason in ('measured support is settling', 'waiting for new odometry'):
            self.handoff_invalid_since = None
            self.handoff_invalid_reason = None
            return ready
        if self.handoff_invalid_since is None or self.handoff_invalid_reason != guard.reason:
            self.handoff_invalid_since = now
            self.handoff_invalid_reason = guard.reason
        # Geometry/load faults get a short bounded recovery window. A deliberate
        # posture ramp may move the body longer, but must still settle before
        # either velocity adapter is enabled.
        # CHAMP and RL publish their gait state asynchronously.  During a
        # switch the gait can briefly leave ``idle`` while it finishes its
        # measured stand transition.  Give that transition the same bounded
        # recovery window as the posture ramp, while retaining a hard limit
        # so a genuinely stale or unsafe handoff cannot wait indefinitely.
        # Each fault must persist continuously on its own. Time spent waiting
        # for a different condition must not shorten this recovery window.
        # VerifiedHybridSwitch retains the overall handoff deadline.
        grace = 2. if guard.reason in (
            'waiting for stationary level body', 'waiting for idle gait') else .45
        if now-self.handoff_invalid_since >= grace:
            heights = [round(foot.z, 4) for foot in guard.feet]
            raise RuntimeError('measured support became unsafe during controller switch: '
                               f'{guard.reason}, foot_z={heights}, surface_z={guard.surface_z}; '
                               f'diagnostics={self.handoff_diagnostics(guard, now)}')
        return False

    def fail(self, reason):
        location = 'unknown'
        if self.feet:
            x = [self.progress(foot.x) for foot in self.feet]
            top = self.course.surfaces[2]
            if max(x) < self.course.first_edge:
                location = 'approach'
            elif min(x) > self.course.surfaces[5].left:
                location = 'landing'
            elif min(x) >= top.left and max(x) <= top.right:
                location = 'crest'
            else:
                location = 'stairs'
        report = dict(reason=str(reason), controller=self.traversal.mode, location=location,
                      transitions=list(self.traversal.transitions))
        self.traversal.stop()
        self.pending = None
        return report
