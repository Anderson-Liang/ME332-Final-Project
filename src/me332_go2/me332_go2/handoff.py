"""Measured far-side ground support required for an RL to CHAMP handoff."""
import math
from collections import deque

from me332_go2.stairs import FOOT_RADIUS, JOINTS, LEGS, Quaternion, feet_from_joints


class LandingHandoff:
    """Keep a continuous support window separate from physical boundary protection."""

    def __init__(self, edge_x, direction, lane_y, half_width, *,
                 near_edge=None, surface_z=0.0):
        self.edge_x = edge_x
        self.direction = direction
        self.lane_y = lane_y
        self.half_width = half_width
        self.near_edge = near_edge
        self.surface_z = surface_z
        self.joints = None
        self.loads = None
        self.joint_history = deque(maxlen=64)
        self.load_history = deque(maxlen=64)
        self.feet = ()
        self.clear = False
        self.has_geometry = False
        self.has_support_feedback = False
        self.armed = False
        self.stable_since = None
        self.boundary_since = None
        self.last_time = None
        self.last_supported_time = None
        self.ready = False
        self.reason = 'waiting for measured support'
        self.failure = None
        self.ready_since = None

    @staticmethod
    def _remember(history, sample):
        if not math.isfinite(sample[0]):
            raise ValueError('non-finite feedback time')
        if history and sample[0] < history[-1][0]:
            history.clear()
        if history and sample[0] == history[-1][0]:
            history[-1] = sample
        else:
            history.append(sample)

    @staticmethod
    def _aligned(history, now, *, forces=False):
        for stamp, values in reversed(history):
            if abs(stamp-now) < 1.e-8:
                return values
        for (left, a), (right, b) in zip(history, list(history)[1:]):
            if left < now < right and right-left <= .12:
                if forces:
                    return tuple(min(x, y) for x, y in zip(a, b))
                fraction = (now-left)/(right-left)
                return tuple(x + fraction*(y-x) for x, y in zip(a, b))
        return None

    @staticmethod
    def _stamp(message):
        stamp = message.header.stamp
        return stamp.sec + stamp.nanosec * 1.e-9

    def receive_joints(self, message):
        try:
            names, values = tuple(message.name), tuple(message.position)
            positions = dict(zip(names, values))
            if (len(set(names)) != len(names) or len(names) != len(values)
                    or not all(math.isfinite(value) for value in values)):
                raise ValueError('duplicate joints')
            self.joints = (self._stamp(message), tuple(positions[name] for name in JOINTS))
            self._remember(self.joint_history, self.joints)
        except (AttributeError, KeyError, TypeError, ValueError):
            self.joints = None
            self.joint_history.clear()

    def receive_loads(self, message):
        try:
            if len(set(message.joint_names)) != len(message.joint_names):
                raise ValueError('duplicate joint names')
            sensor = message.interface_values[message.joint_names.index('foot_force')]
            names, readings = tuple(sensor.interface_names), tuple(sensor.values)
            if (len(set(names)) != len(names) or len(names) != len(readings)
                    or not all(math.isfinite(value) for value in readings)):
                raise ValueError('invalid force readings')
            values = dict(zip(names, readings))
            self.loads = (self._stamp(message), tuple(values[f'{leg}_foot_force'] for leg in LEGS))
            self._remember(self.load_history, self.loads)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            self.loads = None
            self.load_history.clear()

    def _wait(self, reason):
        self.stable_since = None
        self.last_supported_time = None
        self.ready = False
        self.ready_since = None
        self.reason = reason
        return False

    def _wait_feedback(self, now, reason):
        # Joint/force callbacks can arrive just after odometry. Keep the prior
        # witness for one bounded feedback interval, without authorizing this
        # unobserved sample or extending the witness beyond measured support.
        if self.last_supported_time is None or now-self.last_supported_time > .12:
            return self._wait(reason)
        self.ready = False
        self.ready_since = None
        self.reason = reason
        return False

    def reset(self):
        """Discard the prior crossing's temporal witness and boundary history."""
        self.feet = ()
        self.clear = False
        self.has_geometry = False
        self.has_support_feedback = False
        self.armed = False
        self.stable_since = None
        self.boundary_since = None
        self.last_time = None
        self.last_supported_time = None
        self.reason = 'waiting for measured support'
        self.failure = None
        self.ready = False
        self.ready_since = None

    def update(self, now, body, orientation, linear_speed, angular_speed, idle):
        """Use time-aligned odometry, joints and foot forces, in world coordinates."""
        self.clear = self.has_geometry = self.has_support_feedback = False
        if self.failure is not None:
            return False
        values = (now, body.x, body.y, body.z, orientation.x, orientation.y,
                  orientation.z, orientation.w, linear_speed, angular_speed)
        if not all(math.isfinite(value) for value in values):
            self.boundary_since = None
            return self._wait('non-finite body state')
        if self.last_time is not None and (now < self.last_time or now - self.last_time > .15):
            self.stable_since = self.boundary_since = None
            self.last_supported_time = None
        self.last_time = now
        if self.joints is None or not all(math.isfinite(v) for v in self.joints[1]):
            self.boundary_since = None
            return self._wait('waiting for all twelve measured joints')
        joints = self._aligned(self.joint_history, now)
        if joints is None:
            self.boundary_since = None
            return self._wait_feedback(now, 'joint feedback is not time-aligned')
        norm = math.hypot(orientation.x, orientation.y, orientation.z, orientation.w)
        if not .95 < norm < 1.05:
            self.boundary_since = None
            return self._wait('invalid body orientation')
        rotation = Quaternion(orientation.x/norm, orientation.y/norm,
                              orientation.z/norm, orientation.w/norm)
        self.feet = tuple(body + rotation.rotate(foot) for foot in feet_from_joints(joints))
        self.has_geometry = True
        distances = tuple(self.direction * (foot.x - self.edge_x) for foot in self.feet)
        if self.near_edge is not None:
            distances = tuple(min(distance, self.direction * (self.near_edge - foot.x))
                              for distance, foot in zip(distances, self.feet))
        lateral = tuple(abs(foot.y - self.lane_y) for foot in self.feet)
        self.clear = (min(distances) >= .05
                      and max(lateral) <= self.half_width - .05)
        self.armed |= min(distances) >= FOOT_RADIUS and max(lateral) <= self.half_width
        loads = self._aligned(self.load_history, now, forces=True)
        if loads is None:
            self.boundary_since = None
            return self._wait_feedback(now, 'waiting for time-aligned four-foot force feedback')
        self.has_support_feedback = True

        # Preferred clearance can fluctuate during braking. A physical crossing
        # by a loaded foot, after reaching the landing, is a separate fault.
        crossed = self.armed and any(
            force > 0. and (distance < -FOOT_RADIUS or side > self.half_width + FOOT_RADIUS)
            for distance, side, force in zip(distances, lateral, loads))
        if crossed:
            if self.boundary_since is None:
                self.boundary_since = now
            elif now - self.boundary_since >= .12:
                self.failure = 'loaded foot crossed the landing boundary'
            return self._wait('checking a possible landing boundary crossing')
        self.boundary_since = None
        if not self.clear:
            return self._wait('waiting for all four feet to clear the last riser and lane edges')
        if not all(abs(foot.z - (self.surface_z + FOOT_RADIUS)) <= .03 for foot in self.feet):
            return self._wait('waiting for all four feet at support height')
        if min(loads) <= 0.:
            return self._wait('waiting for all four feet to carry load')
        if (linear_speed >= .03 or angular_speed >= .08 or linear_speed < 0.
                or angular_speed < 0. or 1.-2.*(rotation.x**2 + rotation.y**2) < .98):
            return self._wait('waiting for stationary level body')
        if not idle:
            return self._wait('waiting for idle gait')
        if self.last_supported_time == now:
            if self.ready:
                self.reason = 'measured support is stable'
                return True
            self.reason = 'waiting for new odometry'
            return False
        self.last_supported_time = now
        if self.stable_since is None:
            self.stable_since = now
        self.reason = 'measured support is settling'
        if now - self.stable_since >= .55:
            self.reason = 'measured support is stable'
            self.ready = True
            self.ready_since = now
            return True
        return False
