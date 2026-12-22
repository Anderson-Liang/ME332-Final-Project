"""Continuous joint references for a measured CHAMP takeover."""
import math


class JointHandoff:
    def __init__(self, duration=1.):
        if not math.isfinite(duration) or duration <= 0.:
            raise ValueError('handoff duration must be positive')
        self.duration = duration
        self.token = self.pose = self.started = self.last_time = None
        self.aborted = False
        self.ready = False

    @staticmethod
    def positions(values):
        values = tuple(values)
        if len(values) != 12 or not all(math.isfinite(v) for v in values):
            raise ValueError('handoff requires twelve finite measured joints')
        return values

    def hold(self, token, measured):
        measured = self.positions(measured)
        if token == self.token:
            return
        if not token:
            raise ValueError('handoff token is missing')
        self.token, self.pose = token, measured
        self.started = self.last_time = None
        self.aborted = self.ready = False

    def release(self, token, now):
        if token != self.token or self.aborted or self.started is not None:
            return
        if not math.isfinite(now) or (self.last_time is not None and now < self.last_time):
            raise ValueError('handoff simulation time moved backwards or is invalid')
        self.started = self.last_time = now

    def abort(self, token, measured):
        if token == self.token:
            self.pose = self.positions(measured)
            self.started = self.last_time = None
            self.aborted, self.ready = True, False

    def sample(self, now, target):
        target = self.positions(target)
        if not math.isfinite(now) or (self.last_time is not None and now < self.last_time):
            self.ready = False
            raise ValueError('handoff simulation time moved backwards or is invalid')
        self.last_time = now
        if self.pose is None:
            return target
        if self.started is None:
            return self.pose
        phase = min(1., max(0., (now-self.started)/self.duration))
        blend = phase*phase*(3.-2.*phase)
        self.ready = phase == 1.
        return tuple(a + blend*(b-a) for a, b in zip(self.pose, target))
