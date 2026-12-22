"""Small, deterministic policy for the shared semantic and gesture base command."""

import math


class ControlArbiterPolicy:
    owners = frozenset(('semantic', 'gesture'))
    # Longitudinal, lateral and vertical velocity, followed by yaw rate.
    limits = (0.6, 0.3, 0.06, 0.8)
    zero = (0.0,) * len(limits)

    def __init__(self, command_timeout=0.30):
        if not math.isfinite(command_timeout) or command_timeout <= 0:
            raise ValueError('command_timeout must be a positive finite number')
        self.command_timeout = command_timeout
        self.owner = None
        self.stopped = False
        self.commands = {owner: (self.zero, None) for owner in self.owners}

    def claim(self, owner):
        if owner not in self.owners:
            return False, 'unknown base controller'
        if self.stopped:
            return False, 'emergency stop is latched'
        if self.owner is None:
            self.owner = owner
            self.commands[owner] = (self.zero, None)
            return True, ''
        if self.owner == owner:
            return True, ''
        return False, f'{self.owner} owns the base'

    def release(self, owner):
        if owner != self.owner:
            return False
        self.owner = None
        self.commands[owner] = (self.zero, None)
        return True

    def receive(self, owner, command, now):
        if owner not in self.owners:
            return False
        if (len(command) != len(self.limits) or not math.isfinite(now)
                or not all(math.isfinite(value) for value in command)):
            self.commands[owner] = (self.zero, None)
            return False
        bounded = tuple(max(-limit, min(limit, value)) for value, limit in zip(command, self.limits))
        self.commands[owner] = (bounded, now)
        return True

    def emergency_stop(self):
        self.stopped = True
        self.owner = None
        self.commands = {owner: (self.zero, None) for owner in self.owners}

    def reset_stop(self):
        if self.owner is not None:
            return False
        self.stopped = False
        self.commands = {owner: (self.zero, None) for owner in self.owners}
        return True

    def claim_reset(self):
        if self.owner is not None:
            return False, f'{self.owner} owns the base'
        self.stopped = False
        self.commands = {owner: (self.zero, None) for owner in self.owners}
        self.owner = 'semantic'
        return True, ''

    def output(self, now):
        if self.stopped or self.owner is None or not math.isfinite(now):
            return self.zero
        command, received_at = self.commands[self.owner]
        if received_at is None or not 0 <= now - received_at <= self.command_timeout:
            return self.zero
        return command
