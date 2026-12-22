"""Non-blocking strict CHAMP/RL ownership switch with readback."""
import json
from time import monotonic

from controller_manager_msgs.srv import ListControllers, SwitchController


CHAMP_CONTROLLERS = frozenset(('joint_group_effort_controller',))
RL_CONTROLLERS = frozenset(('stair_leg_controller', 'rl_kp', 'rl_kd'))
STARTUP_READY_TIMEOUT = 60.
SWITCH_TIMEOUT = 12.
LANDING_SETTLE_SIM_S = 4.
LANDING_SETTLE_WALL_S = 30.


def controller_sets(target):
    if target == 'champ':
        return CHAMP_CONTROLLERS, RL_CONTROLLERS
    if target == 'rl':
        return RL_CONTROLLERS, CHAMP_CONTROLLERS
    raise ValueError(f'unknown hybrid controller {target}')


class VerifiedHybridSwitch:
    """Pollable service adapter used by all stair entry points.

    The command mux is held in transition throughout the operation. Neither
    adapter receives motion until the manager confirms exclusive ownership.
    A timeout, guard failure or invalid readback leaves the mux disabled.
    """

    def __init__(self, switch, listing, *, zero, mode, guard=lambda: None, now=monotonic,
                 handoff=None, settle_clock=None):
        self.switch, self.list = switch, listing
        self.zero, self.mode, self.guard, self.now = zero, mode, guard, now
        self.current = self.target = None
        self.stage = None
        self.future = None
        self.active = set()
        self.last_readback_at = None
        self.last_readback_stage = None
        self.last_failure_snapshot = None
        self.active_seen = False
        self.handoff = handoff
        self.settle_clock = settle_clock
        self.last_settle_stamp = None

    def start(self, target):
        controller_sets(target)
        if self.target is not None:
            raise RuntimeError('hybrid controller handoff already in progress')
        self.zero()
        self.mode('transition')
        self.target, self.stage = target, 'before'
        self.settle_deadline = None
        self.last_settle_stamp = self.settle_clock() if self.settle_clock is not None else None
        self.ready_at = self.now()+.15
        self.active_seen = False
        self.last_failure_snapshot = None
        # The launch-time CHAMP bootstrap loads and activates the first gait
        # independently of this runtime switcher. Give that bootstrap time to
        # finish, then use the shorter deadline for an actual ownership switch.
        self.startup_deadline = self.now()+STARTUP_READY_TIMEOUT
        self.deadline = self.startup_deadline

    def _remember_active(self, response):
        self.active = self._active(response)
        self.last_readback_at = self.now()
        self.last_readback_stage = self.stage

    def _failure_snapshot(self):
        age = None
        if self.last_readback_at is not None:
            age = max(0., self.now()-self.last_readback_at)
        confirmed = None
        for mode in ('champ', 'rl'):
            desired, other = controller_sets(mode)
            if desired <= self.active and not other & self.active:
                confirmed = mode
        return {
            'last_confirmed_mode': confirmed,
            'active_controllers': sorted(self.active),
            'readback_age_s': None if age is None else round(age, 3),
            'readback_stage': self.last_readback_stage,
            'switch_stage': self.stage,
            'requested_target': self.target,
        }

    @staticmethod
    def _active(response):
        if response is None:
            raise RuntimeError('controller manager returned no state')
        return {item.name for item in response.controller if item.state == 'active'}

    def poll(self):
        if self.target is None:
            return True
        try:
            return self._poll()
        except Exception as error:
            snapshot = self._failure_snapshot()
            self.last_failure_snapshot = snapshot
            if self.handoff is not None:
                self.handoff.cancel()
            self.zero()
            self.mode('transition')
            self.current = None
            self.target = self.stage = self.future = None
            raise RuntimeError(
                f'{error}; controller_manager_last_readback={json.dumps(snapshot, sort_keys=True)}'
            ) from error

    def _poll(self):
        self.zero()
        supported = self.guard() is not False
        self._refresh_settle_deadline()
        if self.settle_deadline is not None and self.settle_clock() > self.settle_deadline:
            raise RuntimeError('landing posture timeout')
        if self.now() > self.deadline:
            if not self.active_seen:
                raise RuntimeError('no gait controller became active during startup')
            raise RuntimeError('hybrid controller manager timeout')
        desired, other = controller_sets(self.target)
        if self.stage == 'before':
            if self.now() < self.ready_at or not self.list.service_is_ready():
                return False
            self.future = self.list.call_async(ListControllers.Request())
            self.stage = 'before_result'
            return False
        if self.stage == 'settling':
            return self._settle(supported)
        if self.stage != 'preparing':
            if not self.future.done():
                return False
            response = self.future.result()
        if self.stage == 'before_result':
            self._remember_active(response)
            # Initial controller loading and activation belong to the launch
            # bootstrap. Never ask controller_manager to activate a gait when
            # no gait controller is active yet. Once CHAMP comes up, a request
            # for CHAMP is simply adopted. A request for RL becomes a normal,
            # strict handoff from that active gait.
            if not self.active.intersection(CHAMP_CONTROLLERS | RL_CONTROLLERS):
                self.stage = 'before'
                self.future = None
                self.ready_at = self.now()+.15
                return False
            if not self.active_seen:
                self.active_seen = True
                self.deadline = self.now()+SWITCH_TIMEOUT
            # Consume the response once. Waiting on support, the pose hold or
            # switch service must not make an old readback look fresh.
            self.stage, self.future = 'preparing', None
            if self.handoff is not None:
                self.handoff.begin(self.target)
        if self.stage == 'preparing':
            if self.handoff is not None and not self.handoff.prepared():
                return False
            if desired <= self.active and not other & self.active:
                self.stage, self.future = 'settling', None
                return self._settle(supported)
            if not supported:
                return False
            if not self.switch.service_is_ready():
                return False
            request = SwitchController.Request(
                activate_controllers=sorted(desired-self.active),
                deactivate_controllers=sorted(other & self.active),
                strictness=SwitchController.Request.STRICT, activate_asap=True)
            request.timeout.sec = 8
            self.future = self.switch.call_async(request)
            self.stage = 'switch_result'
            return False
        if self.stage == 'switch_result':
            if response is None or not response.ok:
                raise RuntimeError(f'strict {self.target} controller switch rejected')
            self.future = self.list.call_async(ListControllers.Request())
            self.stage = 'after_result'
            return False
        self._remember_active(response)
        if not desired <= self.active or other & self.active:
            raise RuntimeError(f'controller ownership is not exclusive after switch {sorted(self.active)}')
        if self.stage == 'final_result':
            if supported and self.handoff.settled():
                return self._complete()
            self.stage, self.future = 'settling', None
            return False
        # Only the physical return to CHAMP uses Gazebo time, after exclusive
        # ownership is confirmed. Retain a separate ceiling for a frozen clock.
        if self.target == 'champ' and self.settle_clock is not None:
            self.settle_deadline = self.settle_clock() + LANDING_SETTLE_SIM_S
            self.deadline = self.now() + LANDING_SETTLE_WALL_S
        self.stage, self.future = 'settling', None
        return self._settle(supported)

    def _refresh_settle_deadline(self):
        """Allow CHAMP's measured joint ramp to follow slow, advancing sim time."""
        if self.target != 'champ' or self.stage != 'settling' or self.settle_clock is None:
            return
        stamp = self.settle_clock()
        if stamp is None:
            return
        if self.last_settle_stamp is None or stamp > self.last_settle_stamp:
            self.last_settle_stamp = stamp
            self.deadline = self.now() + LANDING_SETTLE_WALL_S

    def _settle(self, supported):
        settled = self.handoff is None or self.handoff.settled()
        if not supported or not settled:
            return False
        if self.handoff is None:
            return self._complete()
        if self.list.service_is_ready():
            self.future = self.list.call_async(ListControllers.Request())
            self.stage = 'final_result'
        return False

    def _complete(self):
        self.current, self.target = self.target, None
        self.stage = self.future = None
        self.mode(self.current)
        return True
