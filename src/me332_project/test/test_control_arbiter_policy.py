"""Tests for exclusive shared-base ownership and fail-closed velocity routing."""

from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / 'src/me332_project'))

from me332_project.control_arbiter import ControlArbiterPolicy


def test_only_one_controller_can_hold_the_base_lease():
    policy = ControlArbiterPolicy()

    assert policy.claim('gesture') == (True, '')
    assert policy.claim('semantic') == (False, 'gesture owns the base')
    assert policy.owner == 'gesture'


def test_only_the_current_owner_can_release_the_base_lease():
    policy = ControlArbiterPolicy()
    policy.claim('semantic')

    assert policy.release('gesture') is False
    assert policy.owner == 'semantic'
    assert policy.release('semantic') is True
    assert policy.owner is None


def test_velocity_routing_fails_closed_and_times_out_stale_commands():
    policy = ControlArbiterPolicy(command_timeout=0.25)
    semantic = (0.2, 0.0, 0.0, 0.1)
    gesture = (0.0, 0.0, 0.0, -0.2)

    assert policy.output(0.0) == (0.0, 0.0, 0.0, 0.0)
    policy.claim('semantic')
    policy.receive('gesture', gesture, 0.0)
    assert policy.output(0.1) == (0.0, 0.0, 0.0, 0.0)
    policy.receive('semantic', semantic, 0.1)
    assert policy.output(0.2) == semantic
    assert policy.output(0.36) == (0.0, 0.0, 0.0, 0.0)


def test_emergency_stop_latches_until_reset_and_blocks_new_claims():
    policy = ControlArbiterPolicy()
    assert policy.claim('gesture') == (True, '')
    policy.receive('gesture', (0.0, 0.0, 0.0, 0.2), 1.0)
    policy.emergency_stop()

    assert policy.output(1.01) == (0.0, 0.0, 0.0, 0.0)
    assert policy.claim('semantic') == (False, 'emergency stop is latched')
    assert policy.owner is None
    assert policy.reset_stop() is True
    assert policy.claim('semantic') == (True, '')


def test_reset_claim_clears_a_stop_and_exclusively_owns_the_base():
    policy = ControlArbiterPolicy()
    policy.emergency_stop()

    assert policy.claim_reset() == (True, '')
    assert policy.stopped is False
    assert policy.owner == 'semantic'
    assert policy.output(2.0) == (0.0, 0.0, 0.0, 0.0)
    assert policy.claim('gesture') == (False, 'semantic owns the base')


def test_invalid_velocity_is_replaced_with_zero():
    policy = ControlArbiterPolicy()
    policy.claim('gesture')
    policy.receive('gesture', (float('nan'), 0.0, 0.0, 0.0), 1.0)

    assert policy.output(1.01) == (0.0, 0.0, 0.0, 0.0)
