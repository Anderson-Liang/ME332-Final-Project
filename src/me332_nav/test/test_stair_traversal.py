"""Shared stair phase and support safety contracts."""

from types import SimpleNamespace

import pytest

from me332_nav.stair_traversal import StairTraversal, feet_on_surface, feet_clear_of_surface


def feet(*xs, z=0.30, y=0.80):
    return tuple(SimpleNamespace(x=x, y=y, z=z) for x in xs)


def test_complete_crossing_requires_four_ordered_controller_transitions():
    crossing = StairTraversal()

    assert crossing.mode == "champ"
    assert crossing.enter_ascent() == "rl"
    assert crossing.enter_crest() == "champ"
    assert crossing.enter_descent() == "rl"
    assert crossing.enter_landing() == "champ"
    assert crossing.mode == "champ"
    assert crossing.transitions == ("champ->rl", "rl->champ", "champ->rl", "rl->champ")


def test_phase_transition_rejects_skipping_a_safe_platform():
    crossing = StairTraversal()
    crossing.enter_ascent()

    with pytest.raises(ValueError, match="descent"):
        crossing.enter_landing()


def test_platform_support_requires_all_feet_inside_both_edges_and_at_height():
    platform = feet_on_surface(feet(-2.35, -2.20, -2.05, -2.00, z=.30),
                               left=-2.53, right=-1.93, surface_z=.30,
                               edge_clearance=.05, height_tolerance=.04)
    assert platform
    assert not feet_on_surface(feet(-2.50, -2.20, -2.05, -2.00, z=.30),
                               left=-2.53, right=-1.93, surface_z=.30,
                               edge_clearance=.05, height_tolerance=.04)
    assert not feet_on_surface(feet(-2.35, -2.20, -2.05, -2.00, z=.36),
                               left=-2.53, right=-1.93, surface_z=.30,
                               edge_clearance=.05, height_tolerance=.04)


def test_landing_support_requires_trailing_feet_clear_of_last_riser():
    assert not feet_clear_of_surface(feet(-2.96, -2.82), edge=-2.885,
                                     direction=-1, clearance=.05)
    assert feet_clear_of_surface(feet(-2.96, -2.94), edge=-2.885,
                                 direction=-1, clearance=.05)


def test_fault_keeps_current_controller_and_disallows_resuming_the_crossing():
    crossing = StairTraversal()
    crossing.enter_ascent()
    crossing.stop()
    assert crossing.mode == "rl"
    assert not crossing.complete
    with pytest.raises(RuntimeError, match="stopped"):
        crossing.enter_crest()
