"""Regress the observed low-speed plateau without changing route tolerances."""
import math
import pytest
from me332_nav.controller import Pose, WaypointFollower


def test_near_waypoint_keeps_a_measured_champ_translation_request():
    follower=WaypointFollower([(-1.151821,-3.969257),(-1.204828,-4.097227)],0.,
                              max_linear=.16,max_lateral=.10,corner_tolerance=.02,dock_tolerance=.02)
    command=follower.step(Pose(-1.09,-3.969257,math.pi))
    assert command.linear == pytest.approx(.14, abs=1e-12)
    assert command.lateral == 0. or abs(command.lateral)<1e-12
    assert follower.index == 0
    assert not command.done


def test_dock_translation_keeps_the_existing_speed_cap():
    follower=WaypointFollower([(0.,0.)],0.,max_linear=.16,max_lateral=.10,
                              corner_tolerance=.10,dock_tolerance=.02)
    command=follower.step(Pose(-.04,0.,0.))
    assert command.linear == pytest.approx(.12, abs=1e-12)
    assert not command.done
    command=follower.step(Pose(-.015,0.,0.))
    assert command.done
    assert command.linear == command.lateral == command.angular == 0.


def test_strict_waypoints_converge_with_observed_small_speed_stall():
    follower=WaypointFollower([(-.06,0.),(-.15,0.)],math.pi,
                              max_linear=.16,max_lateral=.10,corner_tolerance=.02,dock_tolerance=.02)
    pose=Pose(0.,0.,math.pi)
    for _ in range(150):
        command=follower.step(pose)
        if command.done:
            break
        # The old .05 m/s request stalls in the recorded CHAMP trace.
        # This bounded plant checks that waypoint feedback can leave that range.
        realized=command.linear if abs(command.linear)>=.10 else 0.
        pose=Pose(pose.x-realized*.05,0.,math.pi)
    assert command.done
    assert math.dist((pose.x,pose.y),(-.15,0.))<=.02
    assert follower.index == 1
