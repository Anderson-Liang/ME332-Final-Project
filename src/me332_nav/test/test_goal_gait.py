"""End-of-course RGB detection and CHAMP step changes."""
import cv2
import numpy as np
import pytest
from sensor_msgs.msg import Image

from me332_nav.goal_gait import GoalDisc, GoalGait


def frame(t, distance=.52, color=(255, 0, 255), encoding='rgb8'):
    # Project a horizontal 40 cm radius disc using the forward camera mount.
    a = np.linspace(0, 2*np.pi, 200)
    x, y = distance + .4*np.cos(a) - .32715, .4*np.sin(a)
    # Clip at the near plane before projecting arcs that cross behind the lens.
    x = np.maximum(x, .1)
    f = 640/np.tan(2.094/2)
    uv = np.c_[640 - f*y/x, 360 + f*(.22 + .04297)/x]
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.fillConvexPoly(pixels, uv.round().astype(np.int32), color)
    msg = Image(height=720, width=1280, step=3840, encoding=encoding, data=pixels.tobytes())
    msg.header.stamp.sec = int(t)
    msg.header.stamp.nanosec = round((t-int(t))*1e9)
    return msg


def test_requires_recent_distinct_goal_frames_and_nearby_odom():
    disc = GoalDisc()
    assert disc.height(.40, 1.) == .03
    disc.observe(frame(1.))
    disc.observe(frame(1.))
    assert disc.height(.40, 1.1) == .03
    disc.observe(frame(1.125, encoding='bgr8'))
    assert disc.height(.501, 1.2) == .03
    assert disc.height(.50, 1.3) == .05
    # The camera loses sight before the hind feet clear the lip.
    disc.observe(frame(1.4, color=(0, 0, 0)))
    assert disc.height(.24, 6.) == .05
    assert disc.height(.08, 7.) == .03
    assert disc.height(.12, 7.1) == .03


def test_wrong_color_distant_and_stale_frames_cannot_trigger():
    disc = GoalDisc()
    for t in (1., 1.125):
        disc.observe(frame(t, color=(0, 255, 255)))
    assert disc.height(.40, 1.2) == .03
    for t in (2., 2.125):
        disc.observe(frame(t, distance=1.7))
    assert disc.height(.40, 2.2) == .03
    for t in (3., 3.125):
        disc.observe(frame(t))
    assert disc.height(.40, 5.) == .03


def test_retreat_or_cancel_clears_the_latch():
    disc = GoalDisc()
    for t in (1., 1.125):
        disc.observe(frame(t))
    assert disc.height(.40, 1.2) == .05
    assert disc.height(.52, 1.3) == .05
    assert disc.height(1.1, 1.4) == .03
    assert disc.height(.40, 1.5) == .03
    for t in (2., 2.125):
        disc.observe(frame(t))
    assert disc.height(.40, 2.2) == .05
    disc.reset()
    assert disc.height(.40, 2.3) == .03


def test_champ_change_is_acknowledged_once_and_reversed_even_if_cancelled_in_flight():
    from concurrent.futures import Future
    from unittest.mock import Mock
    from rcl_interfaces.msg import SetParametersResult
    from rcl_interfaces.srv import SetParameters

    # The real CHAMP parameter service is in a separate Gazebo process.
    client = Mock()
    pending = Future()
    client.set_parameters.return_value = pending
    gait = GoalGait(client, Mock())
    for t in (1., 1.125):
        gait.disc.observe(frame(t))
    gait.update(.40, 1.2)
    gait.update(.37, 1.3)
    gait.update(None, 1.4)
    assert client.set_parameters.call_count == 1
    pending.set_result(SetParameters.Response(results=[SetParametersResult(successful=True)]))
    gait.update(None, 1.5)
    gait.update(None, 1.6)
    changes = [call.args[0][0] for call in client.set_parameters.call_args_list]
    assert [(p.name, p.value) for p in changes] == [
        ('gait.swing_height', .05), ('gait.swing_height', .03)]


def test_front_feet_cross_on_the_flat_profile_before_raising_rear_clearance():
    disc = GoalDisc()
    disc.observe(frame(1., .84))
    disc.observe(frame(1.125, .8))
    assert disc.height(.79, 1.2) == .03
    disc.observe(frame(2., .62))
    disc.observe(frame(2.125, .60))
    assert disc.height(.57, 2.2) == .03


@pytest.mark.parametrize('normal', [.04, .035])
def test_stair_finish_restores_configured_champ_height_after_passing_disc(normal):
    from concurrent.futures import Future
    from unittest.mock import Mock
    from rcl_interfaces.msg import SetParametersResult
    from rcl_interfaces.srv import SetParameters

    client = Mock()
    reply = Future()
    reply.set_result(SetParameters.Response(results=[SetParametersResult(successful=True)]))
    client.set_parameters.return_value = reply
    gait = GoalGait(client, Mock(), normal_height=normal)
    gait.update(.49, .9)
    gait.disc.observe(frame(1.))
    gait.disc.observe(frame(1.125))
    gait.update(.501, 1.2)
    client.set_parameters.assert_not_called()
    gait.update(.50, 1.3)
    gait.update(.20, 2.5)
    gait.update(.10, 3.)
    gait.update(.05, 3.2)
    assert [call.args[0][0].value for call in client.set_parameters.call_args_list] == [.05, normal]


def test_goal_subscription_ignores_images_outside_final_approach(monkeypatch):
    from unittest.mock import Mock

    node, client = Mock(), Mock()
    monkeypatch.setattr('me332_nav.goal_gait.AsyncParameterClient', lambda *_: client)
    finishing = False
    gait = GoalGait.attach(node, active=lambda: finishing)
    msg_type, topic, receive, _ = node.create_subscription.call_args.args
    assert msg_type is Image and topic == '/maze/camera'
    receive(frame(1.))
    receive(frame(1.125))
    finishing = True
    gait.update(.49, 1.2)
    client.set_parameters.assert_not_called()
    receive(frame(1.25))
    receive(frame(1.375))
    gait.update(.49, 1.4)
    assert client.set_parameters.call_args.args[0][0].value == .05
