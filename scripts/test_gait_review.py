import csv
from io import StringIO
from types import SimpleNamespace

from geometry_msgs.msg import Twist

from gait_review import command_recorder


def test_ready_command_record_preserves_planar_velocity_and_phase():
    message = Twist()
    message.linear.x = 0.032
    message.linear.y = 0.15
    message.angular.z = -0.03
    output = StringIO()
    clock = SimpleNamespace(value=12.5)
    pose = SimpleNamespace(value=4.25)
    phase = SimpleNamespace(value='left')
    callback = command_recorder(
        csv.writer(output), lambda: 10., lambda: clock.value,
        lambda: pose.value, lambda: phase.value)

    callback(message)

    row, = csv.reader(output.getvalue().splitlines())
    assert row == ['2.5', '4.25', 'left', '0.032', '0.15', '-0.03']
