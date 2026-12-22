"""Offline checks of synchronized flat-run evidence, without launching Gazebo."""
import csv
import math
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import record_flat as record
from nav_msgs.msg import Odometry
from std_msgs.msg import String, Float64MultiArray
from geometry_msgs.msg import Twist


def test_recording_requires_private_display(monkeypatch, tmp_path):
    monkeypatch.delenv('XAUTHORITY', raising=False)
    with pytest.raises(RuntimeError, match='xvfb-run'):
        record.main(tmp_path/'run')
    assert not (tmp_path/'run').exists()


def test_dispatch_and_capture_preserve_mission_result(monkeypatch, tmp_path):
    subscriptions = {}
    @contextmanager
    def observe(case, directory):
        yield SimpleNamespace(create_subscription=lambda ty, topic, cb, qos:
                              subscriptions.update({topic: cb}))

    @contextmanager
    def capture(out):
        yield 10.

    def launch(args):
        options = record.course.parse_args(args)
        assert options.gui and options.case == 'flat' and options.output == tmp_path/'run/course'
        with record.course.observe(options.case, options.output/'flat'):
            subscriptions['/me332/mission_status'](String(data='placing'))
            pose = Odometry()
            pose.header.stamp.sec = 2
            pose.header.stamp.nanosec = 500000000
            p = pose.pose.pose
            p.position.x, p.position.y, p.position.z = .4, .6, .29
            p.orientation.z = p.orientation.w = math.sqrt(.5)
            subscriptions['/odom'](pose)
            cmd = Twist()
            cmd.linear.x, cmd.linear.y, cmd.angular.z = -.1, .2, .4
            subscriptions['/cmd_vel'](cmd)
            subscriptions['/champ_experiment/foot_support'](
                Float64MultiArray(data=[2.5, 0., 0., 0., 0., 0., .01, .01, 0.]))
        return 1

    monkeypatch.setenv('XAUTHORITY', '/tmp/xvfb-run.123/Xauthority')
    monkeypatch.setenv('DISPLAY', ':99')
    monkeypatch.setattr(record.course, 'observe', observe)
    monkeypatch.setattr(record.course, 'main', launch)
    monkeypatch.setattr(record, 'capture', capture)
    monkeypatch.setattr(record, 'monotonic', lambda: 12.)
    out = tmp_path/'run'
    assert record.main(out) == 1
    assert record.course.observe is observe
    assert (out/'head').read_text().strip()
    with (out/'data.csv').open() as file:
        row, = csv.DictReader(file)
        assert row['phase'] == 'placing'
        assert [float(row[k]) for k in 'wall t x y z yaw roll pitch'.split()] == pytest.approx(
            [2., 2.5, .4, .6, .29, math.pi/2, 0., 0.])
    with (out/'commands.csv').open() as file:
        row, = csv.DictReader(file)
        assert row['phase'] == 'placing'
        assert [float(row[k]) for k in 'wall t vx vy wz'.split()] == [2., 2.5, -.1, .2, .4]
    with (out/'support.csv').open() as file:
        row, = csv.reader(file)
        assert list(map(float, row)) == [2.5, 0., 0., 0., 0., 0., .01, .01, 0.]
    with pytest.raises(FileExistsError):
        record.main(out)
