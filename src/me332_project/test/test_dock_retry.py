import math
import pytest
import rclpy
from types import SimpleNamespace
from me332_project import semantic_robot
from me332_nav.controller import Command


@pytest.mark.parametrize("converges", [True, False])
def test_repeated_settling_bias_is_corrected_but_acceptance_limits_stay_fixed(
        tmp_path, monkeypatch, converges):
    rclpy.init(args=[])
    robot = semantic_robot.make_robot(tmp_path)
    robot.objects = {name: (0., 0.) for name in semantic_robot.SCENE_OBJECT_MODELS}
    entry = (-1.285, -3.60)  # Recorded stop in this braking regression.
    robot.pose = (*entry, .24, 0., math.pi)
    robot.sim_time = 0.
    robot.guard = robot.stop_motion = lambda: None
    requested = []

    class BrakingFollower:
        index = 0

        def __init__(self, points, yaw, **kwargs):
            requested.append((points, yaw, kwargs['dock_yaw_tolerance']))

        def step(self, pose):
            return Command(0., 0., done=True)

    def settle():
        # Two measured CHAMP stops before the first riser, followed by
        # either a corrected heading or a persistent alignment fault.
        if len(requested) == 1:
            robot.pose = (-1.257, -3.581, .24, 0., 3.0386)
        elif len(requested) == 2:
            robot.pose = (-1.291, -3.598, .24, 0., 3.0442)
        else:
            robot.pose = (*entry, .24, 0., -math.pi - (.045 if converges else .081))

    monkeypatch.setattr(semantic_robot, 'WaypointFollower', BrakingFollower)
    monkeypatch.setattr(robot, 'settle', settle)
    try:
        if converges:
            robot.move([(-1.105, -3.6), entry], math.pi)
            assert robot._verify_dock(entry, math.pi)
            assert len(requested) == 3
        else:
            with pytest.raises(RuntimeError, match='朝向'):
                robot.move([entry], math.pi)
            assert len(requested) == 4
        points, heading, tolerance = requested[2]
        assert points == [entry]
        assert 0 < heading - math.pi <= .04
        assert heading - math.pi + tolerance < .075
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()


def test_dock_retry_only_targets_final_point(tmp_path, monkeypatch):
    rclpy.init(args=[])
    robot = semantic_robot.make_robot(tmp_path)
    robot.objects = {name: (0., 0.) for name in semantic_robot.SCENE_OBJECT_MODELS}
    robot.pose = (0., 0., .32, 0., 0.)
    robot.sim_time = 0.
    robot.guard = lambda: None
    robot.stop_motion = lambda: None
    observed = []
    results = iter([False, True])
    class DoneFollower:
        index = 0
        def __init__(self, points, *_args, **_kwargs):
            observed.append(list(points))
        def step(self, _pose):
            return Command(0., 0., done=True)
    monkeypatch.setattr(semantic_robot, 'WaypointFollower', DoneFollower)
    monkeypatch.setattr(robot, 'settle', lambda: None)
    monkeypatch.setattr(robot, '_verify_dock', lambda *_args: next(results))
    monkeypatch.setattr(robot, 'get_logger', lambda: SimpleNamespace(warning=lambda _message: None))
    try:
        robot.move([(1., 0.), (1., 1.), (2., 1.)], 0.)
        assert observed == [[(1., 0.), (1., 1.), (2., 1.)], [(2., 1.)]]
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()

def test_retry_corrects_residual_drift_before_another_stop(tmp_path, monkeypatch):
    """A second stop at the acceptance limit can drift outside it again."""
    import math

    rclpy.init(args=[])
    robot = semantic_robot.make_robot(tmp_path)
    robot.objects = {name: (0., 0.) for name in semantic_robot.SCENE_OBJECT_MODELS}
    robot.pose = (-1.064, -3.60, .24, 0., math.pi)
    robot.sim_time = 0.
    corrections = []
    settled = iter([(-1.053, -3.612, .24, 0., 3.1066),
                    (-1.105, -3.60, .24, 0., math.pi)])
    monkeypatch.setattr(robot, 'guard', lambda: None)
    monkeypatch.setattr(robot, 'stop_motion', lambda: None)
    monkeypatch.setattr(robot, 'settle', lambda: setattr(robot, 'pose', next(settled)))
    monkeypatch.setattr(semantic_robot, 'sleep', lambda _: None)

    def drive(twist):
        corrections.append((twist.linear.x, twist.angular.z))
        if len(corrections) == 1:
            # The original retry would stop here with no heading correction.
            robot.pose = (-1.064, -3.605, .24, 0., math.pi - .065)
        else:
            robot.pose = (-1.105, -3.60, .24, 0., math.pi)

    monkeypatch.setattr(robot, 'drive', drive)
    try:
        robot.move([(-1.105, -3.60)], math.pi)
        assert any(forward > 0. and yaw > 0. for forward, yaw in corrections)
    finally:
        robot.destroy_node()
        rclpy.try_shutdown()
