"""Stop confirmation must tolerate slow rendering without accepting unstable gait."""
from types import SimpleNamespace

import pytest

from me332_project import semantic_robot


@pytest.mark.parametrize('rate, idle_at', [(.15, 1.5), (1., 1.5), (1., None), (0., None)])
def test_settle_clock(monkeypatch, rate, idle_at):
    wall = 0.
    robot = SimpleNamespace(guard=lambda: None, stop_motion=lambda: None,
                            _navigation_time=lambda: wall * rate, gait='settling')

    def advance(delay):
        nonlocal wall
        wall += delay

    def observe():
        # A transient idle pulse during braking must not count toward confirmation.
        if idle_at is not None and (1.0 <= wall <= 1.3 or wall * rate >= idle_at):
            robot.gait = 'idle'
        else:
            robot.gait = 'settling'

    monkeypatch.setattr(semantic_robot, 'monotonic', lambda: wall)
    monkeypatch.setattr(semantic_robot, 'sleep', advance)
    if idle_at is None:
        with pytest.raises(RuntimeError, match='站稳'):
            semantic_robot.Robot.settle(robot, observe)
        assert wall == pytest.approx(8. if rate else 120., abs=.06)
    else:
        semantic_robot.Robot.settle(robot, observe)
        assert idle_at/rate + .5 <= wall <= idle_at/rate + .61
