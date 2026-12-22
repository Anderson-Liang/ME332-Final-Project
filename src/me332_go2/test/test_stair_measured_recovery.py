import math
from types import SimpleNamespace

import pytest

from me332_go2 import recovery as r
from me332_go2.stairs import Crawl, Point, Quaternion, Terrain, inverse_leg


Q = Quaternion(0., 0., 0., 1.)
V = Point(0., 0., 0.)
B = Point(5.6, .8, .34)
F = (Point(5.79,.65,.02), Point(5.79,.95,.02),
     Point(5.40,.65,.12), Point(5.40,.95,.12))
W = (36., 36., 36., 36.)


@pytest.fixture
def gait(monkeypatch):
    g = r.MeasuredCrawl(Terrain([4.09, 5.53], [.1, 0.]), .8)
    g.leg = 2
    g.anchors = list(F)
    g.last_angles = tuple(a + .04 for i, f in enumerate(F) for a in inverse_leg(i, f - B))
    g.body = B
    g.phase = 'shift'
    def fail(self, *_):
        self.phase = 'blocked:transfer:RR'
        return self.last_angles
    monkeypatch.setattr(Crawl, 'update', fail)
    plan = SimpleNamespace(support_margin=lambda b, f: .04, stance_clear=lambda *args: True,
                           swing_clear=lambda *args: True,
                           next_step=lambda *args: (2, Point(5.70,.65,.02), B))
    monkeypatch.setattr(r, 'planner', lambda: plan)
    return g


def tick(g, t, f=F, loads=W, advance=True, q=Q, vel=V):
    return g.update(t, B, f, advance, loads, q, 0., 0., vel)


def test_new_contact_pose_preserves_first_command_and_requires_a_dwell(gait):
    original = gait.last_angles
    assert tick(gait, 0.) == original
    assert gait.status != 'idle' and not gait.status.startswith('blocked:')
    tick(gait, .08)
    assert gait.status != 'swing:RR'
    for i in range(2, 20):
        tick(gait, i * .05)
    assert gait.status == 'swing:RR'


@pytest.mark.parametrize('feet,loads,q', [
    (F, (0., 36., 36., 36.), Q),
    (F[:2] + (Point(5.70,.65,.02), F[3]), W, Q),
    (F, W, Quaternion(.7,0.,0.,.714)),
])
def test_no_recovery_from_missing_contact_wrong_tread_or_tip(gait, feet, loads, q):
    tick(gait, 0., feet, loads, q=q)
    tick(gait, .85, feet, loads, q=q)
    assert gait.status.startswith('blocked:')


def test_stop_before_lift_holds_all_four_feet(gait):
    tick(gait, 0.)
    for i in range(1, 24):
        tick(gait, i * .05, advance=False)
    assert gait.status == 'idle'
    assert gait.last_touchdown is None


def test_airborne_stop_finishes_with_measured_touchdown_then_four_foot_idle(gait):
    for i in range(20):
        tick(gait, i * .05)
    assert gait.status == 'swing:RR'
    landed = list(F)
    landed[2] = gait.target
    for i in range(20, 72):
        tick(gait, i * .05, tuple(landed), advance=False)
    assert gait.status == 'idle'
    assert gait.last_touchdown.leg == 2


def test_airborne_support_loss_cannot_be_reported_as_idle_or_touchdown(gait):
    for i in range(20):
        tick(gait, i * .05)
    for i in range(20, 75):
        tick(gait, i * .05, loads=(0.,36.,0.,36.), advance=False)
    assert gait.status.startswith('blocked:') and gait.last_touchdown is None


def test_lost_support_cannot_advance_shift(gait):
    tick(gait, 0.)
    for i in range(1, 6):
        tick(gait, i * .05)
    assert gait.status == 'shift:RR'
    held = gait.last_angles
    for i in range(6, 13):
        assert tick(gait, i * .05, loads=(0., 0., 9., 9.)) == held
    assert gait.status.startswith('blocked:')


def test_swing_and_probe_recheck_lip_geometry_with_live_pose(gait, monkeypatch):
    for i in range(20):
        tick(gait, i * .05)
    assert gait.status == 'swing:RR'
    plan = r.planner()
    plan.swing_clear = lambda *args: False
    tick(gait, 1.05)
    assert gait.status.startswith('blocked:') and gait.last_touchdown is None


def test_recorded_left_rear_floor_stance_enters_a_collision_checked_transfer(monkeypatch):
    # Four load-bearing contacts at the actual delivery-live final RL transfer stop.
    b = Point(5.723014, .774561, .313726)
    q = Quaternion(-.005598, .014417, -.024469, .999581)
    feet = (Point(5.790645,.678632,.019999), Point(5.781181,.996679,.020000),
            Point(5.436659,.717919,.119999), Point(5.457003,.997066,.120000))
    loads = (81.94, 36.74, 30.64, 7.61)
    g = r.MeasuredCrawl(Terrain([1.80,2.52,3.24,4.09,4.81,5.53], [.1,.2,.3,.2,.1,0.]), .8)
    g.body, g.leg, g.anchors = b, 3, list(feet)
    g.last_angles = r.four_leg_ik(b, feet, q)
    def old_block(self, *_):
        self.phase = 'blocked:transfer:RL'
        return self.last_angles
    monkeypatch.setattr(Crawl, 'update', old_block)
    for i in range(6):
        g.update(i * .04, b, feet, True, loads, q)
    assert g.status == 'shift:RL'
    assert g.target.z == pytest.approx(.020)
    assert r.planner().swing_clear(g, g.leg, feet[g.leg], g.target, g.shift_to, q)


def test_only_quiet_four_contact_calf_clearance_can_trigger_body_relief(gait, monkeypatch):
    plan = r.planner()
    plan.stance_clear = lambda c, b, f, q: b.z >= B.z + .010
    fake = SimpleNamespace(safe_relief=lambda *args: Point(B.x, B.y, B.z + .015),
                           path_improves=lambda *args: True)
    monkeypatch.setattr(r, 'relief_planner', lambda: fake)
    for i in range(7):
        tick(gait, i * .04)
    assert gait.status == 'measured_relief'
    before = gait.last_angles
    tick(gait, .28, loads=(0.,36.,36.,36.))
    assert gait.status.startswith('blocked:')
    assert gait.last_angles == before


def test_final_step_recovery_keeps_earlier_descent_protection(gait):
    gait.terrain = Terrain((1.8, 2.52, 3.24, 4.09, 4.81, 5.53), (.1, .2, .3, .2, .1, 0.))
    feet = tuple(Point(f.x - 1.0, f.y, f.z) for f in F)
    gait.anchors = list(feet)
    tick(gait, 0., feet)
    assert gait.mode is None
    assert gait.status == 'blocked:transfer:RR'
