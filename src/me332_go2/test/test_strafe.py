from math import pi
from me332_go2.champ_adapter import strafe


def test_strafe_corrects_body_frame_drift_and_wraps_heading():
    x, w = strafe((0., 0., pi/2), (-.2, -.03, pi/2+.05), .15)
    assert 0 < x <= .09 and -.3 <= w < 0
    assert abs(strafe((0., 0., pi), (0., 0., -pi+.001), -.15)[1]) < .01
