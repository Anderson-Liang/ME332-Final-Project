"""Check the local RL flat profile. Run .local/rl/env/bin/python -m pytest scripts/rl/test_flat_walk.py."""
import json

import numpy as np
import pytest

pytest.importorskip('mujoco')
pytest.importorskip('onnxruntime')
pytest.importorskip('go2_rl_lab.deploy.deploy_mujoco.utils.mujoco')

from flat_walk import (PROFILE, ROOT, Policy, command, hind_foot_metrics, metrics, scene,
                       schedule, simulate)


def test_reference_and_feedback():
    profile = json.loads(PROFILE.read_text())
    gains = profile['control']
    np.testing.assert_allclose(schedule([0, 1.5, 5, 6.5, 10, 13.5, 14, 16]),
                               [0, .175, .35, .475, .6, .175, 0, 0])
    np.testing.assert_array_equal(command(0., .1, .1, .25, gains), np.zeros(3))
    vx, vy, wz = command(.35, .02, -.01, .2, gains)
    assert vx > .35 and vy < 0. and wz > 0.
    np.testing.assert_allclose(command(.35, .02, -.01, .2, {}), [.35, 0., 0.])


def test_tuning_candidates_use_runtime_hind_clearance():
    from flat_tune import profile as tuning_profile
    runtime = json.loads(PROFILE.read_text())['control']['hind_clearance']
    candidate = tuning_profile(np.zeros(10))
    assert candidate['control']['hind_clearance'] == runtime


@pytest.mark.skipif(not (ROOT/'policy.onnx').exists(), reason='requires local Go2 export')
def test_go2_flat():
    actor = Policy(ROOT)
    profile = json.loads(PROFILE.read_text())
    with pytest.raises(ValueError, match='model hash'):
        simulate(actor, scene(actor.cfg), dict(profile, base='wrong'))
    raw = metrics(simulate(actor, scene(actor.cfg), {}))
    trace = simulate(actor, scene(actor.cfg), profile)
    m = metrics(trace)
    assert all(np.isfinite(a).all() for a in trace.values())
    assert abs(m['slow']-.35) < .02 and abs(m['fast']-.60) < .02
    assert m['speed_mae'] < raw['speed_mae'] and m['lateral'] < min(.03, raw['lateral'])
    assert m['drift'] < .005 and m['support'] == 1.
    assert trace['contact'][(trace['t'] >= 0) & (trace['t'] <= 1)].all()
    for a, b in [(2.5, 6.), (7.5, 11.)]:
        walking = (trace['t'] >= a) & (trace['t'] <= b)
        duty = trace['contact'][walking].mean(axis=0)
        assert np.all((duty > .25) & (duty < .95))


@pytest.mark.skipif(not (ROOT/'policy.onnx').exists(), reason='requires local Go2 export')
def test_hind_feet_clear_floor_during_forward_swing():
    """Contact duty alone misses shuffling a few millimetres above the ground."""
    actor = Policy(ROOT)
    model = scene(actor.cfg)
    tr = simulate(actor, model, json.loads(PROFILE.read_text()))
    quality = hind_foot_metrics(tr, model)
    assert quality['hind_travel'] > .25
    assert quality['hind_skim'] < .15, quality
    assert quality['hind_lifted'] > .55, quality
