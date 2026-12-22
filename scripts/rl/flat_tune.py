"""Seeded flat-ground CEM search. See docs/rl-flat.md for environment setup.

.local/rl/env/bin/python scripts/rl/flat_tune.py evidence/rl/flat_v1/search
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from flat_walk import PROFILE, Policy, ROOT, hind_foot_metrics, metrics, scene, simulate
from me332_go2.rl_policy import MODEL

HIND_CLEARANCE = json.loads(PROFILE.read_text())['control']['hind_clearance']


def setup():
    global policy
    policy = Policy(ROOT)


def profile(params):
    return dict(format='me332-residual-v1', base=MODEL, weights=list(params[:6]),
                control=dict(scale=params[6], alpha=params[7], kp_v=params[8], kp_y=1.65, kp_yaw=2.,
                             release_s=params[9], hold=True,
                             hind_clearance=dict(HIND_CLEARANCE)))


def evaluate(job):
    params, seed = job
    model = scene(policy.cfg)
    try:
        trace = simulate(policy, model, params, seed)
        m = metrics(trace)
        m.update(hind_foot_metrics(trace, model))
    except ValueError as exc:
        return dict(score=-100., reason=str(exc))
    score = -(37*m['speed_mae'] + 22*(abs(m['slow']-.35)+abs(m['fast']-.60)) + 9*m['lateral']
              + .04*m['yaw'] + .10*m['pitch'] + .13*m['roll'] + 7*m['shake']
              + 65*m['bob'] + 12*m['drift'] + 4*(1-m['support'])
              + 35*max(0., m['hind_skim']-.10)
              + 35*max(0., .60-m['hind_lifted'])
              + 2*max(0., .25-m['hind_travel']))
    return dict(score=score, **m)


def tune(out, workers):
    out.mkdir(parents=True)
    rng = np.random.default_rng(1215)
    # Tied leg corrections, velocity feedforward, smoothing, feedback and stance release.
    mean = np.array([.022, .02, .038, -.085, .01, -.02, .99, .94, .4, .14])
    std = np.array([.04, .045, .04, .05, .05, .04, .025, .05, .18, .07])
    shortlist = [profile(mean)]
    with ProcessPoolExecutor(workers, initializer=setup) as pool, (out/'search.jsonl').open('w') as log:
        def run(stage, candidates, seeds):
            jobs = [(p, seed) for p in candidates for seed in seeds]
            results = list(pool.map(evaluate, jobs))
            for (p, seed), row in zip(jobs, results):
                print(json.dumps(dict(stage=stage, seed=seed, params=p, **row), allow_nan=False),
                      file=log, flush=True)
            scores = np.array([r['score'] for r in results]).reshape(len(candidates), -1)
            print(stage, scores.mean(axis=1).round(3), flush=True)
            return scores.mean(axis=1)

        for generation in range(7):
            population = np.clip(rng.normal(mean, std, (14, 10)),
                                 [-.2]*6+[.90, .75, .05, .04], [.2]*6+[1.2, 1., .8, .30])
            population[0] = mean
            scores = run(generation, [profile(p) for p in population],
                         [300+2*generation, 301+2*generation])
            elite = population[np.argsort(scores)[-3:]]
            mean = .25*mean+.75*elite.mean(axis=0)
            std = .4*std+.6*elite.std(axis=0)
            shortlist.extend([profile(mean), profile(elite[-1])])
        winner = np.argmax(run('select', shortlist, [950, 951, 952, 953]))
        selected = shortlist[winner]
        (out/'chosen.json').write_text(json.dumps(selected, indent=2)+'\n')
        print('Selected', selected, flush=True)
        run('test', [{}, selected], list(range(3000, 3010)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    tune(args.out, args.workers)
