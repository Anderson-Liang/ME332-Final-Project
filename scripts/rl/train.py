"""Seeded cross-entropy policy search, frozen MoE-CTS plus a small residual action layer."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path

import numpy as np
from course import ROOT, Policy, rollout, scene
from me332_go2.rl_policy import MODEL


def setup():
    global actor, worlds
    actor = Policy(ROOT)
    worlds = [scene(actor.cfg, cargo) for cargo in [False, True]]


def episode(job):
    weights, cargo, seed = job
    actor.residual = np.array(weights, dtype=np.float32) if weights is not None else None
    model = worlds[int(cargo)]
    rng = np.random.default_rng(seed)
    model.geom_friction[:, 0] = rng.uniform(.65, 1.05)
    model.dof_armature[6:] = rng.uniform(.005, .011)
    model.dof_damping[6:] = rng.uniform(.0, .1)
    m = rollout(actor, model, seed=seed)
    score = (4*m['steps'] + 8*(m['result']=='succeeded') - 20*abs(.2-m['speed'])
             - 4*m['tilt'] - 1.5*m['shake'] - 8*m['lateral'] - 5*m['reverse'] - 4*m['pause'])
    return dict(cargo=cargo, weights=weights, reward=score, **m)


def save(path, weights, generation):
    path.write_text(json.dumps(dict(format='me332-residual-v1', base=MODEL,
                                    weights=weights, generation=generation), indent=2)+'\n')


def main(args):
    out = args.out
    out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    rng = np.random.default_rng(args.seed)
    mean = np.zeros(6)
    std = np.array([.05, .06, .06, .06, .07, .08])
    with ProcessPoolExecutor(args.workers, initializer=setup) as pool, (out/'rollouts.jsonl').open('w') as log:
        def evaluate(tag, candidates, tests):
            jobs = [(w,c,s) for w in candidates for c,s in tests]
            results = list(pool.map(episode,jobs))
            for result in results:
                print(json.dumps(dict(stage=tag, **result)), file=log, flush=True)
            scores = np.array([r['reward'] for r in results]).reshape(len(candidates),-1)
            success = sum(r['result']=='succeeded' for r in results)
            print(tag, success, '/', len(results), 'mean reward', scores.mean(), flush=True)
            return scores.mean(axis=1)

        for cargo in (False, True):
            evaluate('baseline', [None], [(cargo,s) for s in range(4)])
        history = []
        for gen in range(args.generations):
            # First half unloaded. Retain unloaded trials while introducing the payload.
            tests = [(False, 100+2*gen), (gen >= args.generations//2, 101+2*gen)]
            candidates = np.clip(rng.normal(mean,std,(args.population,6)), -.2,.2)
            candidates[0] = mean
            scores = evaluate(gen, candidates.tolist(), tests)
            elite = candidates[np.argsort(scores)[-args.population//4:]]
            mean = .25*mean + .75*elite.mean(axis=0)
            std = np.maximum(.012, .35*std + .65*elite.std(axis=0))
            history.append(mean.tolist())
            save(out/f'gen{gen}.json', history[-1], gen)
        validation = [(c,s) for c in (False,True) for s in (900,901)]
        scores = evaluate('validation', history, validation)
        winner = int(np.argmax(scores))
        save(out/'best.json', history[winner], winner)
        for cargo in (False,True):
            evaluate('test', [None, history[winner]], [(cargo,s) for s in range(2000,2005)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--generations',type=int,default=6)
    parser.add_argument('--population',type=int,default=12)
    parser.add_argument('--seed',type=int,default=332)
    main(parser.parse_args())
