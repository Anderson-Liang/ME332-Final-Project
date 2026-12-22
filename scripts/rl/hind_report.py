"""Validate complete forward crossings and measure rear clearance using actual Gazebo contacts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from flow_report import evaluate


def landing(t, s, ts, feet):
    far = (ts <= t[-1]) & (np.interp(ts, t, s) > .95)
    # Count all riser/ground double contacts as still on the stair.
    on_step = np.any(np.char.find(feet[:,2:], 'tread_') >= 0, axis=1)
    off = ts[far & on_step][-1] + .001
    front = ts[far & (feet[:,:2]=='link').any(axis=1)][0]
    rear = []
    for foot in feet[:,2:].T:
        last = ts[far & (np.char.find(foot, 'tread_') >= 0)][-1]
        rear.append(ts[far & (ts > last) & (foot == 'link')][0])
    if not front < off <= max(rear)+1.e-6:
        raise ValueError('Missing front-to-rear transition')
    sample = np.arange(front, max(rear), .01)
    def velocity(u):
        return (np.interp(u+.1,t,s)-np.interp(u-.1,t,s))/.2
    v = velocity(sample)
    full = np.arange(t[0]+.1,t[-1]-.1,.01)
    position = np.interp(full,t,s)
    tail = velocity(full[(position >= 1.45) & (position < 1.70)])
    return dict(last_rear_off_s=off-front, rear_ground_s=max(rear)-front,
                rr_ground_s=rear[0]-front, rl_ground_s=rear[1]-front,
                rear_min_mps=v.min(),rear_avg_mps=v.mean(),rear_slow_s=.01*np.sum(v<.12),
                tail_min_mps=tail.min(),tail_avg_mps=tail.mean(),tail_slow_s=.01*np.sum(tail<.12))


def review(folder):
    cfg = json.loads((folder/'result.json').read_text())
    if cfg.get('back_down'):
        raise ValueError('Expected a forward traversal')
    row, _ = evaluate(folder)
    row['landing_fade'] = cfg.get('landing_fade',0.)
    if not row['passed']:
        return row
    a = np.loadtxt(folder/'path.csv',delimiter=',',skiprows=1)
    with (folder/'contacts.csv').open() as f:
        contacts = list(csv.reader(f))[1:]
    ts = np.array([int(c[0]) for c in contacts])*1.e-9
    feet = np.array([c[1:5] for c in contacts])
    row.update(landing(a[:,0],a[:,5],ts,feet))
    row['rear_calf_s'] = .001*sum('RR_calf@' in c[5] or 'RL_calf@' in c[5]
                                 for c in contacts if int(c[0])*1.e-9 >= a[a[:,5]>.75,0][0])
    if (a[:,14] < 0.).any() or a[-1,10] <= 1.30 or row['other_body_s'] > 0.:
        row.update(passed=False, outcome='unexpected_reverse_or_landing')
    return row


def main(out, groups):
    rows = []
    for group in groups:
        cases = [review(f.parent) for f in sorted(group.glob('*/result.json'))]
        rows.extend(cases)
        ok = [r for r in cases if r['passed']]
        print(group.name,len(ok),'/',len(cases))
        if ok:
            print(' '.join(f"{k}={np.mean([r[k] for r in ok]):.4f}" for k in
                     ['sim_s','last_rear_off_s','rear_ground_s','rear_min_mps','rear_avg_mps',
                      'rear_slow_s','tail_slow_s','rear_calf_s','slow_s','stop_back_m']))
    with out.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('groups',type=Path,nargs='+')
    args = parser.parse_args()
    main(args.output,args.groups)
