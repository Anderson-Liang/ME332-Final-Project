"""Audit out-and-back stair runs with a common reverse-only measurement window."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from trace_report import audit, plt, write_csv


def segment(t, s):
    # Fixed spatial boundaries, with 100 ms of motion on either side of each
    # sample. Do not drop stalls or short changes of direction within the window.
    times = np.arange(t[0], t[-1], .01)
    progress = np.interp(times, t, s)
    start = np.flatnonzero(progress <= .52 + 1e-9)[0]
    stop = np.flatnonzero(progress <= -.25 + 1e-9)[0]
    center = times[start:stop]
    velocity = (np.interp(center-.1, t, s) - np.interp(center+.1, t, s)) / .2
    metrics = dict(descent_s=len(center)*.01, avg_back_mps=velocity.mean(),
                   min_back_mps=velocity.min(), max_back_mps=velocity.max(),
                   slow_s=.01*np.sum(velocity < .12),
                   pause_back_s=.01*np.sum(abs(velocity) < .01),
                   wrong_way_s=.01*np.sum(velocity < -.01))
    return metrics, progress[start:stop], velocity


def report(folder):
    result, _, (path, _, _, _, _, _, ts, _, feet, *_) = audit(folder)
    cfg = json.loads((folder/'result.json').read_text())
    if not cfg.get('back_down'):
        raise ValueError('Expected a --back-down trial')
    result['reverse_descent'] = cfg.get('reverse_descent', 0.)
    result['turn_at'] = cfg.get('turn_at', .675)
    result['max_foot_s'] = path[:,11].max()
    result.pop('stop_back_m')  # Forward traversal metric includes the entire return.
    t, s, cmd = path[:,0], path[:,5], path[:,14]
    turns = np.flatnonzero(cmd < 0)
    if not turns.size or s[turns[0]:].min() > -.25:
        result['passed'] = False
        return result, None
    i = turns[0]
    brake = np.flatnonzero((t > t[i]) & (cmd == 0))
    clear = np.flatnonzero((t > t[i]) & (path[:,11] < 0))
    result['turn_s'] = s[i]
    before = (ts >= t[0]) & (ts <= t[i])
    result['crest_feet'] = int((feet[before] == 'tread_03').any(axis=0).sum())
    if result['crest_feet'] != 4:
        result.update(passed=False, outcome='incomplete_platform_contact')
    if brake.size:
        # Include the final transition to flat and approach to the brake.
        moving = np.arange(t[i]+.30, t[brake[0]]-.1, .01)
        if moving.size:
            v = (np.interp(moving-.1, t, s) - np.interp(moving+.1, t, s)) / .2
            result.update(moving_slow_s=.01*np.sum(v < .12), moving_min_mps=v.min(),
                          moving_dip_distance_m=s[i]-np.interp(moving[v.argmin()], t, s))
    details, x, v = segment(t[i:], s[i:])
    with (folder/'actor.csv').open() as f:
        reverse = [r for r in csv.DictReader(f) if float(r['vx']) < 0]
    result.update(details, return_s=t[-1]-t[i],
                  peak_delay_s=t[i+s[i:].argmax()]-t[i],
                  peak_forward_m=s[i:].max()-s[i],
                  to_clear_s=t[clear[0]]-t[i] if clear.size else None,
                  stop_overrun_m=s[brake[0]]-s[-1] if brake.size else None,
                  actor_min_mps=min(float(r['actor_vx']) for r in reverse))
    if result['other_body_s'] > 0 or not clear.size or not brake.size:
        result.update(passed=False, outcome='body_contact_or_incomplete_return')
    return result, (x, v)


def main(output, groups):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':10,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout='constrained', sharey=True)
    fig.suptitle('Go2  |  原路倒退下三级，按机身位置对齐', fontsize=15, weight='bold')
    rows = []
    for direction, label, ax in zip(['east','west'], ['朝东','朝西'], axes):
        ax.set_title(label)
        ax.axhspan(0, .12, color='#f4e8db', alpha=.55)
        ax.axhline(.20, color='#667684', lw=1., ls=':')
        for group, color in zip(groups, ['#b25c26','#00796e','#62657c','#6f539f']):
            for idx, folder in enumerate(sorted(group.glob(direction+'[0-9]'))):
                row, curve = report(folder)
                rows.append(row)
                if curve is not None and group in groups[:2]:
                    ax.plot(*curve, lw=1.3, alpha=.85, color=color,
                            label=("修改前" if group == groups[0] else "修改后") if idx == 0 else None)
        ax.set(xlim=(.52,-.25), ylim=(0.,.32), xlabel='机身相对底阶边缘的位置 (m)')
        ax.legend(frameon=False, ncol=2)
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('后退速度 (m/s)  ·  200 ms 窗口')
    fig.savefig(output.with_suffix('.png'), dpi=145)
    keys = dict.fromkeys(k for r in rows for k in r)
    write_csv(output.with_suffix('.csv'), [{**keys, **r} for r in rows])
    for r in rows:
        print(r['group'], r['case'], r['outcome'], *(round(r[k],3) for k in
              ['sim_s','return_s','avg_back_mps','slow_s','min_back_mps','pitch_deg','yaw_deg']
              if r.get(k) is not None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('groups', type=Path, nargs='+', help='Reference, final, optional diagnostic groups')
    args = parser.parse_args()
    main(args.output, args.groups)
