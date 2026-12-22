"""Evaluate short dips and velocity ripple from Gazebo odometry, independently of success."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def motion(t, progress, pitch):
    """Use equal simulation-time samples, independent of starting step phase or heading."""
    if np.any(np.diff(t) <= 0.):
        raise ValueError("Odometry must be strictly increasing")
    sample = np.arange(t[0]+.2, t[-1]-.2, .01)
    distance = np.interp(sample, t, progress)

    def derivative(x, times):
        return (np.interp(times+.1, t, x) - np.interp(times-.1, t, x))/.2

    speed = derivative(progress, sample)
    acceleration = (derivative(progress, sample+.1)-derivative(progress, sample-.1))/.2
    pitch_rate = np.degrees(derivative(pitch, sample))
    # Approach through rear-foot clearance, excluding the commanded flat-ground stop.
    stairs = (distance >= -.2) & (distance < 1.60)
    up = stairs & (distance < .70)
    down = stairs & ~up
    if not up.any() or not down.any() or distance.max() < 1.60:
        raise ValueError("Incomplete traversal")
    stats = dict(speed_std=speed[stairs].std(), acc_rms=np.sqrt(np.mean(acceleration[stairs]**2)),
                 pitch_rate_rms=np.sqrt(np.mean(pitch_rate[stairs]**2)),
                 slow_s=.01*np.count_nonzero(stairs & (speed < .12)),
                 ascent_acc_rms=np.sqrt(np.mean(acceleration[up]**2)),
                 descent_acc_rms=np.sqrt(np.mean(acceleration[down]**2)),
                 ascent_std=speed[up].std(), ascent_peak_v=speed[up].max(),
                 descent_mean_v=speed[down].mean(), descent_min_v=speed[down].min(),
                 descent_std=speed[down].std(), descent_slow_s=.01*np.count_nonzero(down & (speed < .12)))
    return stats, (distance[stairs], speed[stairs], acceleration[stairs])


def evaluate(folder):
    record = json.loads((folder/'result.json').read_text())
    row = dict(group=folder.parent.name, case=folder.name, started='sim_s' in record,
               passed=False, outcome=record['outcome'], total_wall_s=record['total_wall_s'],
               ascent_trim=record.get('ascent_trim',0.), descent=record.get('descent',0.),
               quick_climb=record.get('quick_climb',False))
    if not row['started']:
        return row, None
    from trace_report import audit
    checks, _, data = audit(folder, save_aligned=not (folder/'aligned.csv').exists())
    row.update(checks)
    a = data[0]
    if row['passed']:
        stats, series = motion(a[:,0], a[:,5], a[:,8])
        row.update(stats)
        return row, series
    return row, None


def compare(groups, out):
    from standard_report import plt
    plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False})
    fig, (chart, bars) = plt.subplots(2, 1, figsize=(10, 6.8), layout='constrained',
                                     gridspec_kw={'height_ratios':[2, 1]})
    fig.suptitle('Go2  |  隔离楼梯 · 空载双向速度对照', fontsize=17, weight='bold')
    chart.axvspan(.35,.95, color='#e7eef0', zorder=-2)
    chart.text(.65,.37,'顶部平台',ha='center',color='#3d555e')
    chart.axhline(.12, ls='--', color='#937055',lw=1.2)
    grid = np.linspace(-.19,1.59,260)
    names = ['east1','east2','east3','west1','west2','west3']
    for i, (label, trials) in enumerate(groups):
        color = ('#926235','#007872')[i]
        values = []
        for name in names:
            row, series = trials[name]
            if not row['passed']:
                raise ValueError('Comparison chart requires complete, validated traversals')
            s,v,_ = series
            chart.plot(s,v,lw=.8,color=color,alpha=.23)
            values.append(np.interp(grid,s,v))
        chart.plot(grid,np.mean(values,axis=0),lw=2.3,color=color,label=label)
        x = np.arange(6)+(i-.5)*.35
        duration = [trials[k][0]['slow_s'] for k in names]
        bars.bar(x,duration,.33,color=color)
        for pos, value in zip(x,duration):
            bars.text(pos,value+.05,f'{value:.2f}',ha='center',fontsize=9,color=color)
    chart.set(xlim=(-.2,1.60),ylim=(0,.41),ylabel='前进速度 (m/s)',xlabel='机身相对第一级的前进距离 (m)')
    chart.text(-.18,.099,'低速线 0.12 m/s',color='#785435',fontsize=9)
    chart.legend(loc='upper right',frameon=False,ncol=2)
    bars.set_xticks(np.arange(6),['东 1','东 2','东 3','西 1','西 2','西 3'])
    bars.set(ylabel='低速累计时间 (s)',ylim=(0, max(p.get_height() for p in bars.patches)*1.2+.1))
    for ax in (chart,bars):
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e0e6e9')
    fig.savefig(out.with_suffix('.png'),dpi=150)
    plt.close(fig)


def report(out, groups, plot=False):
    results = []
    collected = []
    for group in groups:
        cases = {}
        for f in sorted(group.glob('*/result.json')):
            row, series = evaluate(f.parent)
            cases[f.parent.name] = (row,series)
            results.append(row)
        if not cases:
            raise ValueError(f'No trials found in {group}')
        collected.append(cases)
        valid = [r for r,_ in cases.values() if r['passed']]
        print(group.name, len(valid), '/', len(cases), 'completed')
        if valid:
            print(' '.join(f"{k}={np.mean([r[k] for r in valid]):.4f}" for k in
                  ['sim_s','slow_s','descent_min_v','speed_std','ascent_std','acc_rms','calf_s']))
    with out.with_suffix('.csv').open('w',newline='') as f:
        keys = list(dict.fromkeys(k for row in results for k in row))
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    if plot:
        compare([('上轮基线',collected[0]),('本轮复测',collected[-1])],out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('groups', type=Path, nargs='+')
    parser.add_argument('--plot',action='store_true',help='Compare the first and last six-trial sets')
    opts = parser.parse_args()
    report(opts.output, opts.groups, opts.plot)
