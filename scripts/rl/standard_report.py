"""Build a reproducible summary and compare unassisted staircase traces."""
import argparse
import csv
import json
from pathlib import Path
import re
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def measure(group, case):
    trial = group/case
    result = json.loads((trial/'result.json').read_text())
    log = (trial/'launch.log').read_text(errors='replace')
    with sqlite3.connect(f'file:{trial}/replay/state.tlog?mode=ro', uri=True) as db:
        assert db.execute('pragma quick_check').fetchone() == ('ok',)
        assert db.execute('select count(*) from messages').fetchone()[0]>1
        assert db.execute("select count(*) from topics where name='/world/standard_maze_stairs_only/changed_state'").fetchone()[0]
    assert 'BalanceAssist' not in log
    gap = re.search(r'Policy (\d+) cycles, ([.\d]+) Hz, max gap ([.\d]+) ms',log)
    path = np.loadtxt(trial/'path.csv', delimiter=',', skiprows=1)
    cap = result.get('yaw_limit', .22)
    result.update(group=group.name, yaw_limit=cap, fall_guard='blocked:fall' in log,
                  hz=float(gap[2]) if gap else None, control_gap_ms=float(gap[3]) if gap else None,
                  yaw_over_old_limit_s=np.diff(path[:,0])[np.abs(path[:-1,9])*1.5>.22].sum())
    if result['fall_guard']:
        result['passed']=False
    if result['outcome']=='left_corridor' and result['yaw_deg']>np.degrees(.65):
        result['outcome']='heading_limit'
    return result,path


def main(args):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False})
    fig,axes=plt.subplots(2,2,figsize=(11,6.5),layout='constrained',sharex=True,sharey='row')
    fig.suptitle('Go2  |  标准迷宫隔离楼梯 · 空载双向测试',fontsize=16,weight='bold')
    rows=[]
    for col,group in enumerate(args.groups):
        top,bottom=axes[:,col]
        top.fill_between([-.8,0,.15,.35,.95,1.15,1.3,2.0],[0,.1,.2,.3,.2,.1,0,0],
                         step='post',color='#dce8ed')
        bottom.axhline(np.degrees(.65),color='#b33c35',lw=1,ls='--')
        for direction,color,label in [('east','#00766c','向东'),('west','#4952aa','向西')]:
            for idx in range(1,4):
                r,a=measure(group,direction+str(idx))
                rows.append(r)
                for ax,v in [(top,a[:,4]),(bottom,np.degrees(abs(a[:,9])))]:
                    ax.plot(a[:,5],v,color=color,lw=1.25,alpha=.8,label=label if idx==1 else None)
                    if not r['passed']:
                        ax.scatter(a[-1,5],v[-1],s=60,marker='x',color='#b33c35',zorder=5)
        top.set_title(f"偏航指令上限 {r['yaw_limit']:.2f} rad/s     ·     {sum(row['passed'] for row in rows[-6:])}/6 通过")
        top.legend(frameon=False,ncol=2,loc='upper left')
        bottom.set_xlabel('相对第一道棱边的前进距离 (m)')
        bottom.set_xlim(-.85,2.03)
        for axis in (top,bottom):
            axis.grid(axis='y',color='#dce8ed')
            axis.tick_params(length=0)
        bottom.set_ylim(0,42)
        top.set_ylim(0,.83)
    axes[0,0].set_ylabel('机身高度 (m)')
    axes[1,0].set_ylabel('航向误差绝对值 (°)')
    fig.savefig(args.output.with_suffix('.png'),dpi=140)
    with args.output.with_suffix('.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('groups',type=Path,nargs=2)
    main(parser.parse_args())
