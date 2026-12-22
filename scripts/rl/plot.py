"""Plot recorded Gazebo position and height for the three groups of trials."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('groups', nargs=3, type=Path)
args = parser.parse_args()
plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':11,
                     'text.color':'#21384b','axes.labelcolor':'#21384b',
                     'xtick.color':'#476273','ytick.color':'#476273'})
fig,(a,b) = plt.subplots(2,1,figsize=(10,6.5),layout='constrained')
fig.suptitle('Go2  |  Gazebo 六级台阶实测',fontsize=17,weight='bold')
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#d9e6ea')
    ax.tick_params(length=0)
a.set(xlabel='起步后的仿真时间 (s)',ylabel='机身纵向位置 x (m)')
a.axhline(6.08,color='#7895a3',ls='--',lw=1)
b.set(xlabel='机身纵向位置 x (m)',ylabel='机身高度 z (m)',xlim=(.6,6.6))
b.fill_between([.6,1.8,2.52,3.24,4.09,4.81,5.53,6.6],[0,.1,.2,.3,.2,.1,0,0],
               step='post',color='#dce8ed',label='踏面')
for group,color,name in zip(args.groups,['#a36a3a','#007d71','#4850bc'],
                            ['原逐腿 · 空载','RL · 空载','RL · 红块']):
    files = sorted(group.glob('*/run.json'))
    for index,file in enumerate(files):
        run = json.loads(file.read_text())
        start = next((e['stamp'] for e in run['events'] if e['data']=='approaching'),None)
        if not start:
            continue
        finish = next((e['stamp'] for e in run['events'] if e['topic']=='stairs_status'
                       and e['data'] in ('succeeded','failed')),np.inf)
        poses = np.asarray(run['poses'])
        t,_,x,_,z = poses[(poses[:,0]>=start)&(poses[:,0]<=finish),:5].T
        for axis,u,v in ((a,t-t[0],x),(b,x,z)):
            axis.plot(u,v,color=color,lw=1.35,alpha=.82,label=name if index==0 else None)
            axis.scatter(u[-1],v[-1],marker='o' if run['outcome']=='succeeded' else 'x',
                         s=40, color=color,zorder=5)
a.legend(frameon=False,ncol=3,loc='lower right')
b.text(.8,.06,'圆点表示任务成功，叉号表示失败。各条线为独立试验，灰色为实际踏面。',fontsize=10)
fig.savefig(args.output,dpi=160)
