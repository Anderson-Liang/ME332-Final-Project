"""Audit /cmd_vel, actor, odom, true collision pairs and post-stop guard by simulation time."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from standard_report import measure, plt


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def return_touches(ts, feet, start, turn, end, steps):
    """First unambiguous collision on each step, separating climb from return."""
    stamps = []
    for name, lo, hi in [(name, start, turn) for name in steps] + [
            (name, turn, end) for name in reversed(steps[:-1])]:
        hits = np.flatnonzero((feet == name).any(axis=1) & (ts >= lo) & (ts < hi))
        stamps.append(float(ts[hits[0]]-start) if hits.size else None)
    return stamps


def audit(folder, *, save_aligned=True):
    row,path = measure(folder.parent,folder.name)
    rec=json.loads((folder/'run.json').read_text())
    post=json.loads((folder/'post_stop.json').read_text())
    assert all(f'{key}:=false' in rec['cmd'] for key in
               ['balance_assist','stair_heading_assist','stair_lateral_damping','stair_longitudinal_damping'])
    t,s=path[:,0],path[:,5]
    pose=np.array(rec['poses'])
    attitude=Rotation.from_quat(pose[:,5:9])
    rate=(attitude[:-1].inv()*attitude[1:]).as_rotvec()[:,2]/np.diff(pose[:,0])
    rate_t=(pose[:-1,0]+pose[1:,0])/2
    with (folder/'contacts.csv').open() as f:
        contacts=list(csv.reader(f))[1:]
    ts=np.array([int(c[0]) for c in contacts])*1e-9
    assert np.diff(ts).max()<.00101 and ts[-1]>t[-1]
    feet=np.array([c[1:5] for c in contacts])
    ground=(feet=='link').all(axis=1)
    treads=[f'tread_0{i}' for i in range(1,6)]
    if folder.name.startswith('west'):
        treads.reverse()
    def first(mask):
        ix=np.flatnonzero(mask & (ts>=t[0]) & (ts<=t[-1]))
        return ts[ix[0]]-t[0] if len(ix) else None
    # Count single-surface pairs. Ignore ambiguous ground/riser double-contacts here.
    if row.get('back_down'):
        turns = np.flatnonzero(path[:,14] < 0)
        turn = t[turns[0]] if turns.size else t[-1]
        touches = return_touches(ts, feet, t[0], turn, t[-1], treads[:3])
        treads = ['up_1','up_2','crest','return_2','return_1']
    else:
        touches=[first((feet==name).any(axis=1)) for name in treads]
    window=(ts>=t[-1]-.5)&(ts<t[-1])
    final_support=ground[window].mean()
    initial_support=ground[(ts>=t[0]-.5)&(ts<t[0])].mean()
    split=(feet[:,2]!='') & (feet[:,3]!='') & (feet[:,2]!=feet[:,3])
    split &= ~np.array(['|' in c[3]+c[4] for c in contacts])
    other=np.array([c[5] for c in contacts])
    calf=np.array(['_calf@' in x for x in other])
    noncalf=np.array([any(v and '_calf@' not in v for v in x.split('|')) for x in other])
    with (folder/'actor.csv').open() as f:
        actor=list(csv.DictReader(f))
    def field(k):
        return np.array([float(r[k]) for r in actor])
    ta=field('sim')
    raw=field('gyro_z')
    observed=field('observed_z') if 'observed_z' in actor[0] else raw
    walking=np.array([r['state']=='walking' for r in actor])
    guard=[e for e in post['events'] if e['data'].startswith('blocked:')]
    result={k:row[k] for k in ('group','case','passed','outcome','sim_s','wall_s','mean_v','min_progress_1s',
          'pause_s','reverse_s','max_dy','roll_deg','pitch_deg','yaw_deg','end_x','end_z','hz','control_gap_ms')}
    if guard or initial_support<.98 or final_support<.98 or None in touches or sorted(touches)!=touches:
        result['passed']=False
        if row['passed']:
            result['outcome']='post_guard_or_contact_check'
    moving=(ts>=t[0])&(ts<t[-1])
    crossing=(path[:,10]<=1.30)&(path[:,11]>=0)&(path[:,14]>0)&(t>=t[0]+.2)
    min_v=((s-np.interp(t-.2,t,s))/.2)[crossing].min()
    result.update(min_speed_200ms=min_v,stop_back_m=s.max()-s[-1],
        rate_z=row.get('rate_z','gyro'), start_ground_fraction=initial_support,
        end_ground_fraction=final_support,calf_s=(calf&moving).sum()*.001,
        other_body_s=(noncalf&moving).sum()*.001,post_guard=guard[-1]['data'] if guard else '',
        gyro_z_std=raw[walking].std(),used_z_std=observed[walking].std(),
        **{f'contact_{k}_s':v for k,v in zip(treads,touches)})
    # Keep a common column order even when travelling west.
    joined=[]
    for i,stamp in enumerate(ta):
        if stamp<t[0] or stamp>t[-1]+1.55: continue
        ci=min(len(contacts)-1,np.searchsorted(ts,stamp+1.e-8,side='right')-1)
        if ci<0: continue
        c=contacts[ci]
        event=next((e['data'] for e in reversed(post['events']) if e.get('stamp') is not None
                    and e['stamp']<=stamp and e['topic']=='stair_gait_status'),'')
        j=dict(sim=stamp,elapsed=stamp-t[0],FR=c[1],FL=c[2],RR=c[3],RL=c[4],other=c[5],
               rear_split=int(split[ci]),state=actor[i]['state'],status=event,
               cmd_vx=actor[i]['vx'],cmd_vy=actor[i]['vy'],cmd_wz=actor[i]['wz'],
               actor_vx=actor[i]['actor_vx'],actor_vy=actor[i]['actor_vy'],actor_wz=actor[i]['actor_wz'],
               raw_z=raw[i],used_z=observed[i],odom_z_rate='',s='',yaw_deg='',lateral='',speed_200ms='')
        if stamp<=t[-1]:
            along=np.interp(stamp,t,s)
            j.update(odom_z_rate=np.interp(stamp,rate_t,rate),s=along,
                     yaw_deg=np.degrees(np.interp(stamp,t,path[:,9])),lateral=np.interp(stamp,t,path[:,6]),
                     speed_200ms=(along-np.interp(stamp-.2,t,s))/.2 if stamp>=t[0]+.2 else '')
        joined.append(j)
    if save_aligned:
        write_csv(folder/'aligned.csv',joined)
    bins=[]
    for lo in np.arange(-.25,1.75,.25):
        ii=np.flatnonzero((s>=lo)&(s<lo+.25)&(path[:,14]>0))
        if len(ii)<2: continue
        l,h=ii[[0,-1]]
        mask=(ta>=t[l])&(ta<t[h])
        sub=(ts>=t[l])&(ts<t[h])
        gyro=(rate_t>=t[l])&(rate_t<t[h])
        bins.append(dict(group=row['group'],case=row['case'],s_min=lo,s_max=lo+.25,
                         sim_start=t[l],sim_end=t[h],yaw_start_deg=np.degrees(path[l,9]),
                         yaw_end_deg=np.degrees(path[h,9]),lateral_end=path[h,6],
                         avg_v=(s[h]-s[l])/(t[h]-t[l]),cmd_wz=field('wz')[mask].mean(),
                         cmd_vy=field('vy')[mask].mean(),actor_vx=field('actor_vx')[mask].mean(),
                         raw_z=raw[mask].mean(),raw_z_rms=np.sqrt(np.mean(raw[mask]**2)),
                         used_z=observed[mask].mean(),odom_body_z=rate[gyro].mean(),
                         rear_split_ms=int(split[sub].sum()),calf_ms=int(calf[sub].sum())))
    return result,bins,(path,ta,raw,observed,rate_t,rate,ts,split,feet,field('wz'),field('vy'))


def plot(records,out):
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
    fig,axes=plt.subplots(5,3,figsize=(13,9),sharex=True,sharey='row',layout='constrained',
                          gridspec_kw={'height_ratios':[1.2,1.4,1,1,.9]})
    fig.suptitle('Go2  |  以楼梯位置对齐的实测记录',fontsize=16,weight='bold')
    for col,(k,title) in enumerate([(('trace_base','east2'),'原观测  ·  东 2  /  偏航越限'),
                                   (('trace_base','east3'),'原观测  ·  东 3  /  回到地面'),
                                   (('trace_delta','west3'),'姿态差分  ·  西 3  /  原始陀螺波动最大')]):
        if k not in records: return
        a,ta,raw,used,rt,rate,tc,split,feet,wz,vy=records[k]
        t,s=a[:,0],a[:,5]
        keep=(ta>=t[0])&(ta<t[-1])
        sp=np.interp(ta[keep],t,s)
        top,gyro,cmd,vel,foot=axes[:,col]
        top.set_title(title,fontsize=11)
        top.plot(s,np.degrees(a[:,9]),color='#b2362e')
        top.axhline(np.degrees(.65),ls='--',color='#b2362e',lw=1)
        gyro.plot(sp,raw[keep],color='#bdccd8',lw=.85,label='原始 IMU')
        gyro.plot(sp,used[keep],color='#4054a1',lw=.8,label='策略输入')
        gyro.plot(sp,np.interp(ta[keep],rt,rate),color='#ed7926',lw=1.,label='里程计差分')
        cmd.plot(sp,wz[keep],color='#3054a1',label='转向 rad/s')
        cmd.plot(sp,vy[keep],color='#077c66',label='侧向 m/s')
        m=t>t[0]+.2
        vel.plot(s[m],(s[m]-np.interp(t[m]-.2,t,s))/.2,color='#3054a1',label='前进速度 m/s')
        vel.plot(s,a[:,6],color='#077c66',label='横向偏差 m')
        for idx,color,label in [(2,'#cf660c','右后'),(3,'#00796c','左后')]:
            x=[]; y=[]
            for j in np.flatnonzero((tc>t[0])&(tc<t[-1]))[::4]:
                surface=feet[j,idx]
                if surface and '|' not in surface:
                    x.append(tc[j])
                    y.append((0 if surface=='link' else [1,2,3,2,1][int(surface[-1])-1])*10+(.6 if idx==2 else -.6))
            foot.scatter(np.interp(x,t,s),y,s=1.8,color=color,label=label)
        for ax in axes[:,col]:
            ax.axvspan(.35,.95,color='#eef3f6',zorder=-2)
            ax.set_xlim(-.25,1.80)
            ax.tick_params(length=0)
            ax.grid(axis='y',color='#dce4e9')
        foot.set_xlabel('相对第一级的前进距离 (m)')
    for ax,name in zip(axes[:,0],['航向误差 (°)','机身 Z 角速度 (rad/s)','速度指令','里程计','接触面高度 (cm)']):
        ax.set_ylabel(name)
    for ax in axes[1:,1]:
        ax.legend(loc='upper center',fontsize=7,ncol=3,frameon=False,markerscale=3)
    axes[1,0].set_ylim(-2.1,2.8)
    axes[2,0].set_ylim(-.28,.4)
    axes[4,0].set_ylim(-4,45)
    fig.savefig(out.with_suffix('.png'),dpi=140)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('groups',nargs='+',type=Path)
    args=parser.parse_args()
    results,windows,records=[],[],{}
    for group in args.groups:
        for folder in sorted(group.iterdir()):
            if not folder.is_dir(): continue
            result,bins,data=audit(folder)
            records[group.name,folder.name]=data
            results.append(result)
            windows.extend(bins)
            print(group.name,folder.name,result['outcome'],result['passed'],round(result['calf_s'],3),
                  round(result['other_body_s'],3))
    write_csv(args.out.with_suffix('.csv'),results)
    write_csv(args.out.with_name(args.out.stem+'-windows.csv'),windows)
    plot(records,args.out)
