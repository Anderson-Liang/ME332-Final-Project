"""Aggregate Gazebo measurement windows without treating the crest or a partial run as a success."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np


def summary(file):
    record = json.loads(file.read_text())
    events = record['events']
    log = (file.parent/'launch.log').read_text(errors='replace')
    flat = 'base.launch.py' in record['cmd']
    cargo = 'speech_transport.launch.py' in record['cmd']
    evidence = [json.loads(e['data']) for e in events if e['topic']=='stairs_evidence']
    surfaces = [r['surface'] for r in evidence]
    steps = sum(name.startswith(('ascending_', 'descending_')) for name in surfaces)
    status = [e['data'] for e in events if e['topic']=='stairs_status']
    landed = ('landing' in surfaces and 'succeeded' in status and steps == 6)
    start = next((e['stamp'] for e in events if e['data']=='approaching'), None)
    end = next((e['stamp'] for e in events if e['topic']=='stairs_status'
                and e['data'] in ('failed','succeeded')), None)
    held = [row[1] for row in record['cube'] if start and start <= row[0] <= (end or np.inf)]
    outcome = record['outcome']
    reasons = [s for s in re.findall(r'(?:STAIRS|TRANSPORT) failed \| (.*)',log)
               if not s.startswith('The stair navigator reported failure')]
    row = dict(group=file.parents[1].name, trial=file.parent.name,
               load='red' if cargo else 'empty', outcome=outcome,
               steps=steps if not flat else '', landed=landed if not flat else '',
               grasp_checks=len(held) if cargo else '',
               grasp_lost=sum(h!='me332_red_cube' for h in held) if cargo else '',
               total_sim_s=record['sim_s'], total_wall_s=record['wall_s'],
               reason=' / '.join(reasons) or ('' if outcome=='succeeded' else outcome))
    if start is None:
        return row
    data = np.array(record['poses'])
    trace = data[(data[:,0]>=start) & (data[:,0]<=(end or np.inf))]
    if len(trace)<2:
        return row
    t,wall,x,y,z,i,j,k,w = trace.T
    r = np.arctan2(2*(w*i+j*k), 1-2*(i*i+j*j))
    p = np.arcsin(np.clip(2*(w*j-k*i),-1,1))
    yaw = np.arctan2(2*(w*k+i*j), 1-2*(j*j+k*k))
    # Common 0.20 simulation-second windows for RL and crawl, include final partial bin.
    times = np.r_[np.arange(t[0], t[-1]-1e-6, .2), t[-1]]
    dt = np.diff(times)
    dx = np.diff(np.interp(times,t,x))
    v = dx/dt
    row.update(cross_sim_s=t[-1]-t[0], cross_wall_s=wall[-1]-wall[0],
               start_x=x[0], end_x=x[-1], end_y=y[-1], end_z=z[-1],
               avg_mps=(x[-1]-x[0])/(t[-1]-t[0]), peak_mps=v.max(),
               pause_s=dt[abs(v)<.01].sum(), reverse_s=dt[v<-.01].sum(),
               reverse_m=-dx[v<-.01].sum(), lateral_max_m=abs(y-.8).max(),
               roll_max_deg=np.degrees(abs(r).max()), pitch_max_deg=np.degrees(abs(p).max()),
               yaw_max_deg=np.degrees(abs(yaw).max()), odom_max_gap=np.diff(t).max())
    return {key:round(float(value),4) if isinstance(value,np.floating) else value
            for key,value in row.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('groups',type=Path,nargs='+')
    args = parser.parse_args()
    rows = [summary(f) for group in args.groups for f in sorted(group.glob('*/run.json'))]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
