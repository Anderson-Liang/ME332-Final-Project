"""Pair existing Gazebo replay videos in time order without resampling the robot motion."""
import argparse
from pathlib import Path
import sqlite3

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def speed_trace(t, progress):
    v = (np.interp(t+.10,t,progress) - np.interp(t-.10,t,progress))/.20
    return t-t[0], v, (progress >= -.2) & (progress < 1.60)


def clip_times(times, start):
    # Same selection as replay_video.frames, including any early recording burst.
    last = -1.
    stamps = []
    for t in times:
        if t >= start-.8 and t-last >= .04:
            stamps.append(t-start)
            last = t
    return np.array(stamps)


def timing(folder):
    a = np.loadtxt(folder/'path.csv', delimiter=',', skiprows=1)
    with sqlite3.connect(f'file:{folder}/replay/state.tlog?mode=ro',uri=True) as db:
        times = db.execute("SELECT time_recv FROM messages JOIN topics ON topics.id=topic_id "
                           "WHERE name LIKE '%/changed_state' ORDER BY messages.id")
        stamps = clip_times((ns*1e-9 for ns, in times),a[0,0])
    if len(stamps)<2 or np.max(np.diff(stamps))>.051:
        raise ValueError(f'Unexpected frame timing in {folder}')
    return stamps, speed_trace(a[:,0],a[:,5])


def strip(label, color, trace, reverse=False):
    t,v,region = trace
    bg = Image.new('RGB',(960,142),'#f4f7f8')
    draw = ImageDraw.Draw(bg)
    font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    draw.text((19,9),label,font=ImageFont.truetype(font,24,index=2),fill=color)
    draw.text((20,50),'后退为负  ·  m/s' if reverse else '前进速度  ·  m/s',font=ImageFont.truetype(font,18,index=2),fill='#44556a')
    canvas = np.asarray(bg)[:,:,::-1].copy()
    x = np.rint(245+t*34).astype(int)
    y = np.rint(82-v*171).astype(int)
    canvas[:,x[region].min():x[region].max()] = (239,232,223)
    for level in ([-.20,-.12,.0,.20,.32] if reverse else [-.20,.0,.12,.20,.32]):
        line = round(82-level*171)
        cv2.line(canvas,(245,line),(937,line),(211,200,187),1)
        cv2.putText(canvas,f'{level:.2f}',(184,line+5),cv2.FONT_HERSHEY_SIMPLEX,.43,(105,92,76),1,cv2.LINE_AA)
    cv2.polylines(canvas,[np.column_stack([x,y]).astype(np.int32)],False,(178,167,152),1,cv2.LINE_AA)
    return canvas


def annotate(bg, trace, elapsed, color):
    t,v,_ = trace
    j = np.searchsorted(t,elapsed,side='right')
    view = bg.copy()
    if j:
        line = np.column_stack([245+t[:j]*34,82-v[:j]*171]).round().astype(np.int32)
        cv2.polylines(view,[line],False,color,3,cv2.LINE_AA)
        cv2.circle(view,tuple(line[-1]),6,color,-1,cv2.LINE_AA)
    val=np.interp(elapsed,t,v,left=0.,right=0.)
    cv2.putText(view,f'{val:+.3f}',(20,113),cv2.FONT_HERSHEY_DUPLEX,1.03,color,2,cv2.LINE_AA)
    return view


def compare(args):
    reverse = args.back_down
    reference = 'back_base' if reverse else 'trace_delta'
    cases = ['east1','west1'] if reverse else ['east1','west1','east2','west2','east3','west3']
    before = cv2.VideoCapture(str(args.baseline/('back-base.mp4' if reverse else 'trace-six.mp4')))
    joined = cv2.VideoCapture(str(args.clips)) if reverse else None
    output = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'avc1'),20,(1600,568))
    if not before.isOpened() or not output.isOpened():
        raise RuntimeError('Cannot read or write AVC video')
    try:
        for case in cases:
            after = joined if reverse else cv2.VideoCapture(str(args.clips/(case+'.mp4')))
            times, curves = zip(timing(args.baseline/reference/case),timing(args.group/case))
            if abs(times[0][0]-times[1][0])>.051:
                raise ValueError('Mismatched start')
            backgrounds = [strip('原始后退指令' if reverse else '上轮基线','#954e21',curves[0],reverse),
                           strip('倒退补偿与提前换向' if reverse else '本轮平滑控制','#007466',curves[1],reverse)]
            print(case, len(times[0]),len(times[1]),flush=True)
            for i in range(max(map(len,times))):
                sides=[]
                for j,stream in enumerate((before,after)):
                    if i>=len(times[j]):
                        frame=np.full((682,960,3),(51,37,22),np.uint8)
                        cv2.putText(frame,'END OF RECORDING',(245,339),cv2.FONT_HERSHEY_DUPLEX,
                                    1.4,(230,230,230),2,cv2.LINE_AA)
                    else:
                        ok,image=stream.read()
                        if not ok:
                            raise ValueError(f'Truncated video at {case} frame {i}')
                        panel=annotate(backgrounds[j],curves[j],times[j][i],[(33,78,149),(102,116,0)][j])
                        frame=np.vstack((image,panel))
                    sides.append(cv2.resize(frame,(800,568),interpolation=cv2.INTER_AREA))
                output.write(np.hstack(sides))
            if reverse and case != cases[-1]:
                continue
            if after.read()[0]:
                raise ValueError(f'Unexpected extra frames in {case}')
            after.release()
        if before.read()[0]:
            raise ValueError('Unexpected extra frames in baseline')
    finally:
        if joined is not None:
            joined.release()
        before.release()
        output.release()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--back-down',action='store_true',
                        help='Compare contiguous east1/west1 clips against back-base.mp4')
    parser.add_argument('output',type=Path)
    parser.add_argument('group',type=Path)
    parser.add_argument('clips',type=Path)
    parser.add_argument('--baseline',type=Path,default=Path('evidence/rl'))
    compare(parser.parse_args())
