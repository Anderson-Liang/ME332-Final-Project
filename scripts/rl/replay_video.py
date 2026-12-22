"""Render the actual Gazebo state log at 20 fps. No dynamics or control are executed."""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
import sqlite3
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import xacro
from gz.msgs10.serialized_map_pb2 import SerializedStateMap

# Gazebo Sim 8 component ids in the original .tlog.
POSE, NAME = -7527930132038368260, -998690179357215250
PARENT, LINK = 50322453549405034, -3677718506378185967
CACHE = Path('.local/rl/render').resolve()
WIDTH, HEIGHT = 960, 540


def mesh(dae):
    import vtk
    CACHE.mkdir(exist_ok=True)
    stl = CACHE/(dae.stem+'.stl')
    if stl.exists() and stl.stat().st_mtime > dae.stat().st_mtime:
        return stl
    lib = ct.CDLL('libassimp.so.5')
    lib.aiCreatePropertyStore.restype = lib.aiImportFileExWithProperties.restype = ct.c_void_p
    props = ct.c_void_p(lib.aiCreatePropertyStore())
    lib.aiSetImportPropertyInteger(props,b'IMPORT_COLLADA_IGNORE_UP_DIRECTION',1)
    scene = ct.c_void_p(lib.aiImportFileExWithProperties(bytes(dae),0x108,None,props))
    lib.aiReleasePropertyStore(props)
    tmp = CACHE/(dae.stem+'-full.stl')
    if not scene or lib.aiExportScene(scene,b'stlb',bytes(tmp),0):
        raise RuntimeError(dae)
    lib.aiReleaseImport(scene)
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(tmp))
    reduced = vtk.vtkQuadricDecimation()
    reduced.SetInputConnection(reader.GetOutputPort())
    reduced.SetTargetReduction(.95)
    writer = vtk.vtkSTLWriter()
    writer.SetInputConnection(reduced.GetOutputPort())
    writer.SetFileTypeToBinary()
    writer.SetFileName(str(stl))
    writer.Write()
    return stl


def coords(x):
    return ' '.join(str(s) for s in x)


def visual_model():
    urdf = ET.fromstring(xacro.process_file('src/me332_go2/urdf/robot.xacro',
                                          mappings={'GAZEBO':'true'}).toxml())
    root = ET.fromstring(f'''<mujoco>
        <compiler angle="radian" inertiafromgeom="false"/>
        <visual><global offwidth="{WIDTH}" offheight="{HEIGHT}" fovy="40"/>
        <quality shadowsize="1024" offsamples="1"/>
        <headlight ambient=".46 .46 .46" diffuse=".55 .55 .55" specular=".2 .2 .2"/></visual>
        <asset><texture type="skybox" builtin="gradient" rgb1=".12 .20 .29" rgb2=".63 .70 .77" width="128" height="128"/><texture name="grid" type="2d" builtin="checker" rgb1=".84 .87 .89"
            rgb2=".8 .83 .85" width="128" height="128"/>
        <material name="floor" texture="grid" texrepeat="8 8"/></asset>
        <worldbody><light pos="-3 -5 3" dir=".2 .35 -1" diffuse=".5 .5 .5"/>
        <geom type="plane" pos="-2.235 -3.60 0" size="4 4 .01" material="floor"/></worldbody>
        </mujoco>''')
    assets, world = root.find('asset'), root.find('worldbody')
    steps = ET.parse('标准迷宫仿真/楼梯隔离测试.sdf')
    for i,step in enumerate(steps.findall(".//model[@name='standard_maze_double_sided_stairs']/link")):
        ET.SubElement(world,'geom',type='box',pos=coords(step.findtext('pose').split()[:3]),
                      size=coords(np.fromstring(step.findtext('collision/geometry/box/size'),sep=' ')/2),
                      rgba=['.30 .45 .57 1','.39 .57 .67 1','.22 .48 .54 1'][min(i,4-i)])
    for link in urdf.findall('link'):
        name = link.get('name')
        if name in ('base', 'imu_link') or link.find('visual') is None:
            continue
        body = ET.SubElement(world,'body',name='base' if name=='trunk' else name,mocap='true')
        for visual in link.findall('visual'):
            geometry = visual.find('geometry')[0]
            origin = visual.find('origin')
            pos, rpy = origin.get('xyz','0 0 0'), origin.get('rpy','0 0 0')
            quat = np.roll(Rotation.from_euler('xyz',np.fromstring(rpy,sep=' ')).as_quat(),1)
            params = dict(pos=pos,quat=coords(quat),type=geometry.tag)
            if geometry.tag == 'mesh':
                dae = Path(geometry.get('filename').removeprefix('file://'))
                if assets.find(f"mesh[@name='{dae.stem}']") is None:
                    ET.SubElement(assets,'mesh',name=dae.stem,file=str(mesh(dae)))
                params['mesh'] = dae.stem
                color = '.80 .83 .84 1' if name=='trunk' else '.14 .18 .22 1'
            elif geometry.tag == 'box':
                params['size'] = coords(np.fromstring(geometry.get('size'),sep=' ')/2)
                color = '.88 .43 .10 1'
            else:
                params['size'] = geometry.get('radius')
                color = '.05 .07 .08 1'
            ET.SubElement(body,'geom',**params,rgba=color)
    return mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def frames(folder, model, data):
    db = sqlite3.connect(f'file:{folder}/replay/state.tlog?mode=ro',uri=True)
    ids, poses = {}, {}
    last = -1.
    start = np.loadtxt(folder/'path.csv',delimiter=',',skiprows=1,max_rows=1)[0]
    for ns,blob in db.execute("SELECT time_recv,message FROM messages JOIN topics ON topics.id=topic_id "
                              "WHERE name LIKE '%/changed_state' ORDER BY messages.id"):
        state = SerializedStateMap.FromString(blob)
        if not ids:
            base = next(k for k,v in state.entities.items() if NAME in v.components and
                        v.components[NAME].component==b'me332_go2')
            for k,v in state.entities.items():
                c = v.components
                if LINK in c and int(c[PARENT].component)==base:
                    name = c[NAME].component.decode()
                    if name!='imu_link':
                        ids[k]=model.body(name).mocapid[0]
            assert len(ids) == model.nmocap and min(ids.values())>=0
        for k,v in state.entities.items():
            if (k==base or k in ids) and POSE in v.components:
                poses[k]=np.fromstring(v.components[POSE].component.decode(),sep=' ')
        t = ns*1e-9
        if t < start-.8 or t-last<.04:
            continue
        last=t
        root = poses[base]
        rot=Rotation.from_euler('xyz',root[3:])
        local = np.stack([poses[k] for k in ids])
        slots = list(ids.values())
        data.mocap_pos[slots] = rot.apply(local[:,:3])+root[:3]
        data.mocap_quat[slots] = np.roll((rot*Rotation.from_euler('xyz',local[:,3:])).as_quat(),1,axis=1)
        mj.mj_forward(model,data)
        yield t,t-start,root
    db.close()


def render(args):
    model=visual_model()
    data=mj.MjData(model)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:]=[-2.235,-3.60,.32]
    cam.azimuth,cam.elevation,cam.distance=88,-15,2.96
    out=cv2.VideoWriter(str(args.out),cv2.VideoWriter_fourcc(*'avc1'),20,(WIDTH,HEIGHT))
    if not out.isOpened():
        raise RuntimeError('H264 encoder unavailable')
    with mj.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        for folder in args.folders:
            result=json.loads((folder/'result.json').read_text())
            rows=list(csv.reader((folder/'contacts.csv').open()))[1:]
            stamps=np.array([int(a[0])*1e-9 for a in rows])
            print(folder,flush=True)
            for time,elapsed,root in frames(folder,model,data):
                if args.preview and root[2]<.60:
                    continue
                renderer.update_scene(data,camera=cam)
                im=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
                pair=rows[max(0,np.searchsorted(stamps,time,side='right')-1)][3:5]
                right,left=[x.replace('tread_','T').replace('link','floor') or 'air' for x in pair]
                yaw=np.degrees(root[5])-(180 if 'west' in folder.name else 0)
                yaw=(yaw+180)%360-180
                cv2.rectangle(im,(0,0),(WIDTH,53),(51,37,22),-1)
                cv2.rectangle(im,(0,HEIGHT-46),(WIDTH,HEIGHT),(51,37,22),-1)
                def label(x,y,text,size=.55,color=(245,245,245)):
                    cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,color,1,cv2.LINE_AA)
                label(20,33,'Go2  /  GAZEBO REPLAY    '+folder.parent.name+'  /  '+folder.name,.63)
                label(666,33,f't {elapsed:6.2f} s   yaw {yaw:+5.1f} deg')
                label(20,HEIGHT-17,f'RR {right:12}   RL {left:12}    X {root[0]:+.3f}    Y {root[1]:+.3f}    Z {root[2]:.3f} m')
                if elapsed>=result['sim_s']:
                    ok=result['passed']
                    label(780,HEIGHT-16,'SETTLED' if ok else 'GUARD STOP',.61,(137,233,124) if ok else (120,155,255))
                if args.preview:
                    cv2.imwrite(str(args.out.with_suffix('.png')),im)
                    break
                out.write(im)
    out.release()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('folders',type=Path,nargs='+')
    parser.add_argument('--preview',action='store_true')
    render(parser.parse_args())
