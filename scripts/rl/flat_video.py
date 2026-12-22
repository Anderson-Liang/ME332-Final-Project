"""Render timed Go2 simulation frames and measured telemetry, without re-simulating.

.local/rl/env/bin/python scripts/rl/flat_video.py evidence/rl/flat_v1
"""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import tempfile
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

W, H, TOP, V = 1280, 720, 66, 530
LAB = Path('.local/rl/go2_rl_lab/deploy/deploy_mujoco/assets')
MESHES = Path('.local/rl/flat_assets').resolve()


def visual_model(gazebo):
    """Get lab MJCF or map the recorded links to the project's own URDF visuals."""
    if gazebo:
        from replay_video import visual_model as project_model
        with tempfile.TemporaryDirectory() as tmp:
            xml = str(Path(tmp)/'project.xml')
            mj.mj_saveLastXML(xml, project_model())
            root = ET.parse(xml).getroot()
        root.remove(root.find('visual'))
        assets, world = root.find('asset'), root.find('worldbody')
        for item in list(assets):
            if item.tag != 'mesh':
                assets.remove(item)
        for item in list(world):
            if item.tag != 'body':
                world.remove(item)
        for mesh in assets.findall('mesh'):
            name = Path(mesh.get('file'))
            full = name.with_name(name.stem+'-full.stl')
            if full.exists():
                mesh.set('file', str(full))
        for geom in world.iter('geom'):
            if geom.get('mesh') == 'trunk':
                geom.set('rgba', '.62 .67 .72 1')
            if geom.get('type') == 'box':
                geom.set('rgba', '.95 .42 .10 1')
    else:
        root = ET.parse(LAB/'go2.xml').getroot()
        root.find('compiler').set('meshdir', str(MESHES))
        assets, world = root.find('asset'), root.find('worldbody')
        for mesh in assets.findall('mesh'):
            file = mesh.get('file')
            pointer = (LAB/'go2'/file).read_bytes()
            sha = hashlib.sha256((MESHES/file).read_bytes()).hexdigest()
            if ('sha256:'+sha).encode() not in pointer and hashlib.sha256(pointer).hexdigest() != sha:
                raise ValueError(f'Mesh hash mismatch for {file}')
        for geom in world.iter('geom'):
            if geom.get('class') != 'visual':
                geom.set('rgba', '0 0 0 0')
        colors = dict(metal='.21 .246 .28', gray='.48 .54 .61', black='.065 .086 .11', white='.94 .95 .96')
        for material in assets.findall('material'):
            material.set('rgba', colors[material.get('name')]+' 1')
            material.set('specular', '.48')
            material.set('shininess', '.35')
    stat = root.find('statistic')
    if stat is not None:
        root.remove(stat)
    ET.SubElement(root, 'statistic', center='2.5 0 0', extent='3.8')
    root.append(ET.fromstring(f"""<visual>
        <global offwidth="{W}" offheight="{V}" fovy="32"/>
        <map znear=".008" zfar="30" shadowscale="1" shadowclip="1.4" />
        <quality shadowsize="3072" offsamples="4"/>
        <headlight ambient=".42 .43 .45" diffuse=".34 .34 .34" specular=".24 .24 .24"/>
        <rgba haze=".67 .74 .81 1"/>
        </visual>"""))
    ET.SubElement(assets, 'texture', type='skybox', builtin='gradient', width='64', height='384',
                  rgb1='.28 .40 .52', rgb2='.72 .80 .87')
    ET.SubElement(assets, 'texture', name='surface', type='2d', builtin='checker', width='512',
                  height='512', rgb1='.68 .736 .776', rgb2='.635 .69 .734',
                  mark='edge', markrgb='.54 .60 .65')
    ET.SubElement(assets, 'material', name='lane', texture='surface', texuniform='true',
                  texrepeat='1 1', specular='0', shininess='0')
    ET.SubElement(world, 'light', pos='1 -2 4', dir='.2 .24 -1', directional='true',
                  diffuse='.43 .42 .40', specular='.48 .48 .48')
    ET.SubElement(world, 'light', pos='4 2 2', dir='-.3 -.8 -.45', directional='true',
                  diffuse='.23 .25 .29', specular='.38 .39 .42', castshadow='false')
    ET.SubElement(world, 'geom', type='plane', size='0 0 .05', material='lane')
    for side in (-1, 1):
        def marking(x, y, length, width, color):
            ET.SubElement(world, 'geom', type='box', pos=f'{x} {side*y} .00012',
                          size=f'{length} {width} .0001', rgba=color, contype='0', conaffinity='0')
        marking(2, .51, 14, .006, '.215 .32 .40 1')
        for n in range(-15, 46):
            major = n % 5 == 0
            marking(n/5, .58 if major else .555, .012 if major else .004,
                    .055 if major else .03, '.96 .43 .10 1' if major else '.24 .37 .44 1')
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))


def camera(elapsed, duration, follow, gazebo):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [follow+.035, 0., .315 if gazebo else .193]
    def ease(a, b):
        u = np.clip((elapsed-a)/(b-a), 0., 1.)
        return u*u*(3.-2.*u)
    cam.azimuth = 124-36*ease(1, 5)-38*ease(7, 10.5)+55*ease(11.25, duration-.5)
    cam.elevation = -17+8*ease(1, 5)-12*ease(7, 10.5)+7*ease(11.25, duration-.5)
    cam.distance = (1.85 if gazebo else 1.39) - .18*ease(1, 5)+.27*ease(7, 10.5)-.10*ease(11.25, duration-.5)
    return cam


def recorded_data(folder, m, d, gazebo):
    """One output frame per original sample with no time scaling or pose interpolation."""
    if not gazebo:
        with np.load(folder/'v1.npz') as tr:
            use = (tr['t'] >= 0) & (tr['t'] < 16.)
            time, ref, xy, contact, q = [tr[k][use] for k in ('t', 'ref', 'xy', 'contact', 'q')]
            ts, x = tr['t'], tr['xy'][:, 0]
        def place(i):
            d.qpos[:] = q[i]
        center = q[:, 0]
        fps = 50
    else:
        from replay_video import frames
        clock, positions, quats = [], [], []
        for t, _, _ in frames(folder, m, d):
            clock.append(t)
            positions.append(d.mocap_pos.copy())
            quats.append(d.mocap_quat.copy())
        def place(i):
            d.mocap_pos[:] = positions[i]
            d.mocap_quat[:] = quats[i]
        center = np.array(positions)[:, m.body('base').mocapid[0], 0]
        time = np.array(clock)-clock[0]
        fps = 20
        path = np.loadtxt(folder/'path.csv', delimiter=',', skiprows=1)
        ts, x = path[:, 0]-clock[0], path[:, 5]
        with (folder/'path.csv').open() as file:
            header = next(csv.reader(file))
        speed_column = header.index('reference_vx' if 'reference_vx' in header else 'command_vx')
        ref = np.where(time < ts[0], 0., path[np.searchsorted(ts, time, side='right')-1, speed_column])
        xy = np.column_stack([np.interp(time, ts, col) for col in (x, path[:, 6])])
        with (folder/'contacts.csv').open() as file:
            rows = list(csv.reader(file))[1:]
        stamps = np.array([int(row[0])*1e-9 for row in rows])
        idx = np.searchsorted(stamps, clock, side='right')-1
        if idx.min() < 0 or np.max(abs(stamps[idx]-clock)) > .003:
            raise ValueError('Contact data out of sync')
        contact = np.array([[bool(rows[i][k]) for k in (2, 1, 4, 3)] for i in idx])
    np.testing.assert_allclose(np.diff(time), 1/fps, atol=.0001)
    v = (np.interp(time+.10, ts, x)-np.interp(time-.10, ts, x))/.20
    return time, ref, xy, contact, v, gaussian_filter1d(center, fps*.12), fps, place


LIGHT, DARK, ACCENT = '#eff5fa', '#0e2032', '#44ebc9'
DIM, GOLD = '#a5bbcd', '#ffb361'
CJK = '/usr/share/fonts/opentype/noto/NotoSansCJK-'
MONO = '/usr/share/fonts/truetype/ubuntu/UbuntuMono-'
FONTS = {}


def label(draw, x, y, s, size, color=LIGHT, font='Regular', anchor='lm'):
    if (font, size) not in FONTS:
        FONTS[font, size] = (ImageFont.truetype(MONO+font+'.ttf', size)
                             if font in ('B','R') else ImageFont.truetype(CJK+font+'.ttc', size, index=2))
    draw.text((x, y), s, font=FONTS[font, size], fill=color, anchor=anchor)


def overlay(gz, t, ref, xy, contacts, v):
    """Compact time-aligned speed chart, odometry and four contact indicators."""
    base = Image.new('RGB', (W, H), DARK)
    draw = ImageDraw.Draw(base)
    draw.rectangle((26, 20, 31, 47), fill=ACCENT)
    label(draw, 46, 32, 'Go2  RL LAB', 28, LIGHT, 'Bold')
    draw.line((239, 19, 239, 47), '#445a70', 2)
    label(draw, 263, 32, '平地行走   /   带臂空载' if gz else '平地行走   /   裸机', 23, LIGHT, 'Bold')
    label(draw, 1020, 32, 'Gazebo   ·   原速回放' if gz else 'MuJoCo   ·   原速回放', 18, DIM, anchor='rm')
    draw.line((1044, 20, 1044, 46), '#445a70', 2)
    y0 = TOP+V
    for x in (190, 387, 562, 1044):
        draw.line((x, y0+23, x, H-23), '#354b61', 2)
    for x, text in [(27,'前进速度'), (215,'净位移'), (412,'横向偏差')]:
        label(draw, x, y0+30, text, 19, DIM)
    label(draw, 116, y0+30, 'm/s', 20, DIM, 'R')
    label(draw, 291, y0+30, 'm', 20, DIM, 'R')
    label(draw, 503, y0+30, 'cm', 20, DIM, 'R')
    xmin, xmax = 593, 1017
    chartx = np.rint(xmin+(xmax-xmin)*t/t[-1]).astype(int)
    max_v, min_v = (.51, -.34) if gz else (.71, -.09)
    def graph_y(values):
        return np.rint(H-17 - (values-min_v)*56/(max_v-min_v)).astype(int)
    for level in (0., max(ref)):
        line = int(graph_y(level))
        draw.line((xmin, line, xmax, line), '#385169', 1)
    def points(series):
        return list(zip(chartx.tolist(), graph_y(series).tolist()))
    for x, color, text in [(xmin, GOLD, '目标'), (xmin+100, ACCENT, '实测')]:
        draw.line((x, y0+29, x+25, y0+29), color, 3)
        label(draw, x+34, y0+28, text, 17, LIGHT)
    draw.line(points(ref), GOLD, 2)
    measured = points(v)
    label(draw, 1152, y0+26, '足端触地', 18, DIM, anchor='mm')
    for x, y, text in [(1101, y0+59, '左前'), (1193, y0+59, '右前'),
                       (1101, y0+94, '左后'), (1193, y0+94, '右后')]:
        label(draw, x, y, text, 17)

    if gz:
        start, brake = np.flatnonzero(ref > 0)[[0,-1]]
        at_speed = ref.max()-.001

    def compose(frame, i):
        canvas = base.copy()
        canvas.paste(Image.fromarray(frame), (0, TOP))
        draw = ImageDraw.Draw(canvas)
        label(draw, 1253, 34, f'{t[i]:05.2f} s', 28, LIGHT, 'B', 'rm')
        if gz:
            phase = ('站立' if i < start else '起步' if t[i]-t[start] < .8 else '匀速行走'
                     if ref[i] >= at_speed else '减速' if ref[i] else '停车收腿'
                     if t[i]-t[brake] < 1.3 else '站立')
        else:
            phase = np.array(['站立','起步','低速行走','加速','快速行走','减速','低速行走','减速','停车','站立'])[
                np.searchsorted([1, 2, 6, 7, 11, 12, 13, 14, 15], t[i], side='right')]
        label(draw, 675, 32, phase, 22, ACCENT, 'Bold', 'mm')
        for x, v1, color in [(24, v[i], ACCENT), (212, xy[i, 0], LIGHT), (408, xy[i, 1]*100, LIGHT)]:
            number = round(float(v1), 2 if x < 400 else 1) or 0.
            label(draw, x, y0+80, f'{number:.2f}' if x<400 else f'{number:+.1f}', 48, color, 'B')
        label(draw, xmax, y0+28, f'{ref[i]:.2f} m/s', 22, GOLD, 'B', 'rm')
        ox, oy = measured[i]
        draw.line((ox, y0+46, ox, H-15), '#839cb0', 1)
        if i > 0:
            draw.line(measured[:i+1], ACCENT, 3, joint='curve')
        draw.ellipse((ox-4,oy-4,ox+4,oy+4), fill=ACCENT)
        for j, down in enumerate(contacts[i]):
            x, y = 1083+92*(j%2), y0+59+35*(j//2)
            draw.ellipse((x-7, y-7, x+7, y+7), fill=ACCENT if down else '#42566d')
        return canvas
    return compose


def render(args):
    folder, gz = args.folder, args.gazebo
    m = visual_model(gz)
    d = mj.MjData(m)
    t, ref, xy, contact, v, follow, fps, place = recorded_data(folder, m, d, gz)
    compose = overlay(gz, t, ref, xy, contact, v)
    duration = len(t)/fps
    path = folder/('go2_gazebo.mp4' if gz else 'go2_flat_v1.mp4')
    print(path, len(t), fps, duration, flush=True)
    with mj.Renderer(m, height=V, width=W) as renderer:
        from OpenGL import GL
        print(GL.glGetString(GL.GL_RENDERER), flush=True)

        def capture(i):
            place(i)
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=camera(t[i], duration, follow[i], gz))
            return compose(renderer.render(), i)
        if args.preview:
            for sec in (0, 4.6, 9.8, 13, 15):
                capture(min(len(t)-1, round(sec*fps))).save(folder/f'view_{sec}.png')
            return
        ff = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
              '-pixel_format', 'rgb24', '-video_size', f'{W}x{H}', '-framerate', str(fps), '-i', '-',
              '-c:v', 'libx264', '-preset', 'fast', '-crf', '16', '-pix_fmt', 'yuv420p',
              '-movflags', '+faststart', '-threads', '4', str(path)]
        with subprocess.Popen(ff, stdin=subprocess.PIPE) as encoder:
            for i in range(len(t)):
                encoder.stdin.write(capture(i).tobytes())
                if i%100 == 0:
                    print(i, flush=True)
        if encoder.returncode:
            raise RuntimeError('FFmpeg encoding failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--gazebo', action='store_true')
    parser.add_argument('--preview', action='store_true')
    render(parser.parse_args())
