// Run with a Node.js environment that provides pptxgenjs and jszip.
const fs = require('node:fs');
const path = require('node:path');
const PptxGenJS = require('pptxgenjs');
const JSZip = require('jszip');

const deck = new PptxGenJS();
deck.layout = 'LAYOUT_WIDE';
deck.author = 'ME332 课程设计小组';
deck.subject = 'Unitree Go2 迷宫导航与机械臂抓放';
deck.title = 'ME332 课程设计答辩';
deck.lang = 'zh-CN';
deck.theme = {
  headFontFace: 'Microsoft YaHei',
  bodyFontFace: 'Microsoft YaHei',
  lang: 'zh-CN',
};

const SH = deck.ShapeType;
const C = {
  paper: 'F5F7FA', white: 'FFFFFF', ink: '142335', body: '30485B', subtle: '425E73',
  line: 'CDD9E1', blue: '007C86', pale: 'E4F2F2', navy: '102637', sky: '69D5D3',
  deep: '183A50', amber: '945319', cream: 'FAEDD9', wall: '34596D',
};

function txt(slide, text, x, y, w, h, styles = {}) {
  slide.addText(text, {
    x, y, w, h, fontFace: 'Microsoft YaHei', fontSize: 18, color: C.ink,
    valign: 'mid', margin: 0, breakLine: false, lang: 'zh-CN', ...styles,
  });
}

function rect(slide, x, y, w, h, fill, outline = fill) {
  slide.addShape(SH.rect, {x, y, w, h, line: {color: outline, width: 0.6}, fill: {color: fill}});
}

function line(slide, x1, y1, x2, y2, color = C.line, width = 1, endArrowType) {
  const swap = x2 < x1 || (x2 === x1 && y2 < y1);
  if (swap) {
    [x1, x2] = [x2, x1];
    [y1, y2] = [y2, y1];
  }
  const stroke = {color, width};
  if (endArrowType) stroke[swap ? 'beginArrowType' : 'endArrowType'] = endArrowType;
  slide.addShape(SH.line, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipV: y2 < y1, line: stroke,
  });
}

function dot(slide, x, y, r, color) {
  slide.addShape(SH.ellipse, {
    x: x-r, y: y-r, w: 2*r, h: 2*r, line: {color, width: 0.6}, fill: {color},
  });
}

function page(kicker, title, subtitle, minute) {
  const slide = deck.addSlide();
  slide.background = {color: C.paper};
  rect(slide, 0, 0, 13.333, 0.085, C.blue);
  txt(slide, kicker, 0.65, 0.35, 10, 0.25, {bold: true, fontSize: 12, color: C.blue});
  txt(slide, title, 0.65, 0.75, 11.9, 0.51, {fontSize: 30, bold: true});
  txt(slide, subtitle, 0.67, 1.48, 11.8, 0.33, {fontSize: 16, color: C.subtle});
  line(slide, 0.65, 6.94, 12.67, 6.94);
  txt(slide, 'ME332   /   期末课程设计', 0.65, 7.02, 8.0, 0.23, {fontSize: 10, color: C.subtle});
  txt(slide, minute, 11.22, 7.02, 1.45, 0.23, {fontSize: 10, align: 'right', color: C.subtle});
  return slide;
}

function note(slide, cues, sources) {
  slide.addNotes(['讲述提示', ...cues, '', '核对来源', ...sources].join('\n'));
}

const evidenceDir = path.join(__dirname, '../evidence');
const surfaces = [
  'ascending_1', 'ascending_2', 'ascending_3', 'descending_1', 'descending_2', 'descending_3',
];
const gestureNames = {summon: '走来', dismiss: '走离', stand: '站起', crouch: '蹲下'};
const colorNames = {red: '红', green: '绿', blue: '蓝'};

function parseJson(value) {
  if (typeof value !== 'string') return value;
  try { return JSON.parse(value); } catch { return undefined; }
}

function optionalText(file) {
  return fs.existsSync(file) ? fs.readFileSync(file, 'utf8').replace(/^\uFEFF/, '') : '';
}

function evidenceFiles(folder, pattern) {
  const directory = path.join(evidenceDir, folder);
  return fs.existsSync(directory)
    ? fs.readdirSync(directory).filter(name => pattern.test(name)).sort()
    : [];
}

function records(file) {
  return optionalText(file).split(/\r?\n/).map(line => parseJson(line.trim())).filter(Boolean);
}

function sequencePresent(sequence, expected) {
  let index = 0;
  for (const item of sequence) {
    if (item === expected[index]) index++;
    if (index === expected.length) return true;
  }
  return false;
}

function stairsResult() {
  const trials = evidenceFiles('stairs', /^trial\d+\.json$/).map(filename => {
    const source = path.join(evidenceDir, 'stairs', filename);
    const record = parseJson(optionalText(source));
    if (!Array.isArray(record?.events)) return undefined;
    const samples = record.events.filter(event => event.topic === 'stairs_evidence')
      .map(event => parseJson(event.data)).filter(Boolean);
    const states = record.events.filter(event => event.topic === 'stairs_status')
      .map(event => event.data);
    const phases = [];
    for (const sample of samples) {
      const expected = surfaces[phases.length];
      const direction = expected?.startsWith('ascending') ? 1 : -1;
      if (expected && sample.surface === expected && Number.isFinite(sample.measured_delta)
        && direction * sample.measured_delta >= 0.045) phases.push(sample);
    }
    const landed = samples.find(sample => sample.surface === 'landing' && sample.pose?.x >= 6.08);
    const complete = record.outcome === 'succeeded' && states.at(-1) === 'succeeded'
      && phases.length === surfaces.length && Boolean(landed);
    const logfile = filename.replace(/\.json$/, '.log');
    const log = optionalText(path.join(evidenceDir, 'stairs', logfile));
    // Foot link position is above the 0.20 m tread by the foot radius.
    const firstDownFoot = [...log.matchAll(
      /last_touchdown:(\w+) measured_foot=\(([-\d.]+),([-\d.]+),([-\d.]+)\)[^\r\n]*?force=([-\d.]+) N/g,
    )].find(match => Number(match[2]) >= 4.09 && Number(match[2]) < 4.81
      && Number(match[4]) >= 0.20 && Number(match[4]) <= 0.255 && Number(match[5]) > 0);
    return {filename, trial: Number(filename.match(/\d+/)[0]), logfile, phases,
      complete, landed, firstDownFoot};
  }).filter(Boolean);
  const best = trials.sort((a, b) =>
    Number(b.complete) - Number(a.complete) || b.phases.length - a.phases.length
    || Number(Boolean(b.firstDownFoot)) - Number(Boolean(a.firstDownFoot)) || b.trial - a.trial)[0];
  if (!best) return {status: '场景已建模', detail: '上下各 3 级，踏步高差 0.10 m。\n等待 Gazebo 越障记录。', sources: []};
  const up = best.phases.filter(sample => sample.surface.startsWith('ascending')).length;
  const down = best.phases.length - up;
  const sources = [`evidence/stairs/${best.filename}`];
  if (best.complete) return {
    status: '上下台阶全程通过',
    detail: `上行 3/3 · 下行 3/3。\n远侧落地 x = ${best.landed.pose.x.toFixed(2)} m。`,
    sources,
  };
  const isolatedName = evidenceFiles('stairs', /^late-isolated\d+-driver\.log$/).reverse()
    .find(name => records(path.join(evidenceDir, 'stairs', name)).some(event =>
      event.result === 'last_riser_clear' && event.gait === 'idle' && event.pose?.[1] >= 6.10));
  if (isolatedName) sources.push(`evidence/stairs/${isolatedName}`);
  else if (best.firstDownFoot) sources.push(`evidence/stairs/${best.logfile}`);
  const foot = isolatedName ? '最后一级已独立实测落地停稳。' : best.firstDownFoot
    ? `首只下行脚有接触回执（${best.firstDownFoot[1]} ${Number(best.firstDownFoot[5]).toFixed(1)} N）。`
    : '远侧落地尚未通过。';
  return {status: `上行 ${up}/3 · 下行 ${down}/3`, detail: `${foot}\n该轮全程尚未通过。`, sources};
}

function gestureResult() {
  const offline = evidenceFiles('interactions', /^pexels-wave-\d+-final\.jsonl$/);
  const nativeLogs = evidenceFiles('interactions', /^gesture-native\w*\.log$/);
  const nativeEvents = nativeLogs.flatMap(filename => {
    const asPath = name => path.join(evidenceDir, 'interactions', name);
    const recognition = filename.replace(/\.log$/, '-recognition.jsonl');
    const detections = records(asPath(recognition))
      .filter(event => event.kind === 'gesture' && Object.hasOwn(gestureNames, event.command));
    const measured = [...optionalText(asPath(filename)).matchAll(/GESTURE_MOTION (\{[^\r\n]+\})/g)]
      .map(match => parseJson(match[1]))
      .filter(event => {
        if (event?.state !== 'succeeded') return false;
        if (event.gesture === 'stand') return Number.isFinite(event.body_z_m) && event.body_z_m >= 0.29;
        if (event.gesture === 'crouch') return Number.isFinite(event.body_z_m) && event.body_z_m <= 0.245;
        if (event.gesture === 'summon') return Number.isFinite(event.displacement_m) && event.displacement_m >= 0.24;
        return event.gesture === 'dismiss' && Number.isFinite(event.displacement_m) && event.displacement_m <= -0.24;
      });
    return detections.filter(detection => measured.some(event => event.gesture === detection.command))
      .map(detection => ({detection, filename, recognition}));
  });
  if (nativeEvents.length) {
    const commands = [...new Set(nativeEvents.map(event => event.detection.command))];
    const sources = [...new Set(nativeEvents.flatMap(event => [event.filename, event.recognition]))]
      .map(filename => `evidence/interactions/${filename}`);
    return {
      status: `${commands.length} 类手势联动通过`,
      detail: `真人视频触发 ${commands.map(command => gestureNames[command]).join('、')}。\nGo2 动作有实测回执。`,
      sources,
    };
  }
  for (const filename of offline) {
    const detection = records(path.join(evidenceDir, 'interactions', filename))
      .find(event => event.kind === 'gesture' && Object.hasOwn(gestureNames, event.command));
    if (!detection) continue;
    const name = detection.command === 'dismiss' ? '挥手' : gestureNames[detection.command];
    const duration = Number.isFinite(detection.duration_seconds)
      ? `，动作 ${detection.duration_seconds.toFixed(2)} s` : '';
    return {status: `识别真人${name}`, detail: `公开视频中识别出动作${duration}。\nGazebo 动作联动待验。`,
      sources: [`evidence/interactions/${filename}`]};
  }
  return {status: '识别前端待验', detail: '按时序识别招手、挥手、抬手和压手。\n等待真人视频与联动记录。', sources: []};
}

function speechResult() {
  const runs = evidenceFiles('interactions', /^speech-(red|green|blue)\d+\.json$/);
  const expected = ['picking', 'crossing', 'placing', 'succeeded'];
  let bestCrossing;
  for (const filename of runs.reverse()) {
    const record = parseJson(optionalText(path.join(evidenceDir, 'interactions', filename)));
    if (!Array.isArray(record?.events)) continue;
    const states = record.events.filter(event => /(^|\/)speech_mission_status$/.test(event.topic))
      .map(event => event.data);
    const color = filename.match(/speech-(red|green|blue)/)[1];
    const source = `evidence/interactions/${filename}`;
    const crossed = new Set(record.events.filter(event => event.topic === 'stairs_evidence')
      .map(event => parseJson(event.data)?.surface).filter(surface => surfaces.includes(surface))).size;
    if (crossed > (bestCrossing?.crossed ?? 0) && sequencePresent(states, ['picking', 'crossing'])) {
      bestCrossing = {color, crossed, source};
    }
    if (record.outcome !== 'succeeded' || states.at(-1) !== 'succeeded'
      || !sequencePresent(states, expected)) continue;
    return {status: `${colorNames[color]}块搬运完成`, detail: '语音任务完成抓取、过阶及远侧落地。\nGazebo 任务终态 succeeded。',
      sources: [source]};
  }
  if (bestCrossing) return {
    status: `${colorNames[bestCrossing.color]}块携行通过 ${bestCrossing.crossed}/6 级`,
    detail: '已由合成普通话触发实际抓取。\n远侧放置待验。',
    sources: [bestCrossing.source],
  };
  const logs = evidenceFiles('interactions', /^vosk-dry-run-(red|green|blue)\.log$/);
  const colors = new Set();
  const sources = [];
  for (const filename of logs) {
    const color = filename.match(/vosk-dry-run-(red|green|blue)/)[1];
    const command = records(path.join(evidenceDir, 'interactions', filename))
      .find(item => item.kind === 'transport' && item.color === color && item.transcript);
    if (!command) continue;
    colors.add(command.color);
    sources.push(`evidence/interactions/${filename}`);
  }
  return colors.size
    ? {status: `${colors.size}/3 条语音解析通过`, detail: '合成普通话音频提取颜色及搬运意图。\n含负载的越障抓放待验。', sources}
    : {status: '语音前端待验', detail: '语音任务由抓取、过阶和放置组成。\n等待录音解析与 Gazebo 记录。', sources: []};
}

// 1. Cover
{
  const s = deck.addSlide();
  s.background = {color: C.navy};
  rect(s, 0.76, 0.75, 0.42, 0.065, C.sky);
  txt(s, 'ME332  ·  机器人操作系统', 0.76, 0.96, 6.0, 0.35,
      {fontSize: 15, color: C.sky, bold: true});
  txt(s, 'Go2 迷宫导航\n与机械臂抓放', 0.76, 1.55, 7.2, 2.02,
      {fontSize: 42, color: C.white, bold: true, valign: 'top', paraSpaceAfterPt: 5});
  txt(s, '开源四足底座 · 自制四自由度机械臂', 0.80, 4.32, 6.3, 0.40,
      {fontSize: 18, color: 'C0D9E2'});
  txt(s, 'ROS 2 Jazzy   /   Gazebo Harmonic', 0.80, 4.92, 6.4, 0.36,
      {fontSize: 15, color: 'C0D9E2'});
  txt(s, '课程设计答辩', 0.80, 6.81, 5, 0.28, {fontSize: 12, color: C.sky, bold: true});
  line(s, 7.45, 5.97, 12.50, 5.97, '48687B', 1.1);
  // This editable outline is an explanatory side view, without model-scale claims.
  rect(s, 8.0, 3.68, 3.62, 0.57, C.deep, C.sky);
  rect(s, 11.62, 3.78, 0.28, 0.36, C.deep, C.sky);
  const limbs = [
    [[8.47,4.22],[8.05,4.99],[8.55,5.86]],
    [[8.89,4.22],[8.65,4.99],[9.19,5.86]],
    [[10.78,4.22],[10.52,4.99],[11.01,5.86]],
    [[11.22,4.22],[11.30,4.99],[11.82,5.86]],
  ];
  for (const [index, chain] of limbs.entries()) {
    line(s, ...chain[0], ...chain[1], index % 2 ? '69D5D3' : '3A6D80', 4);
    line(s, ...chain[1], ...chain[2], index % 2 ? '69D5D3' : '3A6D80', 3);
    dot(s, ...chain[1], 0.065, C.sky);
    line(s, chain[2][0]-0.13, chain[2][1], chain[2][0]+0.17, chain[2][1], C.sky, 3);
  }
  const arm = [[9.65,3.66],[9.72,3.22],[9.20,2.71],[10.10,2.18],[11.11,2.58]];
  for (let i = 1; i < arm.length; i++) {
    line(s, ...arm[i-1], ...arm[i], C.white, 5);
    dot(s, ...arm[i], 0.08, C.sky);
  }
  line(s, 11.11, 2.58, 11.43, 2.72, C.white, 4);
  line(s, 11.41, 2.68, 11.60, 2.63, C.white, 2);
  line(s, 11.41, 2.73, 11.50, 2.91, C.white, 2);
  rect(s, 11.95, 5.58, 0.35, 0.35, 'D39662');
  txt(s, '结构示意', 8.0, 6.16, 4.30, 0.25,
      {align: 'right', fontSize: 11, color: 'A7C1CE'});
  note(s,
    ['0:30。介绍要验证的任务：Go2 在已知迷宫中完成停靠，机械臂随后抓取指定色方块、抬升与放置。',
     '指出右侧是结构示意。成员与学号按课程要求另补。'],
    ['ME332 课程设计要求 V2；项目报告草稿第 1 节。']);
}

// 2. ROS graph
{
  const s = page('系统架构', '任务节点串联导航、停靠与抓放',
    'Gazebo 提供里程计、关节状态和目标方块位姿。ROS 2 节点执行闭环控制。', '讲述 0:55');
  const y = 2.32;
  const xs = [0.76, 3.83, 6.90, 9.97];
  const boxes = [
    ['任务编排', 'me332_project', '启动与跟踪阶段'],
    ['导航与停靠', 'me332_nav', 'A* 与航点跟踪'],
    ['Go2 四足控制', 'me332_go2', '步态 · 仿真姿态辅助'],
    ['机械臂抓放', 'me332_arm', '逆解与关节轨迹'],
  ];
  for (let i = 0; i < boxes.length; i++) {
    const [label, pkg, detail] = boxes[i];
    rect(s, xs[i], y, 2.50, 1.18, C.white, C.line);
    rect(s, xs[i], y, 2.50, 0.055, C.blue);
    txt(s, label, xs[i]+0.16, y+0.13, 2.19, 0.29, {bold: true, fontSize: 16});
    txt(s, pkg, xs[i]+0.16, y+0.48, 2.16, 0.21, {fontSize: 11, color: C.blue});
    txt(s, detail, xs[i]+0.16, y+0.78, 2.16, 0.24, {fontSize: 11, color: C.subtle});
  }
  line(s, 3.26, 2.89, 3.82, 2.89, C.blue, 1.8, 'triangle');
  line(s, 6.33, 2.89, 6.89, 2.89, C.blue, 1.8, 'triangle');
  txt(s, '/cmd_vel', 6.26, 1.93, 0.80, 0.22, {align: 'center', fontSize: 9.5, color: C.blue});
  line(s, 6.67, 2.17, 6.67, 2.78, C.blue, 0.8);
  line(s, 2.00, 3.50, 2.00, 4.14, C.blue, 1.45);
  line(s, 2.00, 4.14, 11.22, 4.14, C.blue, 1.45);
  line(s, 11.22, 4.14, 11.22, 3.52, C.blue, 1.45, 'triangle');
  txt(s, '停靠成功后发起抓放服务', 4.53, 3.78, 4.10, 0.23,
      {align: 'center', color: C.blue, fontSize: 12, bold: true});
  rect(s, 0.76, 4.86, 11.71, 0.98, C.navy);
  txt(s, 'Gazebo Harmonic', 1.00, 5.03, 3.58, 0.36, {fontSize: 20, color: C.white, bold: true});
  txt(s, '/clock    /odom    /joint_states    方块位姿与接触状态', 5.00, 5.09, 7.09, 0.29,
      {fontSize: 14, color: 'C7E2E8'});
  txt(s, '环境  Ubuntu 24.04.5 LTS · ROS 2 Jazzy · Gazebo 8.15.0', 0.77, 6.17, 7.4, 0.30,
      {fontSize: 13, color: C.subtle});
  txt(s, 'Go2 上游版本  5434c58', 8.73, 6.17, 3.75, 0.30,
      {fontSize: 13, color: C.subtle, align: 'right'});
  note(s, ['0:55。沿上方从任务编排讲到导航和四足步态，再沿第二条线路讲停靠成功后才请求机械臂。',
    '验收开启 Gazebo 专用姿态辅助，横滚/俯仰力矩上限 35 N·m。它不施加平移力或偏航力矩，也不写入位姿，四足步态驱动 12 个关节。',
    '导航使用 Gazebo 里程计和已知墙图。'],
    ['工程 launch/demo.launch.py、mission.py、base.launch.py 和 arm.launch.py。',
     '上游固定提交 https://github.com/legubiao/quadruped_ros2_control/tree/5434c5810d1a7fe223bcfd04550e9d3bfdd4b458']);
}

// 3. Maze configured walls and independently generated default route
{
  const s = page('自主导航', '已知墙图规划路线，里程计闭环停靠',
    '验收默认路线由起点到相邻东侧取物位。A* 根据通道连通性规划。', '讲述 1:00');
  const maze = JSON.parse(fs.readFileSync(path.join(__dirname, '../src/me332_nav/config/maze.json'), 'utf8'));
  const finalDock = [1, 0];  // Gazebo Run 11 acceptance goal
  const encode = cell => cell.join(',');
  const connected = (p, q) => maze.passages.some(([a,b]) =>
    (encode(a) === encode(p) && encode(b) === encode(q)) ||
    (encode(a) === encode(q) && encode(b) === encode(p)));
  const closed = new Set([encode(maze.start_cell)]);
  const queue = [[maze.start_cell]];
  let route;
  while (queue.length) {
    const trail = queue.shift();
    const at = trail.at(-1);
    if (encode(at) === encode(finalDock)) { route = trail; break; }
    for (const cell of maze.passages.filter(edge => edge.some(p => encode(p) === encode(at))).flat()) {
      const key = encode(cell);
      if (!closed.has(key)) {
        closed.add(key);
        queue.push([...trail, cell]);
      }
    }
  }
  if (!route) throw new Error('The configured maze has no route to the dock');
  const x = 1.04, y = 2.17, d = 1.03;
  const toXY = ([column,row]) => [x + (column + 0.5)*d, y + (maze.rows - row - 0.5)*d];
  rect(s, x, y, d*maze.columns, d*maze.rows, C.white, C.wall);
  const east = x+d*maze.columns, south = y+d*maze.rows;
  line(s,x,y,east,y,C.wall,3);
  line(s,x,south,east,south,C.wall,3);
  line(s,x,y,x,south,C.wall,3);
  line(s,east,y,east,south,C.wall,3);
  for (let j = 0; j < maze.rows; j++) {
    for (let i = 0; i < maze.columns; i++) {
      const [cx,cy] = toXY([i,j]);
      if (i < maze.columns-1) {
        const passage = connected([i,j], [i+1,j]);
        line(s,cx+d/2,cy-d/2,cx+d/2,cy+d/2,passage ? C.line : C.wall,passage ? 0.6 : 3);
      }
      if (j < maze.rows-1) {
        const passage = connected([i,j], [i,j+1]);
        line(s,cx-d/2,cy-d/2,cx+d/2,cy-d/2,passage ? C.line : C.wall,passage ? 0.6 : 3);
      }
      txt(s, `${i},${j}`, cx-0.43,cy+0.20,0.36,0.19,{fontSize:8,color:C.subtle});
    }
  }
  for (let i = 1; i < route.length; i++) line(s, ...toXY(route[i-1]), ...toXY(route[i]), C.blue, 4);
  dot(s, ...toXY(maze.start_cell), 0.10, C.blue);
  dot(s, ...toXY(finalDock), 0.12, C.amber);
  const [gx, gy] = toXY(finalDock);
  line(s, gx+0.20, gy, gx+0.45, gy, C.amber, 1.5, 'triangle');
  dot(s, 1.08, 6.61, 0.06, C.blue);
  txt(s, '起点 (0.80, 0.80) m', 1.22, 6.48, 2.12, 0.23, {fontSize: 11});
  dot(s, 3.23, 6.61, 0.06, C.amber);
  txt(s, '目标停靠 (1.70, 0.80) m', 3.37, 6.48, 2.6, 0.23, {fontSize: 11});
  const info = [
    ['场景', '4 × 4 栅格 · 格长 0.90 m · 净宽 0.82 m'],
    ['默认路线', `中心线 ${((route.length-1)*maze.cell_size).toFixed(2)} m · 停靠朝东`],
    ['速度上限', '前进 0.11 m/s · 横移 0.15 m/s\n转向 0.28 rad/s'],
    ['停靠判定', '位置 ≤ 0.10 m · 航向 ≤ 0.075 rad\n持续 0.40 s'],
  ];
  for (let i = 0; i < info.length; i++) {
    const y0 = 2.23 + i*1.09;
    line(s, 6.22, y0, 12.43, y0);
    txt(s, info[i][0], 6.28, y0+0.16, 5.9, 0.25, {bold: true, fontSize: 13, color: C.blue});
    txt(s, info[i][1], 6.28, y0+0.43, 6.0, i>=2 ? 0.54 : 0.34, {fontSize: 17});
  }
  note(s, ['1:00。指出验收默认路线只经过起点和东侧邻格，图中青线是按当前连通性得到的规划路径。',
    '五航点长路线也完成验证。经两次转向后，35.8 仿真秒停靠在 (2.563, 2.597) m，抓起并放置红色方块。',
    '参数是程序判据。里程计失效或超时会停车。'],
    ['默认迷宫配置和导航控制源码；Ubuntu Gazebo Run 11 启动参数与导航回执。']);
}

// 4. Articulated arm and physics checks
{
  const s = page('机械臂与抓放', '四旋转轴定位，双指接触确认抓取',
    '方块位姿从 Gazebo 转入安装座坐标系，解析逆解生成关节目标。', '讲述 1:05');
  rect(s, 0.78, 2.17, 6.17, 4.19, C.white, C.line);
  line(s, 1.05, 5.93, 6.65, 5.93, C.line, 1.2);
  rect(s, 1.39, 5.65, 1.14, 0.28, C.navy);
  const j = [[1.97,5.63],[1.97,5.15],[3.08,3.94],[4.47,4.32]];
  for (let i = 1; i < j.length; i++) line(s, ...j[i-1], ...j[i], C.wall, 7);
  line(s, ...j[3], 5.03, 4.73, C.wall, 5);
  line(s, 4.92, 4.86, 5.12, 4.59, C.wall, 4);
  line(s, 4.92, 4.86, 5.08, 5.01, C.wall, 3);
  line(s, 5.12, 4.59, 5.28, 4.75, C.wall, 3);
  for (const q of j) dot(s, ...q, 0.09, C.blue);
  txt(s, '基座偏航', 0.97, 5.27, 0.90, 0.24, {fontSize: 10, color: C.blue});
  txt(s, '肩俯仰', 2.10, 5.15, 1.0, 0.25, {fontSize: 11, color: C.blue});
  txt(s, '肘俯仰', 2.65, 3.53, 1.0, 0.25, {fontSize: 11, color: C.blue});
  txt(s, '腕俯仰', 4.19, 3.89, 1.0, 0.25, {fontSize: 11, color: C.blue});
  txt(s, '平行夹爪', 5.37, 4.63, 1.20, 0.31, {fontSize: 11, color: C.blue});
  rect(s, 5.32, 5.57, 0.35, 0.35, 'D39662');
  txt(s, '大臂 0.245 m   ·   前臂 0.300 m', 1.02, 2.48, 5.6, 0.33,
      {fontSize: 16, bold: true});
  txt(s, '机构侧视示意', 5.15, 6.03, 1.55, 0.21,
      {fontSize: 10, align: 'right', color: C.subtle});
  const checks = [
    ['01  抓取', '两侧指垫接触同一目标，且方块处于两指之间'],
    ['02  抬升', '可释放约束有效，方块中心抬高 ≥ 0.08 m'],
    ['03  放置', '解除约束后，中心高度 0.025 ± 0.016 m\n平面落点误差 ≤ 0.075 m'],
  ];
  checks.forEach(([label,body], i) => {
    const y = 2.22 + i*1.35;
    line(s, 7.37, y, 12.55, y);
    txt(s,label,7.40,y+0.15,5.05,0.25,{fontSize:14,bold:true,color:C.blue});
    txt(s,body,7.40,y+0.51,5.05,i===2?0.65:0.50,{fontSize:15});
  });
  note(s, ['1:05。解释基座负责水平指向，肩、肘、腕在径向平面求逆解。',
    '结合示意讲如何接近和闭合。Gazebo 插件在满足双侧接触后建约束。此页是程序阈值，下一页给出同一次验收的实测数值。'],
    ['me332_arm/urdf/arm.xacro，kinematics.py，controller.py，src/grasp_system.cpp。']);
}

// 5. Measured evidence from the completed run on the default course.
{
  const s = page('验收结果', '默认路线完成自主停靠与红块抓放',
    'Ubuntu Gazebo Run 11 · 任务终态 succeeded · 718 个实测里程计样本', '讲述 0:55');
  const rows = [
    ['Ubuntu · 构建与场景', '9 个包构建通过', '迷宫、台阶两份 SDF 均通过 gz sdf -k'],
    ['Go2 · 自主停靠', '10.2 s 仿真时间', '实测 (1.626, 0.848) m · 航向 0.020 rad\n距目标约 0.088 m，满足停靠门槛'],
    ['红块 · 双侧接触抓取', '抬升至 z = 0.165 m', '初始中心 (2.14, 0.80, 0.025) m'],
    ['红块 · 落地释放', '任务 succeeded', '释放后中心 (2.069, 1.105, 0.025) m'],
    ['姿态辅助 · 仿真配置', '横滚/俯仰 35 N·m', '力矩上限。平移力、偏航力矩均为零。'],
  ];
  rows.forEach(([level,result,detail],i) => {
    const y=2.12 + i*0.83;
    line(s,0.77,y,12.50,y);
    txt(s,level,0.83,y+0.17,3.2,0.39,{fontSize:15,bold:true});
    txt(s,result,4.13,y+0.16,2.8,0.39,{fontSize:18,bold:true,color:C.blue});
    txt(s,detail,7.09,y+0.10,5.22,0.54,{fontSize:14,color:C.body});
  });
  rect(s, 0.79, 6.41, 11.70, 0.34, C.cream);
  txt(s, '五航点长路线也完成抓放。TA 统一场景与 QQ 报告模板待取得。', 0.94, 6.42, 11.32, 0.30,
      {fontSize: 11, color: C.amber});
  note(s,['0:55。先说验收采用默认短路线和 Gazebo 姿态辅助，再说明同轮先停靠、后抓取和放置，最终状态 succeeded。',
    '观察器记录墙钟 54.398 s、抽样覆盖 24.378 s 仿真时间、718 个里程计样本。导航阶段为 10.2 s 仿真时间。',
    '5 个控制器激活，展开模型有 18 个受控关节，本地 16 项测试通过。长路线曾在第 4/5 航点后超时。',
    'TA 统一场景与 QQ 报告模板待取得。'],
    ['Ubuntu Gazebo Run 11 与 base-long01.json 的导航、抓放及里程计回执。']);
}

// 6. Measured extension milestones, read from the recorded artifacts.
{
  const s = page('加分项目', '台阶、手势与语音验证进展',
    '每项展示当前已经记录的验证阶段。', '讲述 0:25');
  const results = [
    ['台阶越障', stairsResult()],
    ['自然手势', gestureResult()],
    ['自然语音', speechResult()],
  ];
  for (const [i, [title, result]] of results.entries()) {
    const x = 0.81 + 4.04*i;
    rect(s, x, 2.35, 3.62, 2.88, C.white, C.line);
    rect(s, x, 2.35, 3.62, 0.07, C.blue);
    txt(s, title, x+0.17, 2.63, 3.28, 0.31, {fontSize: 15, bold: true});
    txt(s, result.status, x+0.17, 3.14, 3.28, 0.40, {fontSize: 18, bold: true, color: C.blue});
    txt(s, result.detail, x+0.17, 3.84, 3.23, 0.87, {fontSize: 13, color: C.body, valign: 'top'});
  }
  rect(s, 0.81, 5.64, 11.69, 0.78, C.navy);
  txt(s, '判定依据', 1.00, 5.87, 2.45, 0.29, {fontSize: 15, bold: true, color: C.white});
  txt(s, '逐级里程计与足端接触   ·   真人关键点轨迹   ·   音频转写及任务回执',
    3.62, 5.87, 8.46, 0.29, {fontSize: 12.5, color: 'C7E2E8'});
  note(s, ['0:25。依次概述三个验证层级。', ...results.map(([title, result]) =>
    `${title}　${result.status}。${result.detail.replaceAll('\n', ' ')}`)],
    results.flatMap(([,result]) => result.sources));
}

// 7. A short proof-of-run slot in the delivery timeline
{
  const stairsEvidence = stairsResult();
  const completeStairs = stairsEvidence.status === '上下台阶全程通过';
  const s = page('演示安排', '迷宫抓放、手势与台阶证据',
    '先播放 32 秒迷宫原生回放，再展示真人手势回执和台阶记录。', '讲述 0:40');
  const parts = [
    ['00:00–00:32','迷宫抓放回放','查看起点、导航停靠和红块抓放'],
    ['00:32–00:50','四类手势回执','对照真人视频识别和 Go2 实测动作'],
    ['00:50–01:15','台阶越障记录', completeStairs
      ? '展示同一轮的六级里程计和远侧停稳'
      : '标明连续通过的级数与独立落地验证'],
  ];
  for (let i=0;i<parts.length;i++) {
    const x=0.81+4.04*i;
    rect(s,x,2.42,3.62,1.75,C.white,C.line);
    rect(s,x,2.42,3.62,0.07,C.blue);
    txt(s,parts[i][0],x+0.17,2.60,3.24,0.28,{fontSize:12,color:C.blue,bold:true});
    txt(s,parts[i][1],x+0.17,3.00,3.24,0.30,{fontSize:19,bold:true});
    txt(s,parts[i][2],x+0.17,3.53,3.21,0.36,{fontSize:12,color:C.subtle});
    if (i>0) line(s,x-0.40,3.29,x-0.09,3.29,C.blue,1.7,'triangle');
  }
  rect(s,0.81,4.66,11.69,0.96,C.navy);
  txt(s,'同步展示证据',1.00,4.81,2.82,0.31,{fontSize:17,bold:true,color:C.white});
  txt(s,'原生回放   ·   手势动作测量   ·   台阶逐级里程计',4.00,4.88,8.11,0.31,
      {fontSize:14,color:'C7E2E8'});
  txt(s,'讲述 5:30 + 演示最多 1:15 = 6:45',0.83,6.04,5.92,0.39,
      {fontSize:18,bold:true,color:C.ink});
  txt(s,'迷宫原生回放 0:32',8.40,6.09,4.09,0.29,
      {fontSize:14,bold:true,color:C.blue,align:'right'});
  note(s,['0:40。演示最多 75 秒，讲述和演示合计最多 6:45。',
    '00:00–00:32 播放 ME332-Gazebo-demo.mp4。前约 9 秒展示迷宫全景，约 9–22 秒看导航与停靠，约 22–32 秒看抓放。用任务日志补充抓取高度和落点。',
    '00:32–00:50 对照四段真人视频的识别记录与 Gazebo 实测回执，给出退开和靠近的位移以及趴下和站起的机身高度。',
    '00:50–01:15 如果已有同一轮六级通过和远侧停稳的原生录像，可加速播放并标明倍率。否则展示逐级里程计及对应试验编号，说明连续越障和独立落地各自验证的范围。'],
    ['evidence/ME332-Gazebo-demo.mp4', 'evidence/interactions/gesture-native04-recognition.jsonl 与 gesture-native04.log',
      ...stairsEvidence.sources, '项目 README 与课程答辩时长要求。']);
}

async function writeDeck() {
  const output = process.argv[2] || path.join(__dirname, 'ME332答辩草稿.pptx');
  const pptx = await JSZip.loadAsync(await deck.write({outputType: 'nodebuffer'}));
  const manifest = await pptx.file('[Content_Types].xml').async('string');
  // PptxGenJS can declare extra masters in Content_Types.xml even when there
  // are no corresponding parts. Retain each genuine native master.
  const cleaned = manifest.replace(
    /<Override\b[^>]*PartName="\/(ppt\/slideMasters\/slideMaster\d+\.xml)"[^>]*\/>/g,
    (override, part) => pptx.file(part) ? override : '',
  );
  pptx.file('[Content_Types].xml', cleaned);
  fs.writeFileSync(output, await pptx.generateAsync({type: 'nodebuffer', compression: 'DEFLATE'}));
}

writeDeck().catch(error => {console.error(error); process.exitCode = 1;});
