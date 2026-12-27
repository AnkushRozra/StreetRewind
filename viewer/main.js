import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { CameraModel } from './camera_model.js';
import { buildScene } from './scene_builder.js';
import { SurroundBowl } from './surround.js';
import { ModelLibrary, DIMS } from './models.js';

const $ = (id) => document.getElementById(id);
const CAMS = ['front', 'rear', 'left', 'right'];
const LS_KEY = 'fsd-calib-v2';

// ---------------------------------------------------------------- state
let data = null;          // raw pipeline output
let scene3 = null;        // buildScene() result
let defaultCalib = null;
let calib = null;
let viewMode = 'chase';
let mode = 'basic';

// ---------------------------------------------------------------- three.js setup
const canvas = $('three');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color('#e9ecf0');
const basicFog = new THREE.Fog('#e9ecf0', 45, 95);
scene.fog = basicFog;

const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 400);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.target.set(4, 0, 0);

scene.add(new THREE.HemisphereLight('#ffffff', '#b9c0c8', 1.6));
const sun = new THREE.DirectionalLight('#ffffff', 1.4);
sun.position.set(-10, 14, 30);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -40, right: 40, top: 40, bottom: -40, near: 1, far: 100 });
scene.add(sun, sun.target);

// ground + road
const ground = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.MeshLambertMaterial({ color: '#dfe3e8' }));
ground.receiveShadow = true;
scene.add(ground);
const road = new THREE.Mesh(new THREE.PlaneGeometry(400, 11), new THREE.MeshLambertMaterial({ color: '#c9ced5' }));
road.position.z = 0.005;
road.receiveShadow = true;
scene.add(road);

// dashed lane markings that scroll with ego odometry
const DASH = 3, GAP = 6, PERIOD = DASH + GAP;
const laneGroups = [];
for (const [y, opacity] of [[1.75, 0.95], [-1.75, 0.95], [5.25, 0.5], [-5.25, 0.5]]) {
  const g = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ color: '#ffffff', transparent: true, opacity });
  for (let i = -8; i < 12; i++) {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(DASH, 0.15), mat);
    m.position.set(i * PERIOD, y, 0.01);
    g.add(m);
  }
  scene.add(g);
  laneGroups.push(g);
}

// ---------------------------------------------------------------- models
function mat(color, opts = {}) { return new THREE.MeshStandardMaterial({ color, roughness: 0.55, metalness: 0.05, ...opts }); }

function makeCar({ L = 4.4, W = 1.82, H = 1.5, color = '#9aa4b0', glass = '#4a5560' } = {}) {
  const g = new THREE.Group();
  const bodyH = H * 0.5;
  const body = new THREE.Mesh(new RoundedBoxGeometry(L, W, bodyH, 3, 0.22), mat(color));
  body.position.z = 0.28 + bodyH / 2;
  const cabin = new THREE.Mesh(new RoundedBoxGeometry(L * 0.55, W * 0.86, H * 0.42, 3, 0.25), mat(glass, { roughness: 0.25 }));
  cabin.position.set(-L * 0.05, 0, 0.28 + bodyH + H * 0.17);
  const roof = new THREE.Mesh(new RoundedBoxGeometry(L * 0.42, W * 0.84, 0.06, 2, 0.03), mat(color));
  roof.position.set(-L * 0.08, 0, cabin.position.z + H * 0.21);
  g.add(body, cabin, roof);
  const wheelGeo = new THREE.CylinderGeometry(0.33, 0.33, 0.24, 20);
  const wheelMat = mat('#2a2f35');
  for (const sx of [L * 0.32, -L * 0.32]) for (const sy of [W / 2 - 0.1, -W / 2 + 0.1]) {
    const w = new THREE.Mesh(wheelGeo, wheelMat);
    w.position.set(sx, sy, 0.33);
    g.add(w);
  }
  g.traverse(o => { if (o.isMesh) { o.castShadow = true; } });
  return g;
}

function makeTruck() {
  const g = new THREE.Group();
  const cab = new THREE.Mesh(new RoundedBoxGeometry(2.0, 2.3, 2.6, 3, 0.2), mat('#9aa4b0'));
  cab.position.set(2.6, 0, 1.7);
  const box = new THREE.Mesh(new RoundedBoxGeometry(5.6, 2.4, 3.0, 3, 0.15), mat('#b6bec7'));
  box.position.set(-1.3, 0, 1.9);
  g.add(cab, box);
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return g;
}

function makePerson() {
  const g = new THREE.Group();
  const m = mat('#e07b39');
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, 0.85, 4, 12), m);
  body.rotation.x = Math.PI / 2;
  body.position.z = 0.75;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.15, 16, 12), m);
  head.position.z = 1.55;
  g.add(body, head);
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return g;
}

function makeBike() {
  const g = new THREE.Group();
  const m = mat('#5f86b3');
  const frame = new THREE.Mesh(new RoundedBoxGeometry(1.7, 0.35, 0.55, 2, 0.1), m);
  frame.position.z = 0.75;
  const rider = new THREE.Mesh(new THREE.CapsuleGeometry(0.22, 0.6, 4, 10), m);
  rider.rotation.x = Math.PI / 2;
  rider.position.set(-0.1, 0, 1.4);
  const wg = new THREE.TorusGeometry(0.32, 0.07, 8, 20);
  for (const x of [0.62, -0.62]) {
    const w = new THREE.Mesh(wg, mat('#2a2f35'));
    w.rotation.x = Math.PI / 2;
    w.position.set(x, 0, 0.36);
    g.add(w);
  }
  g.add(frame, rider);
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return g;
}

function makeAnimal() {
  const g = new THREE.Group();
  const m = mat('#a68a64');
  const body = new THREE.Mesh(new RoundedBoxGeometry(1.6, 0.6, 0.7, 2, 0.2), m);
  body.position.z = 1.0;
  const head = new THREE.Mesh(new RoundedBoxGeometry(0.45, 0.35, 0.4, 2, 0.1), m);
  head.position.set(0.95, 0, 1.2);
  g.add(body, head);
  for (const x of [0.55, -0.55]) for (const y of [0.2, -0.2]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.07, 0.7), m);
    leg.rotation.x = Math.PI / 2;
    leg.position.set(x, y, 0.35);
    g.add(leg);
  }
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return g;
}

const ego = makeCar({ color: '#fbfbfc', glass: '#2b333b' });
scene.add(ego);
const lib = new ModelLibrary();
let egoLib = null;              // library model used as ego in Intermediate / Advanced
let trackInfo = {};             // "cam:tid" -> {type, color} from pipeline/classify.py
const GRP_DEFAULT = { vehicle: 'sedan', big: 'truck', person: 'person', bike: 'motorcycle', animal: 'cow' };

const FACTORY = { vehicle: () => makeCar(), big: makeTruck, person: makePerson, bike: makeBike, animal: makeAnimal };
const pool = new Map(); // key -> Object3D
const cutPool = new Map(); // key -> video cutout mesh (Advanced)

function getObj(o) {
  const useLib = mode !== 'basic';
  const key = (useLib ? 'L:' : 'B:') + o.key;
  let obj = pool.get(key);
  if (!obj) {
    if (useLib) {
      const info = trackInfo[o.key] ?? {};
      const type = DIMS[info.type] ? info.type : GRP_DEFAULT[o.grp];
      obj = lib.make(type, info.color);
      obj.userData.type = type;
    } else {
      obj = FACTORY[o.grp]();
    }
    scene.add(obj);
    pool.set(key, obj);
  }
  return [key, obj];
}

// ---------------------------------------------------------------- views
const VIEWS = {
  basic: {
    chase: { pos: [-11, 0, 5.2], target: [7, 0, 0] },
    top:   { pos: [2.9, 0, 42], target: [3, 0, 0] },
    side:  { pos: [0, -16, 5], target: [1, 0, 0.5] },
    front: { pos: [14, 0, 4.5], target: [-2, 0, 0.5] },
    dash:  { pos: [2.3, 0, 1.25], target: [12, 0, 0.9], fov: 70 },
    orbit: { pos: [-12, 10, 10], target: [2, 0, 0], spin: true },
  },
  get intermediate() { return this.basic; },
  advanced: {
    chase: { pos: [-9, 0, 4.2], target: [5, 0, 0] },
    top:   { pos: [-0.05, 0, 17], target: [0, 0, 0] },
    side:  { pos: [-1, -9, 5.5], target: [0.5, 0, 0.3] },
    front: { pos: [9, 0, 4], target: [-1, 0, 0.6] },
    dash:  { pos: [2.3, 0, 0.75], target: [12, 0, 0.6], fov: 75 },
    orbit: { pos: [-7, 6, 5], target: [0, 0, 0.5], spin: true },
  },
};
let tween = null;
function setView(v, instant = false) {
  viewMode = v;
  document.querySelectorAll('#viewbtns button').forEach(b => b.classList.toggle('on', b.dataset.view === v));
  const p = VIEWS[mode][v];
  controls.autoRotate = !!p.spin;
  camera.fov = p.fov ?? 50;
  camera.updateProjectionMatrix();
  controls.autoRotateSpeed = 1.2;
  const to = { pos: new THREE.Vector3(...p.pos), target: new THREE.Vector3(...p.target) };
  if (instant) { camera.position.copy(to.pos); controls.target.copy(to.target); controls.update(); tween = null; return; }
  tween = { t0: performance.now(), dur: 900, from: { pos: camera.position.clone(), target: controls.target.clone() }, to };
}
function stepTween() {
  if (!tween) return;
  const k = Math.min(1, (performance.now() - tween.t0) / tween.dur);
  const e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
  camera.position.lerpVectors(tween.from.pos, tween.to.pos, e);
  controls.target.lerpVectors(tween.from.target, tween.to.target, e);
  if (k >= 1) tween = null;
}

function setMode(m) {
  mode = m;
  document.body.classList.toggle('advanced', m === 'advanced');
  document.querySelectorAll('#modebtns button').forEach(b => b.classList.toggle('on', b.dataset.mode === m));
  const adv = m === 'advanced';
  bowl.mesh.visible = adv;
  ego.visible = m === 'basic';
  if (egoLib) egoLib.visible = m !== 'basic';
  for (const o of pool.values()) o.visible = false;
  ground.visible = road.visible = !adv;
  laneGroups.forEach(g => g.visible = !adv);
  scene.fog = adv ? null : basicFog;
  scene.background.set(adv ? '#1b1f24' : '#e9ecf0');
  setView(viewMode);
}
document.querySelectorAll('#modebtns button').forEach(b => b.onclick = () => setMode(b.dataset.mode));
document.querySelectorAll('#viewbtns button').forEach(b => b.onclick = () => setView(b.dataset.view));

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  const ov = $('overlay');
  ov.width = ov.clientWidth * devicePixelRatio;
  ov.height = ov.clientHeight * devicePixelRatio;
}
addEventListener('resize', resize);

// ---------------------------------------------------------------- data loading
function setVideoSource() {
  const hd = !!data.video_hd && $('useHD').checked;
  $('hdlabel').style.display = data.video_hd ? '' : 'none';
  const src = `../${hd ? data.video_hd : data.video}`;
  if (video.src.endsWith(src.slice(2))) return;
  const t = video.currentTime, playing = !video.paused;
  video.src = src;
  video.onloadedmetadata = () => {
    bowl.setTextureSize(video.videoWidth, video.videoHeight);
    if (t) video.currentTime = t;
    if (playing) video.play();
  };
}
$('useHD').onchange = () => data && setVideoSource();
const video = $('video');
const bowl = new SurroundBowl(video);
bowl.mesh.visible = false;
scene.add(bowl.mesh);

async function loadClip(name) {
  data = await (await fetch(`../data/${name}.json`)).json();
  const tr = await fetch(`../data/${name}.tracks.json`).catch(() => null);
  trackInfo = tr && tr.ok ? await tr.json() : {};
  setVideoSource();
  bowl.setFrameSize(data.width, data.height);
  rebuild();
}

let rebuildTimer = 0;
function rebuild() {
  if (!data) return;
  scene3 = buildScene(data, calib);
  for (const o of pool.values()) scene.remove(o);
  pool.clear();
  for (const m of cutPool.values()) { scene.remove(m); m.material.dispose(); }
  cutPool.clear();
}
function scheduleRebuild() { bowl.updateCalib(calib); clearTimeout(rebuildTimer); rebuildTimer = setTimeout(rebuild, 120); }

function frameIndexAt(t) {
  const fr = data.frames;
  let lo = 0, hi = fr.length - 1;
  if (t <= fr[0].t) return 0;
  if (t >= fr[hi].t) return hi;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (fr[m].t <= t) lo = m; else hi = m; }
  return lo;
}

// ---------------------------------------------------------------- per-frame update
function lerpAngle(a, b, t) { let d = b - a; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return a + d * t; }

function update3D(t) {
  const k = frameIndexAt(t);
  const k2 = Math.min(k + 1, data.frames.length - 1);
  const ta = data.frames[k].t, tb = data.frames[k2].t;
  const a = tb > ta ? Math.min(1, Math.max(0, (t - ta) / (tb - ta))) : 0;

  const A = scene3.frames[k], B = new Map(scene3.frames[k2].map(o => [o.key, o]));
  const seen = new Set();
  const showObjs = mode !== 'advanced' || $('showObjs').checked;
  for (const o of A) {
    if (!showObjs) continue;
    const b = B.get(o.key) || o;
    const [pkey, obj] = getObj(o);
    obj.visible = true;
    obj.position.set(o.x + (b.x - o.x) * a, o.y + (b.y - o.y) * a, 0);
    const targetHeading = lerpAngle(o.heading, b.heading, a);
    obj.rotation.z = obj.userData.init ? lerpAngle(obj.rotation.z, targetHeading, 0.15) : targetHeading;
    obj.userData.init = true;
    seen.add(pkey);
  }
  for (const [key, obj] of pool) if (!seen.has(key)) { obj.visible = false; obj.userData.init = false; }

  // video cutouts: real pixels of each detected object standing upright (Advanced)
  const cuts = new Set();
  if (mode === 'advanced' && $('showCuts').checked) {
    for (const o of A) {
      const b = B.get(o.key) || o;
      let m = cutPool.get(o.key);
      if (!m) { m = bowl.makeCutout(); scene.add(m); cutPool.set(o.key, m); }
      const near = a < 0.5 ? o : b;            // box from the data frame closest to the video frame
      bowl.placeCutout(m, o.cam, o.gx + (b.gx - o.gx) * a, o.gy + (b.gy - o.gy) * a, near.box);
      m.visible = true;
      cuts.add(o.key);
    }
  }
  for (const [key, m] of cutPool) if (!cuts.has(key)) m.visible = false;

  // lane dash scroll
  const odo = scene3.odo[k] + (scene3.odo[k2] - scene3.odo[k]) * a;
  const off = -(odo % PERIOD);
  for (const g of laneGroups) g.position.x = off;

  // HUD
  const fr = data.frames[k];
  $('speed').textContent = fr.s ?? '–';
  document.querySelectorAll('#gears span').forEach(s => s.classList.toggle('on', s.dataset.g === fr.g));
  $('stats').textContent = `${A.length} objects · frame ${fr.i}`;
}

// ---------------------------------------------------------------- video overlay (boxes + calibration grid)
const ov = $('overlay'), octx = ov.getContext('2d');
const COLORS = ['#ff4d4d', '#3fb3ff', '#ffd23f', '#6cff6c'];

function drawOverlay(t) {
  const sx = ov.width / data.width, sy = ov.height / data.height;
  octx.clearRect(0, 0, ov.width, ov.height);
  octx.lineWidth = 1.5 * devicePixelRatio;
  octx.font = `${11 * devicePixelRatio}px system-ui`;

  if ($('showBoxes').checked) {
    const fr = data.frames[frameIndexAt(t)];
    for (const [ci, tid, cls, conf, x1, y1, x2, y2] of fr.d) {
      const tile = calib.cameras[data.cameras[ci]].tile;
      octx.strokeStyle = COLORS[ci];
      octx.strokeRect((tile[0] + x1) * sx, (tile[1] + y1) * sy, (x2 - x1) * sx, (y2 - y1) * sy);
      octx.fillStyle = COLORS[ci];
      octx.fillText(`${data.classes[cls]} #${tid}`, (tile[0] + x1) * sx + 2, (tile[1] + y1) * sy - 3);
    }
  }
  if ($('showGrid').checked) drawGrid(sx, sy);
}

function drawGrid(sx, sy) {
  const car = calib.car;
  for (const name of CAMS) {
    const cam = calib.cameras[name];
    const model = new CameraModel(cam);
    const [tx, ty, tw, th] = cam.tile;
    octx.save();
    octx.beginPath(); octx.rect(tx * sx, ty * sy, tw * sx, th * sy); octx.clip();
    const poly = (pts, color, w) => {
      octx.strokeStyle = color; octx.lineWidth = w * devicePixelRatio; octx.beginPath();
      let pen = false;
      for (const p of pts) {
        const px = model.worldToPixel(p[0], p[1], p[2] ?? 0);
        if (!px) { pen = false; continue; }
        const X = (tx + px[0]) * sx, Y = (ty + px[1]) * sy;
        if (pen) octx.lineTo(X, Y); else octx.moveTo(X, Y);
        pen = true;
      }
      octx.stroke();
    };
    const R = 20;
    for (let v = -R; v <= R; v++) {
      const major = v % 5 === 0;
      const col = major ? 'rgba(0,255,200,0.9)' : 'rgba(0,255,200,0.35)';
      const a = [], b = [];
      for (let s = -R; s <= R; s += 0.25) { a.push([v, s]); b.push([s, v]); }
      poly(a, col, major ? 1.5 : 1);
      poly(b, col, major ? 1.5 : 1);
    }
    // ego footprint
    const L = car.length / 2, W = car.width / 2;
    const fp = [];
    const edge = (p, q) => { for (let i = 0; i <= 20; i++) fp.push([p[0] + (q[0] - p[0]) * i / 20, p[1] + (q[1] - p[1]) * i / 20]); };
    edge([L, W], [L, -W]); edge([L, -W], [-L, -W]); edge([-L, -W], [-L, W]); edge([-L, W], [L, W]);
    poly(fp, '#ff3366', 2.5);
    octx.restore();
  }
}

// ---------------------------------------------------------------- transport
$('play').onclick = () => video.paused ? video.play() : video.pause();
video.onplay = () => $('play').textContent = '❚❚';
video.onpause = () => $('play').textContent = '▶';
$('seek').oninput = (e) => { if (video.duration) video.currentTime = (e.target.value / 1000) * video.duration; };
$('rate').onchange = (e) => video.playbackRate = +e.target.value;
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.code === 'Space') { e.preventDefault(); $('play').click(); }
  if (e.code === 'ArrowRight') video.currentTime += 1 / 15 * (e.shiftKey ? 30 : 1);
  if (e.code === 'ArrowLeft') video.currentTime -= 1 / 15 * (e.shiftKey ? 30 : 1);
});
const fmt = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

// ---------------------------------------------------------------- calibration UI
const SLIDERS = [
  ['pos.0', 'pos X', -3, 3, 0.01], ['pos.1', 'pos Y', -1.5, 1.5, 0.01], ['pos.2', 'height', 0.2, 2, 0.01],
  ['yaw', 'yaw°', -180, 180, 0.5], ['pitch', 'pitch°', -20, 90, 0.25], ['roll', 'roll°', -30, 30, 0.25],
  ['f', 'focal', 100, 450, 1], ['aspect', 'aspect', 0.6, 1.4, 0.005], ['cx', 'cx', 200, 440, 1], ['cy', 'cy', 80, 260, 1], ['bodyV', 'body cut', 100, 999, 1],
];
function getP(o, path) { const [a, b] = path.split('.'); return b === undefined ? o[a] : o[a][+b]; }
function setP(o, path, v) { const [a, b] = path.split('.'); if (b === undefined) o[a] = v; else o[a][+b] = v; }

function buildSliders() {
  const box = $('sliders');
  box.innerHTML = '';
  const cam = calib.cameras[$('calCam').value];
  for (const [path, label, min, max, step] of SLIDERS) {
    const row = document.createElement('div');
    row.className = 'slider';
    row.innerHTML = `<span>${label}</span><input type="range" min="${min}" max="${max}" step="${step}"><input type="number" step="${step}">`;
    const [r, n] = row.querySelectorAll('input');
    r.value = n.value = getP(cam, path);
    const apply = (v) => { setP(cam, path, +v); r.value = n.value = +v; saveCalib(); scheduleRebuild(); };
    r.oninput = () => apply(r.value);
    n.onchange = () => apply(n.value);
    box.appendChild(row);
  }
}
function saveCalib() { localStorage.setItem(LS_KEY, JSON.stringify(calib)); }
$('calCam').onchange = buildSliders;
$('calReset').onclick = () => {
  const n = $('calCam').value;
  calib.cameras[n] = structuredClone(defaultCalib.cameras[n]);
  saveCalib(); buildSliders(); bowl.updateCalib(calib); rebuild();
};
$('calDownload').onclick = () => {
  const blob = new Blob([JSON.stringify({ _note: defaultCalib._note, car: calib.car, cameras: calib.cameras }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'cameras.json'; a.click();
};

// ---------------------------------------------------------------- main loop
function tick() {
  requestAnimationFrame(tick);
  if (data && scene3) {
    const t = video.currentTime || 0;
    update3D(t);
    drawOverlay(t);
    if (video.duration) {
      if (document.activeElement !== $('seek')) $('seek').value = (t / video.duration) * 1000;
      $('time').textContent = `${fmt(t)} / ${fmt(video.duration)}`;
    }
  }
  stepTween();
  controls.update();
  renderer.render(scene, camera);
}

async function init() {
  defaultCalib = await (await fetch('cameras.json')).json();
  const saved = localStorage.getItem(LS_KEY);
  calib = saved ? JSON.parse(saved) : structuredClone(defaultCalib);
  for (const n of CAMS) for (const k in defaultCalib.cameras[n])   // fill keys added in newer versions
    if (calib.cameras[n][k] === undefined) calib.cameras[n][k] = structuredClone(defaultCalib.cameras[n][k]);
  bowl.updateCalib(calib);
  buildSliders();
  resize();
  setView('chase', true);

  const index = await (await fetch('../data/index.json')).json();
  const sel = $('clip');
  for (const c of index.clips) sel.add(new Option(c, c));
  sel.onchange = () => loadClip(sel.value);
  await lib.load('models/');
  egoLib = lib.make('suv', 'white');
  egoLib.visible = false;
  scene.add(egoLib);
  console.log('model library:', lib.source);
  if (index.clips.length) await loadClip(index.clips[0]);
  tick();
}
init();
window.__fsd = { get data() { return data; }, get scene3() { return scene3; }, get calib() { return calib; }, video, scene, camera, controls, lib };
