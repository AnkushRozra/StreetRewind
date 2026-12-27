// Turns raw per-camera detections (pixel boxes + track ids) into smoothed
// vehicle-frame objects, using the current camera calibration.
import { CameraModel } from './camera_model.js';

// how far behind the visible ground-contact point the object's centre lies (m)
const CENTER_PUSH = { vehicle: 1.0, big: 1.6, person: 0.2, bike: 0.4, animal: 0.5 };

export function classGroup(name) {
  if (name === 'car') return 'vehicle';
  if (name === 'bus' || name === 'truck') return 'big';
  if (name === 'person') return 'person';
  if (name === 'bicycle' || name === 'motorcycle') return 'bike';
  return 'animal';
}

export function buildScene(data, calib, opts = {}) {
  const maxDist = opts.maxDist ?? 45;
  const camNames = data.cameras;
  const models = camNames.map(n => new CameraModel(calib.cameras[n]));
  const nF = data.frames.length;

  // 1. project every detection, group by track
  const tracks = new Map();
  for (let fi = 0; fi < nF; fi++) {
    const fr = data.frames[fi];
    for (const d of fr.d) {
      const [ci, tid, cls, conf, x1, y1, x2, y2] = d;
      const model = models[ci];
      const g = model.pixelToGround((x1 + x2) / 2, y2, maxDist);
      if (!g) continue;
      const clsName = data.classes[cls];
      const grp = classGroup(clsName);
      // push from visible contact point toward object centre, along the horizontal ray
      const hx = g[2][0], hy = g[2][1], hn = Math.hypot(hx, hy) || 1;
      const push = CENTER_PUSH[grp];
      const x = g[0] + (hx / hn) * push, y = g[1] + (hy / hn) * push;
      const key = ci + ':' + tid;
      let tr = tracks.get(key);
      if (!tr) { tr = { key, cam: ci, cls: clsName, grp, pts: [] }; tracks.set(key, tr); }
      tr.pts.push({ fi, x, y, conf, px: (hx / hn) * push, py: (hy / hn) * push, box: [x1, y1, x2, y2] });
    }
  }

  // 2. smooth each track (centred moving average over contiguous samples) + heading
  const W = opts.smooth ?? 3; // half-window
  const frames = Array.from({ length: nF }, () => []);
  for (const tr of tracks.values()) {
    const p = tr.pts;
    if (p.length < (opts.minTrackLen ?? 3)) continue;
    for (let i = 0; i < p.length; i++) {
      let sx = 0, sy = 0, n = 0;
      for (let j = Math.max(0, i - W); j <= Math.min(p.length - 1, i + W); j++) {
        if (Math.abs(p[j].fi - p[i].fi) > W * 2) continue;
        sx += p[j].x; sy += p[j].y; n++;
      }
      p[i].sx = sx / n; p[i].sy = sy / n;
    }
    for (let i = 0; i < p.length; i++) {
      const a = p[Math.max(0, i - 4)], b = p[Math.min(p.length - 1, i + 4)];
      const dt = (data.frames[b.fi].t - data.frames[a.fi].t) || 1;
      const ego = (data.frames[p[i].fi].s ?? 0) / 3.6;
      const gx = (b.sx - a.sx) / dt + ego, gy = (b.sy - a.sy) / dt;
      const gs = Math.hypot(gx, gy);
      let heading = 0;
      if (tr.grp !== 'person' && gs > 2.5) heading = Math.atan2(gy, gx);
      frames[p[i].fi].push({ key: tr.key, cam: tr.cam, cls: tr.cls, grp: tr.grp,
        x: p[i].sx, y: p[i].sy, heading, conf: p[i].conf, moving: gs > 2.5,
        gx: p[i].sx - p[i].px, gy: p[i].sy - p[i].py, box: p[i].box });
    }
  }

  // 3. de-duplicate objects seen by two cameras at once
  for (let fi = 0; fi < nF; fi++) {
    const objs = frames[fi].sort((a, b) => b.conf - a.conf);
    const keep = [];
    for (const o of objs) {
      const r = o.grp === 'person' ? 0.8 : 2.5;
      if (keep.some(k => k.cam !== o.cam && k.grp === o.grp && Math.hypot(k.x - o.x, k.y - o.y) < r)) continue;
      keep.push(o);
    }
    frames[fi] = keep;
  }

  // 4. ego odometry (metres travelled) for road-marking scroll
  const odo = new Float64Array(nF);
  for (let i = 1; i < nF; i++) {
    const dt = data.frames[i].t - data.frames[i - 1].t;
    odo[i] = odo[i - 1] + ((data.frames[i].s ?? 0) / 3.6) * dt;
  }
  return { frames, odo };
}
