// Model library for the Intermediate view: one 3D model per object type, tinted
// with the detected colour. Uses glTF models listed in models/manifest.json when
// present (e.g. Kenney Car Kit, CC0), otherwise detailed code-built models.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

// real-world size (length, width, height) in metres
export const DIMS = {
  sedan: [4.5, 1.75, 1.45], hatchback: [3.9, 1.7, 1.5], suv: [4.6, 1.85, 1.75], pickup: [5.2, 1.85, 1.8],
  van: [4.8, 1.9, 2.0], truck: [7.5, 2.4, 3.2], bus: [11, 2.5, 3.2], rickshaw: [2.7, 1.3, 1.75],
  tractor: [3.6, 1.9, 2.5], motorcycle: [2.0, 0.7, 1.6], scooter: [1.8, 0.7, 1.6], bicycle: [1.8, 0.6, 1.7],
  person: [0.5, 0.5, 1.7], cow: [2.0, 0.7, 1.5], dog: [0.9, 0.3, 0.6], goat: [1.0, 0.35, 0.8],
};
export const PAINT = {
  white: '#f2f3f5', silver: '#c3c8ce', grey: '#7d838b', black: '#2b2e33', red: '#b3242b', blue: '#2f5aa8',
  brown: '#7a5638', beige: '#d6c7a3', yellow: '#e8c22e', green: '#2f7a45', orange: '#e07a26',
};

const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.15, ...o });
const GLASS = std('#1d2630', { roughness: 0.1, metalness: 0.5 });
const TYRE = std('#1c1e21', { roughness: 0.9, metalness: 0 });
const RIM = std('#9aa0a8', { roughness: 0.3, metalness: 0.8 });
const LIGHT_F = new THREE.MeshStandardMaterial({ color: '#fffbe8', emissive: '#fff4cc', emissiveIntensity: 0.6 });
const LIGHT_R = new THREE.MeshStandardMaterial({ color: '#c41d1d', emissive: '#a00', emissiveIntensity: 0.6 });
const SKIN = std('#c48a64', { roughness: 0.8, metalness: 0 });

function rbox(l, w, h, r, mat, x = 0, y = 0, z = 0) {
  const m = new THREE.Mesh(new RoundedBoxGeometry(l, w, h, 3, Math.min(r, l / 2, w / 2, h / 2) * 0.99), mat);
  m.position.set(x, y, z);
  return m;
}
function wheels(g, L, W, r = 0.32, axles = [0.33, -0.33]) {
  const tg = new THREE.CylinderGeometry(r, r, 0.22, 24), rg = new THREE.CylinderGeometry(r * 0.6, r * 0.6, 0.23, 16);
  for (const ax of axles) for (const s of [1, -1]) {
    const t = new THREE.Mesh(tg, TYRE), rim = new THREE.Mesh(rg, RIM);
    t.position.set(L * ax, s * (W / 2 - 0.12), r);
    rim.position.copy(t.position);
    g.add(t, rim);
  }
}
function lights(g, L, W, z, front = true, rear = true) {
  if (front) for (const s of [1, -1]) g.add(rbox(0.06, 0.32, 0.12, 0.03, LIGHT_F, L / 2 - 0.01, s * (W / 2 - 0.28), z));
  if (rear) for (const s of [1, -1]) g.add(rbox(0.06, 0.32, 0.12, 0.03, LIGHT_R, -L / 2 + 0.01, s * (W / 2 - 0.28), z));
}

// ---------------------------------------------------------------- code-built models (+X = forward)
function car(type, paint) {
  const [L, W, H] = DIMS[type];
  const g = new THREE.Group(), body = std(paint);
  const clear = 0.18, bodyH = H * (type === 'suv' ? 0.52 : 0.47);
  g.add(rbox(L, W, bodyH, 0.25, body, 0, 0, clear + bodyH / 2));
  // greenhouse: sedan = cabin centred with boot, hatchback = cabin to the rear, suv = long tall cabin
  const cab = { sedan: [0.48, -0.06], hatchback: [0.55, -0.12], suv: [0.66, -0.08] }[type] ?? [0.5, -0.05];
  const cabL = L * cab[0], cabH = H - clear - bodyH;
  g.add(rbox(cabL, W * 0.84, cabH, 0.22, GLASS, L * cab[1], 0, clear + bodyH + cabH / 2 - 0.02));
  g.add(rbox(cabL * 0.82, W * 0.86, 0.06, 0.03, body, L * cab[1], 0, H - 0.02));               // roof
  for (const s of [1, -1]) g.add(rbox(0.12, 0.05, cabH * 0.9, 0.02, body, L * cab[1] + cabL * 0.25, s * W * 0.43, clear + bodyH + cabH / 2)); // B-pillars
  wheels(g, L, W, type === 'suv' ? 0.36 : 0.32, [0.31, -0.31]);
  lights(g, L, W, clear + bodyH * 0.7);
  return g;
}

function pickup(paint) {
  const [L, W, H] = DIMS.pickup, g = new THREE.Group(), body = std(paint);
  g.add(rbox(L, W, 0.85, 0.2, body, 0, 0, 0.3 + 0.42));
  g.add(rbox(L * 0.36, W * 0.9, 0.7, 0.18, GLASS, L * 0.12, 0, 1.45));
  g.add(rbox(L * 0.4, W, 0.08, 0.02, std('#2b2e33'), -L * 0.27, 0, 1.17));                      // bed liner
  wheels(g, L, W, 0.38, [0.32, -0.3]);
  lights(g, L, W, 0.9);
  return g;
}

function van(paint) {
  const [L, W, H] = DIMS.van, g = new THREE.Group(), body = std(paint);
  g.add(rbox(L, W, H - 0.25, 0.3, body, 0, 0, 0.25 + (H - 0.25) / 2));
  g.add(rbox(0.5, W * 0.9, 0.55, 0.1, GLASS, L / 2 - 0.45, 0, H * 0.7));
  for (const s of [1, -1]) g.add(rbox(L * 0.6, 0.04, 0.45, 0.05, GLASS, -0.1, s * W / 2, H * 0.72));
  wheels(g, L, W, 0.34, [0.33, -0.33]);
  lights(g, L, W, 0.9);
  return g;
}

function truck(paint) {
  const [L, W, H] = DIMS.truck, g = new THREE.Group();
  g.add(rbox(2.0, W, 2.5, 0.25, std(paint), L / 2 - 1.0, 0, 0.5 + 1.25));
  g.add(rbox(0.1, W * 0.85, 0.9, 0.05, GLASS, L / 2 + 0.0, 0, 2.3));
  g.add(rbox(L - 2.2, W + 0.05, 2.7, 0.12, std('#d7dade'), -1.1, 0, 0.7 + 1.35));
  wheels(g, L, W, 0.5, [0.36, -0.2, -0.36]);
  lights(g, L, W, 0.9);
  return g;
}

function bus(paint) {
  const [L, W, H] = DIMS.bus, g = new THREE.Group(), body = std(paint);
  g.add(rbox(L, W, H - 0.35, 0.35, body, 0, 0, 0.35 + (H - 0.35) / 2));
  for (const s of [1, -1]) g.add(rbox(L * 0.86, 0.04, 0.9, 0.05, GLASS, -0.2, s * W / 2, H * 0.68));
  g.add(rbox(0.06, W * 0.9, 1.3, 0.05, GLASS, L / 2, 0, H * 0.62));
  wheels(g, L, W, 0.5, [0.36, -0.3]);
  lights(g, L, W, 0.9);
  return g;
}

function rickshaw(paint) {
  const [L, W, H] = DIMS.rickshaw, g = new THREE.Group();
  const shell = std(paint === PAINT.white || paint === PAINT.silver ? '#1f6b3a' : paint);
  g.add(rbox(L, W, 0.55, 0.15, shell, 0, 0, 0.55));
  g.add(rbox(L * 0.9, W * 1.02, 0.8, 0.25, std('#1f1f1f', { roughness: 0.9 }), -0.05, 0, 1.3));   // canvas hood
  g.add(rbox(0.06, W * 0.8, 0.55, 0.03, GLASS, L / 2 - 0.25, 0, 1.15));
  g.add(rbox(L * 0.9, W * 1.06, 0.06, 0.03, std('#e8c22e'), -0.05, 0, H - 0.02));                // yellow roof
  const tg = new THREE.CylinderGeometry(0.24, 0.24, 0.16, 20);
  for (const [x, y] of [[L * 0.4, 0], [-L * 0.32, W / 2 - 0.08], [-L * 0.32, -W / 2 + 0.08]]) {
    const t = new THREE.Mesh(tg, TYRE); t.position.set(x, y, 0.24); g.add(t);
  }
  return g;
}

function rider(g, x, z, color = '#3a5f8f') {
  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.2, 0.45, 4, 10), std(color, { roughness: 0.8, metalness: 0 }));
  torso.position.set(x, 0, z); torso.rotation.set(Math.PI / 2, 0.25, 0);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 12), std('#222', { roughness: 0.4 }));   // helmet
  head.position.set(x + 0.08, 0, z + 0.45);
  g.add(torso, head);
}

function twoWheeler(type, paint) {
  const [L] = DIMS[type], g = new THREE.Group();
  const r = type === 'bicycle' ? 0.34 : 0.3;
  const tg = new THREE.TorusGeometry(r, type === 'bicycle' ? 0.03 : 0.08, 8, 24);
  for (const x of [L / 2 - r, -L / 2 + r]) {
    const t = new THREE.Mesh(tg, TYRE); t.rotation.x = Math.PI / 2; t.position.set(x, 0, r); g.add(t);
  }
  if (type === 'bicycle') {
    const bar = std('#3d6fb5');
    g.add(rbox(L * 0.6, 0.05, 0.05, 0.02, bar, 0, 0, 0.6));
    g.add(rbox(0.05, 0.05, 0.55, 0.02, bar, -0.15, 0, 0.55));
  } else {
    g.add(rbox(L * 0.62, 0.32, 0.38, 0.12, std(paint), -0.05, 0, 0.62));
    g.add(rbox(0.35, 0.25, 0.12, 0.05, std('#111'), -0.2, 0, 0.86));                               // seat
    g.add(rbox(0.08, 0.6, 0.06, 0.03, std('#333'), L / 2 - 0.4, 0, 1.0));                          // handlebar
  }
  rider(g, -0.15, 1.2, '#4a5a6a');
  return g;
}

function person() {
  const g = new THREE.Group();
  const shirt = std(['#3a5f8f', '#8f3a3a', '#3a8f5a', '#d9d9d9', '#6b4a8f'][Math.floor(Math.random() * 5)], { roughness: 0.85, metalness: 0 });
  const legs = std('#2c3440', { roughness: 0.9, metalness: 0 });
  for (const s of [1, -1]) { const l = new THREE.Mesh(new THREE.CapsuleGeometry(0.08, 0.7, 4, 8), legs); l.rotation.x = Math.PI / 2; l.position.set(0, s * 0.1, 0.45); g.add(l); }
  const t = new THREE.Mesh(new THREE.CapsuleGeometry(0.18, 0.45, 4, 10), shirt); t.rotation.x = Math.PI / 2; t.position.z = 1.15;
  const h = new THREE.Mesh(new THREE.SphereGeometry(0.12, 16, 12), SKIN); h.position.z = 1.58;
  g.add(t, h);
  return g;
}

function animal(type) {
  const [L, W, H] = DIMS[type], g = new THREE.Group(), m = std(type === 'cow' ? '#e9e4da' : '#8a6a4a', { roughness: 0.9, metalness: 0 });
  g.add(rbox(L * 0.7, W, H * 0.4, 0.15, m, 0, 0, H * 0.65));
  g.add(rbox(L * 0.25, W * 0.6, H * 0.3, 0.08, m, L * 0.42, 0, H * 0.8));
  for (const x of [L * 0.25, -L * 0.25]) for (const y of [W * 0.3, -W * 0.3]) {
    const l = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, H * 0.45), m); l.rotation.x = Math.PI / 2; l.position.set(x, y, H * 0.22); g.add(l);
  }
  return g;
}

function builtin(type, paint) {
  switch (type) {
    case 'sedan': case 'hatchback': case 'suv': return car(type, paint);
    case 'pickup': return pickup(paint);
    case 'van': return van(paint);
    case 'truck': return truck(paint);
    case 'tractor': return truck('#c0392b');
    case 'bus': return bus(paint === PAINT.white || paint === PAINT.silver ? '#d9822b' : paint);
    case 'rickshaw': return rickshaw(paint);
    case 'motorcycle': case 'scooter': case 'bicycle': return twoWheeler(type, paint);
    case 'person': return person();
    default: return animal(DIMS[type] ? type : 'dog');
  }
}

// ---------------------------------------------------------------- library (glTF if available)
// Kenney models share one palette texture, so "painting" a car means recolouring
// its body's palette cell in a copy of the texture (shading preserved).
function dominantBodyColour(scene, img) {
  const cv = document.createElement('canvas');
  cv.width = img.width; cv.height = img.height;
  const ctx = cv.getContext('2d');
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, cv.width, cv.height).data;
  const votes = new Map();
  scene.traverse(o => {
    if (!o.isMesh || !/body/i.test(o.name + (o.parent?.name ?? ''))) return;
    const uv = o.geometry.attributes.uv;
    const idx = o.geometry.index;
    if (!uv) return;
    // area-weighted vote over triangles (sample at the triangle's UV centroid)
    const n = idx ? idx.count : uv.count;
    const pos = o.geometry.attributes.position;
    const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
    for (let t = 0; t < n; t += 3) {
      const i0 = idx ? idx.getX(t) : t, i1 = idx ? idx.getX(t + 1) : t + 1, i2 = idx ? idx.getX(t + 2) : t + 2;
      a.fromBufferAttribute(pos, i0); b.fromBufferAttribute(pos, i1); c.fromBufferAttribute(pos, i2);
      const area = b.sub(a).cross(c.sub(a)).length();
      const u = (uv.getX(i0) + uv.getX(i1) + uv.getX(i2)) / 3, v = (uv.getY(i0) + uv.getY(i1) + uv.getY(i2)) / 3;
      const x = Math.min(cv.width - 1, Math.max(0, Math.floor(u * cv.width)));
      const y = Math.min(cv.height - 1, Math.max(0, Math.floor(v * cv.height)));
      const k = (y * cv.width + x) * 4;
      const key = (px[k] << 16) | (px[k + 1] << 8) | px[k + 2];
      votes.set(key, (votes.get(key) ?? 0) + area);
    }
  });
  // paint = the most-used *saturated* colour (skips grey trim, glass, tyres)
  let best = 0, bw = -1;
  const hsl = {};
  for (const [k, w] of votes) {
    new THREE.Color(((k >> 16) & 255) / 255, ((k >> 8) & 255) / 255, (k & 255) / 255).getHSL(hsl);
    if (hsl.s > 0.3 && hsl.l > 0.2 && hsl.l < 0.85 && w > bw) { bw = w; best = k; }
  }
  const rgb = [(best >> 16) & 255, (best >> 8) & 255, best & 255];
  new THREE.Color(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255).getHSL(hsl);
  return { rgb, hue: hsl.h, px, w: cv.width, h: cv.height };
}

export class ModelLibrary {
  constructor() { this.gltf = {}; this.manifest = null; this.texCache = new Map(); }

  async load(base = 'models/') {
    try {
      const r = await fetch(base + 'manifest.json');
      if (!r.ok) return this;
      this.manifest = await r.json();
    } catch { return this; }
    const loader = new GLTFLoader();
    await Promise.all(Object.entries(this.manifest.types).map(async ([type, spec]) => {
      try {
        const g = await loader.loadAsync(base + spec.file);
        let tex = null;
        g.scene.traverse(o => { if (o.isMesh && o.material.map) tex = o.material.map; });
        const body = tex ? dominantBodyColour(g.scene, tex.image) : null;
        this.gltf[type] = { scene: g.scene, spec, tex, body };
      } catch (e) { console.warn('model failed', type, e); }
    }));
    return this;
  }

  get source() { return Object.keys(this.gltf).length ? `Kenney glTF (${Object.keys(this.gltf).join(', ')}) + built-in` : 'built-in'; }

  paintedTexture(entry, paint) {
    const { body, tex } = entry;
    const key = body.rgb.join(',') + '|' + paint;
    if (this.texCache.has(key)) return this.texCache.get(key);
    const target = new THREE.Color(paint);
    const [br, bg, bb] = body.rgb;
    const bl = 0.299 * br + 0.587 * bg + 0.114 * bb || 1;
    const out = new Uint8ClampedArray(body.px);
    const c = new THREE.Color(), hsl = {};
    for (let k = 0; k < out.length; k += 4) {
      c.setRGB(out[k] / 255, out[k + 1] / 255, out[k + 2] / 255).getHSL(hsl);
      let dh = Math.abs(hsl.h - body.hue); dh = Math.min(dh, 1 - dh);
      if (hsl.s < 0.25 || dh > 0.04) continue;                  // only the paint's palette cells (all shades)
      const shade = (0.299 * out[k] + 0.587 * out[k + 1] + 0.114 * out[k + 2]) / bl;
      out[k] = target.r * 255 * shade; out[k + 1] = target.g * 255 * shade; out[k + 2] = target.b * 255 * shade;
    }
    const cv = document.createElement('canvas');
    cv.width = body.w; cv.height = body.h;
    cv.getContext('2d').putImageData(new ImageData(out, body.w, body.h), 0, 0);
    const t = new THREE.CanvasTexture(cv);
    t.flipY = tex.flipY; t.colorSpace = tex.colorSpace;
    t.magFilter = tex.magFilter; t.minFilter = tex.minFilter;
    t.wrapS = tex.wrapS; t.wrapT = tex.wrapT;
    this.texCache.set(key, t);
    return t;
  }

  // returns a fresh Object3D for `type`, +X forward, sitting on Z=0, scaled to real size
  make(type, colorName) {
    const paint = PAINT[colorName] ?? PAINT.silver;
    const entry = this.gltf[type];
    let obj;
    if (entry) {
      const src = entry.scene.clone(true);
      const map = entry.body && !entry.spec.keepColor ? this.paintedTexture(entry, paint) : null;
      src.traverse(o => {
        if (!o.isMesh) return;
        o.material = o.material.clone();
        if (map) o.material.map = map;
        o.material.roughness = 0.45;
        o.material.metalness = 0.1;
      });
      // glTF is Y-up: rotate to Z-up, turn the model's front to +X, then stretch each axis to real size
      src.rotation.x = Math.PI / 2;
      const w = new THREE.Group(); w.add(src);
      w.rotation.z = (entry.spec.yaw ?? 0) * Math.PI / 180;
      const holder = new THREE.Group(); holder.add(w);
      const size = new THREE.Box3().setFromObject(holder).getSize(new THREE.Vector3());
      const [L, W, H] = DIMS[type];
      holder.scale.set(L / size.x, W / size.y, H / size.z);
      holder.updateMatrixWorld(true);
      const b2 = new THREE.Box3().setFromObject(holder);
      holder.position.set(-(b2.min.x + b2.max.x) / 2, -(b2.min.y + b2.max.y) / 2, -b2.min.z);
      obj = new THREE.Group(); obj.add(holder);
    } else {
      obj = builtin(type, paint);
    }
    obj.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
    return obj;
  }
}
