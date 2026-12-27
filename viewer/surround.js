// "Advanced" view: projects the four live fisheye feeds onto 3D geometry on the GPU.
//  - SurroundBowl: flat ground near the car, walls curving up further out.
//  - VideoCutout: an upright card at a detected object's position showing only that
//    object's pixels (its detection box) from the camera that saw it, so cars and
//    people stand up instead of being smeared across the road.
// Uses the same equidistant fisheye model + mounting as camera_model.js.
import * as THREE from 'three';
import { CameraModel } from './camera_model.js';

const CAMS = ['front', 'rear', 'left', 'right'];

const vert = /* glsl */`
  varying vec3 vPos;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);   // world == vehicle frame
    vPos = wp.xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
  }`;

const common = /* glsl */`
  uniform sampler2D vid;
  uniform vec2 frameSize;
  uniform vec2 texSize;
  uniform mat3 R[4];
  uniform vec3 P[4];
  uniform vec4 K[4];      // f, fy, cx, cy
  uniform vec4 T[4];      // tile x, y, w, h
  uniform vec4 M[4];      // valid-image ellipse cx, cy, rx, ry (tile px)
  uniform float maxTh[4];
  uniform float bodyV[4]; // rows below this show our own bodywork
  uniform float sharpen;
  varying vec3 vPos;

  // world point -> tile pixel for camera i; returns theta in z
  vec3 project(int i, vec3 p) {
    vec3 c = R[i] * (p - P[i]);
    float th = acos(clamp(c.z / length(c), -1.0, 1.0));
    float phi = atan(c.y, c.x);
    return vec3(K[i].z + K[i].x * th * cos(phi), K[i].w + K[i].y * th * sin(phi), th);
  }

  // Catmull-Rom bicubic sample (9 bilinear taps): smoother than bilinear when the
  // 640x340 camera image is magnified, without amplifying compression blocks
  vec3 bicubic(vec2 f) {
    vec2 ts = texSize;
    vec2 samplePos = f * ts;
    vec2 tc1 = floor(samplePos - 0.5) + 0.5;
    vec2 d = samplePos - tc1;
    vec2 w0 = d * (-0.5 + d * (1.0 - 0.5 * d));
    vec2 w1 = 1.0 + d * d * (-2.5 + 1.5 * d);
    vec2 w2 = d * (0.5 + d * (2.0 - 1.5 * d));
    vec2 w3 = d * d * (-0.5 + 0.5 * d);
    vec2 w12 = w1 + w2;
    vec2 o12 = w2 / w12;
    vec2 t0 = (tc1 - 1.0) / ts, t3 = (tc1 + 2.0) / ts, t12 = (tc1 + o12) / ts;
    vec3 r = vec3(0.0);
    r += texture2D(vid, vec2(t0.x, t0.y)).rgb * w0.x * w0.y;
    r += texture2D(vid, vec2(t12.x, t0.y)).rgb * w12.x * w0.y;
    r += texture2D(vid, vec2(t3.x, t0.y)).rgb * w3.x * w0.y;
    r += texture2D(vid, vec2(t0.x, t12.y)).rgb * w0.x * w12.y;
    r += texture2D(vid, vec2(t12.x, t12.y)).rgb * w12.x * w12.y;
    r += texture2D(vid, vec2(t3.x, t12.y)).rgb * w3.x * w12.y;
    r += texture2D(vid, vec2(t0.x, t3.y)).rgb * w0.x * w3.y;
    r += texture2D(vid, vec2(t12.x, t3.y)).rgb * w12.x * w3.y;
    r += texture2D(vid, vec2(t3.x, t3.y)).rgb * w3.x * w3.y;
    return clamp(r, 0.0, 1.0);
  }

  vec3 tap(int i, vec2 uv) {
    vec2 lo = T[i].xy + 1.5, hi = T[i].xy + T[i].zw - 1.5;     // never bleed into the next tile
    vec2 f = clamp(T[i].xy + uv, lo, hi) / frameSize;
    f.y = 1.0 - f.y;
    vec3 c = bicubic(f);
    if (sharpen > 0.0) {
      vec2 px = 1.0 / texSize;
      vec3 b = texture2D(vid, f + vec2(px.x, 0.0)).rgb + texture2D(vid, f - vec2(px.x, 0.0)).rgb
             + texture2D(vid, f + vec2(0.0, px.y)).rgb + texture2D(vid, f - vec2(0.0, px.y)).rgb;
      c = clamp(c + sharpen * (c - 0.25 * b), 0.0, 1.0);
    }
    return c;
  }`;

const bowlFrag = /* glsl */`
  ${common}
  uniform float sharp;
  uniform vec2 carHalf;

  void main() {
    vec3 acc = vec3(0.0);
    float wsum = 0.0;
    for (int i = 0; i < 4; i++) {
      vec3 pr = project(i, vPos);
      vec2 uv = pr.xy;
      float th = pr.z;
      if (th > maxTh[i]) continue;
      if (uv.x < 1.0 || uv.y < 1.0 || uv.x > T[i].z - 2.0 || uv.y > T[i].w - 2.0) continue;
      if (uv.y > bodyV[i]) continue;
      if (uv.x < 64.0 && uv.y < 40.0) continue;                 // "Front"/"Rear" label
      vec2 e = (uv - M[i].xy) / M[i].zw;
      float em = dot(e, e);
      if (em > 1.0) continue;
      float w = smoothstep(maxTh[i], maxTh[i] * 0.45, th)
              * smoothstep(1.0, 0.8, em)
              * smoothstep(bodyV[i], bodyV[i] - 20.0, uv.y);
      w = pow(w, sharp);                                         // high power = narrow seams, no ghosting
      acc += tap(i, uv) * w;
      wsum += w;
    }
    vec3 fallback = vec3(0.24, 0.26, 0.29);                     // blind band: plain asphalt tone
    vec3 col = mix(fallback, acc / max(wsum, 1e-6), smoothstep(0.0, 0.02, wsum));
    vec2 q = abs(vPos.xy) - carHalf;                            // shadow under the car
    float under = 1.0 - smoothstep(0.0, 0.6, max(q.x, q.y));
    col *= 1.0 - 0.75 * under;
    gl_FragColor = vec4(col, 1.0);   // video pixels are already display-ready sRGB: no conversion
  }`;

const cutFrag = /* glsl */`
  ${common}
  uniform int cam;
  uniform vec4 box;        // detection box in tile px: x1, y1, x2, y2

  void main() {
    vec3 pr = project(cam, vPos);
    vec2 uv = pr.xy;
    if (vPos.z < 0.0 || uv.x < box.x || uv.y < box.y || uv.x > box.z || uv.y > box.w) discard;
    gl_FragColor = vec4(tap(cam, uv), 1.0);
  }`;

function bowlGeometry({ flat = 10, rmax = 40, height = 34, xStretch = 1.3, rings = 110, segs = 192 } = {}) {
  const pos = [], idx = [];
  for (let i = 0; i <= rings; i++) {
    const r = rmax * Math.pow(i / rings, 1.4);
    const z = r > flat ? height * Math.pow((r - flat) / (rmax - flat), 2) : 0;
    for (let j = 0; j <= segs; j++) {
      const a = (j / segs) * Math.PI * 2;
      pos.push(r * xStretch * Math.cos(a), r * Math.sin(a), z);
    }
  }
  const row = segs + 1;
  for (let i = 0; i < rings; i++) for (let j = 0; j < segs; j++) {
    const a = i * row + j, b = a + row;
    idx.push(a, b, a + 1, b, b + 1, a + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  return g;
}

// card in its local frame: X across, Z up; placed so it faces the source camera
const CARD = new THREE.PlaneGeometry(9, 5).rotateX(Math.PI / 2).translate(0, 0, 2.5);

export class SurroundBowl {
  constructor(video) {
    this.texture = new THREE.VideoTexture(video);
    this.texture.colorSpace = THREE.NoColorSpace;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.generateMipmaps = false;
    const arr = (fn) => Array.from({ length: 4 }, fn);
    this.shared = {
      vid: { value: this.texture },
      frameSize: { value: new THREE.Vector2(1280, 720) },
      texSize: { value: new THREE.Vector2(1280, 720) },
      R: { value: arr(() => new THREE.Matrix3()) },
      P: { value: arr(() => new THREE.Vector3()) },
      K: { value: arr(() => new THREE.Vector4()) },
      T: { value: arr(() => new THREE.Vector4()) },
      M: { value: arr(() => new THREE.Vector4()) },
      maxTh: { value: [1.5, 1.5, 1.5, 1.5] },
      bodyV: { value: [999, 999, 999, 999] },
      sharpen: { value: 0.0 },     // >0 re-enables unsharp mask (amplifies compression blocks)
    };
    this.uniforms = { ...this.shared, sharp: { value: 8 }, carHalf: { value: new THREE.Vector2(2.2, 0.91) } };
    this.material = new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: vert, fragmentShader: bowlFrag, side: THREE.DoubleSide,
    });
    this.mesh = new THREE.Mesh(bowlGeometry(), this.material);
    this.mesh.frustumCulled = false;
    this.calib = null;
  }

  setFrameSize(w, h) { this.shared.frameSize.value.set(w, h); }
  setTextureSize(w, h) { this.shared.texSize.value.set(w, h); }

  updateCalib(calib) {
    this.calib = calib;
    const u = this.shared;
    CAMS.forEach((name, i) => {
      const cam = calib.cameras[name];
      const m = new CameraModel(cam);
      u.R.value[i].set(...m.vehicleToCamera());
      u.P.value[i].set(...cam.pos);
      u.K.value[i].set(cam.f, cam.f * cam.aspect, cam.cx, cam.cy);
      u.T.value[i].set(...cam.tile);
      const mk = cam.mask ?? [cam.cx, cam.cy, 400, 400];
      u.M.value[i].set(...mk);
      u.maxTh.value[i] = (cam.maxDeg ?? 95) * Math.PI / 180;
      u.bodyV.value[i] = cam.bodyV ?? 999;
    });
    this.uniforms.carHalf.value.set(calib.car.length / 2, calib.car.width / 2);
  }

  makeCutout() {
    const mat = new THREE.ShaderMaterial({
      uniforms: { ...this.shared, cam: { value: 0 }, box: { value: new THREE.Vector4() } },
      vertexShader: vert, fragmentShader: cutFrag, side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(CARD, mat);
    mesh.frustumCulled = false;
    return mesh;
  }

  // place a cutout at ground contact point (gx, gy) for a detection in camera `ci`
  placeCutout(mesh, ci, gx, gy, box) {
    const pos = this.calib.cameras[CAMS[ci]].pos;
    mesh.position.set(gx, gy, 0);
    mesh.rotation.set(0, 0, Math.atan2(gy - pos[1], gx - pos[0]) + Math.PI / 2); // card normal points at camera
    mesh.material.uniforms.cam.value = ci;
    mesh.material.uniforms.box.value.set(box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 3);
  }
}
