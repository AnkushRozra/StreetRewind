// Equidistant fisheye camera model + mounting, in the vehicle frame
// (X forward, Y left, Z up; metres). Camera frame: x right, y down, z forward.

const D2R = Math.PI / 180;

function prep(cam) {
  const r = cam.roll * D2R, p = cam.pitch * D2R, y = cam.yaw * D2R;
  return {
    ...cam,
    cr: Math.cos(r), sr: Math.sin(r),
    cp: Math.cos(p), sp: Math.sin(p),
    cy_: Math.cos(y), sy_: Math.sin(y),
    fy: cam.f * cam.aspect,
    maxTh: (cam.maxDeg ?? 95) * D2R,
  };
}

export class CameraModel {
  constructor(cam) { this.set(cam); }
  set(cam) { this.c = prep(cam); }

  // tile pixel -> unit ray in vehicle frame
  pixelToRay(u, v) {
    const c = this.c;
    const dx = (u - c.cx) / c.f, dy = (v - c.cy) / c.fy;
    const th = Math.hypot(dx, dy);
    const phi = Math.atan2(dy, dx);
    const s = Math.sin(th);
    let x = s * Math.cos(phi), y = s * Math.sin(phi);
    const z = Math.cos(th);
    // roll
    const x2 = x * c.cr - y * c.sr, y2 = x * c.sr + y * c.cr;
    // pitch (down) -> level camera frame
    const lx = x2, ly = y2 * c.cp + z * c.sp, lz = -y2 * c.sp + z * c.cp;
    // yaw -> vehicle frame
    return [lz * c.cy_ + lx * c.sy_, lz * c.sy_ - lx * c.cy_, -ly];
  }

  // tile pixel -> ground point (Z=0) or null
  pixelToGround(u, v, maxDist = 60) {
    const d = this.pixelToRay(u, v);
    if (d[2] > -0.01) return null; // at/above horizon
    const t = -this.c.pos[2] / d[2];
    const X = this.c.pos[0] + t * d[0], Y = this.c.pos[1] + t * d[1];
    if (Math.hypot(X - this.c.pos[0], Y - this.c.pos[1]) > maxDist) return null;
    return [X, Y, d];
  }

  // 3x3 rotation vehicle -> camera (row-major), consistent with worldToPixel
  vehicleToCamera() {
    const c = this.c;
    const rot = (dX, dY, dZ) => {
      const lz = dX * c.cy_ + dY * c.sy_, lx = dX * c.sy_ - dY * c.cy_, ly = -dZ;
      const y2 = ly * c.cp - lz * c.sp, z = ly * c.sp + lz * c.cp;
      return [lx * c.cr + y2 * c.sr, -lx * c.sr + y2 * c.cr, z];
    };
    const a = rot(1, 0, 0), b = rot(0, 1, 0), d = rot(0, 0, 1); // columns
    return [a[0], b[0], d[0], a[1], b[1], d[1], a[2], b[2], d[2]];
  }

  // vehicle-frame point -> tile pixel or null (outside lens FOV)
  worldToPixel(X, Y, Z) {
    const c = this.c;
    const dX = X - c.pos[0], dY = Y - c.pos[1], dZ = Z - c.pos[2];
    const lz = dX * c.cy_ + dY * c.sy_;
    const lx = dX * c.sy_ - dY * c.cy_;
    const ly = -dZ;
    const y2 = ly * c.cp - lz * c.sp;
    const z = ly * c.sp + lz * c.cp;
    const x2 = lx;
    const x = x2 * c.cr + y2 * c.sr, y = -x2 * c.sr + y2 * c.cr;
    const n = Math.hypot(x, y, z);
    if (n < 1e-6) return null;
    const th = Math.acos(Math.max(-1, Math.min(1, z / n)));
    if (th > c.maxTh) return null;
    const phi = Math.atan2(y, x);
    return [c.cx + c.f * th * Math.cos(phi), c.cy + c.fy * th * Math.sin(phi)];
  }
}
