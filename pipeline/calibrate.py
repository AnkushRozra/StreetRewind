"""Self-calibrate the four fisheye cameras from driving footage (no target needed).

Stage 1 - orientation + lens (pitch, roll, yaw, f, aspect, cx, cy):
    While driving, every static point (trees, buildings, kerbs - not just road)
    must satisfy the epipolar constraint of the car's own motion: forward along
    its heading plus a small yaw per frame pair. This is independent of depth,
    so the abundant roadside texture can be used. Residual = angular distance
    of the tracked ray from its epipolar plane, in pixels.
Stage 2 - mount height:
    With orientation fixed the horizon is right, so true road points (lane
    markings, cracks) are identified and their ground motion must equal the
    distance driven (speed from the overlay OCR) -> metric height per camera.

Usage: python pipeline/calibrate.py [--in viewer/cameras.json] [--out viewer/cameras.json]
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMS = ["front", "rear", "left", "right"]
ROT = ["pitch", "roll", "yaw", "f", "aspect", "cx", "cy"]
D2R = np.pi / 180
REAR_AXLE_X = -1.35
GAP = 4
EVERY = 15


# ---------------------------------------------------------------- camera model (mirrors viewer/camera_model.js)
def model(cam, p=None, h=None):
    v = dict(zip(ROT, p)) if p is not None else {k: cam[k] for k in ROT}
    return dict(pitch=v["pitch"] * D2R, roll=v["roll"] * D2R, yaw=v["yaw"] * D2R, f=v["f"],
                fy=v["f"] * v["aspect"], cx=v["cx"], cy=v["cy"],
                pos=np.array([cam["pos"][0], cam["pos"][1], cam["pos"][2] if h is None else h]))


def pixel_to_ray(c, u, v):
    dx, dy = (u - c["cx"]) / c["f"], (v - c["cy"]) / c["fy"]
    th = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    x, y, z = np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.cos(th)
    cr, sr = np.cos(c["roll"]), np.sin(c["roll"])
    cp, sp = np.cos(c["pitch"]), np.sin(c["pitch"])
    cy_, sy_ = np.cos(c["yaw"]), np.sin(c["yaw"])
    x2, y2 = x * cr - y * sr, x * sr + y * cr
    lx, ly, lz = x2, y2 * cp + z * sp, -y2 * sp + z * cp
    return np.stack([lz * cy_ + lx * sy_, lz * sy_ - lx * cy_, -ly], -1)


def ray_to_ground(c, r):
    Z = np.minimum(r[..., 2], -1e-3)
    t = -c["pos"][2] / Z
    return c["pos"][0] + t * r[..., 0], c["pos"][1] + t * r[..., 1], r[..., 2]


def ground_to_pixel(c, X, Y):
    dX, dY, dZ = X - c["pos"][0], Y - c["pos"][1], -c["pos"][2]
    cy_, sy_ = np.cos(c["yaw"]), np.sin(c["yaw"])
    cp, sp = np.cos(c["pitch"]), np.sin(c["pitch"])
    cr, sr = np.cos(c["roll"]), np.sin(c["roll"])
    lz, lx, ly = dX * cy_ + dY * sy_, dX * sy_ - dY * cy_, -dZ
    y2, z = ly * cp - lz * sp, ly * sp + lz * cp
    x, y = lx * cr + y2 * sr, -lx * sr + y2 * cr
    th = np.arccos(np.clip(z / np.sqrt(x * x + y * y + z * z), -1, 1))
    phi = np.arctan2(y, x)
    return c["cx"] + c["f"] * th * np.cos(phi), c["cy"] + c["fy"] * th * np.sin(phi)


def rotz(a, v):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)


def cam_baseline(pos, d, dpsi):
    """Camera centre displacement (in the t1 car frame) for driving d metres while yawing dpsi."""
    P = np.array([REAR_AXLE_X, 0.0, 0.0])
    rel = np.broadcast_to(pos - P, (len(d), 3))
    moved = rotz(dpsi, rel) + P
    moved[:, 0] += d * np.cos(dpsi / 2)
    moved[:, 1] += d * np.sin(dpsi / 2)
    return moved - pos


def ego_move_ground(X, Y, d, dpsi):
    px = X - REAR_AXLE_X - d * np.cos(dpsi / 2)
    py = Y - d * np.sin(dpsi / 2)
    c, s = np.cos(-dpsi), np.sin(-dpsi)
    return c * px - s * py + REAR_AXLE_X, s * px + c * py


# ---------------------------------------------------------------- data collection
def usable_mask(cam, shape):
    h, w = shape
    vv, uu = np.mgrid[0:h, 0:w]
    mcx, mcy, rx, ry = cam.get("mask", [cam["cx"], cam["cy"], 400, 400])
    m = ((uu - mcx) / rx) ** 2 + ((vv - mcy) / ry) ** 2 < 0.85
    m &= ~((uu < 70) & (vv < 45))
    return m.astype(np.uint8) * 255


def collect(calib, clips, max_pairs):
    sparse, dense = [], []   # rows: cam, pair, u1, v1, u2, v2, d
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    pair_id = 0
    masks = {}
    for clip in clips:
        meta = json.load(open(os.path.join(ROOT, "data", clip + ".json")))
        speed = {f["i"]: f["s"] for f in meta["frames"]}
        boxes = {f["i"]: f["d"] for f in meta["frames"]}
        fps = meta["fps"]
        cap = cv2.VideoCapture(os.path.join(ROOT, meta["video"]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        starts = [i for i in range(0, n - GAP, EVERY)
                  if speed.get(i) and speed.get(i + GAP) and 15 <= speed[i] <= 70]
        if len(starts) > max_pairs:
            starts = [starts[k] for k in np.linspace(0, len(starts) - 1, max_pairs).astype(int)]
        want = {k: None for s in starts for k in (s, s + GAP)}
        i = -1
        while cap.grab():
            i += 1
            if i in want:
                want[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
        cap.release()
        for s in starts:
            g1, g2 = want[s], want[s + GAP]
            if g1 is None or g2 is None:
                continue
            d = (speed[s] + speed[s + GAP]) / 2 / 3.6 * GAP / fps
            for ci, name in enumerate(CAMS):
                cam = calib["cameras"][name]
                x, y, w, h = cam["tile"]
                t1, t2 = np.ascontiguousarray(g1[y:y + h, x:x + w]), np.ascontiguousarray(g2[y:y + h, x:x + w])
                if name not in masks:
                    masks[name] = usable_mask(cam, t1.shape)
                m = masks[name].copy()
                for det in boxes.get(s, []):
                    if det[0] == ci:
                        cv2.rectangle(m, (det[4] - 10, det[5] - 10), (det[6] + 10, det[7] + 10), 0, -1)
                # sparse corners (mostly roadside structure) -> stage 1
                p1 = cv2.goodFeaturesToTrack(t1, 150, 0.01, 12, mask=m, blockSize=7)
                if p1 is not None:
                    p2, st, _ = cv2.calcOpticalFlowPyrLK(t1, t2, p1, None, winSize=(21, 21), maxLevel=4)
                    pb, st2, _ = cv2.calcOpticalFlowPyrLK(t2, t1, p2, None, winSize=(21, 21), maxLevel=4)
                    fb = np.linalg.norm(p1 - pb, axis=2).ravel()
                    flow = np.linalg.norm(p2 - p1, axis=2).ravel()
                    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 0.5) & (flow > 1.0)
                    for a, b in zip(p1[ok].reshape(-1, 2), p2[ok].reshape(-1, 2)):
                        sparse.append([ci, pair_id, a[0], a[1], b[0], b[1], d])
                # dense flow on textured pixels -> stage 2 (road points picked later)
                F = dis.calc(t1, t2, None)
                B = dis.calc(t2, t1, None)
                gm = cv2.GaussianBlur(cv2.magnitude(cv2.Sobel(t1, cv2.CV_32F, 1, 0), cv2.Sobel(t1, cv2.CV_32F, 0, 1)), (0, 0), 3)
                vv, uu = np.mgrid[4:h - 4:8, 4:w - 4:8]
                fx, fy = F[vv, uu, 0], F[vv, uu, 1]
                u2, v2 = uu + fx, vv + fy
                inb = (u2 >= 0) & (u2 < w - 1) & (v2 >= 0) & (v2 < h - 1)
                bx = B[np.clip(v2, 0, h - 1).astype(int), np.clip(u2, 0, w - 1).astype(int)]
                fbe = np.hypot(fx + bx[..., 0], fy + bx[..., 1])
                ok = inb & (fbe < 0.6) & (gm[vv, uu] > 12) & (np.hypot(fx, fy) > 1.0) & (m[vv, uu] > 0)
                for a1, b1, a2, b2 in zip(uu[ok], vv[ok], u2[ok], v2[ok]):
                    dense.append([ci, pair_id, a1, b1, a2, b2, d])
            pair_id += 1
        print(f"  {clip}: {len(starts)} pairs | {len(sparse)} sparse, {len(dense)} dense tracks", flush=True)
    return np.array(sparse, np.float64), np.array(dense, np.float64), pair_id


# ---------------------------------------------------------------- stage 1: epipolar
def stage1(calib, obs, n_pairs, keep):
    cams = [calib["cameras"][n] for n in CAMS]
    p0 = np.concatenate([[c[k] for k in ROT] for c in cams] + [np.zeros(n_pairs)])
    lo = np.concatenate([[c["pitch"] - 30, c["roll"] - 20, c["yaw"] - 30, c["f"] * 0.6, 0.85, 230, 100]
                         for c in cams] + [np.full(n_pairs, -0.2)])
    hi = np.concatenate([[c["pitch"] + 30, c["roll"] + 20, c["yaw"] + 30, c["f"] * 1.6, 1.05, 410, 240]
                         for c in cams] + [np.full(n_pairs, 0.2)])
    o = obs[keep]
    ci, pi = o[:, 0].astype(int), o[:, 1].astype(int)
    NP = len(ROT)

    def resid(p):
        r = np.zeros(len(o))
        dpsi_all = p[4 * NP:][pi]
        for k in range(4):
            sel = ci == k
            c = model(cams[k], p[k * NP:(k + 1) * NP])
            r1 = pixel_to_ray(c, o[sel, 2], o[sel, 3])
            dpsi = dpsi_all[sel]
            r2 = rotz(dpsi, pixel_to_ray(c, o[sel, 4], o[sel, 5]))
            b = cam_baseline(c["pos"], o[sel, 6], dpsi)
            b /= np.linalg.norm(b, axis=1, keepdims=True)
            nrm = np.cross(b, r1)
            nn = np.linalg.norm(nrm, axis=1)
            ok = nn > 0.05
            e = np.where(ok, np.einsum("ij,ij->i", nrm, r2) / np.maximum(nn, 1e-6), 0.0)
            r[sel] = e * c["f"]
        return r

    J = lil_matrix((len(o), len(p0)), dtype=np.int8)
    rows = np.arange(len(o))
    for j in range(NP):
        J[rows, ci * NP + j] = 1
    J[rows, 4 * NP + pi] = 1
    res = least_squares(resid, np.clip(p0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), jac_sparsity=J,
                        loss="soft_l1", f_scale=0.7, x_scale="jac", max_nfev=150)
    return res.x, resid


def apply_rot(calib, p):
    out = json.loads(json.dumps(calib))
    for k, n in enumerate(CAMS):
        for j, name in enumerate(ROT):
            out["cameras"][n][name] = round(float(p[k * len(ROT) + j]), 4 if name == "aspect" else 2)
    return out


# ---------------------------------------------------------------- stage 2: heights from road motion
def stage2(calib, dense, dpsi):
    heights = {}
    for k, name in enumerate(CAMS):
        cam = calib["cameras"][name]
        o = dense[dense[:, 0] == k]
        c = model(cam)
        r1 = pixel_to_ray(c, o[:, 2], o[:, 3])
        X, Y, Z = ray_to_ground(dict(c, pos=c["pos"]), r1)
        rng = np.hypot(X - c["pos"][0], Y - c["pos"][1])
        road = (Z < -0.12) & (rng > 1.0) & (rng < 9.0)   # comfortably below the (now correct) horizon
        o, dp = o[road], dpsi[o[road, 1].astype(int)]
        if len(o) < 50:
            heights[name] = (cam["pos"][2], len(o), float("nan"))
            continue

        def resid(hv):
            cc = model(cam, h=hv[0])
            X, Y, _ = ray_to_ground(cc, pixel_to_ray(cc, o[:, 2], o[:, 3]))
            X2, Y2 = ego_move_ground(X, Y, o[:, 6], dp)
            u, v = ground_to_pixel(cc, X2, Y2)
            return np.concatenate([u - o[:, 4], v - o[:, 5]])

        best = None
        for h0 in (0.5, 0.8, 1.1, 1.4):          # 1-D problem: multi-start to be safe
            r = least_squares(resid, [h0], bounds=([0.25], [2.0]), loss="soft_l1", f_scale=1.0)
            if best is None or r.cost < best.cost:
                best = r
        err = np.median(np.hypot(*resid(best.x).reshape(2, -1)))
        heights[name] = (float(best.x[0]), len(o), float(err))
    return heights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(ROOT, "viewer", "cameras.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "viewer", "cameras.json"))
    ap.add_argument("--pairs", type=int, default=150, help="frame pairs per clip")
    a = ap.parse_args()
    calib = json.load(open(a.inp))
    clips = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(ROOT, "data", "VID_*.json")))
    t0 = time.time()
    print("collecting feature tracks...")
    sparse, dense, n_pairs = collect(calib, clips, a.pairs)
    print(f"{len(sparse)} sparse / {len(dense)} dense tracks from {n_pairs} pairs ({time.time() - t0:.0f}s)")

    keep = np.ones(len(sparse), bool)
    p, rf = stage1(calib, sparse, n_pairs, keep)
    for it in range(2):
        err = np.abs(rf(p))
        thr = max(0.8, np.percentile(err, 85))
        idx = np.where(keep)[0]
        keep[idx[err >= thr]] = False
        print(f"stage 1 pass {it + 1}: median epipolar err {np.median(err):.2f}px; keeping {keep.sum()} (< {thr:.2f}px)")
        p, rf = stage1(apply_rot(calib, p), sparse, n_pairs, keep)
    err = np.abs(rf(p))
    print(f"stage 1 final: median {np.median(err):.2f}px, 90th pct {np.percentile(err, 90):.2f}px")
    out = apply_rot(calib, p)
    dpsi = p[4 * len(ROT):]
    print(f"  per-pair yaw change: median |{np.degrees(np.median(np.abs(dpsi))):.2f}| deg")

    heights = stage2(out, dense, dpsi)
    for name, (hv, n, e) in heights.items():
        print(f"stage 2 {name}: height {hv:.2f} m from {n} road points (median err {e:.2f}px)")
        out["cameras"][name]["pos"][2] = round(hv, 3)

    for n in CAMS:
        b, c = calib["cameras"][n], out["cameras"][n]
        print(f"  {n:5s} " + "  ".join(f"{k}:{b[k]:.4g}->{c[k]:.4g}" for k in ROT) +
              f"  h:{b['pos'][2]:.3g}->{c['pos'][2]:.3g}")
    json.dump(out, open(a.out, "w"), indent=2)
    print(f"wrote {a.out}  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
