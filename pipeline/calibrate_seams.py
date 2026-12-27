"""Stage 3: tune what motion can't determine (front/rear focal length and
orientation fine-tune, all mount heights) by making the overlapping corners
of the four ground projections agree, over many frames.

Score = normalised cross-correlation of high-pass-filtered ground images in
each front/rear x left/right overlap (insensitive to exposure differences).

Usage: python pipeline/calibrate_seams.py --in pipeline/cameras_stage1.json --out pipeline/cameras_calibrated.json
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import topview as T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = [("front", "left"), ("front", "right"), ("rear", "left"), ("rear", "right")]
# (camera, key, half-range)
PARAMS = [("front", "f", 70), ("front", "pitch", 6), ("front", "roll", 4), ("front", "yaw", 4), ("front", "h", 0.35),
          ("rear", "f", 70), ("rear", "pitch", 6), ("rear", "roll", 4), ("rear", "yaw", 4), ("rear", "h", 0.4),
          ("left", "h", 0.4), ("right", "h", 0.4), ("left", "yaw", 3), ("right", "yaw", 3)]


def get(cal, cam, k):
    return cal["cameras"][cam]["pos"][2] if k == "h" else cal["cameras"][cam][k]


def put(cal, cam, k, v):
    if k == "h":
        cal["cameras"][cam]["pos"][2] = v
    else:
        cal["cameras"][cam][k] = v


def load_frames(n_per_clip=10):
    frames = []
    for js in sorted(glob.glob(os.path.join(ROOT, "data", "VID_*.json"))):
        meta = json.load(open(js))
        moving = [f["i"] for f in meta["frames"] if f["s"] and f["s"] > 8]
        if not moving:
            continue
        pick = [moving[k] for k in np.linspace(0, len(moving) - 1, n_per_clip).astype(int)]
        cap = cv2.VideoCapture(os.path.join(ROOT, meta["video"]))
        for i in pick:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cap.release()
    return frames


def highpass(img):
    return img - cv2.GaussianBlur(img, (0, 0), 4)


class Scorer:
    def __init__(self, frames, base):
        self.frames = frames
        self.X, self.Y = T.grid(10.0, 8.0, 0.05)
        self.base_counts = None
        self.base = base

    def views(self, cal, name):
        cam = cal["cameras"][name]
        u, v, w = T.cam_maps(cam, self.X, self.Y)
        imgs = [highpass(T.sample(f, cam, u, v)) for f in self.frames]
        return imgs, w

    def score(self, cal, detail=False):
        vs = {n: self.views(cal, n) for n in ("front", "rear", "left", "right")}
        total, counts, per = 0.0, [], {}
        for a, b in PAIRS:
            (ia, wa), (ib, wb) = vs[a], vs[b]
            m = (wa > 0.05) & (wb > 0.05)
            counts.append(int(m.sum()))
            if m.sum() < 200:
                per[a + "-" + b] = 0.0
                continue
            nccs = []
            for xa, xb in zip(ia, ib):
                pa, pb = xa[m], xb[m]
                pa, pb = pa - pa.mean(), pb - pb.mean()
                den = np.sqrt((pa * pa).sum() * (pb * pb).sum()) + 1e-6
                nccs.append((pa * pb).sum() / den)
            per[a + "-" + b] = float(np.mean(nccs))
            total += per[a + "-" + b]
        if self.base_counts is None:
            self.base_counts = counts
        # don't let the optimiser "win" by shrinking the overlaps away
        shrink = sum(max(0.0, 0.5 - c / max(bc, 1)) for c, bc in zip(counts, self.base_counts))
        s = total / len(PAIRS) - shrink
        return (s, per, counts) if detail else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=os.path.join(ROOT, "pipeline", "cameras_stage1.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "pipeline", "cameras_calibrated.json"))
    a = ap.parse_args()
    base = json.load(open(a.inp))
    t0 = time.time()
    frames = load_frames()
    print(f"{len(frames)} frames loaded")
    sc = Scorer(frames, base)
    s0, per0, c0 = sc.score(base, True)
    print(f"start score {s0:.4f}  {per0}  overlaps {c0}")
    x0 = np.array([get(base, c, k) for c, k, _ in PARAMS])
    span = np.array([r for _, _, r in PARAMS])

    def build(z):
        cal = json.loads(json.dumps(base))
        for (c, k, _), v in zip(PARAMS, x0 + z * span):
            put(cal, c, k, float(v))
        return cal

    n = [0]

    def obj(z):
        n[0] += 1
        return -sc.score(build(np.clip(z, -1, 1)))

    res = minimize(obj, np.zeros(len(PARAMS)), method="Powell", bounds=[(-1, 1)] * len(PARAMS),
                   options={"maxfev": 1500, "xtol": 1e-3, "ftol": 1e-5})
    best = build(np.clip(res.x, -1, 1))
    s1, per1, c1 = sc.score(best, True)
    print(f"end score {s1:.4f}  {per1}  overlaps {c1}  ({n[0]} evals, {time.time() - t0:.0f}s)")
    for (c, k, _), v0 in zip(PARAMS, x0):
        print(f"  {c:5s} {k:5s} {v0:8.3f} -> {get(best, c, k):8.3f}")
    for cam in best["cameras"].values():
        for k in ("pitch", "roll", "yaw", "f", "cx", "cy"):
            cam[k] = round(cam[k], 2)
        cam["pos"] = [round(p, 3) for p in cam["pos"]]
    json.dump(best, open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
