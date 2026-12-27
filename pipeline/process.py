"""Detect + track road users in each of the 4 fisheye tiles and read the overlay.

Output: data/<clip>.json with raw per-camera pixel boxes (tile coordinates),
track ids, class, confidence, plus ego speed/gear per processed frame.
Ground projection happens in the viewer so calibration can be tuned live.

Usage:
    python pipeline/process.py exterior/VID_20260101_120000_GEN.mp4 [--stride 2] [--model yolo11m.pt]
    python pipeline/process.py --all
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from ocr import OverlayReader  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMERAS = ["front", "rear", "left", "right"]
TILES = {"front": (0, 0, 640, 340), "rear": (640, 0, 640, 340),
         "left": (0, 340, 640, 340), "right": (640, 340, 640, 340)}
# COCO ids worth showing
KEEP = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
        15: "cat", 16: "dog", 17: "horse", 19: "cow"}
CLASS_NAMES = list(dict.fromkeys(KEEP.values()))


def is_own_car(x1, y1, x2, y2, w, h):
    """Big boxes hugging the bottom of a tile are our own bodywork."""
    return y2 > h * 0.93 and (x2 - x1) > w * 0.45


def median_filter(vals, k=7):
    out = list(vals)
    half = k // 2
    for i in range(len(vals)):
        win = [v for v in vals[max(0, i - half): i + half + 1] if v is not None]
        out[i] = int(np.median(win)) if win else None
    return out


def process(video, model_name, stride, conf, imgsz, ocr):
    name = os.path.splitext(os.path.basename(video))[0]
    models = {c: YOLO(model_name) for c in CAMERAS}  # one tracker state per camera
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    t0 = time.time()
    i = -1
    while True:
        ok = cap.grab()
        if not ok:
            break
        i += 1
        if i % stride:
            continue
        ok, fr = cap.retrieve()
        if not ok:
            break
        speed, gear = ocr.read(fr)
        dets = []
        for ci, cam in enumerate(CAMERAS):
            x, y, w, h = TILES[cam]
            tile = fr[y:y + h, x:x + w]
            r = models[cam].track(tile, persist=True, tracker="bytetrack.yaml", conf=conf,
                                  imgsz=imgsz, classes=list(KEEP), verbose=False)[0]
            if r.boxes is None or r.boxes.id is None:
                continue
            for b, tid, c, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.int().cpu().tolist(),
                                     r.boxes.conf.cpu().tolist(), r.boxes.cls.int().cpu().tolist()):
                x1, y1, x2, y2 = [int(round(v)) for v in b]
                if is_own_car(x1, y1, x2, y2, w, h):
                    continue
                dets.append([ci, tid, CLASS_NAMES.index(KEEP[cl]), round(c, 2), x1, y1, x2, y2])
        frames.append({"i": i, "t": round(i / fps, 4), "s": speed, "g": gear, "d": dets})
        if len(frames) % 100 == 0:
            el = time.time() - t0
            print(f"  {name}: frame {i}/{n}  ({len(frames) / el:.1f} proc-fps)", flush=True)
    cap.release()

    speeds = median_filter([f["s"] for f in frames])
    for f, s in zip(frames, speeds):
        f["s"] = s
    out = {"video": os.path.relpath(video, ROOT).replace("\\", "/"), "fps": fps, "stride": stride,
           "width": W, "height": H, "cameras": CAMERAS, "classes": CLASS_NAMES,
           "model": model_name, "frames": frames}
    os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
    path = os.path.join(ROOT, "data", name + ".json")
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"wrote {path}  ({len(frames)} frames, {sum(len(f['d']) for f in frames)} detections, "
          f"{time.time() - t0:.0f}s)")
    update_index()


def update_index():
    clips = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(ROOT, "data", "VID_*.json")))
    with open(os.path.join(ROOT, "data", "index.json"), "w") as fh:
        json.dump({"clips": clips}, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--model", default="yolo11m.pt")
    ap.add_argument("--stride", type=int, default=2, help="process every Nth frame")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    videos = sorted(glob.glob(os.path.join(ROOT, "exterior", "*.mp4"))) if a.all else a.videos
    if not videos:
        ap.error("give video paths or --all")
    videos = [os.path.abspath(v) for v in videos]
    all_videos = sorted(glob.glob(os.path.join(ROOT, "exterior", "*.mp4")))
    ocr = OverlayReader(all_videos)
    os.chdir(os.path.join(ROOT, "pipeline"))  # keep downloaded weights in pipeline/
    for v in videos:
        process(v, a.model, a.stride, a.conf, a.imgsz, ocr)


if __name__ == "__main__":
    main()
