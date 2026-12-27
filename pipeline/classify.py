"""Tag every track with a fine-grained type, colour and facing using CLIP
(zero-shot - no training). Votes over each track's clearest crops.

Writes data/<clip>.tracks.json  { "cam:tid": {type, conf, color, facing} }

Usage: python pipeline/classify.py [--all | clip names]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES = [(0, 0, 640, 340), (640, 0, 640, 340), (0, 340, 640, 340), (640, 340, 640, 340)]
CROPS_PER_TRACK = 5

# type -> prompts (averaged); keys are what the viewer's model library understands
VEHICLE_TYPES = {
    "sedan": ["a photo of a sedan car", "a photo of a saloon car with a boot"],
    "hatchback": ["a photo of a small hatchback car", "a photo of a compact hatchback"],
    "suv": ["a photo of an SUV", "a photo of a large sport utility vehicle"],
    "pickup": ["a photo of a pickup truck"],
    "van": ["a photo of a van", "a photo of a minivan"],
    "truck": ["a photo of a lorry", "a photo of a large cargo truck"],
    "bus": ["a photo of a bus"],
    "rickshaw": ["a photo of an auto rickshaw", "a photo of a three-wheeled tuk-tuk"],
    "tractor": ["a photo of a tractor"],
}
TWO_WHEEL = {
    "motorcycle": ["a photo of a person riding a motorcycle", "a photo of a motorbike"],
    "scooter": ["a photo of a person riding a scooter"],
    "bicycle": ["a photo of a person riding a bicycle"],
}
ANIMALS = {"cow": ["a photo of a cow"], "dog": ["a photo of a dog"], "goat": ["a photo of a goat"]}
FACING = {"front": ["the front of a vehicle facing the camera, headlights"],
          "back": ["the rear of a vehicle, tail lights"],
          "side": ["the side of a vehicle"]}
COLORS = {"white": (235, 235, 235), "silver": (175, 178, 182), "grey": (110, 112, 116), "black": (30, 30, 32),
          "red": (170, 30, 35), "blue": (35, 70, 150), "brown": (110, 80, 55), "beige": (200, 185, 150),
          "yellow": (225, 190, 40), "green": (40, 110, 60), "orange": (220, 110, 30)}


class Clip:
    def __init__(self, device):
        self.device = device
        self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
        self.model.eval()
        self.tok = open_clip.get_tokenizer("ViT-B-32")
        self.heads = {k: self._text(v) for k, v in
                      [("vehicle", VEHICLE_TYPES), ("twowheel", TWO_WHEEL), ("animal", ANIMALS), ("facing", FACING)]}

    @torch.no_grad()
    def _text(self, table):
        keys, embs = list(table), []
        for k in keys:
            e = self.model.encode_text(self.tok(table[k]).to(self.device)).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            embs.append(e / e.norm())
        return keys, torch.stack(embs)

    @torch.no_grad()
    def image(self, crops):
        x = torch.stack([self.pre(Image.fromarray(c[..., ::-1])) for c in crops]).to(self.device)
        e = self.model.encode_image(x).float()
        return e / e.norm(dim=-1, keepdim=True)

    def probs(self, img_emb, head):
        keys, t = self.heads[head]
        p = (100.0 * img_emb @ t.T).softmax(-1).mean(0).cpu().numpy()
        return dict(zip(keys, p.tolist()))


def body_colour(crop):
    """Body colour from the middle of the box. Brightness-aware so that hazy
    white cars still read as white rather than grey."""
    h, w = crop.shape[:2]
    c = crop[int(h * 0.3):int(h * 0.7), int(w * 0.2):int(w * 0.8)]
    if c.size == 0:
        return "silver"
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    hh, ss, vv = np.median(hsv[:, 0]), np.median(hsv[:, 1]), np.median(hsv[:, 2])
    v_hi = np.percentile(hsv[:, 2], 75)
    if ss < 45:                                    # achromatic paint
        if v_hi > 165:
            return "white"
        if vv > 120:
            return "silver"
        if vv > 70:
            return "grey"
        return "black"
    if hh < 8 or hh >= 170:
        return "red"
    if hh < 20:
        return "orange" if vv > 140 else "brown"
    if hh < 34:
        return "yellow" if ss > 90 else "beige"
    if hh < 85:
        return "green"
    if hh < 130:
        return "blue"
    return "red"


def run(clip_name, clf):
    meta = json.load(open(os.path.join(ROOT, "data", clip_name + ".json")))
    classes = meta["classes"]
    # choose the clearest detections per track: big boxes not cut off at the tile edge
    cand = defaultdict(list)
    for f in meta["frames"]:
        for ci, tid, cls, conf, x1, y1, x2, y2 in f["d"]:
            tw, th = TILES[ci][2], TILES[ci][3]
            cut = x1 <= 2 or y1 <= 2 or x2 >= tw - 2 or y2 >= th - 2
            area = (x2 - x1) * (y2 - y1)
            cand[(ci, tid)].append((area * conf * (0.3 if cut else 1.0), f["i"], cls, (x1, y1, x2, y2)))
    want = defaultdict(list)
    for key, lst in cand.items():
        lst.sort(reverse=True)
        picks = lst[:: max(1, len(lst) // (CROPS_PER_TRACK * 3))][:CROPS_PER_TRACK * 3]
        picks = sorted(picks, reverse=True)[:CROPS_PER_TRACK]
        for _, i, cls, box in picks:
            want[i].append((key, cls, box))

    crops = defaultdict(list)
    cap = cv2.VideoCapture(os.path.join(ROOT, meta["video"]))
    i = -1
    while cap.grab():
        i += 1
        if i not in want:
            continue
        fr = cap.retrieve()[1]
        for key, cls, (x1, y1, x2, y2) in want[i]:
            tx, ty, tw, th = TILES[key[0]]
            pw, ph = int((x2 - x1) * 0.08), int((y2 - y1) * 0.08)
            a, b = max(0, y1 - ph), min(th, y2 + ph)
            c, d = max(0, x1 - pw), min(tw, x2 + pw)
            if b - a < 8 or d - c < 8:
                continue
            crops[key].append((classes[cls], fr[ty + a:ty + b, tx + c:tx + d].copy()))
    cap.release()

    out = {}
    for key, items in crops.items():
        base = max(set(c for c, _ in items), key=[c for c, _ in items].count)
        imgs = [im for _, im in items]
        emb = clf.image(imgs)
        rec = {"base": base}
        if base in ("car", "truck", "bus"):
            p = clf.probs(emb, "vehicle")
            if base == "bus":
                p = {"bus": 1.0}
            elif base == "truck":      # YOLO's "truck" is often an SUV through a fisheye
                p = {k: v for k, v in p.items() if k != "bus"}
            else:                      # boxy fisheye crops fool CLIP into van/pickup/truck: keep car types
                p = {k: v for k, v in p.items() if k in ("hatchback", "sedan", "suv", "rickshaw")}
            t = max(p, key=p.get)
            rec.update(type=t, conf=round(p[t] / sum(p.values()), 2))
            rec["color"] = max(set(body_colour(im) for im in imgs), key=[body_colour(im) for im in imgs].count)
        elif base in ("motorcycle", "bicycle"):
            p = clf.probs(emb, "twowheel")
            if base == "bicycle":
                p = {"bicycle": 1.0}
            t = max(p, key=p.get)
            rec.update(type=t, conf=round(p[t], 2))
        elif base == "person":
            rec.update(type="person", conf=1.0)
        else:
            p = clf.probs(emb, "animal")
            t = max(p, key=p.get)
            rec.update(type=t, conf=round(p[t], 2))
        out[f"{key[0]}:{key[1]}"] = rec
    path = os.path.join(ROOT, "data", clip_name + ".tracks.json")
    json.dump(out, open(path, "w"), separators=(",", ":"))
    counts = defaultdict(int)
    for r in out.values():
        counts[r["type"]] += 1
    print(f"wrote {path}: {len(out)} tracks  {dict(sorted(counts.items(), key=lambda x: -x[1]))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    clips = a.clips or sorted(os.path.splitext(os.path.basename(p))[0]
                              for p in glob.glob(os.path.join(ROOT, "data", "VID_*_GEN.json")))
    clf = Clip("cuda" if torch.cuda.is_available() else "cpu")
    for c in clips:
        run(c, clf)


if __name__ == "__main__":
    main()
