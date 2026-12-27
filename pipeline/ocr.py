"""Reads the burned-in overlay (speed, gear) from the bottom strip of each frame.

The overlay uses a fixed monospace font at fixed positions, so we use template
matching. Digit templates are bootstrapped automatically from the date and
clock text, whose values we know from the file name (VID_YYYYMMDD_HHMMSS):
    "DeC 08 2026"  -> digits 0 8 2 6 and the letter D
    "09:MM"        -> 0 9 and the minute digits (start time + elapsed)
The 'P' template comes from the first second of a clip (car parked at start),
if available. Unknown gear glyphs are reported as '?'.
"""
import os
import re
from datetime import datetime, timedelta

import cv2
import numpy as np

# Overlay layout in the 1280x720 frame (monospace glyphs, measured)
STRIP_Y0, STRIP_Y1 = 688, 711
PITCH = 15.9            # character pitch in px
C0 = 28.5               # centre x of the first character ("0" of speed)
HALF_W = 7


def col_x(col):
    return C0 + col * PITCH


SPEED_X = [col_x(c) for c in (0, 1, 2)]
GEAR_X = 213.0                                   # gear letter is not on the grid
DATE_X = {"D": col_x(18), "0a": col_x(22), "8": col_x(23),
          "2a": col_x(25), "0b": col_x(26), "2b": col_x(27), "6": col_x(28)}
TIME_X = [col_x(c) for c in (33, 34, 36, 37)]    # H H : M M

TEMPLATE_FILE = os.path.join(os.path.dirname(__file__), "ocr_templates.npz")


def cell(gray, cx):
    """Glyph around centre cx, cropped to its tight bounding box and resized,
    so sub-pixel placement differences don't matter."""
    x = int(round(cx - HALF_W - 1))
    c = gray[STRIP_Y0:STRIP_Y1, x:x + 2 * HALF_W + 2].astype(np.float32) / 255.0
    m = c > 0.45
    if not m.any():
        return np.zeros((18, 10), np.float32)
    ys, xs = np.where(m)
    c = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return cv2.resize(c, (10, 18), interpolation=cv2.INTER_AREA)


def clip_start(path):
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(path))
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def build_templates(videos, samples_per_video=12):
    acc = {}

    def add(label, img):
        acc.setdefault(label, []).append(img)

    for v in videos:
        start = clip_start(v)
        cap = cv2.VideoCapture(v)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur = n / fps
        times = np.linspace(1, dur - 1, samples_per_video)
        for t in times:
            wall = start + timedelta(seconds=float(t))
            if not 3 <= wall.second <= 57:  # avoid minute-boundary ambiguity
                continue
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, fr = cap.read()
            if not ok:
                continue
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            hhmm = wall.strftime("%H%M")
            for col, ch in zip(TIME_X, hhmm):
                add(ch, cell(g, col))
            add("D", cell(g, DATE_X["D"]))
            for k, ch in [("0a", "0"), ("8", "8"), ("2a", "2"), ("0b", "0"), ("2b", "2"), ("6", "6")]:
                add(ch, cell(g, DATE_X[k]))
        # P from the very start (cars are usually parked when recording starts)
        cap.set(cv2.CAP_PROP_POS_MSEC, 500)
        ok, fr = cap.read()
        if ok:
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            acc.setdefault("_gear0", []).append(cell(g, GEAR_X))
        cap.release()

    tpl = {k: np.mean(v, axis=0) for k, v in acc.items() if not k.startswith("_")}
    # A start-of-clip gear glyph that is not 'D' is taken to be 'P'
    for gimg in acc.get("_gear0", []):
        if "D" in tpl and np.mean((gimg - tpl["D"]) ** 2) > 0.01:
            tpl["P"] = gimg
            break
    np.savez(TEMPLATE_FILE, **tpl)
    return tpl


class OverlayReader:
    def __init__(self, videos=None):
        if os.path.exists(TEMPLATE_FILE):
            z = np.load(TEMPLATE_FILE)
            self.tpl = {k: z[k] for k in z.files}
        else:
            self.tpl = build_templates(videos)
        self.digits = {k: v for k, v in self.tpl.items() if k.isdigit()}
        self.gears = {k: v for k, v in self.tpl.items() if k in "PRND"}
        missing = set("0123456789") - set(self.digits)
        if missing:
            print(f"[ocr] warning: no template for digits {sorted(missing)}")

    @staticmethod
    def _best(img, tpls):
        best, err = None, 1e9
        for k, t in tpls.items():
            e = float(np.mean((img - t) ** 2))
            if e < err:
                best, err = k, e
        return best, err

    def read(self, frame_bgr):
        g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        s = ""
        for col in SPEED_X:
            d, e = self._best(cell(g, col), self.digits)
            if e > 0.05:
                return None, self.read_gear(g)
            s += d
        return int(s), self.read_gear(g)

    def read_gear(self, g):
        k, e = self._best(cell(g, GEAR_X), self.gears)
        return k if e < 0.05 else "?"
