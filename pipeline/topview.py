"""Render a stitched top-down ground image from one quad frame (mirrors the
viewer's bowl shader on the flat part) - used to check / optimise seams."""
import numpy as np
import cv2

from calibrate import CAMS, D2R

EXTENT_X, EXTENT_Y, RES = 12.0, 9.0, 0.04   # metres around the car, metres/pixel


def grid(extent_x=EXTENT_X, extent_y=EXTENT_Y, res=RES):
    xs = np.arange(extent_x, -extent_x, -res)          # image rows: forward is up
    ys = np.arange(extent_y, -extent_y, -res)          # image cols: left is left
    Y, X = np.meshgrid(ys, xs)
    return X, Y


def cam_maps(cam, X, Y):
    """Tile pixel coordinates (u, v) + weight for ground points X, Y."""
    pos = np.array(cam["pos"], float)
    yaw, pitch, roll = cam["yaw"] * D2R, cam["pitch"] * D2R, cam["roll"] * D2R
    f, fy, cx, cy = cam["f"], cam["f"] * cam["aspect"], cam["cx"], cam["cy"]
    dX, dY, dZ = X - pos[0], Y - pos[1], -pos[2]
    lz = dX * np.cos(yaw) + dY * np.sin(yaw)
    lx = dX * np.sin(yaw) - dY * np.cos(yaw)
    ly = -dZ
    y2 = ly * np.cos(pitch) - lz * np.sin(pitch)
    z = ly * np.sin(pitch) + lz * np.cos(pitch)
    x = lx * np.cos(roll) + y2 * np.sin(roll)
    y = -lx * np.sin(roll) + y2 * np.cos(roll)
    th = np.arccos(np.clip(z / np.sqrt(x * x + y * y + z * z), -1, 1))
    phi = np.arctan2(y, x)
    u = cx + f * th * np.cos(phi)
    v = cy + fy * th * np.sin(phi)
    maxth = cam.get("maxDeg", 95) * D2R
    mcx, mcy, rx, ry = cam.get("mask", [cx, cy, 400, 400])
    em = ((u - mcx) / rx) ** 2 + ((v - mcy) / ry) ** 2
    body = cam.get("bodyV", 999)
    tw, thh = cam["tile"][2], cam["tile"][3]
    ok = (th < maxth) & (em < 1) & (v < body) & (u > 1) & (v > 1) & (u < tw - 1) & (v < thh - 1) & ~((u < 64) & (v < 40))
    ss = lambda e0, e1, t: np.clip((t - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((t - e0) / (e1 - e0), 0, 1))
    w = ss(maxth, maxth * 0.45, th) * ss(1.0, 0.75, em) * ss(body, body - 30, v) * ok
    return u.astype(np.float32), v.astype(np.float32), w.astype(np.float32)


def sample(frame, cam, u, v):
    x, y, w, h = cam["tile"]
    return cv2.remap(frame[y:y + h, x:x + w], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def render(frame, calib, sharp=3.0, X=None, Y=None):
    if X is None:
        X, Y = grid()
    acc = np.zeros(X.shape + (3,), np.float32)
    ws = np.zeros(X.shape, np.float32)
    for n in CAMS:
        cam = calib["cameras"][n]
        u, v, w = cam_maps(cam, X, Y)
        w = w ** sharp
        acc += sample(frame, cam, u, v).astype(np.float32) * w[..., None]
        ws += w
    img = np.where(ws[..., None] > 1e-3, acc / np.maximum(ws, 1e-3)[..., None], 60).astype(np.uint8)
    L, W = calib["car"]["length"] / 2, calib["car"]["width"] / 2
    r0, r1 = int((EXTENT_X - L) / RES), int((EXTENT_X + L) / RES)
    c0, c1 = int((EXTENT_Y - W) / RES), int((EXTENT_Y + W) / RES)
    cv2.rectangle(img, (c0, r0), (c1, r1), (240, 240, 240), -1)
    return img
