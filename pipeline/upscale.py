"""AI super-resolution (Real-ESRGAN) of the quad camera video, per camera tile.

Each 640x340 tile is upscaled 4x by the model, then downsampled to 2x
(1280x680) - sharper than a native 2x pass - and reassembled into a
2560x1440 quad. Tiles are processed separately so cameras never bleed
into each other. The overlay strip is resized normally.

Usage:
    python pipeline/upscale.py exterior/VID_...mp4 [--div 2] [--seconds 10] [--model pipeline/weights/realesr-general-x4v3.pth]
Writes exterior_hd/<name>_hd.mp4 and records it as "video_hd" in data/<name>.json.
"""
import argparse
import json
import os
import subprocess
import threading
import time
import queue

import cv2
import numpy as np
import spandrel
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES = [(0, 0, 640, 340), (640, 0, 640, 340), (0, 340, 640, 340), (640, 340, 640, 340)]


def encoder_args():
    """NVENC (GPU) if the driver supports it, else CPU x264."""
    probe = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=256x144",
                            "-t", "0.1", "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
    if probe.returncode == 0:
        print("encoder: h264_nvenc (GPU)")
        return ["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "19", "-b:v", "0", "-g", "15"]
    print("encoder: libx264 (CPU) - NVENC unavailable")
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-g", "15"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--model", default=os.path.join(ROOT, "pipeline", "weights", "realesr-general-x4v3.pth"))
    ap.add_argument("--div", type=int, default=2, help="keep every Nth frame (2 = 15 fps output)")
    ap.add_argument("--seconds", type=float, default=0, help="only the first N seconds (for testing)")
    ap.add_argument("--out")
    a = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    model = spandrel.ModelLoader().load_from_file(a.model).cuda().eval()
    scale = model.scale

    src = os.path.abspath(a.video)
    name = os.path.splitext(os.path.basename(src))[0]
    out = a.out or os.path.join(ROOT, "exterior_hd", f"{name}_hd.mp4")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.seconds:
        n = min(n, int(a.seconds * fps))
    W, H = 2560, 1440
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{W}x{H}", "-r", f"{fps / a.div:g}", "-i", "-", *encoder_args(),
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)

    # reader thread -> GPU -> writer thread, so decode/encode overlap with inference
    q_in, q_out = queue.Queue(8), queue.Queue(8)

    def reader():
        i = -1
        while i + 1 < n and cap.grab():
            i += 1
            if i % a.div == 0:
                q_in.put(cap.retrieve()[1])
        q_in.put(None)

    def writer():
        while (f := q_out.get()) is not None:
            ff.stdin.write(f.tobytes())

    threading.Thread(target=reader, daemon=True).start()
    wt = threading.Thread(target=writer, daemon=True)
    wt.start()

    t0, done = time.time(), 0
    total = (n + a.div - 1) // a.div
    with torch.inference_mode():
        while (fr := q_in.get()) is not None:
            batch = np.stack([fr[y:y + h, x:x + w, ::-1] for x, y, w, h in TILES])
            xt = torch.from_numpy(np.ascontiguousarray(batch)).cuda().permute(0, 3, 1, 2).float().div_(255)
            yt = model(xt).clamp_(0, 1)
            # 4x -> 2x on the GPU (area average), back to uint8 BGR
            yt = torch.nn.functional.interpolate(yt, scale_factor=2 / scale, mode="area")
            up = (yt.mul_(255).round_().byte().permute(0, 2, 3, 1).flip(-1)).cpu().numpy()
            canvas = np.empty((H, W, 3), np.uint8)
            for (x, y, w, h), im in zip(TILES, up):
                canvas[y * 2:(y + h) * 2, x * 2:(x + w) * 2] = im
            canvas[1360:] = cv2.resize(fr[680:], (W, H - 1360), interpolation=cv2.INTER_CUBIC)
            q_out.put(canvas)
            done += 1
            if done % 50 == 0:
                el = time.time() - t0
                print(f"  {done}/{total} frames  {done / el:.2f} fps  ETA {(total - done) / (done / el) / 60:.1f} min", flush=True)
    q_out.put(None)
    wt.join()
    ff.stdin.close()
    ff.wait()
    print(f"wrote {out} ({done} frames, {time.time() - t0:.0f}s)")

    meta_path = os.path.join(ROOT, "data", name + ".json")
    if os.path.exists(meta_path) and not a.seconds:
        meta = json.load(open(meta_path))
        meta["video_hd"] = os.path.relpath(out, ROOT).replace("\\", "/")
        json.dump(meta, open(meta_path, "w"), separators=(",", ":"))
        print("recorded video_hd in", meta_path)


if __name__ == "__main__":
    main()
