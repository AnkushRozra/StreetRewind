<div align="center">

# StreetRewind

**Turn ordinary 4-camera car footage into a 3D replay of the road.**

Finds the traffic in a surround recording and rebuilds the scene,<br>
so you can watch the drive again from any angle.

![Python: 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![viewer: three.js](https://img.shields.io/badge/viewer-three.js-000000?style=flat-square&logo=threedotjs&logoColor=white)
![detection: YOLO11](https://img.shields.io/badge/detection-YOLO11-6f42c1?style=flat-square)
![license: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue?style=flat-square)

[Get started](#get-started) · [Demo](#demo) · [How it works](#how-it-works) · [Project page](https://ankushrozra.github.io/projects/fsd-replay/)

</div>

## What StreetRewind does

A surround recorder saves four fisheye views tiled into one video, with the speed and gear burned into the picture. It
is hard to tell from that what was happening around the car. StreetRewind finds and follows every vehicle, person and
animal in the four views, works out where each one was on the road, and draws the scene in a 3D viewer in your browser.

It replays recordings. It does not run live, and it does not control a car.

## Features

- **Detects and tracks traffic.** Cars, trucks, two-wheelers, people and animals, followed from frame to frame.
- **Names what it sees.** A second model tags vehicle type and colour, including auto-rickshaws and tractors.
- **Reads speed and gear** from the text in the video, so it needs no connection to the car.
- **Replays from any angle.** Chase, top, side, front, dash and orbit cameras, next to the original footage.
- **Three views.** Basic shapes, detailed models, or the real camera pictures wrapped around the car.
- **Calibrates from driving footage.** No calibration board or rig.

## Get started

### Requirements

- Python 3.10 or newer, and [Node.js](https://nodejs.org/)
- An NVIDIA graphics card is strongly recommended. Processing also runs without one, but slowly
- Your own recording: one 1280×720 video with the front, rear, left and right views tiled together

> [!NOTE]
> No footage is included. The tile layout, the on-screen speed text and the camera values match one recorder and one
> car, so expect to adjust them for yours.

### Install

These commands are for Windows PowerShell.

```powershell
git clone https://github.com/AnkushRozra/StreetRewind.git
cd StreetRewind
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
cd viewer; npm install; cd ..
```

The second `pip` line needs PyTorch first. If you have a different card or none, get the right PyTorch command from
[pytorch.org](https://pytorch.org/get-started/locally/).

### Replay your first drive

1. Put the video in a folder named `exterior/`, named `VID_YYYYMMDD_HHMMSS_GEN.mp4`. The time in the name is used to
   learn the digits burned into the video.
2. Find the traffic. The detection model downloads itself the first time.

   ```powershell
   .venv\Scripts\python pipeline\process.py --all
   ```

3. Add vehicle types and colours:

   ```powershell
   .venv\Scripts\python pipeline\classify.py
   ```

4. Start the viewer and open <http://localhost:8000/viewer/>:

   ```powershell
   python serve.py
   ```

If objects sit in the wrong place, [calibrate the cameras](#calibrate-the-cameras).

## Demo

[![Four car cameras, then the same traffic rebuilt in 3D](docs/media/demo.webp)](https://ankushrozra.github.io/projects/fsd-replay/)

[Watch the film and clips](https://ankushrozra.github.io/projects/fsd-replay/) · [Download the film (MP4)](docs/media/demo.mp4)

<sub>Recorded on real drives. The 3D scene is built only from the four camera views.</sub>

### Screenshots

<table>
<tr>
<td width="50%"><img src="docs/media/fsd-viewer.webp" alt="The viewer: the 3D scene next to the footage it came from"><br><sub>The viewer: the 3D scene next to the footage it came from</sub></td>
<td width="50%"><img src="docs/media/fsd-feeds.webp" alt="What the cameras saw, with each vehicle boxed and numbered"><br><sub>What the cameras saw, with each vehicle boxed and numbered</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-basic.webp" alt="Basic view: position and size only"><br><sub>Basic view: position and size only</sub></td>
<td width="50%"><img src="docs/media/fsd-junction.webp" alt="Intermediate view: vehicle type and colour added"><br><sub>Intermediate view: vehicle type and colour added</sub></td>
</tr>
</table>

<details>
<summary><b>More camera angles</b></summary>
<br>

<table>
<tr>
<td width="50%"><img src="docs/media/fsd-chase.webp" alt="Chase"><br><sub>Chase</sub></td>
<td width="50%"><img src="docs/media/fsd-front.webp" alt="Front, looking back"><br><sub>Front, looking back</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-side.webp" alt="Side"><br><sub>Side</sub></td>
<td width="50%"><img src="docs/media/fsd-top.webp" alt="Top"><br><sub>Top</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-orbit.webp" alt="Orbit"><br><sub>Orbit</sub></td>
<td width="50%"><img src="docs/media/fsd-grid.webp" alt="Calibration check with a one-metre grid"><br><sub>Calibration check with a one-metre grid</sub></td>
</tr>
</table>

</details>

## How it works

```mermaid
flowchart LR
  A[Tiled video] --> B[Detect and track<br>YOLO11 + ByteTrack] --> D[Place on the road]
  A --> C[Read speed and gear] --> D
  B --> E[Tag type and colour<br>CLIP] --> D
  D --> F[3D viewer<br>three.js]
```

`process.py` writes `data/<clip>.json` with the raw boxes, track ids and speed. `classify.py` adds
`data/<clip>.tracks.json`, voting over each track's five clearest pictures. The viewer turns those boxes into road
positions using the camera model in `viewer/cameras.json`.

## Using the viewer

| Control | Action |
|---|---|
| Space | Play or pause |
| ← / → | Step one frame (hold Shift for 2 seconds) |
| Drag, scroll | Move and zoom the camera |

**Basic** shows simple shapes, **Intermediate** uses a model for each vehicle type, and **Advanced** wraps the four real
camera pictures around the car. The dark band beside the car in Advanced is ground that no camera can see.

## Calibrate the cameras

**Automatically,** from a few processed drives:

```powershell
.venv\Scripts\python pipeline\calibrate.py --out pipeline\cameras_stage1.json
.venv\Scripts\python pipeline\calibrate_seams.py --in pipeline\cameras_stage1.json --out viewer\cameras.json
```

The first step uses the fact that anything fixed, like a tree or a kerb, must move consistently with the car. The
second makes the overlapping corners of the four views agree.

**By hand,** in the viewer: open **Camera calibration**, tick **ground grid** and pause where lane markings are clear.
Adjust each camera until the one-metre grid lies flat on the road. Start with pitch, then focal, cx and cy, then yaw and
roll. **Download cameras.json** saves the result; replace `viewer/cameras.json` with it.

## Options

| Command | Meaning |
|---|---|
| `process.py <video>` | Process one video instead of `--all` |
| `--model yolo11s.pt` | A smaller, faster detection model (default `yolo11m.pt`) |
| `--stride 1` | Use every frame (default 2) |
| `serve.py 9000` | Use another port |

## Project layout

```
pipeline/process.py            detection, tracking, speed and gear
pipeline/classify.py           vehicle type and colour
pipeline/calibrate*.py         automatic calibration
pipeline/upscale.py            optional: a sharper video (needs FFmpeg and Real-ESRGAN weights)
viewer/                        the 3D viewer
serve.py                       local web server
```

## Limits

- Distances are approximate, especially for objects that are partly hidden or very close.
- Lane lines in the 3D scene are decoration. They are not detected.
- Only speed is known, not steering, so the direction other vehicles face is rough.

## Contributing

Bug reports and ideas are welcome: [open an issue](https://github.com/AnkushRozra/StreetRewind/issues) or send a pull request.
Good places to start:

- Support for other recorders and tile layouts
- Lane detection
- Steering estimated from the video

## License

[AGPL-3.0](LICENSE), because the detector, [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), is AGPL-3.0.
The vehicle models are from the [Kenney Car Kit](https://kenney.nl/assets/car-kit) (CC0).
