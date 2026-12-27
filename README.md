# StreetRewind

**Turns ordinary 4-camera car footage into a Tesla-style 3D replay of the road.**

[![Four car cameras, then the same traffic rebuilt in 3D](docs/media/demo.webp)](https://ankushrozra.github.io/projects/fsd-replay/)

[Watch the full film and clips on the project page](https://ankushrozra.github.io/projects/fsd-replay/) · [Download the film (MP4)](docs/media/demo.mp4)

A surround recorder saves four fisheye views (front, rear, left, right) tiled into one 1280×720 video, with the speed
and gear burned into the picture. This project finds and tracks the traffic in each view and rebuilds the scene in 3D.
It replays recordings; it does not run live or control a car.

## Screenshots

<table>
<tr>
<td width="50%"><img src="docs/media/fsd-viewer.webp" alt="The viewer: the 3D scene next to the footage it came from"><br><sub>The viewer: the 3D scene next to the footage it came from</sub></td>
<td width="50%"><img src="docs/media/fsd-feeds.webp" alt="What the cameras saw, with each vehicle boxed and numbered"><br><sub>What the cameras saw, with each vehicle boxed and numbered</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-basic.webp" alt="Basic mode: position and size only"><br><sub>Basic mode: position and size only</sub></td>
<td width="50%"><img src="docs/media/fsd-junction.webp" alt="Intermediate mode: vehicle type and colour added"><br><sub>Intermediate mode: vehicle type and colour added</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-chase.webp" alt="Chase view"><br><sub>Chase view</sub></td>
<td width="50%"><img src="docs/media/fsd-front.webp" alt="Front view, looking back"><br><sub>Front view, looking back</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-side.webp" alt="Side view"><br><sub>Side view</sub></td>
<td width="50%"><img src="docs/media/fsd-top.webp" alt="Top view"><br><sub>Top view</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/media/fsd-orbit.webp" alt="Orbit view"><br><sub>Orbit view</sub></td>
<td width="50%"><img src="docs/media/fsd-grid.webp" alt="Calibration check with a one-metre grid"><br><sub>Calibration check with a one-metre grid</sub></td>
</tr>
</table>

## How it works

```
exterior/*.mp4 ──► pipeline/process.py ──► data/<clip>.json ──► viewer/ (three.js)
                   YOLO11 + ByteTrack per      raw pixel boxes,     fisheye → ground projection,
                   camera, overlay OCR         track ids, speed     smoothing, 3D scene, calibration
```

## Setup (once)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
cd viewer; npm install; cd ..
```

## Process clips

No recordings are included. Put your own in `exterior/`, named `VID_YYYYMMDD_HHMMSS_GEN.mp4`: the time in the name is
used to learn the digits burned into the video. The camera values in `viewer/cameras.json` fit one car, so expect to
calibrate for yours. The YOLO weights download themselves on the first run.

```powershell
.venv\Scripts\python pipeline\process.py exterior\VID_20260101_120000_GEN.mp4
.venv\Scripts\python pipeline\process.py --all
```

Options: `--model yolo11s.pt` (faster) / `yolo11m.pt` (default), `--stride 1` (every frame; default 2 = 15 Hz).

## View

```powershell
python serve.py
```

Open http://localhost:8000/viewer/ . Space = play/pause, ←/→ = step (Shift = 2 s).

## AI object tagging (for Intermediate)

```powershell
.venv\Scripts\python pipeline\classify.py
```

Tags every track using CLIP (zero-shot): vehicle type (hatchback / sedan / SUV / auto-rickshaw /
pickup / van / truck / bus / tractor, motorcycle / scooter / bicycle, cow / dog) and body colour,
voted over each track's 5 clearest crops → `data/<clip>.tracks.json`.

## Camera calibration (automatic)

```powershell
.venv\Scripts\python pipeline\calibrate.py --out pipeline\cameras_stage1.json
.venv\Scripts\python pipeline\calibrate_seams.py --in pipeline\cameras_stage1.json --out viewer\cameras.json
```

1. `calibrate.py` — orientation + lens of each camera from the driving footage: every static point
   (trees, buildings, kerbs) must move consistently with the car's own forward motion (epipolar constraint).
2. `calibrate_seams.py` — front/rear focal length and mount heights by making the overlapping
   corners of the four ground projections agree.

## Views

- **Basic** — clean rendered scene (ego car, detected objects as simple shapes, cosmetic lanes).
- **Intermediate** — Tesla-style: each object drawn with a model for its AI-detected type and colour.
  Vehicle models: [Kenney Car Kit](https://kenney.nl/assets/car-kit) (CC0) listed in
  `viewer/models/manifest.json`, recoloured to the detected paint colour and stretched to real dimensions.
  Bus, auto-rickshaw, two-wheelers, people and animals use built-in models.
- **Advanced** — the four real camera feeds projected on the GPU onto a 3D "bowl" around the car
  (flat ground near the car, curved walls further out), so you can swing the camera to any angle
  over the real video. Tick **3D objects** to overlay the detected objects.

Camera angles: Chase, Top, Side, Front, Orbit (auto-rotates); drag/scroll to adjust any of them.
The dark band right beside the car is ground none of the cameras can see.

## Calibrating the cameras

Positions are only as good as the camera model. Open **Camera calibration**, tick
**ground grid**, pause on a frame with clear lane markings/kerbs and adjust each
camera (pitch first, then focal / cx / cy, then yaw/roll) until the 1 m grid lies
flat on the road and the red ego-footprint outline hugs the car body. The values
are stored in the browser; use *Download cameras.json* and replace
`viewer/cameras.json` to make them the default.

## Known limitations (v1)

- Camera intrinsics/extrinsics are estimated by eye, so distances are approximate.
- Lane lines in the 3D view are cosmetic (assumed straight lanes scrolling with speed),
  not detected.
- Ego motion is speed-only (no steering / yaw rate), so other objects' headings are rough.
- Distance comes from where a box touches the ground; occluded or cut-off boxes
  (very close objects at the tile edge) are less accurate.

## License

[AGPL-3.0](LICENSE), because the detector, [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), is AGPL-3.0. The vehicle models are from the
[Kenney Car Kit](https://kenney.nl/assets/car-kit) (CC0). Not affiliated with Tesla.
