# Wildfire Rescue Detection

Real-time detection of people and animals near wildfire for drone and ground-robot search and rescue,
powered by **SiMa.ai Modalix**. Every person or animal is boxed **green** when it is away from fire and
**red** (`IN FIRE`) when flames are close, live on the DevKit.

[![Output video: firefighters in a burning forest boxed red, then boxed green after the retardant drop](docs/images/demo.webp)](docs/videos/demo_wildfire_rescue_detection_output.mp4)

[Watch Full Output Video here](docs/videos/demo_wildfire_rescue_detection_output.mp4)

Two detectors run on every frame on the Modalix MLA: a COCO YOLO26m finds people and ten kinds of
animal, and a YOLO26n fine-tuned on the D-Fire dataset finds fire. Distance to the flames is measured in
each being's own body heights, so the rule works at any altitude or camera distance.

## You need

- A SiMa.ai Modalix DevKit with **platform 3.0** and **Neat Library 0.6** (`dpkg -l sima-neat`).
- The DevKit's `pyneat` Python environment (`~/pyneat`). NumPy and OpenCV come with the DevKit image.
- A machine running [Insight](https://developer.sima.ai/software/tools/insight/) that the DevKit can
  reach, to watch the output.
- Optional: an H.264 or H.265 RTSP stream from a drone or camera.

The models (`models/`) and a 25-second sample clip (`assets/samples/`) are included in this repository.

## Install and run

### 1. Get the code — on Modalix

```sh
git clone https://github.com/SiMa-ai/demo-wildfire-rescue-detection.git
cd demo-wildfire-rescue-detection
source ~/pyneat/bin/activate
pip install -r requirements.txt
```

`requirements.txt` only adds PyYAML. Do not install `opencv-python` into this environment: it replaces
the DevKit's OpenCV build and changes the results (see [Troubleshooting](#troubleshooting)).

### 2. Point it at Insight — on Modalix

Set the address of the machine running Insight, as the DevKit reaches it, in `configs/config.yaml`:

```yaml
output:
  insight:
    host: <insight-host-ip>
```

Check the configuration without loading models:

```sh
python3 src/fire_rescue/main.py --config configs/config.yaml --validate-config-only
```

### 3. Start the demo — on Modalix

Python:

```sh
python3 src/fire_rescue/main.py --config configs/config.yaml
```

Or C++, built on the DevKit:

```sh
cmake -S cpp -B build && cmake --build build -j
./build/yolo26-fire-rescue --config configs/config.yaml
```

To cross-compile instead, in a Neat SDK container with the Modalix sysroot, then copy
`build/yolo26-fire-rescue` to the DevKit:

```sh
SYSROOT=<modalix-sysroot> CROSS_COMPILE=aarch64-linux-gnu- \
  cmake -S cpp -B build -DCMAKE_TOOLCHAIN_FILE="$PWD/cpp/cmake/toolchains/aarch64-modalix.cmake"
cmake --build build -j
```

Both versions behave the same and read the same configuration. Stop either with Ctrl-C.

### 4. Watch it — in Insight

Open channel `0` (`output.insight.channel`). The video lags the input by `danger.lookahead_s` (3 s) so
each decision can see what happens next in the shot.

## Try it

| Scene in the sample clip | What you should see |
| --- | --- |
| Firefighters among the flames and burning cars, 0–16 s | Every firefighter boxed red, including close-ups where the person hides the fire behind them |
| Air tanker drops retardant, 16–20 s | Mostly no people on screen: no boxes |
| Firefighter inside the retardant cloud, 20–21 s | Boxed red |
| The crew after the drop, fire out, 21–25 s | Both boxed green |

For a live drone or camera feed, set `source.type: rtsp`, `source.rtsp.url` and `source.rtsp.codec` in
`configs/config.yaml`.

## How it works

```text
video file (decode process) --+                +--> YOLO26m COCO (MLA) --> people and animals --+
                              +--> BGR frame --+                                                +--> tracker + fire votes --> Insight video + metadata
RTSP (Neat decode) -----------+                +--> YOLO26n D-Fire (MLA) --> fire --------------+
```

- **Two detectors per frame.** Neat letterboxes each frame to 640x640 and decodes the YOLO26 outputs
  on the device. Living beings are `person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra,
  giraffe` (configurable).
- **Look-alike filter.** A fire box counts only when it holds bright flame pixels, so a sunlit jacket or
  a red truck does not raise an alarm.
- **Scale-free danger rule.** A being is in danger when flames lie within `danger.near_distance` of its
  own body heights. In a close-up, where the person hides the fire behind them, fire seen in the same
  shot within about a second counts too.
- **Stable colours.** Each colour is a vote over the frames around it within the same shot, and scene
  cuts reset tracking, so nothing carries from one shot to the next.
- **Readable labels.** When neighbouring boxes would cover each other's labels, a label moves inside or
  below its box.

Each frame's results also go to Insight as JSON on `metadata_port + channel`, type `fire-rescue`, so the
same output can feed an operator console or a robot's planner:

```json
{"beings": [{"id": 1, "label": "person", "in_fire": true, "bbox": [299.0, 54.0, 122.0, 274.0]}], "in_fire": 1}
```

## Results

Measured on a Modalix DevKit (platform 3.0.1, Neat 0.6.2) on the packaged clip, with Python and C++
giving the same counts:

| Measure | Value |
| --- | --- |
| Frames | 600 (25.0 s, 1280x720 at 23.976 fps) |
| Frames with a person or animal | 498 |
| Frames with one of them in fire | 408 |
| Frames with people or animals, none in fire | 90 |
| Throughput, `runtime.realtime: false` | Python about 32–40 fps, C++ about 44–52 fps |
| Model time per frame, both detectors | about 12 ms |

The fire model (`yolo26n_dfire`, w8a8) scores 0.61 mAP50 on 1,000 D-Fire test images, against 0.62 for
the floating-point model. Why YOLO26m is the default: [models/README.md](models/README.md#why-yolo26m).

## Configuration

All settings are in [`configs/config.yaml`](configs/config.yaml). Paths are relative to the directory the
app is started from (the repository root).

| Key | Default | Meaning |
| --- | --- | --- |
| `models.life.path` | [YOLO26m](models/yolo26m_w8a8_mpk.tar.gz) | People and animal detector |
| `models.life.classes` | person + 10 animals | COCO classes that count as living beings |
| `models.hazard.path` | [YOLO26n D-Fire](models/yolo26n_dfire_w8a8_mpk.tar.gz) | Fire detector |
| `source.type` | `video_file` | `video_file` or `rtsp` |
| `source.video_path` | [sample clip](assets/samples/demo_wildfire_rescue_detection_input.mp4) | Input clip |
| `source.loop` | `false` | Replay the video file when it ends |
| `source.rtsp.url`<br>`.codec`<br>`.tcp`<br>`.latency_ms` | `""`<br>`h264`<br>`true`<br>`200` | Live stream settings |
| `detection.life_score_threshold` | `0.20` | Minimum confidence for a person or animal |
| `detection.hazard_score_threshold` | `0.15` | Minimum confidence for fire; lower catches smaller flames, with more false alarms |
| `detection.nms_iou`<br>`max_detections` | `0.60`<br>`100` | NMS overlap and detections kept, both models |
| `tracking.*` | see file | Track start/confirm score, IoU and centre-distance matching, missing-frame tolerance |
| `danger.near_distance` | `0.75` | Flames within this many body heights turn a box red |
| `danger.lookahead_s` | `3.0` | Output delay so each decision can see what follows (1 to 10 s) |
| `output.dir`<br>`save_every` | `output`<br>`0` | Save every Nth annotated frame as `frame_*.jpg`; `0` = off |
| `output.insight.host` | `<insight-host-ip>` | **Must be set** |
| `output.insight.channel` | `0` | Insight channel |
| `output.insight.video_port`<br>`metadata_port` | `9000`<br>`9100` | UDP port bases (plus channel) |
| `output.insight.bitrate_kbps` | `4000` | H.264 bitrate of the output video |
| `runtime.frames` | `0` | Frame limit; `0` = until the file ends (or forever for RTSP) |
| `runtime.realtime` | `true` | Play files at their frame rate; `false` runs as fast as possible |
| `runtime.profile` | `false` | Print per-stage timing every 100 frames |

To record the annotated output as a video, set `output.save_every: 1` and join the frames, for example
`ffmpeg -framerate 24000/1001 -pattern_type glob -i 'output/frame_*.jpg' -c:v libx264 -pix_fmt yuv420p out.mp4`.
Each run clears existing `frame_*.jpg` files in `output.dir`.

## Test

On a host (no DevKit), the unit tests cover configuration rules, labels, the look-alike filter, flame
masks, scene cuts, danger rules, drawing and metadata:

```sh
pip install -r requirements-dev.txt
python3 -m pytest -m unit
```

On the DevKit, the end-to-end test runs the app on the sample clip and checks the results against
`testing.e2e` in the config. Set `FIRE_RESCUE_CPP_BINARY` to test the C++ binary too, and run the C++
unit test against the built binary:

```sh
pip install pytest
FIRE_RESCUE_CPP_BINARY=build/yolo26-fire-rescue python3 -m pytest -m e2e
./build/yolo26-fire-rescue_unit_test ./build/yolo26-fire-rescue
```

## Repository layout

```text
.
├── configs/config.yaml        All settings
├── src/fire_rescue/           Python app (main.py) and its tracker, danger and video reader modules
├── cpp/                       C++ app, standalone CMake build, aarch64 toolchain file, vendored helpers
├── models/                    Compiled MPKs, label files, model license, README
├── scripts/                   Train, export, compile and evaluate the fire model
├── assets/samples/            demo_wildfire_rescue_detection_input.mp4 and its source note
├── docs/                      README clip (images/) and the full output video (videos/)
├── .github/workflows/ci.yml   Host checks: Python syntax, unit tests, shellcheck
└── tests/                     Python unit and e2e tests, C++ unit test, helpers
```

To rebuild the models, see [models/README.md](models/README.md) and [scripts/README.md](scripts/README.md).

## Troubleshooting

- **Boxes change or people turn red too often after `pip install`:** a PyPI OpenCV (`opencv-python`)
  was installed into `~/pyneat` and shadows the DevKit's OpenCV. Remove it with
  `pip uninstall opencv-python`; `python -c "import cv2; print(cv2.__file__)"` should point to
  `/usr/lib/python3/dist-packages`.
- **`output.insight.host must be set to the Insight host address`:** set it in `configs/config.yaml`.
- **A person deep in thick smoke is missed:** the detector loses people it can barely see. A being
  missing for more than `tracking.max_missing_frames` frames is found again as a new one.
- **Flames are visible but no one turns red:** the fire detector must report the fire, and the being
  must be within `danger.near_distance` body heights of it. Lower `detection.hazard_score_threshold` or
  raise `danger.near_distance`.
- **`failed to probe RTSP frame size and rate`:** confirm the URL plays from the DevKit and that
  `source.rtsp.tcp` matches the server.

## Third-party notices

The models are Ultralytics YOLO26 (GNU AGPL-3.0), and some C++ and test helpers come from sima-neat/apps
(Apache-2.0). The sample clip is an excerpt of a copyrighted film, for internal demonstrations only. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Release status: [RELEASE.md](RELEASE.md).
