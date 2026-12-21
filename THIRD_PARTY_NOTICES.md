# Third-party notices

This repository includes or depends on the following third-party material. No license is granted
for this repository's own code by this file; see the repository owner for that.

## Models

| Item | Upstream | License |
| --- | --- | --- |
| `models/yolo26m_w8a8_mpk.tar.gz` | Ultralytics YOLO26m (COCO-pretrained), compiled for SiMa Modalix | GNU AGPL-3.0, as shipped with the model package: [`models/licenses/ULTRALYTICS_AGPL-3.0.txt`](models/licenses/ULTRALYTICS_AGPL-3.0.txt) |
| `models/yolo26n_dfire_w8a8_mpk.tar.gz` | Ultralytics YOLO26n fine-tuned on D-Fire, compiled for SiMa Modalix | Same Ultralytics license as above |

Ultralytics: https://github.com/ultralytics/ultralytics

## Datasets (used to train / evaluate, not included)

| Dataset | Upstream | License |
| --- | --- | --- |
| D-Fire (fire and smoke detection) | https://github.com/gaiasd/DFireDataset | CC0-1.0, as reported by the original source. The CC0 notice concerns the collection and disclaims ownership/clearance of third-party image rights. |
| COCO (via the YOLO26m pretrained weights) | https://cocodataset.org | See the COCO terms of use |

## Sample video

| File | Upstream | License |
| --- | --- | --- |
| `assets/samples/demo_wildfire_rescue_detection_input.mp4` | 25-second excerpt of the feature film *Only the Brave* (2017), as published by Fandango MOVIECLIPS | **Copyrighted; no license to redistribute.** See [`assets/samples/demo_wildfire_rescue_detection_input_SOURCE.md`](assets/samples/demo_wildfire_rescue_detection_input_SOURCE.md) |
| `docs/videos/demo_wildfire_rescue_detection_output.mp4`, `docs/images/demo.webp` | The demo's output on that clip | **Copyrighted; no license to redistribute**, as above. |

## Code

| Path | Upstream | License |
| --- | --- | --- |
| `cpp/third_party/sima_neat_apps_support/` (runtime and test helpers) | sima-neat/apps support library | Apache-2.0: [`cpp/third_party/sima_neat_apps_support/LICENSE`](cpp/third_party/sima_neat_apps_support/LICENSE) |
| `cpp/cmake/toolchains/aarch64-modalix.cmake` | sima-neat/apps | Apache-2.0 (same file as above) |
| `tests/utils/config_cases.py`, `tests/utils/metadata_json_listener.py` | sima-neat/apps test utilities | Apache-2.0 (same file as above) |
| `src/fire_rescue/`, `cpp/main.cpp`, `cpp/utils/`, `tests/` (app code) | Derived from the sima-neat/apps `yolo26-fire-rescue` example | Apache-2.0 upstream; see the repository owner |

## Runtime dependencies (not included)

- Neat Library and `pyneat` (SiMa SDK) - provided with the SiMa SDK / DevKit image.
- OpenCV, NumPy, PyYAML, nlohmann/json and GStreamer - installed separately, each under its own license.
