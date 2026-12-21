# Release readiness

This checklist tracks what is needed to show the demo to customers from a clean DevKit.

## Available

- Python and C++ applications with the same behaviour and configuration, built from this repository.
- Compiled models in `models/`: YOLO26m COCO (Model Browser `yolo26m`, w8a8) and YOLO26n fine-tuned on
  D-Fire (w8a8), with checksums and rebuild steps.
- A 25-second sample clip (`assets/samples/demo_wildfire_rescue_detection_input.mp4`), an excerpt of the
  film *Only the Brave*, with its source and checksum.
- Host unit tests (CI) and DevKit end-to-end tests for both applications.

## Verified

On a Modalix DevKit with platform 3.0.1 (B2798) and Neat 0.6.2, from a fresh copy of the demo:

- `pip install -r requirements.txt`, configuration check, Python run and C++ run (native build and
  cross-compiled build) on the sample clip.
- `pytest -m e2e` passes for Python and C++; the C++ unit test passes (81 checks).
- Python and C++ report the same counts (600 frames, 408 with a being in fire).

## Before sharing outside SiMa.ai

- **Blocker: the sample clip is copyrighted.** It is an excerpt of a commercial film (Fandango
  MOVIECLIPS), and no license to redistribute it has been obtained. Replace it with licensed or
  public-domain footage, or clear the rights, before this repository is made public or given to a
  customer. The output video and the README clip (`docs/`) show the same footage, and all three also
  stay in the git history. See `assets/samples/demo_wildfire_rescue_detection_input_SOURCE.md`.

## Before a customer demo

- Confirm the first-party source license with IT/legal; none has been assigned. Keep the Ultralytics
  AGPL-3.0 model notice and the Apache-2.0 notice for the vendored sima-neat/apps helpers.
- Watch the output live in Insight on the demo network (the e2e test reads the metadata stream, not
  the Insight viewer).
- For a live drone feed, test the RTSP source with the actual camera and codec.
- Optional: publish install packages through the shared Vulcan workflow, as `demo-palette-ivi` does.
  That needs the repository's publishing role and artifact namespace set up by the platform team.

Known limits: people in thick smoke can be missed, and the fire model is trained on D-Fire (daylight,
visible-light imagery). Thermal or night footage needs different models.
