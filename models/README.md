# Models

| File | What it is | Source model | Precision | Used as |
| --- | --- | --- | --- | --- |
| `yolo26m_w8a8_mpk.tar.gz` | Compiled Modalix MPK, COCO 80-class detector | Ultralytics YOLO26m (COCO), from the SiMa model browser, id `yolo26m` | `w8a8` (INT8) | `models.life` - finds people and animals |
| `yolo26n_dfire_w8a8_mpk.tar.gz` | Compiled Modalix MPK, 2-class detector (`smoke`, `fire`) | Ultralytics YOLO26n fine-tuned on the D-Fire dataset, id `yolo26n_dfire` | `w8a8` (INT8) | `models.hazard` - finds fire |
| `coco_labels.txt` | 80 COCO class names, one per line, in model output order | - | - | `models.life.labels` |
| `dfire_labels.txt` | `smoke`, `fire` | - | - | `models.hazard.labels` |
| `licenses/ULTRALYTICS_AGPL-3.0.txt` | License that ships with the YOLO26 model package (GNU AGPL-3.0) | - | - | applies to both MPKs |

Both models take a 640x640 letterboxed image. The application lets Neat do the letterbox (pad 114),
the BGR conversion and the YOLO26 box decode (`BoxDecodeType.YoloV26`); see `src/fire_rescue/main.py`.
`models.life.classes` in `configs/config.yaml` selects which COCO classes count as living beings:
person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra and giraffe.

SHA-256:

```text
aee9f2c37f30f56256bb6b436855c6347a3c9a76b1caaf5779dfc999bcb7c1c4  yolo26m_w8a8_mpk.tar.gz
26007b76e05511506843303895524fa2958b972903ec5d645f958f37d6bf6631  yolo26n_dfire_w8a8_mpk.tar.gz
```

The `*.tar.gz` files are committed directly; no Git LFS is needed.

## Accuracy

`yolo26n_dfire` scores 0.61 mAP50 on 1,000 images from the D-Fire test split, against 0.62 for the
floating-point model.

## Rebuilding

- **`yolo26m`**: download it from the model browser with `sima-cli` 2.1.20 or newer:

  ```bash
  sima-cli models download --id yolo26m --variant w8a8
  unzip -o models/yolo26m/w8a8/yolo26m_w8a8_default.zip -d models/yolo26m/w8a8
  cp models/yolo26m/w8a8/yolo26m_w8a8_mpk.tar.gz models/
  ```

  Other COCO YOLO26 sizes (`yolo26n`, `yolo26s`, `yolo26l`, `yolo26x`) download the same way; point
  `models.life.path` at the package you want.

- **`yolo26n_dfire`**: either download it the same way (`--id yolo26n_dfire --variant w8a8`), or
  rebuild it from scratch with the training, export and compile scripts in [`../scripts/`](../scripts/README.md).

## Why YOLO26m

Measured on a Modalix DevKit (platform 3.0.1, Neat 0.6.2) on an earlier 73-second public-domain clip of
firefighters (U.S. Forest Service and BLM footage), frames where the
person or animal on screen is boxed:

| Detector, threshold | Drip torch in smoke (14-36 s) | Walking a burning line (36-50 s) | Crew at the burn (50-73 s) |
| --- | --- | --- | --- |
| YOLO26s, 0.30 | 141 / 331 | 122 / 206 | 349 / 354 |
| YOLO26m, 0.20 (default) | 193 / 331 | 182 / 206 | 354 / 354 |

Both models take about 11.5 ms per frame together with the fire model, so the larger detector costs
no throughput on this pipeline.
