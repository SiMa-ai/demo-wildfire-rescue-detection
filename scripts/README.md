# Scripts: rebuilding the fire model

These scripts reproduce `models/yolo26n_dfire_w8a8_mpk.tar.gz`, the YOLO26n fire detector fine-tuned
on D-Fire. The people and animal model, `yolo26m_w8a8_mpk.tar.gz`, is the stock COCO YOLO26m from the
SiMa model browser and is not rebuilt here (see [`../models/README.md`](../models/README.md)).

| Step | Script | Where it runs |
| --- | --- | --- |
| 1. Fine-tune YOLO26n on D-Fire | `train/train_dfire.py` (`train/resume_dfire.py` to resume) | Host with `ultralytics`, `torch` |
| 2. Export to ONNX (opset 12, 640x640, folded) | `compile/export_onnx.py` | Host with `ultralytics`, `onnx`, `onnxsim` |
| 3. Cut at raw heads, quantize, compile to MPK | `compile/compile_mpk.py` (uses `compile/surgery.py`) | Neat SDK container with the model compiler (`source compile/compile_env.sh`) |
| 4. Accuracy check, fp32 ONNX on host | `eval/host_onnx.py` | Host with `onnxruntime` |
| 4. Accuracy check, INT8 MPK on the DevKit | `eval/board_mpk.py` | Modalix DevKit with `pyneat` |
| 5. Score both prediction files | `eval/score.py` | Host with `ultralytics`, `torch` |

```bash
# 1. Train (D-Fire in YOLO format: data.yaml with names 0: smoke, 1: fire)
python scripts/train/train_dfire.py --data /path/to/dfire/data.yaml --weights yolo26n.pt

# 2. Export the best checkpoint
python scripts/compile/export_onnx.py runs/dfire_yolo26n/weights/best.pt build/yolo26n_dfire.onnx

# 3. Compile (inside the Neat SDK container)
source scripts/compile/compile_env.sh
python scripts/compile/compile_mpk.py build/yolo26n_dfire.onnx /path/to/dfire/train/images build/mpk w8a8

# 4-5. Accuracy on 1,000 D-Fire test images
export DFIRE_TEST_DIR=/path/to/dfire/test          # contains images/ and labels/
python scripts/eval/host_onnx.py build/yolo26n_dfire.onnx build/fp32.json         # host
python scripts/eval/board_mpk.py models/yolo26n_dfire_w8a8_mpk.tar.gz int8.json    # DevKit
NMS=1 python scripts/eval/score.py build/fp32.json int8.json                       # host
```

`score.py` prints mAP50 and mAP50-95 per file; `NMS=1` applies class-wise NMS at IoU 0.7, as the
board's box decode does. The shipped model scored 0.61 mAP50 on the D-Fire test sample against 0.62 for
the floating-point model.

The fire model was trained on a 4,000-image train / 500-image val subset of D-Fire; the script that
drew that subset is not included. The full D-Fire training split works with the same command.
