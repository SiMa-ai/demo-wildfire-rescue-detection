"""Export the fine-tuned YOLO26n checkpoint to a folded, opset-12 ONNX (1x3x640x640, no NMS).

Usage: python scripts/compile/export_onnx.py <best.pt> <out.onnx>   (needs ultralytics, onnx, onnxsim)
"""
import os, shutil, sys, tempfile
from pathlib import Path
import onnx
from onnxsim import simplify

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    os.environ.update({"YOLO_AUTOINSTALL": "False", "YOLO_OFFLINE": "True"})
    from ultralytics import YOLO
    ckpt = Path(tmp) / "model.pt"; shutil.copyfile(src, ckpt)
    out = YOLO(str(ckpt)).export(format="onnx", imgsz=640, batch=1, device="cpu", opset=12, half=False,
                                 dynamic=False, simplify=False, nms=False)
    model, ok = simplify(onnx.load(out), perform_optimization=False,
                         overwrite_input_shapes={"images": [1, 3, 640, 640]}, dynamic_input_shape=False)
    assert ok
    onnx.save(model, dst)
print("exported", dst, [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output])
