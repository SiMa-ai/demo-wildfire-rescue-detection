"""fp32 reference: run the exported ONNX on the D-Fire test sample. Usage: host_onnx.py model.onnx out.json [conf]"""
import sys
import cv2
import numpy as np
import onnxruntime as ort
from common import TEST, image_list, letterbox, unletterbox, save

model, out = sys.argv[1], sys.argv[2]
conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01
sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
name = sess.get_inputs()[0].name
preds = {}
for i, fn in enumerate(image_list()):
    img = cv2.imread(str(TEST / "images" / fn))
    h, w = img.shape[:2]
    lb, r, pad = letterbox(img)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    det = sess.run(None, {name: x})[0][0]
    preds[fn] = unletterbox([d.tolist() for d in det if d[4] >= conf], r, pad, w, h)
    if i % 200 == 0:
        print(i, flush=True)
save(out, preds)
print("wrote", out, len(preds))
