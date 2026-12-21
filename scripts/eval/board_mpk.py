"""INT8 on the DevKit: same letterboxed 640x640 BGR frames through Neat. Usage: board_mpk.py model.tar.gz out.json [conf]"""
import struct, sys
import cv2
import numpy as np
import pyneat
from common import TEST, image_list, letterbox, unletterbox, save

model_path, out = sys.argv[1], sys.argv[2]
conf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.01


def tensor(frame):
    return pyneat.Tensor.from_numpy(np.ascontiguousarray(frame), copy=True,
                                    image_format=pyneat.PixelFormat.BGR, memory=pyneat.TensorMemory.EV74)


opt = pyneat.ModelOptions()
opt.preprocess.kind = pyneat.InputKind.Image
opt.preprocess.enable = pyneat.AutoFlag.On
opt.preprocess.color_convert.input_format = pyneat.PreprocessColorFormat.BGR
opt.preprocess.resize.enable = pyneat.AutoFlag.On
opt.preprocess.resize.mode = pyneat.ResizeMode.Letterbox
opt.preprocess.resize.pad_value = 114
opt.preprocess.preset = pyneat.NormalizePreset.COCO_YOLO
opt.decode_type = pyneat.BoxDecodeType.YoloV26
opt.num_classes = 2
opt.score_threshold = conf
opt.nms_iou_threshold = 0.7
opt.top_k = 300
model = pyneat.Model(model_path, opt)
names = image_list()
runner = None
preds = {}
for i, fn in enumerate(names):
    img = cv2.imread(str(TEST / "images" / fn))
    h, w = img.shape[:2]
    lb, r, pad = letterbox(img)
    if runner is None:
        runner = model.build([tensor(lb)], route_options=pyneat.ModelRouteOptions(), run_options=pyneat.RunOptions())
    payload = runner.run([tensor(lb)])[0].copy_payload_bytes()
    n = struct.unpack_from("<I", payload, 0)[0]
    dets = []
    for k in range(n):
        x, y, bw, bh, s, c = struct.unpack_from("<iiiifi", payload, 4 + 24 * k)
        dets.append([x, y, x + bw, y + bh, s, c])
    preds[fn] = unletterbox(dets, r, pad, w, h)
    if i % 200 == 0:
        print(i, flush=True)
save(out, preds)
print("wrote", out, len(preds))
