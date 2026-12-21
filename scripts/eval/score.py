"""mAP50 and mAP50-95 of prediction files on the D-Fire test sample, with Ultralytics' metric code."""
import json, sys
import cv2
import numpy as np
import os
import torch
import torchvision
NMS = os.environ.get('NMS') == '1'
from ultralytics.utils.metrics import ap_per_class, box_iou
from common import TEST, image_list

IOUV = torch.linspace(0.5, 0.95, 10)
from ultralytics.models.yolo.detect import DetectionValidator
VALIDATOR = DetectionValidator()
VALIDATOR.iouv = IOUV


def labels(fn):
    img = cv2.imread(str(TEST / "images" / fn))
    h, w = img.shape[:2]
    p = TEST / "labels" / (fn.rsplit(".", 1)[0] + ".txt")
    rows = [list(map(float, l.split())) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    return [[c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h] for c, x, y, bw, bh in rows]


gts = {fn: labels(fn) for fn in image_list()}
for path in sys.argv[1:]:
    preds = json.loads(open(path).read())
    tp, conf, pcls, tcls = [], [], [], []
    for fn, gt in gts.items():
        det = torch.tensor(preds.get(fn, []), dtype=torch.float32).reshape(-1, 6)
        if NMS and len(det):  # the board's box decode applies class-wise NMS at IoU 0.7
            det = det[torchvision.ops.batched_nms(det[:, :4], det[:, 4], det[:, 5].long(), 0.7)]
        g = torch.tensor(gt, dtype=torch.float32).reshape(-1, 5)
        tcls += g[:, 0].tolist()
        correct = torch.zeros(len(det), 10, dtype=torch.bool)
        if len(det) and len(g):
            correct = VALIDATOR.match_predictions(det[:, 5], g[:, 0], box_iou(g[:, 1:], det[:, :4]))
            correct = torch.as_tensor(correct)
        tp.append(correct.numpy()); conf += det[:, 4].tolist(); pcls += det[:, 5].tolist()
    res = ap_per_class(np.concatenate(tp), np.array(conf), np.array(pcls), np.array(tcls))
    ap, ucls = res[5], res[6]
    per = {["smoke", "fire"][int(c)]: round(float(ap[i, 0]), 4) for i, c in enumerate(ucls)}
    print(f"{path}: mAP50={ap[:, 0].mean():.4f} mAP50-95={ap.mean():.4f} per-class mAP50={per}")
