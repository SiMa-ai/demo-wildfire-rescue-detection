"""Shared letterbox and image list for the D-Fire accuracy check (host fp32 ONNX vs board INT8 MPK).

Set DFIRE_TEST_DIR to the D-Fire test split in YOLO format (a folder with images/ and labels/).
The check uses 1,000 test images drawn with a fixed seed.
"""
import json, os, random
from pathlib import Path
import cv2
import numpy as np

SIZE = 640
TEST = Path(os.environ.get("DFIRE_TEST_DIR", "datasets/dfire/test"))


def image_list(count=1000, seed=0):
    names = sorted(p.name for p in (TEST / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(seed).shuffle(names)
    return names[:count]


def letterbox(img):
    """Ultralytics-style letterbox to SIZE x SIZE with pad 114; returns image, scale, (pad_x, pad_y)."""
    h, w = img.shape[:2]
    r = min(SIZE / h, SIZE / w)
    nw, nh = round(w * r), round(h * r)
    px, py = (SIZE - nw) / 2, (SIZE - nh) / 2
    out = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    top, left = round(py - 0.1), round(px - 0.1)
    out = cv2.copyMakeBorder(out, top, SIZE - nh - top, left, SIZE - nw - left, cv2.BORDER_CONSTANT, value=(114,) * 3)
    return out, r, (left, top)


def unletterbox(dets, r, pad, w, h):
    """dets: list of [x1,y1,x2,y2,score,cls] in letterbox pixels -> original pixels."""
    out = []
    for x1, y1, x2, y2, s, c in dets:
        x1, x2 = [min(max((v - pad[0]) / r, 0), w) for v in (x1, x2)]
        y1, y2 = [min(max((v - pad[1]) / r, 0), h) for v in (y1, y2)]
        if x2 > x1 and y2 > y1:
            out.append([x1, y1, x2, y2, float(s), int(c)])
    return out


def save(path, preds):
    Path(path).write_text(json.dumps(preds))
