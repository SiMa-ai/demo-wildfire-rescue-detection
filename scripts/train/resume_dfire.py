"""Resume an interrupted D-Fire fine-tune from its last checkpoint.

Usage:
    python scripts/train/resume_dfire.py [runs/dfire_yolo26n/weights/last.pt]
"""
import os
import sys

import torch

torch.set_num_threads(10)
os.environ["YOLO_AUTOINSTALL"] = "False"
from ultralytics import YOLO  # noqa: E402

checkpoint = sys.argv[1] if len(sys.argv) > 1 else "runs/dfire_yolo26n/weights/last.pt"
YOLO(checkpoint).train(resume=True)
