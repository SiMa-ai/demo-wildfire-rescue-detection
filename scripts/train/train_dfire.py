"""Fine-tune YOLO26n on D-Fire (classes 0=smoke, 1=fire) with Ultralytics.

The shipped fire model was trained with these settings (13 epochs, 640 px, batch 16, CPU, seed 0) on a
4,000-image train / 500-image val subset of D-Fire in YOLO format; its weights/best.pt was exported and
compiled. Ultralytics 8.4.0 was used.

Usage:
    python scripts/train/train_dfire.py --data <dfire>/data.yaml [--weights yolo26n.pt] [--device cpu]
"""
import argparse
import os

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Ultralytics data.yaml for D-Fire (names: 0 smoke, 1 fire)")
    parser.add_argument("--weights", default="yolo26n.pt", help="COCO-pretrained YOLO26n checkpoint")
    parser.add_argument("--epochs", type=int, default=13)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=10, help="torch CPU threads")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="dfire_yolo26n")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    os.environ["YOLO_AUTOINSTALL"] = "False"
    from ultralytics import YOLO

    YOLO(args.weights).train(data=args.data, epochs=args.epochs, imgsz=640, batch=args.batch, workers=4,
                             device=args.device, project=args.project, name=args.name, exist_ok=True,
                             patience=50, plots=True, seed=0)


if __name__ == "__main__":
    main()
