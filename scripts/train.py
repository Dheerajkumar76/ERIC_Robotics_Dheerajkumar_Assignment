#!/usr/bin/env python
"""Fine-tune a COCO-pretrained YOLO model (transfer learning) on the 3-class dataset.

COCO pretraining already contains 'stop sign', and its low-level features transfer well
to cones and barriers.  Training is done in two stages:
  1. freeze the backbone (first 10 modules) for a few epochs so the new 3-class head
     adapts without destroying pretrained features;
  2. unfreeze and fine-tune the whole network with a lower learning rate.

    python scripts/train.py --data datasets/nav3/data.yaml --model yolo11n.pt --epochs 40
"""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights: yolo11n/s.pt, yolo26n.pt, ...")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--freeze-epochs", type=int, default=5, help="stage-1 epochs with frozen backbone (0 = skip)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--project", default="runs/train")
    ap.add_argument("--name", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    from ultralytics import YOLO

    name = a.name or Path(a.model).stem
    common = dict(data=a.data, imgsz=a.imgsz, batch=a.batch, device=a.device, project=str(Path(a.project).resolve()),
                  workers=a.workers, cos_lr=True, close_mosaic=5, patience=15,
                  # augmentations suited to robot / road scenes (no vertical flips: signs & cones are upright)
                  fliplr=0.5, flipud=0.0, hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, degrees=0.0,
                  scale=0.5, mosaic=1.0, mixup=0.05)

    weights = a.model
    if a.freeze_epochs > 0:
        stage1 = YOLO(weights).train(epochs=a.freeze_epochs, freeze=10, lr0=0.01,
                                     name=f"{name}_stage1_frozen", exist_ok=True, **common)
        weights = str(Path(stage1.save_dir) / "weights" / "last.pt")

    stage2 = YOLO(weights).train(epochs=a.epochs, lr0=0.002, warmup_epochs=1,
                                 name=f"{name}_finetune", exist_ok=True, **common)
    best = Path(stage2.save_dir) / "weights" / "best.pt"
    Path("weights").mkdir(exist_ok=True)
    dst = Path("weights") / f"{name}_nav3.pt"
    shutil.copy2(best, dst)
    print(f"best weights -> {dst}")


if __name__ == "__main__":
    main()
