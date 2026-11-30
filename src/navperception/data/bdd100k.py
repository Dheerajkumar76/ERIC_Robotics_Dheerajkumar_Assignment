"""BDD100K -> YOLO conversion.

BDD100K detection labels (det_20 / 100k JSON) contain 10 classes:
pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light,
traffic sign.  There is no cone, barrier or stop-sign class: "traffic sign" covers
every sign type.  BDD100K is therefore used in two ways here:

1. Stop-sign mining.  Every BDD100K "traffic sign" box is a human-drawn box; we run a
   COCO-pretrained detector (COCO has a "stop sign" class) over the image and keep the
   BDD boxes that overlap a confident stop-sign prediction (IoU >= 0.5).  The box
   comes from the human annotation, the class from the model.
2. Hard negatives.  Road-scene images with no target object are added as background
   images so the fine-tuned model learns that ordinary signs, lights, cars etc. are
   *not* cones / barriers / stop signs.

Expected layout (from https://bdd-data.berkeley.edu/ after registering):
    bdd100k/images/100k/{train,val}/*.jpg
    bdd100k/labels/det_20/det_{train,val}.json      (or labels/bdd100k_labels_images_{split}.json)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from tqdm import tqdm

from .. import CLASS_NAMES
from .common import place_image, write_labels, xyxy_to_yolo

BDD_W, BDD_H = 1280, 720
STOP_ID = CLASS_NAMES.index("stop_sign")


def load_bdd_labels(json_path: Path) -> list[dict]:
    with open(json_path) as f:
        return json.load(f)


def iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def convert_bdd100k(bdd_root: Path, out_root: Path, split: str, coco_weights: str = "yolo11s.pt",
                    max_images: int | None = 20000, negatives_ratio: float = 0.3,
                    min_sign_px: int = 12, stop_conf: float = 0.4, seed: int = 0,
                    mode: str = "symlink") -> dict:
    """Mine stop signs from BDD100K and add road-scene hard negatives.

    negatives_ratio: number of background images kept per positive image.
    """
    from ultralytics import YOLO

    bdd_root, out_root = Path(bdd_root), Path(out_root)
    split_dir = {"train": "train", "val": "val"}[split]
    candidates = [bdd_root / "labels" / "det_20" / f"det_{split_dir}.json",
                  bdd_root / "labels" / f"bdd100k_labels_images_{split_dir}.json"]
    json_path = next((p for p in candidates if p.exists()), None)
    if json_path is None:
        raise FileNotFoundError(f"No BDD100K label JSON found, tried: {candidates}")

    frames = load_bdd_labels(json_path)
    random.Random(seed).shuffle(frames)
    if max_images:
        frames = frames[:max_images]

    model = YOLO(coco_weights)
    coco_stop = next(i for i, n in model.names.items() if n == "stop sign")

    positives, negatives = [], []
    for fr in tqdm(frames, desc=f"BDD100K {split}"):
        img_path = bdd_root / "images" / "100k" / split_dir / fr["name"]
        if not img_path.exists():
            continue
        signs = [l["box2d"] for l in (fr.get("labels") or [])
                 if l.get("category") == "traffic sign" and "box2d" in l]
        signs = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in signs
                 if min(b["x2"] - b["x1"], b["y2"] - b["y1"]) >= min_sign_px]

        rows = []
        if signs:
            pred = model.predict(str(img_path), conf=stop_conf, classes=[coco_stop], verbose=False)[0]
            stops = pred.boxes.xyxy.cpu().numpy().tolist() if pred.boxes is not None else []
            for s in signs:
                if any(iou(s, p) >= 0.5 for p in stops):
                    rows.append((STOP_ID, *xyxy_to_yolo(*s, BDD_W, BDD_H)))
        (positives if rows else negatives).append((img_path, rows))

    n_neg = int(len(positives) * negatives_ratio) if positives else min(len(negatives), 500)
    keep = positives + negatives[:n_neg]
    for img_path, rows in keep:
        stem = f"bdd_{img_path.stem}"
        place_image(img_path, out_root / "images" / split / f"{stem}{img_path.suffix}", mode)
        write_labels(out_root / "labels" / split / f"{stem}.txt", rows)

    return {"split": split, "stop_sign_images": len(positives), "background_images": n_neg,
            "stop_sign_boxes": sum(len(r) for _, r in positives)}
