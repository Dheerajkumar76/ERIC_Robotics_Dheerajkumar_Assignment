#!/usr/bin/env python
"""'Before vs after' visual comparison: the same images through each model variant,
side by side, with distance labels and per-variant latency.

    python scripts/compare_variants.py --manifest weights/optimized/manifest.json \
        --images "datasets/nav3/images/val/*.jpg" --n 6 --out results/before_after
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.detection.detector import Detector  # noqa: E402
from navperception.distance.estimator import DistanceEstimator  # noqa: E402
from navperception.pipeline import NavPerception  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def title(img, text):
    bar = np.zeros((40, img.shape[1], 3), np.uint8)
    cv2.putText(bar, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="results/before_after")
    a = ap.parse_args()

    m = json.loads(Path(a.manifest).read_text())
    variants = [("FP32 baseline", m["fp32_pt"]), ("INT8 ONNX", m.get("int8_onnx")),
                ("Pruned", m.get("pruned_pt"))]
    variants = [(n, w) for n, w in variants if w]
    est = DistanceEstimator.from_yaml(ROOT / "configs/camera.yaml", ROOT / "configs/objects.yaml")
    navs = [(n, NavPerception(Detector(w, conf=0.35, device="cpu"), est)) for n, w in variants]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(glob.glob(a.images))[:a.n]:
        img = cv2.imread(p)
        tiles = []
        for name, nav in navs:
            nav.process(img)  # warm-up
            t0 = time.perf_counter()
            objs = nav.process(img)
            ms = (time.perf_counter() - t0) * 1000
            tiles.append(title(nav.annotate(img, objs), f"{name}  |  {ms:.0f} ms  |  {len(objs)} obj"))
        cv2.imwrite(str(out / Path(p).name), np.hstack(tiles))
        print("wrote", out / Path(p).name)


if __name__ == "__main__":
    main()
