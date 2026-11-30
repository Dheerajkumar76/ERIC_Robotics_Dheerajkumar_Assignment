#!/usr/bin/env python
"""Warp a frame to a metric bird's-eye view and plot detections on it.

    python scripts/bev_demo.py --weights weights/yolo11n_nav3.pt --image road.jpg --out results/bev
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.detection.detector import Detector  # noqa: E402
from navperception.distance.estimator import DistanceEstimator  # noqa: E402
from navperception.extras.bev import BirdsEyeView  # noqa: E402
from navperception.pipeline import NavPerception  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--camera", default=str(ROOT / "configs/camera.yaml"))
    ap.add_argument("--objects", default=str(ROOT / "configs/objects.yaml"))
    ap.add_argument("--zmax", type=float, default=30.0)
    ap.add_argument("--out", default="results/bev")
    a = ap.parse_args()

    img = cv2.imread(a.image)
    est = DistanceEstimator.from_yaml(a.camera, a.objects)
    cam = est.camera
    img = cv2.resize(img, (cam.width, cam.height))  # BEV homography is defined at calibrated res.
    nav = NavPerception(Detector(a.weights), est)
    objs = nav.process(img)

    bev = BirdsEyeView(cam, z_max_m=a.zmax)
    top = bev.plot_objects(bev.draw_grid(bev.warp(img)), objs)
    left = nav.annotate(img, objs)
    scale = left.shape[0] / top.shape[0]
    top = cv2.resize(top, (int(top.shape[1] * scale), left.shape[0]))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{Path(a.image).stem}_bev.jpg"
    cv2.imwrite(str(dst), np.hstack([left, top]))
    print("wrote", dst)


if __name__ == "__main__":
    main()
