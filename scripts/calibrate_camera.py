#!/usr/bin/env python
"""Checkerboard calibration -> fx, fy, cx, cy written into configs/camera.yaml.

    python scripts/calibrate_camera.py --images "calib/*.jpg" --cols 9 --rows 6 --square 0.025
"""
import argparse
import glob
from pathlib import Path

import cv2
import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--cols", type=int, default=9, help="inner corners per row")
    ap.add_argument("--rows", type=int, default=6, help="inner corners per column")
    ap.add_argument("--square", type=float, default=0.025, help="square size in metres")
    ap.add_argument("--out", default="configs/camera.yaml")
    a = ap.parse_args()

    objp = np.zeros((a.rows * a.cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts, size = [], [], None
    for p in sorted(glob.glob(a.images)):
        gray = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (a.cols, a.rows))
        if ok:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1),
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            obj_pts.append(objp)
            img_pts.append(corners)
    if len(obj_pts) < 5:
        raise SystemExit(f"only {len(obj_pts)} usable images; need >= 5")

    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    print(f"RMS reprojection error: {rms:.3f}px\nK=\n{K}\ndist={dist.ravel()}")

    cfg = yaml.safe_load(Path(a.out).read_text()) if Path(a.out).exists() else {}
    cfg.update(image_width=size[0], image_height=size[1], fx=float(K[0, 0]), fy=float(K[1, 1]),
               cx=float(K[0, 2]), cy=float(K[1, 2]), distortion=dist.ravel().tolist())
    Path(a.out).write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("updated", a.out)


if __name__ == "__main__":
    main()
