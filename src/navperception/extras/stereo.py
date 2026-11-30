"""Stereo depth: Z = f * B / d  (derivation in docs/epipolar_geometry.md)."""
from __future__ import annotations

import cv2
import numpy as np


def depth_from_disparity(disparity_px, focal_px: float, baseline_m: float, min_disp: float = 0.1):
    d = np.asarray(disparity_px, dtype=np.float64)
    with np.errstate(divide="ignore"):
        z = focal_px * baseline_m / d
    return np.where(d > min_disp, z, np.inf)


def depth_uncertainty(depth_m, focal_px: float, baseline_m: float, disparity_err_px: float = 0.25):
    """dZ = Z^2 / (f B) * dd : depth error grows quadratically with distance."""
    z = np.asarray(depth_m, dtype=np.float64)
    return z ** 2 / (focal_px * baseline_m) * disparity_err_px


def disparity_sgbm(left_gray: np.ndarray, right_gray: np.ndarray, num_disp: int = 128,
                   block: int = 5) -> np.ndarray:
    """Semi-global block matching on a *rectified* pair. Returns disparity in pixels."""
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                 P1=8 * block ** 2, P2=32 * block ** 2, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return sgbm.compute(left_gray, right_gray).astype(np.float32) / 16.0


def object_depth(depth_map: np.ndarray, box_xyxy) -> float | None:
    """Robust object depth: median of finite depths inside the central part of the box."""
    x1, y1, x2, y2 = map(int, box_xyxy)
    cw, ch = (x2 - x1) // 4, (y2 - y1) // 4
    roi = depth_map[y1 + ch:y2 - ch, x1 + cw:x2 - cw]
    roi = roi[np.isfinite(roi)]
    return float(np.median(roi)) if roi.size else None
