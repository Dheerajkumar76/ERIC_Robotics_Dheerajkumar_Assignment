"""Bird's-eye view via a ground-plane homography (inverse perspective mapping).

A point on flat ground at lateral x and forward distance z (metres, level frame,
camera at height h, pitched down by theta) has camera coordinates

    x_c = x
    y_c = h*cos(theta) - z*sin(theta)
    z_c = h*sin(theta) + z*cos(theta)

which is linear in (x, z, 1), so ground -> image is the homography

    H_g2i = K @ M,   M = [[1, 0, 0], [0, -sin t, h cos t], [0, cos t, h sin t]]

The BEV image is a metric grid S (metres -> BEV pixels), so image -> BEV is
H = S @ inv(K @ M).  This uses exactly the same camera model as the distance
estimator, so a cone's BEV position agrees with its ground-plane distance.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from ..distance.camera import PinholeCamera


class BirdsEyeView:
    def __init__(self, camera: PinholeCamera, x_range_m: float = 10.0, z_min_m: float = 1.0,
                 z_max_m: float = 30.0, px_per_m: float = 20.0):
        self.cam = camera
        self.x_range, self.z_min, self.z_max, self.ppm = x_range_m, z_min_m, z_max_m, px_per_m
        self.size = (int(2 * x_range_m * px_per_m), int((z_max_m - z_min_m) * px_per_m))  # (w, h)

        t, h = camera.pitch_rad, camera.camera_height_m
        M = np.array([[1, 0, 0], [0, -math.sin(t), h * math.cos(t)], [0, math.cos(t), h * math.sin(t)]])
        self.H_ground_to_img = camera.K @ M
        S = np.array([[px_per_m, 0, x_range_m * px_per_m], [0, -px_per_m, z_max_m * px_per_m], [0, 0, 1]])
        self.S = S
        self.H_img_to_bev = S @ np.linalg.inv(self.H_ground_to_img)

    def warp(self, image_bgr: np.ndarray) -> np.ndarray:
        cam = self.cam
        if image_bgr.shape[1] != cam.width or image_bgr.shape[0] != cam.height:
            image_bgr = cv2.resize(image_bgr, (cam.width, cam.height))
        return cv2.warpPerspective(image_bgr, self.H_img_to_bev, self.size, flags=cv2.INTER_LINEAR)

    def image_to_ground(self, u: float, v: float) -> tuple[float, float] | None:
        p = np.linalg.inv(self.H_ground_to_img) @ np.array([u, v, 1.0])
        if p[2] <= 0:
            return None
        x, z = p[0] / p[2], p[1] / p[2]
        return (x, z) if z > 0 else None

    def ground_to_bev(self, x: float, z: float) -> tuple[int, int]:
        p = self.S @ np.array([x, z, 1.0])
        return int(p[0]), int(p[1])

    def draw_grid(self, bev: np.ndarray, step_m: float = 5.0) -> np.ndarray:
        out = bev.copy()
        for z in np.arange(math.ceil(self.z_min / step_m) * step_m, self.z_max + 1e-6, step_m):
            _, v = self.ground_to_bev(0, z)
            cv2.line(out, (0, v), (self.size[0], v), (90, 90, 90), 1)
            cv2.putText(out, f"{z:.0f}m", (4, v - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        u0, _ = self.ground_to_bev(0, 0)
        cv2.line(out, (u0, 0), (u0, self.size[1]), (90, 90, 90), 1)
        return out

    def plot_objects(self, bev: np.ndarray, objs) -> np.ndarray:
        """objs: NavObject list. Ground objects are placed at their box-bottom ground point."""
        from ..viz.annotate import COLORS, DEFAULT_COLOR
        out = bev.copy()
        for o in objs:
            r = o.distance
            if r.depth_m is None:
                continue
            x, z = r.lateral_m, r.depth_m
            u, v = self.ground_to_bev(x, z)
            if 0 <= u < self.size[0] and 0 <= v < self.size[1]:
                c = COLORS.get(o.detection.cls_name, DEFAULT_COLOR)
                cv2.circle(out, (u, v), 6, c, -1)
                cv2.putText(out, o.label, (u + 8, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        return out
