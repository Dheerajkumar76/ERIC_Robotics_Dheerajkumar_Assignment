"""Pinhole camera model.

All distance estimation in this project is derived from the pinhole projection

    u = fx * X / Z + cx
    v = fy * Y / Z + cy

where (X, Y, Z) is a point in the camera frame (X right, Y down, Z forward) and
(u, v) its pixel coordinates.  fx, fy are focal lengths *in pixels*:

    f_px = f_mm / pixel_size_mm
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass
class PinholeCamera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    camera_height_m: float = 1.25
    pitch_deg: float = 0.0

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_yaml(cls, path: str | Path) -> "PinholeCamera":
        cfg = yaml.safe_load(Path(path).read_text())
        return cls.from_dict(cfg)

    @classmethod
    def from_dict(cls, cfg: dict) -> "PinholeCamera":
        w, h = int(cfg["image_width"]), int(cfg["image_height"])
        fx, fy = cfg.get("fx"), cfg.get("fy")

        if fx is None or fy is None:
            if cfg.get("focal_length_mm") and cfg.get("pixel_size_um"):
                f = focal_from_sensor(cfg["focal_length_mm"], cfg["pixel_size_um"])
            elif cfg.get("hfov_deg"):
                f = focal_from_hfov(w, cfg["hfov_deg"])
            else:
                raise ValueError("camera config needs fx/fy, focal_length_mm+pixel_size_um, or hfov_deg")
            fx = fx or f
            fy = fy or f

        cx = cfg.get("cx") if cfg.get("cx") is not None else w / 2.0
        cy = cfg.get("cy") if cfg.get("cy") is not None else h / 2.0
        return cls(float(fx), float(fy), float(cx), float(cy), w, h,
                   float(cfg.get("camera_height_m", 1.25)), float(cfg.get("pitch_deg", 0.0)))

    # ------------------------------------------------------------------ helpers
    def scaled_to(self, width: int, height: int) -> "PinholeCamera":
        """Intrinsics for a resized image (focal length scales with resolution)."""
        sx, sy = width / self.width, height / self.height
        return PinholeCamera(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy,
                             width, height, self.camera_height_m, self.pitch_deg)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]], dtype=np.float64)

    @property
    def pitch_rad(self) -> float:
        return math.radians(self.pitch_deg)

    def horizon_row(self) -> float:
        """Image row of the horizon (vanishing line of the ground plane)."""
        return self.cy - self.fy * math.tan(self.pitch_rad)


def focal_from_sensor(focal_length_mm: float, pixel_size_um: float) -> float:
    """f[px] = f[mm] / pixel_pitch[mm]."""
    return focal_length_mm / (pixel_size_um / 1000.0)


def focal_from_hfov(image_width: int, hfov_deg: float) -> float:
    """f[px] = (W/2) / tan(HFOV/2)."""
    return (image_width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
