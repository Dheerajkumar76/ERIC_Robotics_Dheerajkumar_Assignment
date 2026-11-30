"""Geometry-based monocular distance estimation.

Two independent estimators are implemented and fused:

1. Size prior (similar triangles / pinhole)
   An object of known real height H that spans h pixels in the image is at depth

        Z = fy * H / h

   (the same relation holds for width with fx).  Works for every class, including
   pole-mounted stop signs, but depends on how accurate the size prior is.

2. Ground-plane contact
   For objects standing on flat ground, the bottom edge of the box is where the
   object touches the ground.  With the camera at height h_c and pitched down by
   theta, the ray through image row v makes an angle

        alpha = atan((v - cy) / fy)

   below the optical axis, so it hits the ground at horizontal distance

        D = h_c / tan(theta + alpha)

   This needs no size prior but assumes flat ground and a known mounting.

When both are available they are fused with inverse-variance weights (each method
has an assumed relative error).  The reported value is the range from the camera
to the object: sqrt(X^2 + Z^2), where X = (u - cx) * Z / fx is the lateral offset.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .camera import PinholeCamera


@dataclass
class ObjectPrior:
    height_m: float | None = None
    width_m: float | None = None
    on_ground: bool = False


@dataclass
class DistanceResult:
    distance_m: float | None          # fused range camera -> object
    depth_m: float | None             # forward (Z) component
    lateral_m: float | None           # X component (+ = right of the camera)
    method: str                       # "size", "ground", "fused" or "none"
    estimates: dict = field(default_factory=dict)  # per-method forward depth


class DistanceEstimator:
    # Assumed relative (1-sigma) errors used for fusion.  Size prior: real objects vary
    # ~15 % in size and box edges are noisy.  Ground: error grows quickly when the
    # contact point gets close to the horizon, handled in _ground_sigma().
    SIZE_REL_SIGMA = 0.15
    GROUND_REL_SIGMA = 0.10

    def __init__(self, camera: PinholeCamera, priors: dict[str, ObjectPrior],
                 min_box_px: float = 4.0):
        self.camera = camera
        self.priors = priors
        self.min_box_px = min_box_px

    @classmethod
    def from_yaml(cls, camera_yaml: str | Path, objects_yaml: str | Path) -> "DistanceEstimator":
        cam = PinholeCamera.from_yaml(camera_yaml)
        raw = yaml.safe_load(Path(objects_yaml).read_text())
        priors = {normalise(k): ObjectPrior(**v) for k, v in raw.items()}
        return cls(cam, priors)

    # ------------------------------------------------------------------ methods
    def size_depth(self, box_w: float, box_h: float, prior: ObjectPrior) -> float | None:
        """Z = f * H_real / h_pixels (height preferred, width as fallback)."""
        cam = self.camera
        if prior.height_m and box_h >= self.min_box_px:
            return cam.fy * prior.height_m / box_h
        if prior.width_m and box_w >= self.min_box_px:
            return cam.fx * prior.width_m / box_w
        return None

    def ground_depth(self, v_bottom: float) -> float | None:
        """Forward distance to where the ray through row v_bottom meets flat ground."""
        cam = self.camera
        alpha = math.atan2(v_bottom - cam.cy, cam.fy)
        angle = cam.pitch_rad + alpha            # angle below horizontal
        if angle <= math.radians(0.5):           # at / above horizon -> undefined
            return None
        ground_dist = cam.camera_height_m / math.tan(angle)
        # convert horizontal ground distance to depth along the optical axis
        return ground_dist * math.cos(cam.pitch_rad) + cam.camera_height_m * math.sin(cam.pitch_rad)

    def _ground_sigma(self, z: float, v_bottom: float) -> float:
        # dD/dv grows ~ D^2 / (f * h_c): one pixel near the horizon is many metres
        cam = self.camera
        pixel_err = 2.0  # assumed box-edge error in pixels
        dz_dv = (z ** 2) / (cam.fy * cam.camera_height_m)
        return max(self.GROUND_REL_SIGMA * z, pixel_err * dz_dv)

    # ------------------------------------------------------------------ public
    def estimate(self, cls_name: str, box_xyxy, image_size: tuple[int, int] | None = None) -> DistanceResult:
        """Estimate distance for one detection.

        box_xyxy   : (x1, y1, x2, y2) in pixels of the image being processed
        image_size : (width, height) of that image; intrinsics are rescaled if it
                     differs from the calibrated resolution.
        """
        est = self
        if image_size and tuple(image_size) != (self.camera.width, self.camera.height):
            est = DistanceEstimator(self.camera.scaled_to(*image_size), self.priors, self.min_box_px)

        prior = self.priors.get(normalise(cls_name))
        if prior is None:
            return DistanceResult(None, None, None, "none")

        x1, y1, x2, y2 = map(float, box_xyxy)
        w, h = x2 - x1, y2 - y1
        estimates, sigmas = {}, {}

        z_size = est.size_depth(w, h, prior)
        if z_size:
            estimates["size"] = z_size
            sigmas["size"] = est.SIZE_REL_SIGMA * z_size

        # Skip the ground method if the box is cut by the bottom image edge (contact point not visible)
        touches_bottom = y2 >= est.camera.height - 2
        if prior.on_ground and not touches_bottom:
            z_ground = est.ground_depth(y2)
            if z_ground:
                estimates["ground"] = z_ground
                sigmas["ground"] = est._ground_sigma(z_ground, y2)

        if not estimates:
            return DistanceResult(None, None, None, "none", estimates)

        if len(estimates) == 1:
            method, z = next(iter(estimates.items()))
        else:
            weights = {k: 1.0 / sigmas[k] ** 2 for k in estimates}
            z = sum(estimates[k] * weights[k] for k in estimates) / sum(weights.values())
            method = "fused"

        u = (x1 + x2) / 2.0
        x_lat = (u - est.camera.cx) * z / est.camera.fx
        return DistanceResult(math.hypot(x_lat, z), z, x_lat, method, estimates)


def normalise(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")
