"""Detection + distance pipeline used by the scripts."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detection.detector import Detection, Detector
from .distance.estimator import DistanceEstimator, DistanceResult
from .viz.annotate import draw_detection, format_label


@dataclass
class NavObject:
    detection: Detection
    distance: DistanceResult

    @property
    def label(self) -> str:
        return format_label(self.detection.display_name, self.distance.distance_m)

    def as_dict(self) -> dict:
        d, r = self.detection, self.distance
        return {
            "class": d.cls_name, "confidence": round(d.confidence, 3),
            "box_xyxy": [round(v, 1) for v in d.box_xyxy],
            "distance_m": None if r.distance_m is None else round(r.distance_m, 2),
            "depth_m": None if r.depth_m is None else round(r.depth_m, 2),
            "lateral_m": None if r.lateral_m is None else round(r.lateral_m, 2),
            "method": r.method,
            "estimates_m": {k: round(v, 2) for k, v in r.estimates.items()},
        }


class NavPerception:
    def __init__(self, detector: Detector, estimator: DistanceEstimator):
        self.detector = detector
        self.estimator = estimator

    def process(self, image_bgr: np.ndarray) -> list[NavObject]:
        h, w = image_bgr.shape[:2]
        objs = []
        for det in self.detector(image_bgr):
            dist = self.estimator.estimate(det.cls_name, det.box_xyxy, image_size=(w, h))
            objs.append(NavObject(det, dist))
        return sorted(objs, key=lambda o: o.distance.distance_m or 1e9)

    @staticmethod
    def annotate(image_bgr: np.ndarray, objs: list[NavObject]) -> np.ndarray:
        out = image_bgr.copy()
        for o in objs:
            draw_detection(out, o.detection.box_xyxy, o.label, o.detection.cls_name)
        return out
