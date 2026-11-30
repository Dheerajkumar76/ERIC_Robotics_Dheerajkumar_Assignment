"""Thin wrapper around an Ultralytics YOLO model (PyTorch, ONNX, TensorRT, OpenVINO...).

Keeping the rest of the code behind this interface means the distance, viz and
benchmark modules do not care which backend / optimisation variant is loaded.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import DISPLAY_NAMES


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]

    @property
    def display_name(self) -> str:
        return DISPLAY_NAMES.get(self.cls_name, self.cls_name.replace("_", " ").title())


class Detector:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.5, imgsz: int = 640,
                 device: str | None = None, half: bool = False, class_filter: list[str] | None = None,
                 class_aliases: dict[str, str] | None = None):
        from ultralytics import YOLO  # imported lazily so the geometry modules work without it

        self.model = YOLO(weights, task="detect")
        self.conf, self.iou, self.imgsz = conf, iou, imgsz
        self.device, self.half = device, half
        # aliases let a COCO-pretrained model be used for demos: {"stop sign": "stop_sign"}
        self.class_aliases = class_aliases or {}
        self.class_filter = set(class_filter) if class_filter else None

    @property
    def names(self) -> dict[int, str]:
        return self.model.names

    def __call__(self, image_bgr: np.ndarray) -> list[Detection]:
        kw = {"half": True} if self.half else {}
        res = self.model.predict(image_bgr, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                                 device=self.device, verbose=False, **kw)[0]
        out = []
        if res.boxes is None:
            return out
        for xyxy, conf, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                   res.boxes.cls.cpu().numpy().astype(int)):
            name = self.class_aliases.get(self.names[cls], self.names[cls])
            if self.class_filter and name not in self.class_filter:
                continue
            out.append(Detection(int(cls), name, float(conf), tuple(float(v) for v in xyxy)))
        return out
