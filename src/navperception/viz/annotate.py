"""Drawing helpers: boxes labelled like 'Cone, 1.5m'."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = {  # BGR
    "cone": (0, 140, 255),
    "barrier": (0, 220, 255),
    "stop_sign": (40, 40, 230),
}
DEFAULT_COLOR = (200, 200, 200)


def format_label(display_name: str, distance_m: float | None) -> str:
    return f"{display_name}, {distance_m:.1f}m" if distance_m is not None else f"{display_name}, n/a"


def draw_detection(img: np.ndarray, box_xyxy, label: str, cls_name: str = "") -> None:
    color = COLORS.get(cls_name, DEFAULT_COLOR)
    x1, y1, x2, y2 = (int(round(v)) for v in box_xyxy)
    thick = max(2, round(img.shape[0] / 360))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)

    scale = max(0.5, img.shape[0] / 1100)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thick - 1))
    ty = y1 - 4 if y1 - th - base - 4 > 0 else y2 + th + 4
    lx = max(0, min(x1, img.shape[1] - tw - 4))  # keep the label inside the frame
    cv2.rectangle(img, (lx, ty - th - base), (lx + tw + 4, ty + base // 2), color, -1)
    cv2.putText(img, label, (lx + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                max(1, thick - 1), cv2.LINE_AA)


def draw_hud(img: np.ndarray, text: str) -> None:
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
