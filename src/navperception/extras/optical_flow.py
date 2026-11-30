"""Track cones (or any detection) across frames with sparse Lucas-Kanade optical flow.

The detector runs every `detect_every` frames; between detections each track's box is
propagated by the median flow of corner features inside it (cheap: a few ms on CPU,
which is what makes this useful on edge hardware).  On detection frames, tracks are
re-associated by IoU.  Combined with the per-frame distance this gives an approach
rate (m/s) and a time-to-contact for each tracked object.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Track:
    tid: int
    cls_name: str
    box: np.ndarray                 # x1 y1 x2 y2
    points: np.ndarray | None = None
    history: list = field(default_factory=list)  # (t_sec, distance_m)
    misses: int = 0

    def approach_speed(self, window: int = 10) -> float | None:
        """m/s, positive = getting closer (linear fit over the last `window` samples)."""
        h = [(t, d) for t, d in self.history[-window:] if d is not None]
        if len(h) < 3:
            return None
        t, d = np.array(h).T
        if np.ptp(t) < 1e-6:
            return None
        return -float(np.polyfit(t, d, 1)[0])


def box_iou(a, b) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class FlowTracker:
    LK = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def __init__(self, iou_thr: float = 0.3, max_misses: int = 15):
        self.tracks: list[Track] = []
        self.prev_gray = None
        self.iou_thr, self.max_misses = iou_thr, max_misses
        self._next = 0

    def _features(self, gray, box):
        x1, y1, x2, y2 = box.astype(int)
        mask = np.zeros_like(gray)
        mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 255
        return cv2.goodFeaturesToTrack(gray, maxCorners=30, qualityLevel=0.01, minDistance=3, mask=mask)

    def propagate(self, frame_bgr) -> None:
        """Move every track by median optical flow (call on every frame)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None:
            for t in self.tracks:
                if t.points is None or len(t.points) < 3:
                    t.points = self._features(self.prev_gray, t.box)
                    if t.points is None:
                        continue
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, t.points, None, **self.LK)
                good_old, good_new = t.points[st == 1], nxt[st == 1]
                if len(good_new) < 3:
                    t.points = None
                    continue
                d = np.median(good_new - good_old, axis=0)
                # scale change from spread of points (objects grow as the robot approaches)
                s_old = np.median(np.linalg.norm(good_old - good_old.mean(0), axis=1))
                s_new = np.median(np.linalg.norm(good_new - good_new.mean(0), axis=1))
                s = float(np.clip(s_new / s_old, 0.8, 1.25)) if s_old > 1e-3 else 1.0
                cx, cy = (t.box[0] + t.box[2]) / 2 + d[0], (t.box[1] + t.box[3]) / 2 + d[1]
                w, h = (t.box[2] - t.box[0]) * s, (t.box[3] - t.box[1]) * s
                t.box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
                t.points = good_new.reshape(-1, 1, 2)
        self.prev_gray = gray

    def update(self, detections) -> None:
        """Associate fresh detections (list of Detection) with tracks by greedy IoU."""
        unmatched = list(range(len(detections)))
        for t in self.tracks:
            best, best_iou = None, self.iou_thr
            for j in unmatched:
                d = detections[j]
                if d.cls_name != t.cls_name:
                    continue
                v = box_iou(t.box, d.box_xyxy)
                if v > best_iou:
                    best, best_iou = j, v
            if best is not None:
                t.box, t.points, t.misses = np.array(detections[best].box_xyxy), None, 0
                unmatched.remove(best)
            else:
                t.misses += 1
        for j in unmatched:
            d = detections[j]
            self.tracks.append(Track(self._next, d.cls_name, np.array(d.box_xyxy)))
            self._next += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
