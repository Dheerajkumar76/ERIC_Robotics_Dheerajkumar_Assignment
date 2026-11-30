#!/usr/bin/env python
"""Track cones across video frames with Lucas-Kanade optical flow.

The detector runs every N frames; optical flow carries the boxes in between, which
raises effective FPS on CPU.  Each track shows its distance and approach speed.

    python scripts/track_video.py --weights weights/yolo11n_nav3.pt --video cones.mp4 --detect-every 5
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.detection.detector import Detector  # noqa: E402
from navperception.distance.estimator import DistanceEstimator  # noqa: E402
from navperception.extras.optical_flow import FlowTracker  # noqa: E402
from navperception.viz.annotate import draw_detection, draw_hud  # noqa: E402
from navperception import DISPLAY_NAMES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--classes", nargs="+", default=["cone"])
    ap.add_argument("--detect-every", type=int, default=5)
    ap.add_argument("--out", default="results/tracking")
    a = ap.parse_args()

    det = Detector(a.weights, class_filter=a.classes)
    est = DistanceEstimator.from_yaml(ROOT / "configs/camera.yaml", ROOT / "configs/objects.yaml")
    tracker = FlowTracker()

    cap = cv2.VideoCapture(a.video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(Path(a.out) / f"{Path(a.video).stem}_tracked.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    i, t_proc = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        tracker.propagate(frame)
        if i % a.detect_every == 0:
            tracker.update(det(frame))
        t_proc += time.perf_counter() - t0

        t_video = i / fps_in
        for t in tracker.tracks:
            r = est.estimate(t.cls_name, t.box, image_size=(w, h))
            t.history.append((t_video, r.distance_m))
            v = t.approach_speed()
            label = f"#{t.tid} {DISPLAY_NAMES.get(t.cls_name, t.cls_name)}, "
            label += f"{r.distance_m:.1f}m" if r.distance_m else "n/a"
            if v and v > 0.05 and r.distance_m:
                label += f" ({v:.1f} m/s, TTC {r.distance_m / v:.1f}s)"
            draw_detection(frame, t.box, label, t.cls_name)
        i += 1
        draw_hud(frame, f"{i / t_proc:.1f} FPS  (detector every {a.detect_every} frames)")
        writer.write(frame)
    writer.release()
    print(f"{i} frames, {i / max(t_proc, 1e-9):.1f} FPS processing")


if __name__ == "__main__":
    main()
