#!/usr/bin/env python
"""Detect objects and annotate them with their estimated distance ('Cone, 1.5m').

    python scripts/infer.py --weights weights/yolo11n_nav3.pt --source samples/ --out results/annotated
    python scripts/infer.py --weights weights/yolo11n_nav3.pt --source video.mp4 --out results/video
    # demo with the stock COCO model (only 'stop sign' is mapped):
    python scripts/infer.py --weights yolo11n.pt --coco-demo --source img.jpg
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.detection.detector import Detector  # noqa: E402
from navperception.distance.estimator import DistanceEstimator  # noqa: E402
from navperception.pipeline import NavPerception  # noqa: E402
from navperception.viz.annotate import draw_hud  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def build(a) -> NavPerception:
    aliases = {"stop sign": "stop_sign"} if a.coco_demo else None
    filt = ["stop_sign"] if a.coco_demo else None
    det = Detector(a.weights, conf=a.conf, imgsz=a.imgsz, device=a.device, half=a.half,
                   class_aliases=aliases, class_filter=filt)
    est = DistanceEstimator.from_yaml(a.camera, a.objects)
    return NavPerception(det, est)


def run_images(nav, paths, out_dir: Path):
    records = {}
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        t0 = time.perf_counter()
        objs = nav.process(img)
        dt = time.perf_counter() - t0
        vis = nav.annotate(img, objs)
        draw_hud(vis, f"{1 / dt:.1f} FPS")
        cv2.imwrite(str(out_dir / p.name), vis)
        records[p.name] = [o.as_dict() for o in objs]
        print(p.name, [o.label for o in objs])
    (out_dir / "detections.json").write_text(json.dumps(records, indent=2))


def run_video(nav, path: Path, out_dir: Path):
    cap = cv2.VideoCapture(str(path))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_dir / f"{path.stem}_annotated.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    n, t_total = 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        objs = nav.process(frame)
        t_total += time.perf_counter() - t0
        n += 1
        vis = nav.annotate(frame, objs)
        draw_hud(vis, f"{n / t_total:.1f} FPS")
        writer.write(vis)
    writer.release()
    print(f"{n} frames, mean {n / max(t_total, 1e-9):.1f} FPS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="results/annotated")
    ap.add_argument("--camera", default=str(ROOT / "configs/camera.yaml"))
    ap.add_argument("--objects", default=str(ROOT / "configs/objects.yaml"))
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--coco-demo", action="store_true", help="use a stock COCO model (stop signs only)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    nav = build(a)
    src = Path(a.source)
    if src.is_dir():
        run_images(nav, sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS), out)
    elif src.suffix.lower() in VID_EXTS:
        run_video(nav, src, out)
    else:
        run_images(nav, [src], out)


if __name__ == "__main__":
    main()
