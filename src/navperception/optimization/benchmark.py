"""FPS (and optionally mAP) benchmark of model variants on CPU and GPU."""
from __future__ import annotations

import glob
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class BenchResult:
    variant: str
    weights: str
    device: str
    precision: str
    size_mb: float
    fps_end_to_end: float
    latency_ms_mean: float
    latency_ms_p95: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    map50: float | None = None
    map50_95: float | None = None


def device_name(device: str) -> str:
    if device.startswith("cuda") or device.isdigit():
        import torch
        return torch.cuda.get_device_name(0)
    try:  # Linux
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load_images(pattern: str | None, n: int = 50) -> list[np.ndarray]:
    paths = sorted(glob.glob(pattern, recursive=True))[:n] if pattern else []
    imgs = [cv2.imread(p) for p in paths]
    imgs = [i for i in imgs if i is not None]
    if not imgs:  # fall back to a synthetic frame so the benchmark always runs
        rng = np.random.default_rng(0)
        imgs = [rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)]
    return imgs


def benchmark(variant: str, weights: str, device: str = "cpu", half: bool = False,
              images: list[np.ndarray] | None = None, imgsz: int = 640, warmup: int = 10,
              iters: int = 100, data_yaml: str | None = None) -> BenchResult:
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    images = images or load_images(None)
    kw = dict(imgsz=imgsz, device=device, verbose=False, conf=0.25)
    if half:
        kw["half"] = True

    for i in range(warmup):
        model.predict(images[i % len(images)], **kw)

    lat, pre, inf, post = [], [], [], []
    for i in range(iters):
        t0 = time.perf_counter()
        r = model.predict(images[i % len(images)], **kw)[0]
        if device != "cpu":
            import torch
            torch.cuda.synchronize()
        lat.append((time.perf_counter() - t0) * 1000)
        pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])

    m50 = m5095 = None
    if data_yaml:
        metrics = model.val(data=data_yaml, imgsz=imgsz, device=device, verbose=False,
                            plots=False, batch=1 if Path(weights).suffix != ".pt" else 16)
        m50, m5095 = float(metrics.box.map50), float(metrics.box.map)

    lat = np.array(lat)
    return BenchResult(
        variant=variant, weights=str(weights), device=device_name(device),
        precision="FP16" if half else ("INT8" if "int8" in str(weights).lower() else "FP32"),
        size_mb=round(Path(weights).stat().st_size / 1e6, 2) if Path(weights).exists() else float("nan"),
        fps_end_to_end=round(1000 / lat.mean(), 1), latency_ms_mean=round(float(lat.mean()), 2),
        latency_ms_p95=round(float(np.percentile(lat, 95)), 2),
        preprocess_ms=round(float(np.mean(pre)), 2), inference_ms=round(float(np.mean(inf)), 2),
        postprocess_ms=round(float(np.mean(post)), 2),
        map50=None if m50 is None else round(m50, 4), map50_95=None if m5095 is None else round(m5095, 4),
    )


def to_markdown(results: list[BenchResult]) -> str:
    cols = ["variant", "device", "precision", "size_mb", "fps_end_to_end", "latency_ms_mean",
            "latency_ms_p95", "inference_ms", "map50", "map50_95"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    rows = ["| " + " | ".join("-" if asdict(r)[c] is None else str(asdict(r)[c]) for c in cols) + " |"
            for r in results]
    return head + "\n".join(rows) + "\n"
