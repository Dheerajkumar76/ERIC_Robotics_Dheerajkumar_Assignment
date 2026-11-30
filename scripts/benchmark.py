#!/usr/bin/env python
"""Benchmark FPS (+ optional mAP) of every model variant on CPU and GPU.

    python scripts/benchmark.py --manifest weights/optimized/manifest.json \
        --images "datasets/nav3/images/val/*.jpg" --data datasets/nav3/data.yaml \
        --devices cpu 0 --out results/benchmark

Writes results/benchmark/benchmark.{csv,md,json}.  Run it once on each machine you
care about (laptop CPU, Colab GPU, Jetson...) and paste the tables into the README.
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.optimization.benchmark import benchmark, load_images, to_markdown  # noqa: E402


def variants_for(manifest: dict, device: str, extra: list[str]):
    v = []
    if "fp32_pt" in manifest:
        v.append(("PyTorch FP32 (baseline)", manifest["fp32_pt"], False))
        if device != "cpu":
            v.append(("PyTorch FP16", manifest["fp32_pt"], True))
    if "pruned_pt" in manifest:
        v.append((f"Pruned {int(manifest['prune_info']['amount'] * 100)}% FP32", manifest["pruned_pt"], False))
    if device == "cpu":
        if "fp32_onnx" in manifest:
            v.append(("ONNX Runtime FP32", manifest["fp32_onnx"], False))
        if "int8_onnx" in manifest:
            v.append(("ONNX Runtime INT8 (static PTQ)", manifest["int8_onnx"], False))
    elif "fp16_engine" in manifest:
        v.append(("TensorRT FP16", manifest["fp16_engine"], True))
    for w in extra:  # e.g. a lighter / heavier backbone for comparison
        v.append((f"Backbone: {Path(w).stem}", w, False))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--images", default=None)
    ap.add_argument("--data", default=None, help="data.yaml to also compute mAP for each variant")
    ap.add_argument("--devices", nargs="+", default=["cpu"])
    ap.add_argument("--extra-weights", nargs="*", default=[], help="other backbones to compare")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()

    manifest = json.loads(Path(a.manifest).read_text())
    images = load_images(a.images, n=50)
    results = []
    for dev in a.devices:
        for name, w, half in variants_for(manifest, dev, a.extra_weights):
            print(f"[{dev}] {name} ...", flush=True)
            try:
                r = benchmark(name, w, device=dev, half=half, images=images, imgsz=a.imgsz,
                              iters=a.iters, data_yaml=a.data)
                results.append(r)
                print(f"   {r.fps_end_to_end} FPS, mAP50={r.map50}")
            except Exception as e:  # keep going if one backend is unavailable
                print(f"   skipped: {e}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps([asdict(r) for r in results], indent=2))
    with open(out / "benchmark.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        wr.writeheader()
        wr.writerows(asdict(r) for r in results)
    md = to_markdown(results)
    (out / "benchmark.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
