#!/usr/bin/env python
"""Produce edge-optimised variants of a trained model.

    python scripts/optimize.py --weights weights/yolo11n_nav3.pt \
        --calib "datasets/nav3/images/train/*.jpg" --prune 0.3 --out weights/optimized

Outputs: <name>.onnx (FP32), <name>_int8.onnx (static INT8), <name>_pruned30.pt,
and optionally <name>_fp16.engine (TensorRT, needs an NVIDIA GPU + tensorrt).
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.optimization.prune import prune_yolo  # noqa: E402
from navperception.optimization.quantize import export_onnx, quantize_onnx_int8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--calib", required=True, help="glob of calibration images for INT8")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--prune", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--tensorrt", action="store_true")
    ap.add_argument("--out", default="weights/optimized")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = out / Path(a.weights).name
    if src.resolve() != Path(a.weights).resolve():
        shutil.copy2(a.weights, src)
    manifest = {"fp32_pt": str(src)}

    onnx_fp32 = export_onnx(str(src), imgsz=a.imgsz)
    manifest["fp32_onnx"] = str(onnx_fp32)
    manifest["int8_onnx"] = str(quantize_onnx_int8(onnx_fp32, a.calib, n_calib=a.n_calib, imgsz=a.imgsz))

    if a.prune > 0:
        pruned, info = prune_yolo(str(src), a.prune)
        manifest["pruned_pt"], manifest["prune_info"] = str(pruned), info

    if a.tensorrt:
        from ultralytics import YOLO
        manifest["fp16_engine"] = str(YOLO(str(src)).export(format="engine", half=True, imgsz=a.imgsz))

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
