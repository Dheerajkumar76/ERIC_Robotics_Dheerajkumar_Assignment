"""Export to ONNX and post-training INT8 static quantization with ONNX Runtime.

Why static (calibrated) instead of dynamic quantization?  Dynamic quantization only
quantizes weights + MatMul activations at runtime; for a conv net almost all compute is
in Conv layers, which need calibrated activation ranges to run in INT8.

Only Conv / MatMul ops are quantized, and the DFL box-decoding conv in the head is kept
in FP32: quantizing the box decoding / concat / sigmoid tail is the usual cause of large
mAP drops in INT8 YOLO models.
"""
from __future__ import annotations

import glob
import random
from pathlib import Path

import cv2
import numpy as np


def letterbox(img: np.ndarray, size: int = 640, color=(114, 114, 114)) -> np.ndarray:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out


def preprocess(img_bgr: np.ndarray, size: int = 640) -> np.ndarray:
    x = letterbox(img_bgr, size)[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0


def export_onnx(weights: str, imgsz: int = 640, opset: int = 17, half: bool = False) -> Path:
    from ultralytics import YOLO
    out = YOLO(weights).export(format="onnx", imgsz=imgsz, opset=opset, simplify=True,
                               dynamic=False, half=half)
    return Path(out)


class _CalibReader:
    def __init__(self, image_paths: list[str], input_name: str, size: int):
        self.paths, self.input_name, self.size = image_paths, input_name, size
        self._it = iter(self.paths)

    def get_next(self):
        for p in self._it:
            img = cv2.imread(p)
            if img is not None:
                return {self.input_name: preprocess(img, self.size)}
        return None

    def rewind(self):
        self._it = iter(self.paths)


def quantize_onnx_int8(fp32_onnx: str | Path, calib_glob: str, out_path: str | Path | None = None,
                       n_calib: int = 200, imgsz: int = 640, per_channel: bool = True, seed: int = 0) -> Path:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    fp32_onnx = Path(fp32_onnx)
    out_path = Path(out_path) if out_path else fp32_onnx.with_name(fp32_onnx.stem + "_int8.onnx")

    paths = sorted(glob.glob(calib_glob, recursive=True))
    if not paths:
        raise FileNotFoundError(f"no calibration images match {calib_glob}")
    random.Random(seed).shuffle(paths)
    paths = paths[:n_calib]

    prep = fp32_onnx.with_name(fp32_onnx.stem + "_prep.onnx")
    quant_pre_process(str(fp32_onnx), str(prep), skip_symbolic_shape=True)

    model = onnx.load(str(prep))
    input_name = model.graph.input[0].name
    exclude = [n.name for n in model.graph.node if "dfl" in n.name.lower()]

    quantize_static(
        str(prep), str(out_path),
        calibration_data_reader=_CalibReader(paths, input_name, imgsz),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        per_channel=per_channel,
        op_types_to_quantize=["Conv", "MatMul"],
        nodes_to_exclude=exclude,
        calibrate_method=CalibrationMethod.MinMax,
    )

    # Keep Ultralytics metadata (class names, stride, imgsz) so YOLO('x_int8.onnx') still works
    src_meta = {p.key: p.value for p in onnx.load(str(fp32_onnx)).metadata_props}
    q = onnx.load(str(out_path))
    del q.metadata_props[:]
    for k, v in src_meta.items():
        q.metadata_props.add(key=k, value=v)
    onnx.save(q, str(out_path))
    prep.unlink(missing_ok=True)

    ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])  # sanity check
    return out_path
