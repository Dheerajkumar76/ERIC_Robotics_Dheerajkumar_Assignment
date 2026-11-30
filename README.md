# Object Detection + Distance Estimation for Robot Navigation

**Author:** <Dheerajkumar Ramasubramanian> · ERIC Robotics ML assignment

This project detects **cones, barriers and stop signs** with a fine-tuned YOLO model. It estimates each object's distance from the camera with **pinhole-camera geometry** and labels the boxes like `Cone, 1.5m`. The model is then optimized for edge devices with **INT8 quantization, pruning and a lightweight backbone**, and FPS is benchmarked on CPU and GPU.

<!-- After running the notebook, add 2–3 annotated images here, e.g.:
![example](results/annotated/xxxx.jpg)
-->

---

## Contents
1. [Quick start](#quick-start)
2. [Repository layout](#repository-layout)
3. [1. Object detection (transfer learning)](#1-object-detection-transfer-learning)
4. [2. Distance estimation (geometry)](#2-distance-estimation-geometry)
5. [3. Edge optimization + FPS](#3-edge-optimization--fps)
6. [Extra credit](#extra-credit)
7. [Limitations & next steps](#limitations--next-steps)
8. [Contact](#contact)

---

## Quick start

```bash
pip install -r requirements.txt
pytest -q                                   # 18 geometry/data tests, no GPU needed

# full pipeline on a free GPU:  notebooks/colab_pipeline.ipynb
# or step by step:
python scripts/download_roboflow.py ...     # cones + barriers
python scripts/fetch_coco_stopsigns.py      # stop signs
python scripts/prepare_data.py --out datasets/nav3 --yolo ... [--bdd100k /path/to/bdd100k]
python scripts/train.py --data datasets/nav3/data.yaml --model yolo11n.pt
python scripts/infer.py --weights weights/yolo11n_nav3.pt --source samples/ --out results/annotated
python scripts/optimize.py --weights weights/yolo11n_nav3.pt --calib "datasets/nav3/images/train/*.jpg"
python scripts/benchmark.py --manifest weights/optimized/manifest.json --devices cpu 0 --data datasets/nav3/data.yaml
```

## Repository layout

```
configs/
  camera.yaml            intrinsics (fx, fy, cx, cy | f_mm + pixel size | FOV), mounting height & pitch
  objects.yaml           real-world size priors per class
src/navperception/
  data/                  BDD100K converter + stop-sign mining, YOLO/COCO merge with class remapping
  detection/detector.py  backend-agnostic detector wrapper (PyTorch / ONNX / TensorRT)
  distance/              pinhole camera model + size-prior & ground-plane estimators, fusion
  optimization/          ONNX export, INT8 static PTQ, magnitude pruning, FPS/mAP benchmark
  extras/                bird's-eye view homography, LK optical-flow tracker, stereo depth
  viz/annotate.py        "Cone, 1.5m" box labels
  pipeline.py            detection → distance → annotation
scripts/                 thin CLIs around the modules (prepare / train / infer / optimize / benchmark / extras)
tests/                   synthetic-projection tests for all the geometry
docs/                    distance_estimation.md, epipolar_geometry.md (derivations)
notebooks/               colab_pipeline.ipynb: end-to-end run on a T4
```

The design keeps geometry, data, model and optimization code independent. The distance module has no deep-learning dependency, and the detector wrapper hides the backend, so every optimized variant goes through the same pipeline and benchmark.

---

## 1. Object detection (transfer learning)

### Data
BDD100K was the suggested dataset, but its detection labels have **no cone, barrier or stop-sign class**. Its 10 classes are pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light and a generic *traffic sign*. So the training set is built from several sources, all remapped to the 3 target classes (`src/navperception/data/`):

| Source | Classes used | How |
|---|---|---|
| Roboflow Universe [object-detection-traffic-signs](https://universe.roboflow.com/object-detection-m0hrc/object-detection-traffic-signs) (CC BY 4.0) | cones, barrier | YOLO export, name remap |
| Roboflow Universe [roadwork_VPanels_all_objects](https://universe.roboflow.com/roadworkwithdirectionalpanelsallobjects/roadwork_vpanels_all_objects) | Cone, Barrier | YOLO export, name remap |
| COCO-2017 | stop sign | FiftyOne class-filtered download |
| **BDD100K** | stop sign + hard negatives | see below |

**How BDD100K is used.** `data/bdd100k.py` takes the human-drawn BDD100K `traffic sign` boxes and keeps those that overlap (IoU ≥ 0.5) a confident stop-sign prediction from a COCO-pretrained detector. The box comes from the human label, the class from the model. Road-scene frames with no target object are added as **hard negatives**, so the model learns that ordinary signs, lights and vehicles are not cones, barriers or stop signs. Any other COCO-format (LVIS `traffic cone`, Objects365) or YOLO-format dataset can be merged with `--coco`/`--yolo`.

Dataset statistics after the build: `datasets/nav3/build_report.json`. **TODO: paste the per-class counts here.**

### Model and training
* **YOLO11n**, pretrained on COCO (COCO already includes *stop sign*; its low-level features transfer well to cones and barriers).
* **Two-stage fine-tuning** (`scripts/train.py`):
  1. 5 epochs with the backbone frozen (first 10 modules), so the new 3-class head adapts without damaging pretrained features.
  2. Full fine-tuning with a lower LR (0.002) and cosine schedule.
* Augmentations suited to the domain: horizontal flip, HSV jitter, scale and mosaic. No vertical flips or rotation, because cones and signs are upright.

### Results
**TODO: fill in from `runs/train/yolo11n_finetune/` (results.csv / val output).**

| Model | mAP@50 | mAP@50-95 | cone AP50 | barrier AP50 | stop sign AP50 |
|---|---|---|---|---|---|
| YOLO11n fine-tuned | | | | | |

---

## 2. Distance estimation (geometry)

Full derivation and error analysis: [`docs/distance_estimation.md`](docs/distance_estimation.md).

Focal length in pixels comes from calibration (`scripts/calibrate_camera.py`), from the sensor (`f_px = f_mm / pixel_size_mm`), or from the field of view (`f_px = (W/2)/tan(HFOV/2)`). Two independent estimators are used:

1. **Known object size** (all classes): `Z = fy · H_real / h_pixels`, with height priors cone 0.70 m, barrier 1.0 m, stop-sign face 0.75 m.
2. **Ground-plane contact** (cones, barriers): the bottom of the box touches the ground, so `D = h_cam / tan(pitch + atan((v_bottom − cy)/fy))`. This needs no size prior.

When both are available they are **fused by inverse-variance weighting**. The ground method's uncertainty grows as `D²/(f·h_cam)` near the horizon, so it dominates up close and the size prior dominates far away. The output is the range `√(X² + Z²)` including lateral offset. The ground method is automatically skipped for pole-mounted stop signs and for boxes cut off by the bottom image edge. Intrinsics rescale automatically when the input resolution differs from the calibration.

`tests/test_geometry.py` verifies the geometry on synthetic projections: exact recovery with the ground method, ≤ 6 % error with the size method under 5° pitch, lateral offset, resolution scaling, and BEV consistency.

> ⚠️ `configs/camera.yaml` holds an *approximate* dash-cam model (1280×720, 64° HFOV, 1.25 m height). BDD100K does not ship per-image intrinsics, so absolute distances on BDD100K or web images are approximate. On a real robot, run `calibrate_camera.py` and measure the camera height and pitch.

---

## 3. Edge optimization + FPS

`scripts/optimize.py` produces the variants and `scripts/benchmark.py` measures end-to-end FPS (pre-processing + inference + NMS), p95 latency and mAP for each.

| Technique | Implementation | Notes |
|---|---|---|
| **Lightweight backbone** | YOLO11**n** (2.6 M params, 6.5 GFLOPs) vs YOLO11**s** | `--extra-weights` in the benchmark |
| **INT8 quantization** | ONNX Runtime *static* PTQ, QDQ, per-channel, 200 calibration images | Only Conv/MatMul quantized; the DFL box-decoding layer stays FP32 (the usual cause of INT8 YOLO accuracy loss). About 3× smaller file (10.7 MB → 3.2 MB for YOLO11n in a test run) |
| **Pruning** | Global L1-unstructured, 30 % of backbone/neck conv weights, head kept dense | Reduces compressed size; dense kernels don't speed up from unstructured sparsity, so FPS gain is expected to be ~0. Structured channel pruning + fine-tuning is the next step |
| **FP16 / TensorRT** | `half=True`, TensorRT FP16 engine | GPU only |

### Results (before vs after)
**TODO: paste `results/benchmark/benchmark.md` for each machine.**

CPU (<your CPU>):

| Variant | Precision | Size (MB) | FPS | Latency p95 (ms) | mAP@50 |
|---|---|---|---|---|---|
| PyTorch (baseline) | FP32 | | | | |
| ONNX Runtime | FP32 | | | | |
| ONNX Runtime | INT8 | | | | |
| Pruned 30 % | FP32 | | | | |

GPU (<e.g. Tesla T4>):

| Variant | Precision | Size (MB) | FPS | Latency p95 (ms) | mAP@50 |
|---|---|---|---|---|---|
| PyTorch (baseline) | FP32 | | | | |
| PyTorch | FP16 | | | | |
| TensorRT | FP16 | | | | |

Visual before/after (same images through every variant): `results/before_after/`.

---

## Extra credit

* **Epipolar geometry:** full derivation from the essential matrix to `Z = f·B/d` and the depth-resolution law `ΔZ ≈ Z²/(fB)·Δd`, plus its link to the monocular size prior: [`docs/epipolar_geometry.md`](docs/epipolar_geometry.md). Code in `extras/stereo.py` (SGBM disparity, depth, robust per-box depth).
* **Homography / bird's-eye view:** `extras/bev.py` builds the ground-to-image homography `H = K·M(h, pitch)` analytically from the same camera model, warps the frame to a metric top-down grid, and plots each detection at its estimated position (`scripts/bev_demo.py`). A test checks that it agrees exactly with the ground-plane distance.
* **Optical flow:** `extras/optical_flow.py` tracks cones with pyramidal Lucas-Kanade. The detector runs every N frames and median feature flow (with scale change) carries the boxes in between, which raises effective FPS on CPU. Distance history gives an **approach speed and time-to-contact** per track (`scripts/track_video.py`).

---

## Limitations & next steps
* The size prior assumes a standard object size; small indoor cones (~0.3–0.45 m) need a different prior or a size sub-class.
* The ground-plane method assumes flat ground and fixed pitch. On a moving robot, pitch could come from the IMU, or the horizon could be estimated per frame.
* For a real distance-accuracy number, record cones at tape-measured distances and report MAE per method.
* Next optimizations: structured channel pruning with fine-tuning (`torch-pruning`), quantization-aware training, OpenVINO INT8 on Intel CPUs, TensorRT INT8 on Jetson.

---

## Contact
- **Name:** <Dheerajkumar Ramasubramanian>
- **Phone:** +91 96113 28405
- **Email:** dheeraj94187@gmail.com
- **GitHub:** [Dheerajkumar76](https://github.com/Dheerajkumar76)
