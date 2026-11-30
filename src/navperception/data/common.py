"""Shared helpers for building the unified YOLO-format dataset."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import yaml

from .. import CLASS_NAMES

# Source-dataset class name -> our class name.  Anything not listed is dropped.
CLASS_ALIASES = {
    "cone": "cone", "cones": "cone", "traffic cone": "cone", "traffic-cone": "cone",
    "traffic_cone": "cone", "traffic-cones": "cone", "trafficcone": "cone", "tube cone": "cone",
    "cone/traffic cone": "cone",
    "barrier": "barrier", "barriers": "barrier", "barricade": "barrier", "jersey barrier": "barrier",
    "road barrier": "barrier", "safety barrier": "barrier", "safety-barrier": "barrier",
    "stop sign": "stop_sign", "stop_sign": "stop_sign", "stop-sign": "stop_sign", "stop": "stop_sign",
    "stopsign": "stop_sign",
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def map_class(name: str, extra: dict[str, str] | None = None) -> int | None:
    key = name.strip().lower()
    target = (extra or {}).get(key) or CLASS_ALIASES.get(key)
    return CLASS_NAMES.index(target) if target in CLASS_NAMES else None


def xyxy_to_yolo(x1, y1, x2, y2, w, h) -> tuple[float, float, float, float]:
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def place_image(src: Path, dst: Path, mode: str = "symlink") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def write_labels(path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows
                            if w > 0 and h > 0))


def write_data_yaml(root: Path) -> Path:
    root = Path(root)
    cfg = {"path": str(root.resolve()), "train": "images/train", "val": "images/val",
           "names": {i: n for i, n in enumerate(CLASS_NAMES)}}
    out = root / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def dataset_stats(root: Path) -> dict:
    stats = {}
    for split in ("train", "val"):
        counts, n_img, n_empty = [0] * len(CLASS_NAMES), 0, 0
        for f in (Path(root) / "labels" / split).glob("*.txt"):
            n_img += 1
            lines = f.read_text().split("\n")
            lines = [l for l in lines if l.strip()]
            n_empty += not lines
            for l in lines:
                counts[int(l.split()[0])] += 1
        stats[split] = {"images": n_img, "background_images": n_empty,
                        **{CLASS_NAMES[i]: c for i, c in enumerate(counts)}}
    return stats
