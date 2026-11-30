"""Merge YOLO-format datasets (e.g. Roboflow Universe exports) and COCO-format JSON
datasets into the unified 3-class dataset, remapping class names."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import yaml
from tqdm import tqdm

from .common import IMG_EXTS, map_class, place_image, write_labels, xyxy_to_yolo

SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "test": "val"}


def _yolo_names(data_yaml: Path) -> list[str]:
    names = yaml.safe_load(data_yaml.read_text())["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


def merge_yolo_dataset(src_root: Path, out_root: Path, prefix: str,
                       extra_aliases: dict[str, str] | None = None, mode: str = "symlink",
                       keep_empty: bool = False) -> dict:
    """src_root must contain data.yaml and <split>/images, <split>/labels (Roboflow layout)
    or images/<split>, labels/<split> (Ultralytics layout)."""
    src_root, out_root = Path(src_root), Path(out_root)
    names = _yolo_names(src_root / "data.yaml")
    remap = {i: map_class(n, extra_aliases) for i, n in enumerate(names)}
    print(f"[{prefix}] class map:", {names[i]: v for i, v in remap.items()})

    stats = defaultdict(int)
    for src_split, dst_split in SPLIT_ALIASES.items():
        for img_dir, lbl_dir in ((src_root / src_split / "images", src_root / src_split / "labels"),
                                 (src_root / "images" / src_split, src_root / "labels" / src_split)):
            if not img_dir.is_dir():
                continue
            for img in tqdm(sorted(img_dir.iterdir()), desc=f"{prefix}/{src_split}"):
                if img.suffix.lower() not in IMG_EXTS:
                    continue
                rows = []
                lbl = lbl_dir / f"{img.stem}.txt"
                if lbl.exists():
                    for line in lbl.read_text().splitlines():
                        p = line.split()
                        if len(p) < 5:
                            continue
                        new = remap.get(int(p[0]))
                        if new is None:
                            continue
                        if len(p) > 5:  # polygon -> bbox
                            xs, ys = list(map(float, p[1::2])), list(map(float, p[2::2]))
                            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                            rows.append((new, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
                        else:
                            rows.append((new, *map(float, p[1:5])))
                if not rows and not keep_empty:
                    continue
                stem = f"{prefix}_{img.stem}"
                place_image(img, out_root / "images" / dst_split / f"{stem}{img.suffix}", mode)
                write_labels(out_root / "labels" / dst_split / f"{stem}.txt", rows)
                stats[f"{dst_split}_images"] += 1
                stats[f"{dst_split}_boxes"] += len(rows)
    return dict(stats)


def merge_coco_json(ann_json: Path, image_dir: Path, out_root: Path, split: str, prefix: str,
                    extra_aliases: dict[str, str] | None = None, mode: str = "symlink",
                    max_images: int | None = None) -> dict:
    """COCO / LVIS / Objects365-style JSON (e.g. COCO 'stop sign', LVIS 'traffic cone')."""
    data = json.loads(Path(ann_json).read_text())
    cat_map = {c["id"]: map_class(c["name"], extra_aliases) for c in data["categories"]}
    cat_map = {k: v for k, v in cat_map.items() if v is not None}
    print(f"[{prefix}] using categories:",
          [c["name"] for c in data["categories"] if c["id"] in cat_map])

    images = {im["id"]: im for im in data["images"]}
    per_img = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in cat_map and not a.get("iscrowd", 0):
            per_img[a["image_id"]].append(a)

    ids = sorted(per_img)[:max_images] if max_images else sorted(per_img)
    n_boxes = 0
    for iid in tqdm(ids, desc=prefix):
        im = images[iid]
        src = Path(image_dir) / im["file_name"]
        if not src.exists():
            continue
        W, H = im["width"], im["height"]
        rows = []
        for a in per_img[iid]:
            x, y, w, h = a["bbox"]
            rows.append((cat_map[a["category_id"]], *xyxy_to_yolo(x, y, x + w, y + h, W, H)))
        stem = f"{prefix}_{Path(im['file_name']).stem}"
        place_image(src, Path(out_root) / "images" / split / f"{stem}{src.suffix}", mode)
        write_labels(Path(out_root) / "labels" / split / f"{stem}.txt", rows)
        n_boxes += len(rows)
    return {f"{split}_images": len(ids), f"{split}_boxes": n_boxes}
