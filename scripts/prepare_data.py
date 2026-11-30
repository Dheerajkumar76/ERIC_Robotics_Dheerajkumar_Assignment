#!/usr/bin/env python
"""Build the unified 3-class (cone, barrier, stop_sign) YOLO dataset.

Examples
--------
# Roboflow Universe exports (YOLOv8 format), downloaded with scripts/download_roboflow.py
python scripts/prepare_data.py --out datasets/nav3 \
    --yolo datasets/raw/cones_barriers:rf1 --yolo datasets/raw/roadwork:rf2

# + stop signs mined from BDD100K and BDD100K road-scene hard negatives
python scripts/prepare_data.py --out datasets/nav3 --bdd100k /data/bdd100k --bdd-max 20000

# + any COCO-format JSON (e.g. COCO 'stop sign', LVIS 'traffic cone')
python scripts/prepare_data.py --out datasets/nav3 \
    --coco annotations/instances_train2017.json:/data/coco/train2017:train:coco
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.data.bdd100k import convert_bdd100k  # noqa: E402
from navperception.data.common import dataset_stats, write_data_yaml  # noqa: E402
from navperception.data.yolo_merge import merge_coco_json, merge_yolo_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--yolo", action="append", default=[], help="path[:prefix] of a YOLO-format dataset")
    ap.add_argument("--coco", action="append", default=[], help="ann.json:image_dir:split[:prefix]")
    ap.add_argument("--bdd100k", type=Path, help="BDD100K root (images/100k, labels/...)")
    ap.add_argument("--bdd-max", type=int, default=20000, help="max BDD100K train frames to scan")
    ap.add_argument("--bdd-negatives", type=float, default=0.3, help="background imgs per positive img")
    ap.add_argument("--alias", action="append", default=[], help="extra class alias, e.g. 'warning_object=cone'")
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    a = ap.parse_args()

    mode = "copy" if a.copy else "symlink"
    aliases = dict(s.lower().split("=", 1) for s in a.alias)
    report = {}

    for i, spec in enumerate(a.yolo):
        path, _, prefix = spec.partition(":")
        report[f"yolo:{path}"] = merge_yolo_dataset(Path(path), a.out, prefix or f"y{i}", aliases, mode)

    for i, spec in enumerate(a.coco):
        parts = spec.split(":")
        ann, img_dir, split = parts[:3]
        prefix = parts[3] if len(parts) > 3 else f"c{i}"
        report[f"coco:{ann}"] = merge_coco_json(Path(ann), Path(img_dir), a.out, split, prefix, aliases, mode)

    if a.bdd100k:
        report["bdd100k:train"] = convert_bdd100k(a.bdd100k, a.out, "train", max_images=a.bdd_max,
                                                  negatives_ratio=a.bdd_negatives, mode=mode)
        report["bdd100k:val"] = convert_bdd100k(a.bdd100k, a.out, "val", max_images=a.bdd_max // 5,
                                                negatives_ratio=a.bdd_negatives, mode=mode)

    yaml_path = write_data_yaml(a.out)
    report["final"] = dataset_stats(a.out)
    (a.out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["final"], indent=2))
    print(f"\ndata.yaml -> {yaml_path}")


if __name__ == "__main__":
    main()
