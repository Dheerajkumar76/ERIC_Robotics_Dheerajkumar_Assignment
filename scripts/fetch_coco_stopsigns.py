#!/usr/bin/env python
"""Download only the COCO-2017 images that contain stop signs (via FiftyOne) and export
them as a YOLO dataset that scripts/prepare_data.py can merge.

    pip install fiftyone
    python scripts/fetch_coco_stopsigns.py --out datasets/raw/coco_stop --max-train 1500 --max-val 200
"""
import argparse
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("datasets/raw/coco_stop"))
    ap.add_argument("--max-train", type=int, default=1500)
    ap.add_argument("--max-val", type=int, default=200)
    a = ap.parse_args()

    import fiftyone as fo
    import fiftyone.zoo as foz
    from fiftyone import ViewField as F

    for split, n in (("train", a.max_train), ("validation", a.max_val)):
        ds = foz.load_zoo_dataset("coco-2017", split=split, label_types=["detections"],
                                  classes=["stop sign"], max_samples=n, shuffle=True, seed=0,
                                  dataset_name=f"coco_stop_{split}")
        view = ds.filter_labels("ground_truth", F("label") == "stop sign")
        view.export(export_dir=str(a.out), dataset_type=fo.types.YOLOv5Dataset,
                    label_field="ground_truth", split="val" if split == "validation" else "train",
                    classes=["stop sign"])
    (a.out / "data.yaml").write_text(yaml.safe_dump({"names": ["stop sign"]}))
    print("exported to", a.out)


if __name__ == "__main__":
    main()
