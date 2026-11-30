import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.data.common import dataset_stats, map_class, write_data_yaml
from navperception.data.yolo_merge import merge_yolo_dataset


def test_map_class():
    assert map_class("Traffic Cone") == 0
    assert map_class("barricade") == 1
    assert map_class("stop sign") == 2
    assert map_class("car") is None
    assert map_class("warning_object", {"warning_object": "cone"}) == 0


def test_merge_roboflow_layout(tmp_path):
    src = tmp_path / "rf"
    (src / "train/images").mkdir(parents=True)
    (src / "train/labels").mkdir(parents=True)
    (src / "data.yaml").write_text(yaml.safe_dump({"names": ["men-at-work", "cones", "barrier"]}))
    cv2.imwrite(str(src / "train/images/a.jpg"), np.zeros((10, 10, 3), np.uint8))
    (src / "train/labels/a.txt").write_text("0 .5 .5 .1 .1\n1 .2 .2 .1 .1\n2 .7 .7 .2 .2\n")

    out = tmp_path / "out"
    merge_yolo_dataset(src, out, "rf")
    write_data_yaml(out)
    lines = (out / "labels/train/rf_a.txt").read_text().split("\n")
    assert [l.split()[0] for l in lines if l] == ["0", "1"]  # men-at-work dropped
    assert dataset_stats(out)["train"]["cone"] == 1
