#!/usr/bin/env python
"""Download public Roboflow Universe datasets in YOLOv8 format.

Needs a free Roboflow API key (https://app.roboflow.com/settings/api):
    export ROBOFLOW_API_KEY=xxxx
    python scripts/download_roboflow.py --out datasets/raw \
        --dataset object-detection-m0hrc/object-detection-traffic-signs/1:cones_barriers \
        --dataset roadworkwithdirectionalpanelsallobjects/roadwork_vpanels_all_objects/1:roadwork

Check each project page for the latest version number.
"""
import argparse
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("datasets/raw"))
    ap.add_argument("--dataset", action="append", required=True, help="workspace/project/version[:name]")
    ap.add_argument("--format", default="yolov8")
    a = ap.parse_args()

    from roboflow import Roboflow
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    for spec in a.dataset:
        ref, _, name = spec.partition(":")
        ws, proj, ver = ref.split("/")
        dst = a.out / (name or proj)
        rf.workspace(ws).project(proj).version(int(ver)).download(a.format, location=str(dst))
        print("downloaded", ref, "->", dst)


if __name__ == "__main__":
    main()
