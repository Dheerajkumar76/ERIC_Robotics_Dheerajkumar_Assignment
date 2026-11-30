"""Geometry tests: project synthetic objects with a known camera, check distances come back."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from navperception.distance.camera import PinholeCamera, focal_from_hfov, focal_from_sensor
from navperception.distance.estimator import DistanceEstimator, ObjectPrior
from navperception.extras.bev import BirdsEyeView
from navperception.extras.stereo import depth_from_disparity, depth_uncertainty

PRIORS = {"cone": ObjectPrior(0.7, 0.36, True), "stop_sign": ObjectPrior(0.75, 0.75, False)}


def make_cam(pitch=0.0, h=1.25):
    return PinholeCamera(fx=1000, fy=1000, cx=640, cy=360, width=1280, height=720,
                         camera_height_m=h, pitch_deg=pitch)


def project(cam, x, y, z):
    """Level-frame point (Y down, origin at camera) -> pixel, honouring pitch."""
    t = cam.pitch_rad
    yc = y * math.cos(t) - z * math.sin(t)
    zc = y * math.sin(t) + z * math.cos(t)
    return cam.fx * x / zc + cam.cx, cam.fy * yc / zc + cam.cy, zc


def cone_box(cam, x, z, H=0.7, W=0.36):
    """Box of a cone standing on the ground at (x, z)."""
    u1, vb, _ = project(cam, x - W / 2, cam.camera_height_m, z)
    u2, _, _ = project(cam, x + W / 2, cam.camera_height_m, z)
    _, vt, _ = project(cam, x, cam.camera_height_m - H, z)
    return (u1, vt, u2, vb)


def test_focal_helpers():
    assert focal_from_sensor(4.0, 2.0) == pytest.approx(2000)
    assert focal_from_hfov(1280, 90) == pytest.approx(640)


@pytest.mark.parametrize("z", [4.0, 6.0, 10.0, 20.0])  # base visible (>3.5 m at 0 deg pitch)
@pytest.mark.parametrize("pitch", [0.0, 5.0])
def test_cone_distance_methods_agree(z, pitch):
    cam = make_cam(pitch)
    est = DistanceEstimator(cam, PRIORS)
    box = cone_box(cam, 0.0, z)
    r = est.estimate("cone", box)
    # ground method is exact for an on-ground object
    _, _, zc = project(cam, 0, cam.camera_height_m, z)
    assert r.estimates["ground"] == pytest.approx(zc, rel=1e-6)
    # size method is approximate under pitch (box height is foreshortened) but close
    assert r.estimates["size"] == pytest.approx(z, rel=0.06)
    assert r.method == "fused"
    assert r.distance_m == pytest.approx(z, rel=0.06)


def test_lateral_offset():
    cam = make_cam()
    est = DistanceEstimator(cam, PRIORS)
    r = est.estimate("cone", cone_box(cam, 3.0, 8.0))
    assert r.lateral_m == pytest.approx(3.0, rel=0.02)
    assert r.distance_m == pytest.approx(math.hypot(3, 8), rel=0.02)


def test_stop_sign_uses_size_only():
    cam = make_cam()
    est = DistanceEstimator(cam, PRIORS)
    z = 12.0
    _, vt, _ = project(cam, 0, -1.5, z)
    _, vb, _ = project(cam, 0, -1.5 + 0.75, z)
    r = est.estimate("Stop Sign", (600, vt, 660, vb))
    assert r.method == "size"
    assert r.depth_m == pytest.approx(z, rel=1e-6)


def test_resolution_scaling():
    cam = make_cam()
    est = DistanceEstimator(cam, PRIORS)
    box = np.array(cone_box(cam, 0, 6.0))
    r_full = est.estimate("cone", box, image_size=(1280, 720))
    r_half = est.estimate("cone", box / 2, image_size=(640, 360))
    assert r_half.distance_m == pytest.approx(r_full.distance_m, rel=1e-6)


def test_box_cut_by_image_bottom_skips_ground():
    cam = make_cam()
    est = DistanceEstimator(cam, PRIORS)
    r = est.estimate("cone", (600, 500, 700, 719.5))
    assert "ground" not in r.estimates and r.method == "size"


def test_unknown_class():
    r = DistanceEstimator(make_cam(), PRIORS).estimate("car", (0, 0, 10, 10))
    assert r.distance_m is None and r.method == "none"


def test_bev_matches_ground_method():
    cam = make_cam(pitch=4.0)
    bev = BirdsEyeView(cam)
    u, v, _ = project(cam, 1.5, cam.camera_height_m, 9.0)
    x, z = bev.image_to_ground(u, v)
    assert (x, z) == pytest.approx((1.5, 9.0), rel=1e-6)


def test_stereo():
    assert depth_from_disparity(50.0, 1000, 0.12) == pytest.approx(2.4)
    assert np.isinf(depth_from_disparity(0.0, 1000, 0.12))
    assert depth_uncertainty(10.0, 1000, 0.12, 0.25) == pytest.approx(100 / 120 * 0.25)
