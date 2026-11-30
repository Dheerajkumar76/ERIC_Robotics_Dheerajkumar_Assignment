# Distance estimation: method and error analysis

Camera frame: X right, Y down, Z forward. Pinhole projection:
`u = fx·X/Z + cx`, `v = fy·Y/Z + cy`, where `f_px = f_mm / pixel_size_mm`.

## Method 1: known object size (all classes)

An object of real height `H` that spans `h` pixels:

```
h = fy · H / Z     ⇒     Z = fy · H / h
```

Size priors come from `configs/objects.yaml`: a 28" cone is 0.70 m, a barrier 1.0 m,
and the face of a standard US stop sign is 0.75 m. Height is used in preference to
width because it changes less with viewing angle.

* Error: `ΔZ/Z = Δh/h + ΔH/H`. A ±2 px box error on a 20 px tall cone gives 10 %.
  A wrong size prior (e.g. a 0.45 m indoor cone) biases every estimate for that object.

## Method 2: ground-plane contact (cone, barrier)

The camera sits at height `h_c`, pitched down by `θ`. The bottom edge `v_b` of the box
is where the object meets the ground. The ray through `v_b` points `α = atan((v_b − cy)/fy)`
below the optical axis, so `θ + α` below the horizontal:

```
D = h_c / tan(θ + α)          (horizontal distance along the ground)
```

* Needs no size prior, so it is robust to cone size variation.
* Assumes flat ground and a known, fixed camera height and pitch.
* Undefined at or above the horizon. Very sensitive near the horizon:
  `∂D/∂v ≈ D² / (fy·h_c)`. With `fy = 1000` and `h_c = 1.25`, one pixel of error at
  20 m is about 0.3 m.
* It is skipped when the box touches the bottom image edge (the contact point is not
  visible) and for stop signs (mounted on poles).

## Fusion

With both estimates available they are combined by inverse-variance weighting.
The size method is given a 15 % relative σ. The ground method's σ is
`max(10 %, 2 px · ∂D/∂v)`. So up close the ground method dominates, and far away
(near the horizon) the size method does. The reported value is the range
`√(X² + Z²)` with `X = (u − cx)·Z/fx`.

## Resolution changes

Focal lengths and principal point scale linearly with image resolution.
`DistanceEstimator.estimate(..., image_size=(w, h))` rescales the intrinsics
automatically, so the same config works on resized frames.

## Validation

`tests/test_geometry.py` projects synthetic cones at known positions (with and without
camera pitch, with lateral offset) and checks that the following hold:
* the ground method recovers the exact depth
* the size method is within 6 % (box-height foreshortening under pitch)
* the BEV homography maps the contact point back to the same ground position

**To validate on the real robot:** place a cone at tape-measured distances
(2, 4, 6, 8, 10 m), record the estimates, and report mean absolute error per method.
