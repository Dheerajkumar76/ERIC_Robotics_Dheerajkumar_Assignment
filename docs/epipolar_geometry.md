# Epipolar geometry: deriving the disparity–depth relation

## 1. Epipolar constraint (general case)

Two cameras with intrinsics `K`, `K'` and relative pose `(R, t)`. A 3-D point `P`
projects to `x` in the left image and `x'` in the right image (homogeneous pixels).
In normalised coordinates `x̂ = K⁻¹x`, `x̂' = K'⁻¹x'`, the vectors `x̂'`, `t` and
`R x̂` are coplanar (they all lie in the epipolar plane through both camera
centres and `P`), so

```
x̂'ᵀ [t]ₓ R x̂ = 0        E = [t]ₓ R          (essential matrix)
x'ᵀ F x = 0              F = K'⁻ᵀ E K⁻¹       (fundamental matrix)
```

For each `x`, `l' = F x` is the epipolar line on which `x'` must lie, so
correspondence search becomes 1-D.

## 2. Rectified stereo

After rectification both cameras have the same `K` (focal length `f` in pixels,
principal point `(cx, cy)`), `R = I`, and `t = (B, 0, 0)`: a pure horizontal
baseline `B`. Then

```
[t]ₓ = [[0, 0, 0], [0, 0, -B], [0, B, 0]]   ⇒   x̂'ᵀ E x̂ = B (ŷ' − ŷ) = 0   ⇒   y' = y
```

Epipolar lines are horizontal image rows: matching only needs to search along the
same row.

## 3. Disparity → depth

Take `P = (X, Y, Z)` in the left camera frame. The right camera is at `(B, 0, 0)`,
so in its frame `P = (X − B, Y, Z)`. Projecting:

```
u_L = f · X / Z + cx
u_R = f · (X − B) / Z + cx
```

Subtracting, the disparity is

```
d = u_L − u_R = f · B / Z
```

so

```
Z = f · B / d
```

(similar triangles: the baseline `B` relates to depth `Z` as disparity `d` relates
to focal length `f`). Then `X = (u_L − cx) · Z / f` and `Y = (v − cy) · Z / f`.

## 4. Depth resolution

Differentiating `Z = fB/d`:

```
∂Z/∂d = −f B / d² = −Z² / (f B)    ⇒    ΔZ ≈ Z² / (f B) · Δd
```

Depth error grows **quadratically** with distance. Example: `f = 1000 px`,
`B = 0.12 m`, sub-pixel matching `Δd = 0.25 px`:

| Z | ΔZ |
|---|----|
| 2 m | 0.008 m |
| 5 m | 0.05 m |
| 10 m | 0.21 m |
| 20 m | 0.83 m |

Design consequence for a robot: a wider baseline or longer focal length extends the
useful range, at the cost of a larger minimum depth (bigger disparity search
range) and more occlusion.

## 5. Link to the monocular method used in this project

The monocular size prior `Z = f · H / h` is the same similar-triangles relation,
with the known object height `H` playing the role of the baseline `B` and its
pixel height `h` playing the role of disparity `d`. It has the same error
behaviour: `ΔZ ≈ Z² / (f H) · Δh`. This is why distance error grows quickly for
small or far objects.

Code: `src/navperception/extras/stereo.py` (`depth_from_disparity`,
`depth_uncertainty`, `disparity_sgbm`, `object_depth`), tested in `tests/test_geometry.py`.
