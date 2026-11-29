# Progress log (autonomous loop, RTX 5070 Ti machine)

Newest first. Each entry: what was tried, numbers, decision. Pictures live next to the runs (runs/<name>/).
Capsule figure, reference frame 15, 3000 points, 3 mm noise unless stated. "in5mm" = share of Gaussian samples
(2-sigma truncated) within 5 mm of the true surface; "on-patch" = point distance to its Gaussian's middle sheet
(best ~2.4 mm).

---

## 2026-11-29 · A1: bent surfels and a plane-based stick-out term (runs/A1)

**Why.** Handoff §2: samples lift off curved limbs (in5mm 0.41). Two independent causes were suspected:
(1) flat sheets cannot follow a limb's curvature, so fewer/longer Gaussians lift off;
(2) the old stick-out measured sample → *nearest data point* with a 5 mm allowance, but the data spacing is ~14 mm,
so the term mostly penalised tangential spread, not lift-off.

**What.**
- `bend=True`: each Gaussian carries 3 curvature numbers; its middle sheet is the paraboloid
  l0 = ½k1·l1² + ½k2·l2² + k12·l1·l2 in its own axes. The shear (l0,l1,l2) → (l0−h, l1, l2) has unit Jacobian,
  so the bent density is exactly normalised; k = 0 is the old flat Gaussian. Own units become
  ((l0−h)/s0, l1/s1, l2/s2), so step 5's "describe in own units, read back in frame j" carries over unchanged.
- `stick_mode="plane"`: distance of a sample to the local data plane (centroid + PCA normal of 8 nearest data
  points; data only) plus a tangential allowance of 2× the median spacing.

**Grid** (price × {flat, bent} × {nn, plane}), 12 fits in parallel, 156 s wall:

| run | m | on-patch | in5mm | sample mean / p90 (mm) |
|---|---|---|---|---|
| flat nn p10 (old default) | 65 | 4.50 | 0.42 | 9.3 / 21.5 |
| flat nn p5 | 95 | 3.40 | 0.53 | 7.3 / 17.4 |
| flat plane p10 | 70 | 3.80 | 0.63 | 5.0 / 10.4 |
| flat plane p5 | 95 | 3.18 | 0.71 | 4.3 / 8.8 |
| **bent nn p5** | **55** | **2.70** | **0.72** | 5.2 / 10.6 |
| bent nn p10 | 42 | 3.44 | 0.58 | 7.7 / 19.5 |
| bent plane (all prices) | 1 | — | — | failed: never split |

**Findings.** Bending is the biggest single win: on-patch 2.70 mm (target 2.4) with *fewer* Gaussians than
any flat setting. The plane term also helps (flat: 0.42 → 0.63 at p10). Bent + plane got stuck at one Gaussian:
a single 300 mm Gaussian may bend with up to 60 m⁻¹ and fold around the body, and the strict 3 mm plane term
then judges every first split as worse. → A2.

---

## 2026-11-29 · Setup on the 5070 Ti machine
- `.venv` with PyTorch 2.11 + CUDA 12.8 (Blackwell OK), numpy/scipy/matplotlib/imageio.
- Baseline reproduced: step 2 gives 65 Gaussians, on-patch 4.5 mm, in5mm 0.42 (handoff: 64 / 4.3 / 0.41).
- Bednarik protocol extracted from paper + code → `bednarik_benchmark.md`.
- Data: ANIM (5 Sumner sequences + walking cat from their repo) downloaded and preprocessed exactly like
  their `anim.py` (`anim_data.py`); AMA (10 mesh sequences) downloaded. DFAUST needs MPI registration (owner).
