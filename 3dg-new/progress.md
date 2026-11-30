# Progress log (autonomous loop, RTX 5070 Ti machine)

Newest first. Each entry: what was tried, numbers, decision. Pictures live next to the runs (runs/<name>/).
Capsule figure, reference frame 15, 3000 points, 3 mm noise unless stated. "in5mm" = share of Gaussian samples
(2-sigma truncated) within 5 mm of the true surface; "on-patch" = point distance to its Gaussian's middle sheet
(best ~2.4 mm).

---

## 2026-11-30 · R5 restarted; R4 logged; stress-test target added

R5's first attempt (2026-11-29 13:45, four jobs in parallel) was stopped for low system memory after about a minute:
no results. Rerun from scratch with `run_queue.py` (two jobs at a time, waits for 8 GB free). `run_real_all.py` also
defaults to two jobs now.

**R4 (2026-11-29): all ANIM sequences**, R3 settings, 2500 input points per frame.

| sequence | m | msL2 ↓ | rank ↓ | mAUC ↑ |
|---|---|---|---|---|
| horse gallop | 91 | 15.45 | 0.49 | 96.69 |
| camel gallop | 82 | 27.83 | 1.95 | 92.11 |
| elephant gallop | 91 | 23.72 | 0.96 | 92.44 |
| **mean, 3 gallops** (Bednarik 11.93 / 0.30 / 98.10) | | **22.33** | **1.13** | **93.74** |
| horse collapse | 85 | 38.58 | 2.23 | 87.21 |
| camel collapse | 78 | 30.30 | 1.73 | 90.74 |
| **mean, 2 collapses** (Bednarik stress test 21.54 / 0.96 / 94.52) | | **34.44** | **1.98** | **88.98** |
| cat walk (their validation) | 97 | 26.25 | 1.59 | 91.59 |

We are behind on both sets. Their ICCV text has ANIM = cat, horse, camel, elephant, with the two collapses as a separate
stress test, so the 3-gallop mean is the one to compare with Table 1. The stress-test target was missing from our notes.

---

## 2026-11-29 · R1–R3: first real data, horse gallop, Bednarik protocol (runs/real)

`run_real.py`: 2500 input points per frame drawn from the 10k samples (as their loader), step 1 → GPU fit →
propagation → transfer of A's GT vertices into B, snapped to B's nearest GT vertex → their metrics (`bednarik_eval.py`).

| run | change | m | msL2 ↓ | rank ↓ | mAUC ↑ |
|---|---|---|---|---|---|
| R1 | capsule settings as they are, + global refinement | 47 | 48.6 | 3.28 | 81.2 |
| R2a | data rescaled to capsule point spacing (×2.16) | 91 | 60.7 | 4.38 | 77.1 |
| R2b | + pose-graph (MST) propagation order | 91 | 30.8 | 1.69 | 90.2 |
| **R3** | **rescale + MST, no global refinement** | 91 | **18.5** | **0.86** | **95.2** |
| stay | nothing moves | – | 55.1 | 3.80 | 80.0 |
| Bednarik | ANIM mean (ICCV Table 1) | 10 patches | 11.93 | 0.30 | 98.10 |

Findings: (1) ANIM is 2.2× finer than the capsules; rescaling the data to the capsule spacing makes every tuned length
apply (more Gaussians on thin legs). (2) Gallop legs move more per frame than their thickness; propagating along the
minimum spanning tree of step 1's Chamfer matrix starts each frame from a similar pose one cycle away. (3) Global
refinement's acceleration penalty fights real fast motion (18.5 without vs 30.8 with) → off by default.
(4) The 49th "frame" was Sumner's rest pose (`*-reference.obj`), not animation → excluded (uncertainties R.1).
Remaining error: hindquarters, tail, lower legs.

---

## 2026-11-29 · B4–B6: link weight and propagation order on the capsules
Link weight 0.3 beats 1.0 on correspondence and surface (22.2 mm / 0.79 vs 25.3 / 0.64); 0.1 or a tighter robust
scale is worse (29 mm). MST order neutral on the capsules (random pairs 25.1 vs 25.6).

---

## 2026-11-29 · B3: surface-following links halve the error (runs/B/B3_*)

**Diagnosis (B2, `diag_drift.py`, ground truth for scoring only).** Tracked centre error split into tangential
(sliding) and normal (off surface), per body part. Legs: 70–100 mm sliding + 35–45 mm off surface; torso 62 mm sliding.
The torso only twists about its own axis (invisible on a capsule). The legs: the thighs are ~2 cm apart, so the
Euclidean K-nearest-centre links join left and right leg (47 left↔right limb links), and the legs swing in antiphase:
the links hold both legs near the reference pose. Constant-velocity starts and wider annealing (B2) changed nothing.

**Fix: `link_mode="surface"`.** Data-point kNN graph (k = 8) at the reference frame; an edge is kept only if it runs
along the surface (offset from each end's PCA tangent plane < 0.5 × edge length; an edge across a gap points along
the normal). Gaussians are linked when ≥ 2 kept edges join their points. Left↔right limb links 47 → 4; 206 links,
degree 3–10. Data only.

| run | ref→all snapped | cont | random snapped | right part | samples ≤5 mm mean/min |
|---|---|---|---|---|---|
| kNN links (B2 base) | 58.0 | 56.7 | 65.4 | 0.921 | 0.51 / 0.35 |
| surface links | 28.7 | 25.8 | 33.6 | 0.962 | 0.62 / 0.50 |
| **surface links, no strict phase (c0 = c = 2)** | **25.3** | **21.7** | **29.4** | 0.966 | 0.64 / 0.55 |
| surface + global refinement (step 6) | 26.7 | 23.5 | 31.2 | 0.964 | 0.63 / 0.54 |
| kNN + global refinement | 54.2 | 52.6 | 61.6 | 0.928 | 0.54 / 0.40 |
| no links | 56.5 | 55.1 | 62.0 | 0.923 | **0.80 / 0.77** |
| stay | 104.8 | 119.4 | 102.9 | 0.768 | – |

Per part after the fix (far frames, tangential): legs 17–29 mm (was 70–100), torso 24 (was 62).
**Open:** links cost surface quality (0.80 without links vs 0.64 with): some Gaussians at shoulders/armpits are
pulled into odd orientations. → B4 (link weight / width / robust scale).
Global refinement (`global_refine.py`, all 40 frames in one GPU batch, acceleration penalty) adds ~2 mm; 40 s.

---

## 2026-11-29 · B1: first propagation + correspondence (runs/B/B1_first_*)

Steps 3–5 implemented (`propagate.py`): frame-by-frame from the reference, annealed likelihood (τ 30 mm → 0),
ARAP-style neighbour links (place + relative rotation, Cauchy, strict → relaxed), size/curvature priors;
correspondence by own units in frame i → same Gaussian in frame j (never chained), hard or top-3 blend.
On the A2 fit (81 Gaussians): reference→all snapped **53.9 mm** (stay 104.8, floor 13.7), random 500 pairs 61.5
(stay 102.9); right-part 0.93 (stay 0.77). Blend ≈ hard (+0.3 mm better).
**Problem:** error grows with distance from the reference and follows the shape of the 'stay' curve: the legs
(feet move 5–10 cm per frame) are not followed; the fit degrades (explain −2.8 → −1.8 per point, samples within
5 mm 0.73 → 0.49). → B2 (constant-velocity start, wider annealing) and step 6 (global refinement).

---

## 2026-11-29 · A3: coarse-to-fine thinness + batched GPU fit (runs/A3) — milestone A met

**Diagnosis of the bent+plane failure.** Debugging the first split showed the thinness term (~300 nats/point for a
coarse blob vs ~20 for everything else) decides coarse splits: the single Gaussian has been flattened for 140 steps,
the pair's fresh children only 80, so "who got thin faster" wins (handoff note 2.5).
**Fix.** Two phases: free thickness max(s0, 0.1 × largest size) until no split pays off, then strict s0 and continue
splitting. The final count is decided under the strict rule.
**GPU.** `fit_gpu.py`: every optimisation is a batch of independent problems (padded points + mask); a split round
optimises all candidates at once. Same result as the CPU code (68 vs 68 Gaussians, same metrics), **25 s vs 183 s**.

| run | m | on-patch | in5mm | sheet in5mm | 3σ cover | time |
|---|---|---|---|---|---|---|
| **bent nn p5 (GPU) — new default** | **68** | **2.66** | **0.826** | 0.92 | 0.97 | 25 s |
| bent nn p5 (CPU) | 68 | 2.69 | 0.823 | 0.90 | 0.98 | 183 s |
| bent plane-sheet p5 | 74 | 2.60 | 0.823 | 0.91 | 0.97 | 116 s |
| bent nn p10 | 47 | 3.52 | 0.713 | 0.81 | 0.93 | 155 s |
| flat plane-sheet p5 | 85 | 3.51 | 0.685 | 0.80 | 0.95 | 203 s |

Leg lift-off (A1/A2) is gone (`runs/compare_A3.png`). Milestone A: on-patch 2.66 mm (best 2.4), 83% of samples
within 5 mm → met; the plane stick-out is not needed with bending + coarse-to-fine, kept as an option.

## 2026-11-29 · A2: curvature cap + stick on the middle sheet (runs/A2)
Bent+plane still stuck at 1 Gaussian. Best: bent nn p5 with cap, 81 Gaussians, on-patch 2.56, in5mm 0.73.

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
