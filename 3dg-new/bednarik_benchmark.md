# Bednarik et al. — benchmark facts (milestone C input)

Sources read 2026-11-29: arXiv 2104.06950v2 (ICCV'21, HTML), arXiv 2111.06838v1 (extended, HTML; partly
summarised, **verify against the PDF**), and the released code
https://github.com/bednarikjan/temporally_coherent_surface_reconstruction (`tcsr/evaluate/{metrics,eval,eval_dataset}.py`).

## Table 1 (ICCV) — mean ± std, OUR = Bednarik

| Dataset | Method | msL2 ↓ | mr ↓ | mAUC ↑ | CD ↓ |
|---|---|---|---|---|---|
| ANIM | AtlasNet | 18.40±24.82 | 0.78±2.85 | 96.28±1.56 | 0.09 |
| ANIM | CC | 33.84±54.13 | 2.21±4.75 | 87.96±7.76 | – |
| ANIM | **OUR** | **11.93±11.00** | **0.30±0.57** | **98.10±0.61** | 0.09 |
| AMA | AtlasNet | 86.80±91.28 | 2.90±6.18 | 70.07±15.31 | 0.30 |
| AMA | CC | 74.58±97.98 | 2.47±6.37 | 77.07±15.00 | – |
| AMA | **OUR** | **57.12±65.33** | **1.55±3.90** | **82.29±11.16** | 0.32 |
| DFAUST | AtlasNet | 31.74±43.46 | 0.90±2.95 | 91.88±5.84 | 0.34 |
| DFAUST | CC | 29.57±65.26 | 1.12±5.26 | 94.35±9.82 | – |
| DFAUST | **OUR** | **19.81±22.19** | **0.38±1.17** | **96.17±2.31** | 0.34 |

Extended version (2111.06838v1, summarised — verify): ANIM OUR 12.60 / 0.36 / 98.00; AMAa (rotation-aligned)
OUR 35.60 / 0.36 / 89.73; DFAUST OUR 18.38 / 0.35 / 96.75; AMA unaligned 49.59 / 0.99 / 84.04.
**Targets to beat (best of both versions):** ANIM 11.93 / 0.30 / 98.10; AMA 57.12 / 1.55 / 82.29 (AMAa 35.60 / 0.36 / 89.73);
DFAUST 18.38 / 0.35 / 96.75.

**Stress test (horse_collapse, camel_collapse), reported separately in the ICCV text:** OUR 21.54 / 0.96 / 94.52
(nrICP 47.50 / 3.32 / 82.48; AtlasNet 53.08 / 3.98 / 79.93). From a page summary, **verify against the PDF**.
The collapses are not part of ANIM's Table 1 mean; note that their loader's `sequences_all` lists all six together.

## Metric definitions — the released code differs from the paper formulas

- Paper: msL2 = mean **squared** distance; mr = (1/N²)ΣΣ 1[‖q_l−q_k‖² < ‖f(p_k)−q_k‖²]; mAUC = area under PCK in [0, 0.02].
- Code (`metrics.py`): `dist = (kpts_gt − kpts_p).square().sum(2)`; msL2 reported = mean of `dist.sqrt()` (Euclidean!),
  CSV column `sl2 (x1e3)`. Rank = `(dist[...,None] > dm_kgt2pc).sum(2) / N` (squared distances compared), ×100 → %.
  PCK: thresholds `linspace(0, 0.02, 100)` applied to **squared** distances; AUC = mean over the 100 steps, ×100 → %.
- Correspondence in their eval: GT point of A → nearest predicted point of A → same-UV predicted point of B →
  **nearest GT point of B** (`pts_reg`). So the prediction is an index into B's GT (registered) points.
- 500 pairs, unseeded `np.random.randint`; within one sequence; 3125 points requested (3120 used, 10 patches).
- Scale: each sequence uniformly scaled so the **first frame fits a unit cube** (stated for ANIM; check processing scripts for AMA/DFAUST).
- ± = std over per-point distances (msL2) or per-pair values (mr, AUC).
- Validation sequences excluded from reported means: cat (ANIM), crane (AMA), jumping_jacks (DFAUST).

## Exact protocol, read from their code (`tcsr/evaluate/eval.py`, `tcsr/data/data_loader.py`, `process_datasets/anim.py`)
- **Preprocessing (ANIM):** per mesh, 10k points sampled uniformly on the surface (pytorch3d `sample_points_from_meshes`).
  Whole sequence centred on the centroid of frame 0's **vertices** and divided by frame 0's largest bounding-box side.
  Saved: `pts_10k` (samples), `pts_gt` (all mesh vertices = the registration), faces, areas.
- **Method input per frame:** `N = 2500` points drawn at random from the 10k (`np.random.choice`, with replacement).
- **Ground truth for scoring:** ALL mesh vertices of the frame (`pts_reg`, `num_pts=0`); vertex k of A corresponds to vertex k of B.
  AMA: vertices truncated to the valid count `pts_gt_valid`.
- **Pairs:** 500 iterations; `idx = randint(len(ds))` over all frames of the sequence, then `idx2` uniform within the
  same sequence (`within_seq`), ≠ idx. Direction A→B only.
- **Prediction chain:** GT vertex of A → nearest predicted point of A → same identity in B → **nearest GT vertex of B**.
  So the answer is always a vertex of B. For us: GT vertex of A → our map A→B → snap to nearest GT vertex of B.
- **Metrics per pair:** d = Euclidean distance between predicted vertex and true vertex (same index).
  msL2 = mean d over all vertices and pairs (×1e3 in tables). rank = #{GT vertices l of B with ‖q_l − q_k‖² < d_k²} / N_B,
  mean (×100). PCK on **d²** at 100 thresholds linspace(0, 0.02); AUC = mean of PCK (×100).
  The ANIM numbers are therefore in units of the frame-0 bounding box (largest side = 1).
- Training config ANIM: neighbour pairs (max_frames 1), random rotation about y + translation augmentation, 200k iterations.

## Data
- ANIM: horse/camel/elephant gallop, horse/camel collapse — http://people.csail.mit.edu/sumner/research/deftransfer/data.html ; cat walk in their repo `data/`.
- AMA: 10 sequences, 3 subjects — https://people.csail.mit.edu/drdaniel/mesh_animation/
- DFAUST: 14 sequences × 10 subjects — https://dfaust.is.tue.mpg.de (registration + licence).
- Processing: `tcsr/process_datasets/<name>.py`. Training points 2500 per frame; AMA aligned by the vertical-axis rotation minimising Chamfer to the previous frame.

## Their cost
V100; 16.1 h per sequence (ICCV), 23.0 h (extended). Adam lr 1e-3, batch 4, 200k iterations, 10 patches, α_mc = 0.1.
