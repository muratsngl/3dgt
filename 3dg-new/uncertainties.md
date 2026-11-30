# Uncertainties and later considerations

Decisions we took for now but want to revisit. Newest step first inside each section.
Status: **open** = not addressed yet, **watch** = check when the relevant step runs.

## Step 1 — reference frame

| # | Point | Why it matters | When to revisit | Status |
|---|---|---|---|---|
| 1.1 | **Touching limbs in the reference pose.** The rule picks the most typical pose, not a pose with limbs apart. | If an arm touches the torso in the reference frame, one Gaussian may span both and, with the count fixed, cannot split when they separate. | When splitting runs (step 2) and on DFAUST. | open |
| 1.2 | **The choice is fragile.** On the capsule sequence the top candidates differ by about 2% (52.4–53.4 mm). Resampling or noise could change the winner. | A different reference frame changes everything downstream. | Check how often the chosen frame changes under a different sampling seed. | watch |
| 1.3 | **The 2% near-tie margin is a guess.** | Too small: the edge-of-sequence problem returns. Too large: we pick a less typical pose. | After step 3, compare drift for a few margins. | open |
| 1.4 | **Only centring, no rotation alignment.** | Fine for the capsules (they barely turn). DFAUST subjects turn; Bednarik pre-align by a vertical-axis rotation. | When we move to DFAUST. | open |
| 1.5 | **Average vs worst-case ranking.** We chose "closest on average"; "smallest worst-case" picks different frames (37/18 here). | Worst-case may matter more if one hard frame drives the drift. | If drift is dominated by a few frames. | open |
| 1.6 | **Cost on long sequences.** All frame pairs are compared (40 frames: ~5 s). This grows with the square of the frame count. | DFAUST sequences have hundreds of frames. | On DFAUST: subsample points or frames. | open |

## Step 0 — data and scoring

| # | Point | Why it matters | When to revisit | Status |
|---|---|---|---|---|
| 0.1 | **Snapping floor is high (13.7 mm at 3000 points).** It comes from sampling gaps, not noise. | Snapped errors near the floor say little about the method. The before-snapping error has no floor. | When comparing methods; maybe raise the point count. | watch |
| 0.2 | **Capsule twist is invisible.** A twist of a limb about its own axis cannot be recovered from geometry. | Part of any error on the capsules is unrecoverable. | Confirm on asymmetric data (DFAUST). | open |
| 0.3 | **Capsules are rigid.** No skin stretch or clothing. | The test is easier than real data, especially for "shape can change". | DFAUST / AMA. | open |
| 0.4 | **Neighbouring frames are almost trivial** at full frame rate ("stay" is within ~6 mm of the floor). | Real differences only show on far-apart pairs. | Always read the reference→all and random-pair results first. | watch |

## Steps 3–6 — propagation, links, correspondence, global refinement

| # | Point | Why it matters | When to revisit | Status |
|---|---|---|---|---|
| 3.1 | **Links follow the surface (B3).** Data kNN graph, edges kept if offset from the tangent plane < 0.5 × length; Gaussians linked with ≥ 2 edges. | Euclidean links joined the two legs and blocked antiphase motion (error 58 → 25 mm when fixed). Threshold 0.5 and k = 8 are guesses; limbs that TOUCH in the reference frame (closer than the noise) would still be joined. | On ANIM/AMA (legs/arms touching in the reference pose). | watch |
| 3.2 | **Links cost surface quality.** No links: 80% of samples within 5 mm over all frames; with links 64%. | The surface requirement is non-negotiable. | B4: weaker/wider/more robust links. | open |
| 3.3 | **Strict-first links hurt** (c0 = 20 → 2 vs 2 throughout: 28.7 vs 25.3 mm). The handoff's "strict first, then relaxed" did not help in this form. | | If drift returns on real data. | watch |
| 3.4 | **Constant-velocity start and wider annealing did not help** (B2). The start was not the bottleneck. | | Real data with faster motion (ANIM gallops). | watch |
| 3.5 | **Torso twist is invisible** on capsules; the remaining torso sliding (~24 mm) is partly unrecoverable. | Sets a floor for the capsule numbers. | DFAUST/AMA. | open |

## Real data (milestones C–D)

| # | Point | Why it matters | When to revisit | Status |
|---|---|---|---|---|
| R.1 | **Sumner's archives contain a rest-pose `*-reference.obj`** (horse/camel/elephant gallop, horse/camel collapse). It sorts last; we DROP it (not an animation frame: 97e-3 mean vertex jump from the last frame). Bednarik's `anim.py` lists every .obj, so they may have kept it. | Changes frame counts (horse 49 → 48) and the pair set; pairs with the rest pose are much harder. | If our numbers are compared line by line with theirs; could run both. | watch |
| R.2 | **Data rescaled to the capsule point spacing (13.2 mm)** before the method, predictions scaled back. Uses the input points only. | All length constants were tuned on the capsules; ANIM is 2.2× finer. Without it the horse fit had 47 Gaussians and missed the lower legs. | If a dataset has very uneven density. | watch |
| R.3 | **Propagation along the pose graph (MST of step 1's Chamfer matrix)** instead of time order. | Gallop legs move more per frame than their thickness; similar poses one cycle apart are closer than consecutive frames (horse: 8.1 vs 15.1e-3). Horse msL2 60.7 → 30.8. Neutral on the capsules. | Non-periodic sequences (AMA). | watch |
| R.4 | **Our pair draw** uses numpy default_rng(0) (theirs: unseeded np.random). Same distribution, different pairs. | ± a little on every number. | — | accepted |
| R.5 | **ANIM mean = the 3 gallops** (cat is validation, the collapses are a separate stress test). Read from a summary of the paper; the released loader lists all six sequences together. | If Table 1 did include the collapses, our comparable R4 mean would be 27.2 / 1.47 / 91.8, not 22.3 / 1.13 / 93.7. | Check the PDF. | open |
| R.6 | **The reference frame differs between R5 variants and R4** (it depends on the input points), which mixes a second change into each comparison. | Elephant: 17 with 10k points, 28 with 2500 (first R5 attempt). | If R5 differences are small. | watch |

## Method-level (from the design discussion)

| # | Point | When to revisit | Status |
|---|---|---|---|
| M.1 | **One Gaussian or several per point** for carrying points between frames (seams at Gaussian borders vs smooth blending). | Correspondence step. | open |
| M.2 | **Neighbour links: how strict.** Must allow skin stretch but block sliding along limbs. | Neighbour-link step. | open |
| M.3 | **Motion spread is only in the loss**, never enforced; splits may or may not follow from it. Armpit Gaussians spanning two parts are allowed. | Splitting and refinement steps. | watch |
| M.4 | **Per-point correction offsets** for motion a single Gaussian cannot follow (loose clothing). Left out for now. | If errors on AMA demand it. | open |

## Step 2 — fitting on the reference frame

| # | Point | Why it matters | When to revisit | Status |
|---|---|---|---|---|
| 2.1 | **Assignment rule.** Nearest centre (world distance) was tried first: 25% of points disagreed with the best-covering Gaussian and only 83% were within 3 sigma of their assigned Gaussian (98% of any). **Changed to: most likely Gaussian** (same quantity as the explain term). | Likelihood includes the mixture weight, so a heavily weighted Gaussian can still win borderline points. | Check the coverage numbers of the next run. | watch |
| 2.2 | **Penalty weights all 1.** All terms are sums over points in the same units, so weight 1 is the neutral start. Balancing them by their values at the start was dropped: with one Gaussian the values are not representative and the likelihood term can be negative. | Weights decide the trade-off between thinness, coverage and count. | Tune from the per-term log of the first runs. | open |
| 2.3 | **Thinness free below 3 mm, scale 2 mm.** Guessed from the 3 mm noise. | At sharp edges (where capsules meet) a thin Gaussian cannot fit; the penalty may force extra splits there. | After the first runs (look at where Gaussians are thick). | watch |
| 2.4 | **Safety limit of 400 Gaussians** (memory, 8 GB). Not a design cap. | If it is ever hit, the count is no longer decided by the error function. | If a run stops at the limit. | watch |
| 2.5 | **Thinness dominates early on.** The first runs stopped at 1–2 Gaussians: one coarse blob pays ~300 per point for thinness against ~2–13 for the other terms, and the split test was unfair (parent already flattened, children fresh and fat). Fixed for now only by the fair test (children start no thicker than the parent). A length-dependent allowance (free thickness = max(3 mm, ~10% of the Gaussian's largest size)) was considered and NOT applied. | Thinness may still drown the fit terms in split decisions, so splits are judged mostly on who gets thinner. | If splitting still stops early or the count looks wrong. | watch |
| 2.6 | **Count price doubled** (10*ln N instead of 5*ln N) to keep the number of Gaussians down; first fair run gave 147. | Fewer Gaussians means longer patches, which lift off curved limbs (arms were the worst). | After the next run: compare count and on-the-patch distance. | watch |
| 2.8 | **Bent surfels (A1).** Paraboloid middle sheet, 3 curvature numbers per Gaussian, unit-Jacobian shear so the density stays normalised. Axis 0 is fixed as the normal (thinness acts on it). | Gives the best on-patch / on-surface numbers with fewer Gaussians. A paraboloid only approximates a circle near its vertex, so very wide patches around a thin limb still lift off at the edges. | If edge lift-off dominates on real data: limit the tangential size relative to 1/curvature. | watch |
| 2.9 | **Curvature limit (A2).** |k| ≤ min(60 m⁻¹, 1 rad / (2·largest tangential size)). | Without it a coarse Gaussian can fold around the body. The 1 rad angle is a guess. | If bent fits stop splitting early or limbs need tighter wraps. | watch |
| 2.10 | **Stick-out measures lift-off from the data plane (A1)** and, with `stick_sheet`, only for samples of the middle sheet (A2). The plane comes from 8 data neighbours (PCA), with no ground truth. | The plane through 8 neighbours is biased by ~3 mm on a 50 mm limb (sagitta) and noisy at sharp creases. | On real data (no noise, different density): scale k_plane and the tolerances with the point spacing. | watch |
| 2.7 | **Split eligibility limits the count.** In the 147 run only 12 of 147 Gaussians had enough points (2 x 12) to be tried. | The stop is then partly decided by min_pts, not by the error function. | If the count stops with few Gaussians eligible. | watch |
