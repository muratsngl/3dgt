"""Step 0, part 2: how we score a correspondence (agreed definitions).

A "mapper" is any function  mapper(i, j) -> (idx, pred)
    idx  : (n_i,) int   index into frame j's points that each frame-i point is matched to   (AFTER snapping)
    pred : (n_i,3) or None   where each frame-i point lands in frame j before snapping        (BEFORE snapping)
Many-to-one is allowed (two frame-i points may share one frame-j point).

For every frame-i point we know, from ground truth, where that exact material point is in frame j
(data.true_position). All scores compare against that. Ground truth is used ONLY here.

Per pair (i, j) we report, in millimetres, over the points still visible in frame j:
    snap   : distance from the matched frame-j point to the true position          (main number)
    cont   : distance from the before-snapping position to the true position       (diagnostic, if pred given)
    floor  : distance from the frame-j point NEAREST to the true position           (best a snapped answer can do)
    for each: mean, median, 90th percentile, share within 1 / 2 / 5 cm
    right_part : share of points matched to a frame-j point of the same true body part (point level, not Gaussian level)
    hit        : share of frame-j points that receive at least one match (collapse check)
    hit_floor  : the same share for the ideal (floor) answer, for reference
    hidden     : how many frame-i points were left out because their material is buried in frame j
Pair sets: reference -> every frame (the drift picture), ~500 random pairs, neighbouring frames.
"""
import numpy as np
from scipy.spatial import cKDTree
from data import true_position, is_buried

THRESH_MM = (10, 20, 50)


def _stats(d_mm):
    out = dict(mean=float(d_mm.mean()), median=float(np.median(d_mm)), p90=float(np.percentile(d_mm, 90)))
    for t in THRESH_MM:
        out[f"in{t // 10}cm"] = float((d_mm <= t).mean())
    return out


def score_pair(seq, i, j, idx, pred=None):
    """Score one directed frame pair i -> j. Returns a flat dict."""
    Xj, part_i, part_j = seq["X"][j], seq["part"][i], seq["part"][j]
    truth = true_position(seq["rest"][i], part_i, seq["poses"], j)          # (n_i,3), noise-free
    vis = ~is_buried(truth, seq["poses"], j, part_i)
    idx = np.asarray(idx)

    floor_d, floor_idx = cKDTree(Xj).query(truth[vis])
    snap_d = np.linalg.norm(Xj[idx[vis]] - truth[vis], axis=1)

    row = dict(i=i, j=j, gap=abs(j - i), n=int(vis.sum()), hidden=int((~vis).sum()))
    for name, d in (("snap", snap_d), ("floor", floor_d)):
        row.update({f"{name}_{k}": v for k, v in _stats(1000 * d).items()})
    if pred is not None:
        cont_d = np.linalg.norm(np.asarray(pred)[vis] - truth[vis], axis=1)
        row.update({f"cont_{k}": v for k, v in _stats(1000 * cont_d).items()})
    row["right_part"] = float((part_j[idx[vis]] == part_i[vis]).mean())
    row["hit"] = len(np.unique(idx)) / len(Xj)
    row["hit_floor"] = len(np.unique(floor_idx)) / len(Xj)
    return row


# ------------------------------------------------------------------ pair sets
def pairs_from_reference(T, ref):
    return [(ref, j) for j in range(T) if j != ref]


def pairs_random(T, n=500, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        i, j = rng.integers(0, T, 2)
        if i != j:
            out.append((int(i), int(j)))
    return out


def pairs_neighbours(T):
    return [(f, f + 1) for f in range(T - 1)] + [(f + 1, f) for f in range(T - 1)]


# ------------------------------------------------------------------ running a mapper
def evaluate(seq, mapper, pairs):
    """Run the mapper on every pair and score it. Returns a list of per-pair dicts."""
    rows = []
    for i, j in pairs:
        idx, pred = mapper(i, j)
        rows.append(score_pair(seq, i, j, idx, pred))
    return rows


def summarize(rows):
    """Average every numeric field over pairs."""
    keys = [k for k in rows[0] if k not in ("i", "j")]
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys if all(k in r for r in rows)}


def print_summary(name, s):
    line = (f"{name:18s} snap mean={s['snap_mean']:6.1f} med={s['snap_median']:6.1f} p90={s['snap_p90']:6.1f} mm "
            f"<=1/2/5cm={s['snap_in1cm']:.2f}/{s['snap_in2cm']:.2f}/{s['snap_in5cm']:.2f} | "
            f"floor mean={s['floor_mean']:5.1f} | right-part={s['right_part']:.3f} hit={s['hit']:.2f} "
            f"(floor {s['hit_floor']:.2f}) hidden={s['hidden']:.0f}")
    if "cont_mean" in s:
        line += f" | cont mean={s['cont_mean']:6.1f}"
    print(line)


def plot_vs_gap(rows_by_name, ref, path):
    """Headline picture: snapped error (mean, with floor) against frame distance from the reference."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, rows in rows_by_name.items():
        rows = sorted(rows, key=lambda r: r["j"])
        js = [r["j"] for r in rows]
        ax[0].plot(js, [r["snap_mean"] for r in rows], "o-", ms=3, label=name)
        ax[1].plot(js, [r["right_part"] for r in rows], "o-", ms=3, label=name)
    any_rows = sorted(next(iter(rows_by_name.values())), key=lambda r: r["j"])
    ax[0].plot([r["j"] for r in any_rows], [r["floor_mean"] for r in any_rows], "k--", lw=1, label="floor")
    for a in ax:
        a.axvline(ref, c="gray", lw=0.8)
        a.set_xlabel("target frame (gray line = reference)")
    ax[0].set_ylabel("mean error after snapping (mm)"); ax[0].set_yscale("log")
    ax[1].set_ylabel("right-part rate")
    ax[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close(fig)
