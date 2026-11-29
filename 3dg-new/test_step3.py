"""Steps 3-5 test on the capsule figure: propagate the step-2 Gaussians through all frames, map points between frames
through them, and score (ground truth for scoring only).

  python test_step3.py --fit runs/A2/<tag>.npz --tag B1 [--set steps=300 sigma_link=0.01 ...]
Writes runs/B/<tag>_*.png / .gif / .json / .log:
  _drift.png   : error vs target frame (reference -> all), ours (hard, blend) vs stay and the floor; right-part rate
  _surface.png : per frame, share of Gaussian samples within 5 mm of the true surface, on-patch distance, link residual
  _motion.gif  : the tracked Gaussians (sheet samples coloured by identity) over the data, front and side
"""
import argparse
import json
import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
import metrics as M
import gaussians as G
from propagate import TrackConfig, propagate, Mapper
from eval_fit import evaluate_fit

ap = argparse.ArgumentParser()
ap.add_argument("--fit", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--out", default="runs/B")
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--gif", action="store_true")
ap.add_argument("--glob", action="store_true", help="step 6: global refinement of all frames together")
ap.add_argument("--gset", nargs="*", default=[], help="GlobalConfig fields")
args = ap.parse_args()
torch.set_num_threads(args.threads)
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, args.out)
os.makedirs(out, exist_ok=True)
base = os.path.join(out, args.tag)
logf = open(base + ".log", "w")


def log(msg):
    print(msg); logf.write(msg + "\n"); logf.flush()


seq = data.make_sequence(T=40, n_pts=3000, seed=0)
Tn = len(seq["X"])
F = np.load(os.path.join(here, args.fit))
ref = int(F["ref"])
bend = bool(F["bend"])
P_ref = tuple(torch.tensor(F[k]) for k in ("mu", "d6", "log_s", "logit", "kraw"))
fitcfg = json.load(open(os.path.join(here, args.fit).replace(".npz", ".json")))["config"]
cfg = TrackConfig()
for k, v in fitcfg.items():
    setattr(cfg.fit, k, v)
for kv in args.set:
    k, v = kv.split("=")
    if k.startswith("fit."):
        setattr(cfg.fit, k[4:], type(getattr(cfg.fit, k[4:]))(v))
    else:
        setattr(cfg, k, type(getattr(cfg, k))(v))
cfg.fit.thin_rel = tuple(cfg.fit.thin_rel) if isinstance(cfg.fit.thin_rel, list) else cfg.fit.thin_rel
log(f"fit {args.fit}: m={len(P_ref[0])}, ref={ref}, bend={bend}; {cfg}")

t0 = time.time()
Ps, info = propagate(seq["X"], P_ref, ref, cfg, log)
secs = time.time() - t0
log(f"propagation: {secs:.0f} s")
if args.glob:
    from global_refine import GlobalConfig, refine
    gcfg = GlobalConfig()
    for kv in args.gset:
        k, v = kv.split("=")
        setattr(gcfg, k, type(getattr(gcfg, k))(v))
    log(f"{gcfg}")
    t1 = time.time()
    Ps = refine(seq["X"], Ps, P_ref, cfg, gcfg, log, ref)
    secs += time.time() - t1

# ------------------------------------------------------------------ correspondence scores
from scipy.spatial import cKDTree
trees = [cKDTree(x) for x in seq["X"]]
mappers = {"ours_hard": Mapper(seq["X"], Ps, bend, "hard"), "ours_blend": Mapper(seq["X"], Ps, bend, "blend"),
           "stay": lambda i, j: (trees[j].query(seq["X"][i])[1], seq["X"][i])}
pair_sets = {"reference->all": M.pairs_from_reference(Tn, ref), "random 500": M.pairs_random(Tn, 500, seed=0),
             "neighbours": M.pairs_neighbours(Tn)}
summary, ref_rows = {}, {}
for pname, pairs in pair_sets.items():
    log(f"\n=== {pname} ({len(pairs)} pairs) ===")
    for name, f in mappers.items():
        rows = M.evaluate(seq, f, pairs)
        s = M.summarize(rows)
        summary[f"{pname}|{name}"] = s
        line = (f"{name:12s} snap mean={s['snap_mean']:6.1f} med={s['snap_median']:6.1f} p90={s['snap_p90']:6.1f} "
                f"| cont mean={s.get('cont_mean', float('nan')):6.1f} med={s.get('cont_median', float('nan')):6.1f} "
                f"| floor={s['floor_mean']:5.1f} | right-part={s['right_part']:.3f} hit={s['hit']:.2f}")
        log(line)
        if pname == "reference->all":
            ref_rows[name] = rows

# ------------------------------------------------------------------ surface requirement in every frame
surf = []
for t in range(Tn):
    r, _ = evaluate_fit(seq, t, seq["X"][t], Ps[t], bend)
    surf.append(dict(frame=t, samples_in5mm=r["samples_in5mm"], on_patch=r["on_patch_mean"], sheet_in5mm=r["sheet_in5mm"],
                     in3sigma=r["in3sigma_assigned"]))
log("\nsurface requirement over frames: samples within 5 mm mean={:.3f} min={:.3f}; on-patch mean={:.2f} max={:.2f} mm".format(
    np.mean([s["samples_in5mm"] for s in surf]), np.min([s["samples_in5mm"] for s in surf]),
    np.mean([s["on_patch"] for s in surf]), np.max([s["on_patch"] for s in surf])))
json.dump(dict(summary=summary, surface=surf, info={str(k): v for k, v in info.items()}, seconds=secs,
               config=str(cfg)), open(base + ".json", "w"), indent=1)
np.savez(base + "_tracks.npz", **{f"{k}_{t}": Ps[t][i].numpy() for t in range(Tn)
                                   for i, k in enumerate(("mu", "d6", "log_s", "logit", "kraw"))}, ref=ref, bend=bend)

# ------------------------------------------------------------------ pictures
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for name, rows in ref_rows.items():
    rows = sorted(rows, key=lambda r: r["j"])
    js = [r["j"] for r in rows]
    ax[0].plot(js, [r["snap_mean"] for r in rows], "o-", ms=3, label=f"{name} (snapped)")
    if name != "stay":
        ax[1].plot(js, [r["cont_mean"] for r in rows], "o-", ms=3, label=f"{name} (before snapping)")
    ax[2].plot(js, [r["right_part"] for r in rows], "o-", ms=3, label=name)
rows = sorted(ref_rows["stay"], key=lambda r: r["j"])
ax[0].plot([r["j"] for r in rows], [r["floor_mean"] for r in rows], "k--", lw=1, label="floor")
ax[1].plot([r["j"] for r in rows], [r["cont_mean"] for r in rows], "o-", ms=3, c="tab:green", label="stay")
for a in ax:
    a.axvline(ref, c="gray", lw=0.8); a.set_xlabel("target frame (gray = reference)"); a.legend(fontsize=8)
ax[0].set_ylabel("mean error after snapping (mm)"); ax[0].set_yscale("log")
ax[1].set_ylabel("mean continuous error (mm)"); ax[1].set_yscale("log")
ax[2].set_ylabel("right-part rate")
fig.suptitle(f"{args.tag}: reference -> every frame (drift picture)")
plt.tight_layout(); plt.savefig(base + "_drift.png", dpi=85); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(18, 4))
ax[0].plot([s["samples_in5mm"] for s in surf], "o-", ms=3, label="all samples"); ax[0].plot([s["sheet_in5mm"] for s in surf], "o-", ms=3, label="sheet samples")
ax[0].set_title("share of Gaussian samples within 5 mm of the true surface"); ax[0].legend(fontsize=8)
ax[1].plot([s["on_patch"] for s in surf], "o-", ms=3); ax[1].axhline(2.4, c="k", ls="--", lw=1); ax[1].set_title("on the patch, mean (mm)")
ax[2].plot([info[t]["link_res_mm"] if t in info else 0 for t in range(Tn)], "o-", ms=3); ax[2].set_title("median link residual (mm)")
for a in ax:
    a.axvline(ref, c="gray", lw=0.8); a.set_xlabel("frame")
plt.tight_layout(); plt.savefig(base + "_surface.png", dpi=85); plt.close(fig)

if args.gif:
    import imageio.v2 as imageio
    m = len(P_ref[0])
    pal = plt.get_cmap("hsv")(np.linspace(0, 1, m, endpoint=False))[np.random.RandomState(0).permutation(m)]
    EPS = G.trunc_normal(48, 2.0, 5) * torch.tensor([0., 1., 1.])
    frames = []
    for t in range(Tn):
        mu, d6, log_s, logit, kraw = Ps[t]
        s = G.sizes(log_s)
        smp = G.sample_points(mu, G.rot6d_to_matrix(d6), s, EPS, G.curv(kraw, s) if bend else None).numpy()
        cols = np.repeat(pal, smp.shape[1], 0)
        smp = smp.reshape(-1, 3)
        fig, ax = plt.subplots(1, 2, figsize=(9, 5.2))
        for c, (i, jx, name) in enumerate([(0, 1, "front"), (2, 1, "side")]):
            ax[c].scatter(seq["X"][t][:, i], seq["X"][t][:, jx], s=0.5, c="0.8")
            ax[c].scatter(smp[:, i], smp[:, jx], s=1.2, c=cols)
            ax[c].set_xlim(-0.8, 0.8) if i == 0 else ax[c].set_xlim(-0.5, 0.5)
            ax[c].set_ylim(-0.05, 1.85); ax[c].set_aspect("equal"); ax[c].set_title(f"{name}, frame {t}" + (" (reference)" if t == ref else ""))
        plt.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    imageio.mimsave(base + "_motion.gif", frames, duration=0.12, loop=0)
log(f"saved {base}_*")
