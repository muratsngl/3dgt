"""Full pipeline on a real sequence (ANIM / AMA) and scoring with Bednarik's protocol.

  python run_real.py horse_gallop --tag R1 [--fitset k=v ...] [--trackset k=v ...] [--gif]
Steps: input = 2500 points per frame drawn from the 10k surface samples (as their loader) -> step 1 reference frame
-> step 2 batched GPU fit -> steps 3-4 propagation -> step 5 transfer of the GT vertices of A into B -> their metrics.
Ground truth (mesh vertices) is used only by bednarik_eval.
Writes runs/real/<seq>_<tag>.json / _pairs.png / _motion.gif / _corr.png.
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
import anim_data
import bednarik_eval as BE
import gaussians as G
from reference import choose_reference
from fit_reference import Config
from fit_gpu import fit_reference_gpu
from propagate import TrackConfig, propagate, Mapper

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("--tag", required=True)
ap.add_argument("--n_in", type=int, default=2500)
ap.add_argument("--pairs", type=int, default=500)
ap.add_argument("--fitset", nargs="*", default=[])
ap.add_argument("--trackset", nargs="*", default=[])
ap.add_argument("--mode", default="blend")
ap.add_argument("--gif", action="store_true")
ap.add_argument("--glob", action="store_true")
ap.add_argument("--rescale", type=int, default=1)
args = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "runs", "real")
os.makedirs(out, exist_ok=True)
base = os.path.join(out, f"{args.seq}_{args.tag}")
logf = open(base + ".log", "w")


def log(msg):
    print(msg, flush=True); logf.write(msg + "\n"); logf.flush()


def parse(obj, kvs):
    for kv in kvs:
        k, v = kv.split("=")
        tgt = obj
        if k.startswith("fit."):
            tgt, k = obj.fit, k[4:]
        typ = type(getattr(tgt, k))
        val = tuple(float(x) for x in v.split(",")) if typ is tuple else ((v.lower() == "true") if typ is bool else typ(v))
        setattr(tgt, k, val)


D = anim_data.load(args.seq)
verts, pts10k = D["verts"], D["pts10k"]
T = len(verts)
rng = np.random.default_rng(0)
Xs_raw = [p[rng.choice(len(p), args.n_in)] for p in pts10k]      # their loader: np.random.choice (with replacement)
X2500 = [p[np.random.default_rng(1).choice(len(p), 2500)] for p in pts10k[:5]]   # spacing reference for the rescale
if args.n_in >= len(pts10k[0]):                                   # R5: all samples of the frame (their training sees all of
    Xs_raw = [np.asarray(p) for p in pts10k]                      # them through per-iteration resampling)
# R2: rescale the data so its point spacing matches the capsule figure (13.2 mm), where every length constant of the method
# was tuned; predictions are scaled back before scoring. Uses the input points only.
from scipy.spatial import cKDTree as _T
spacing = float(np.median([np.median(_T(x).query(x, 2)[0][:, 1]) for x in X2500]))
f = 0.0132 / spacing if args.rescale else 1.0
Xs = [x * f for x in Xs_raw]
log(f"{args.seq}: {T} frames, {verts.shape[1]} vertices, {args.n_in} input points per frame; spacing {spacing:.4f}, scale x{f:.2f}")

t_all = time.time()
ref, info = choose_reference(Xs)
log(f"reference frame {ref} (candidates {info['candidates']})")
fcfg = Config(bend=True, count_factor=5.0, thin_rel=(0.1, 0.0))
parse(fcfg, args.fitset)
t0 = time.time()
P_ref, hist = fit_reference_gpu(Xs[ref], fcfg, log)
t_fit = time.time() - t0
tcfg = TrackConfig(fit=fcfg)
parse(tcfg, args.trackset)
t0 = time.time()
Ps, tinfo = propagate(Xs, P_ref, ref, tcfg, log)
if args.glob:
    from global_refine import GlobalConfig, refine
    Ps = refine(Xs, Ps, P_ref, tcfg, GlobalConfig(), log, ref)
t_track = time.time() - t0
t_method = time.time() - t_all
log(f"method time: fit {t_fit:.0f} s + track {t_track:.0f} s = {t_method:.0f} s total (incl. reference choice)")

mapper = Mapper(Xs, Ps, fcfg.bend, args.mode)
np.savez(base + "_tracks.npz", f=f, ref=ref, bend=fcfg.bend,
         **{f"{k}_{t}": Ps[t][i].numpy() for t in range(T) for i, k in enumerate(("mu", "d6", "log_s", "logit", "kraw"))})
self_err = [np.linalg.norm(mapper.transfer(verts[t] * f, t, t) / f - verts[t], axis=1).mean() * 1e3 for t in (0, ref, T - 1)]
log(f"self-transfer check (A->A, before snapping, x1e3): {np.round(self_err, 2).tolist()}")
pairs = BE.draw_pairs(T, args.pairs, seed=0)
res = {}
for name, fn in (("ours", lambda a, b, Y: mapper.transfer(Y * f, a, b) / f), ("stay", lambda a, b, Y: Y)):
    t0 = time.time()
    s = BE.evaluate(verts, fn, pairs)
    res[name] = s
    log(f"{name:5s}: {BE.fmt(s)}   ({time.time() - t0:.0f} s)")
json.dump(dict(seq=args.seq, tag=args.tag, m=int(P_ref[0].shape[0]), ref=ref, t_fit=t_fit, t_track=t_track,
               t_method=t_method, results={k: {kk: vv for kk, vv in v.items()} for k, v in res.items()},
               fit_config=str(fcfg), track_config=str(tcfg)), open(base + ".json", "w"), indent=1)

# ------------------------------------------------------------------ pictures
pp = res["ours"]["per_pair"]
fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
g = np.array([p["gap"] for p in pp])
ax[0].scatter(g, [p["msl2"] for p in pp], s=6, label="ours")
ax[0].scatter(g, [p["msl2"] for p in res["stay"]["per_pair"]], s=6, alpha=.4, label="stay")
ax[0].set_xlabel("frame gap |A-B|"); ax[0].set_ylabel("msL2 (x1e3)"); ax[0].set_yscale("log"); ax[0].legend()
ax[1].scatter([p["b"] for p in pp], [p["msl2"] for p in pp], s=6, c=[p["a"] for p in pp], cmap="viridis")
ax[1].axvline(ref, c="gray"); ax[1].set_xlabel("target frame B (colour = source A)"); ax[1].set_ylabel("msL2 (x1e3)")
th = np.linspace(0, 0.02, 100)
ax[2].plot(th, res["ours"]["pck"], label=f"ours AUC {res['ours']['auc']:.2f}")
ax[2].plot(th, res["stay"]["pck"], label=f"stay AUC {res['stay']['auc']:.2f}")
ax[2].set_xlabel("threshold on squared distance"); ax[2].set_ylabel("PCK"); ax[2].legend()
fig.suptitle(f"{args.seq} [{args.tag}]: {BE.fmt(res['ours'])}  | m={P_ref[0].shape[0]}, {t_method:.0f} s")
plt.tight_layout(); plt.savefig(base + "_pairs.png", dpi=85); plt.close(fig)

# correspondence picture: colour the vertices of the reference frame, carry the colours to other frames
c = verts[ref] - verts[ref].mean(0)
col = (c - c.min(0)) / (c.max(0) - c.min(0))
show = [0, T // 4, T // 2, (3 * T) // 4, T - 1]
ext = verts[ref].max(0) - verts[ref].min(0)
ax_h, ax_v = int(np.argmax(ext)), int(np.argsort(ext)[1])          # side view: longest axis horizontal
fig, ax = plt.subplots(2, len(show), figsize=(4.6 * len(show), 5.5))
from scipy.spatial import cKDTree
for k, t in enumerate(show):
    pred = mapper.transfer(verts[ref] * f, ref, t) / f
    idx = cKDTree(verts[t]).query(pred)[1]
    err = np.linalg.norm(verts[t][idx] - verts[t], axis=1)
    V = verts[t]
    ax[0, k].scatter(V[idx, ax_h], V[idx, ax_v], s=0.3, c=col[:, [0, 1, 2]].clip(0, 1))
    ax[0, k].set_title(f"frame {t}: colours carried from ref {ref}", fontsize=9)
    sc = ax[1, k].scatter(V[:, ax_h], V[:, ax_v], s=0.3, c=np.clip(err, 0, 0.05), cmap="turbo", vmin=0, vmax=0.05)
    ax[1, k].set_title(f"error per vertex (mean {err.mean() * 1e3:.1f} e-3)", fontsize=9)
    for a in ax[:, k]:
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
plt.colorbar(sc, ax=ax[1, :], fraction=0.02)
plt.savefig(base + "_corr.png", dpi=85, bbox_inches="tight"); plt.close(fig)

if args.gif:
    import imageio.v2 as imageio
    m = P_ref[0].shape[0]
    pal = plt.get_cmap("hsv")(np.linspace(0, 1, m, endpoint=False))[np.random.RandomState(0).permutation(m)]
    EPS = G.trunc_normal(48, 2.0, 5) * torch.tensor([0., 1., 1.])
    lo, hi = f * verts.reshape(-1, 3).min(0), f * verts.reshape(-1, 3).max(0)
    frames = []
    for t in range(T):
        mu, d6, log_s, logit, kraw = Ps[t]
        s = G.sizes(log_s)
        smp = G.sample_points(mu, G.rot6d_to_matrix(d6), s, EPS, G.curv(kraw, s) if fcfg.bend else None).numpy()
        cols = np.repeat(pal, smp.shape[1], 0); smp = smp.reshape(-1, 3)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
        for k, (i, j) in enumerate([(0, 1), (2, 1)]):
            ax[k].scatter(Xs[t][:, i], Xs[t][:, j], s=0.4, c="0.8")
            ax[k].scatter(smp[:, i], smp[:, j], s=0.8, c=cols)
            ax[k].set_xlim(lo[i], hi[i]); ax[k].set_ylim(lo[j], hi[j]); ax[k].set_aspect("equal")
            ax[k].set_title(f"frame {t}" + (" (reference)" if t == ref else ""))
        plt.tight_layout(); fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
    imageio.mimsave(base + "_motion.gif", frames, duration=0.1, loop=0)
log(f"saved {base}_*")
