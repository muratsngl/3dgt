"""Step 2 test: fit Gaussians on the reference frame and check them against ground truth.

Reports (ground truth used for scoring only):
  count and why it stopped, run time
  coverage   : share of points within 3 sigma of their ASSIGNED Gaussian (the rule) and of ANY Gaussian (for reference)
  on the patch : HEADLINE for "points lie on their Gaussian": for every data point, its distance to the flat middle
                 sheet of its assigned Gaussian (the offset along that Gaussian's thinnest axis), in mm.
                 Noise alone gives about 2.4 mm on average (3 mm noise per axis), so ~2.4 mm is the best possible.
  surface-only: (background) share of Gaussian samples (within 2 sigma) within 5 mm of the true surface; mean and p90
  thinness   : distribution of every Gaussian's smallest size
  assignment : share of points whose nearest centre (world) differs from their assigned (most likely) Gaussian
Saves step2_gaussians.npz (for the next steps) and step2_fit.png.
Run:  python test_step2.py            (add --quick for a shorter smoke test)
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
import gaussians as G
from reference import choose_reference
from fit_reference import Config, fit_reference

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="few rounds, few steps: only checks that everything runs")
ap.add_argument("--n_pts", type=int, default=3000)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
log_path = os.path.join(here, "step2_log.txt")
log_file = open(log_path, "w")


def log(msg):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()


seq = data.make_sequence(T=40, n_pts=args.n_pts, seed=0)
ref, _ = choose_reference(seq["X"])
X = seq["X"][ref]
cfg = Config()
if args.quick:
    cfg.max_rounds, cfg.refine_steps, cfg.local_steps = 3, 10, 10
log(f"reference frame {ref}, {len(X)} points; config: {cfg}")

P, hist = fit_reference(X, cfg, log)

# ------------------------------------------------------------------ evaluation against ground truth
with torch.no_grad():
    mu, d6, log_s, logit = P
    R, s = G.rot6d_to_matrix(d6), G.sizes(log_s)
    Xt = torch.tensor(X, dtype=torch.float32)
    a = G.assign(Xt, P)                                               # agreed rule: most likely Gaussian
    U = G.own_units(Xt, mu, R, s)                                     # (n,m,3) own units w.r.t. every Gaussian
    u_all = U.norm(dim=-1)                                            # (n,m) sigmas to every Gaussian
    in_assigned = (u_all[torch.arange(len(X)), a] <= 3).float().mean().item()
    in_any = (u_all.min(1).values <= 3).float().mean().item()
    differ = (G.nearest_world(Xt, mu) != a).float().mean().item()
    # distance of each point to the flat middle sheet of its Gaussian = |offset along the thinnest axis| (in metres)
    thin_axis = s.argmin(1)                                           # (m,) which axis is thinnest
    ia = torch.arange(len(X))
    off = (U[ia, a, thin_axis[a]] * s[a, thin_axis[a]]).abs().numpy() * 1000   # mm
    EPS = G.trunc_normal(128, 2.0, 2)
    smp = (mu[:, None, :] + torch.einsum("mjk,msk->msj", R, s[:, None, :] * EPS[None])).reshape(-1, 3).numpy()
    sz = np.sort(1000 * s.numpy(), axis=1)                           # mm, ascending: [smallest, middle, largest]
ds = 1000 * data.surface_distance(smp, seq["poses"], ref)

log("\n=== step 2 result (ground truth used for scoring only) ===")
log(f"Gaussians: {len(mu)}   stopped because: {hist[-1]['stop']}   time: {hist[-1]['seconds']:.0f} s")
log(f"on the patch: point distance to its Gaussian's middle sheet mean = {off.mean():.1f} mm, median = {np.median(off):.1f} mm, "
    f"p90 = {np.percentile(off, 90):.1f} mm, max = {off.max():.1f} mm   (noise alone: about 2.4 mm mean)")
log(f"coverage: within 3 sigma of assigned Gaussian = {in_assigned:.3f}, of any Gaussian = {in_any:.3f}")
log(f"(background) surface-only: samples within 5 mm of true surface = {(ds <= 5).mean():.3f}; distance mean = {ds.mean():.1f} mm, "
    f"p90 = {np.percentile(ds, 90):.1f} mm, max = {ds.max():.1f} mm")
log(f"thinness: smallest size median = {np.median(sz[:, 0]):.1f} mm, p90 = {np.percentile(sz[:, 0], 90):.1f} mm, "
    f"share <= 4 mm = {(sz[:, 0] <= 4).mean():.2f}; largest size median = {np.median(sz[:, 2]):.1f} mm")
log(f"assignment: points whose nearest centre differs from their most likely Gaussian = {differ:.3f}")

np.savez(os.path.join(here, "step2_gaussians.npz"), ref=ref, mu=mu.numpy(), d6=d6.numpy(), log_s=log_s.numpy(),
         logit=logit.numpy())

# ------------------------------------------------------------------ picture
m = len(mu)
hues = plt.get_cmap("hsv")(np.linspace(0, 1, m, endpoint=False))
pal = hues[np.random.RandomState(0).permutation(m)]
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
for c, (i, j, name) in enumerate([(0, 1, "front"), (2, 1, "side")]):
    ax[0, c].scatter(X[:, i], X[:, j], s=1.5, c=pal[a.numpy()])
    ax[0, c].scatter(mu[:, i], mu[:, j], s=8, c="k", marker="x")
    ax[0, c].set_aspect("equal"); ax[0, c].set_title(f"points coloured by assigned Gaussian ({name}), m={m}")
dense = data.sample_frame(seq["poses"], ref, 20000, np.random.default_rng(7), noise=0.0)[0]
ax[0, 2].scatter(dense[:, 0], dense[:, 1], s=0.3, c="0.8")
far = ds > 5
ax[0, 2].scatter(smp[~far, 0], smp[~far, 1], s=0.5, c="tab:blue", label="sample within 5 mm")
ax[0, 2].scatter(smp[far, 0], smp[far, 1], s=0.8, c="tab:red", label="sample > 5 mm off")
ax[0, 2].set_aspect("equal"); ax[0, 2].legend(fontsize=8, markerscale=8); ax[0, 2].set_title("Gaussian samples vs true surface (grey)")
r = [h["round"] for h in hist]
ax[1, 0].plot(r, [h["m"] for h in hist], "o-"); ax[1, 0].set_title("number of Gaussians"); ax[1, 0].set_xlabel("round")
for k in ("stick", "thin", "cover"):
    ax[1, 1].plot(r, [h[k] for h in hist], "o-", ms=3, label=k)
ax[1, 1].plot(r, [h["explain"] for h in hist], "k--", label="explain"); ax[1, 1].legend(fontsize=8)
ax[1, 1].set_title("error terms per point"); ax[1, 1].set_xlabel("round")
ax[1, 2].hist(sz[:, 0], bins=30, alpha=.7, label="smallest size")
ax[1, 2].hist(sz[:, 2], bins=30, alpha=.7, label="largest size")
ax[1, 2].axvline(1000 * cfg.s0, c="k", ls="--", lw=1, label="s0 (free below)")
ax[1, 2].set_xlabel("mm"); ax[1, 2].legend(fontsize=8); ax[1, 2].set_title("Gaussian sizes")
plt.tight_layout()
plt.savefig(os.path.join(here, "step2_fit.png"), dpi=90)
log(f"saved step2_gaussians.npz, step2_fit.png, step2_log.txt in {here}")
log_file.close()
