"""Scoring of a fitted Gaussian set on one frame against ground truth (scoring only, never used by the method).

Headline numbers for the surface-element requirement (handoff section 2):
  on_patch      : each data point's distance to the middle sheet (flat or bent) of its assigned Gaussian, mm
                  (noise alone gives ~2.4 mm mean with 3 mm noise per axis)
  samples_in5mm : share of Gaussian samples (truncated at 2 sigma) within 5 mm of the true surface; plus mean / p90
Also: count, coverage (3 sigma of assigned / any), size statistics, run time.
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
import gaussians as G


@torch.no_grad()
def evaluate_fit(seq, frame, X, P, bend, n_eval_samples=128):
    mu, d6, log_s, logit, kraw = P
    R, s = G.rot6d_to_matrix(d6), G.sizes(log_s)
    kappa = G.curv(kraw, s) if bend else None
    Xt = torch.tensor(X, dtype=torch.float32)
    a = G.assign(Xt, P)
    U = G.own_units(Xt, mu, R, s, kappa)
    u_all = U.norm(dim=-1)
    ia = torch.arange(len(X))
    normal_axis = torch.zeros(len(mu), dtype=torch.long) if bend else s.argmin(1)
    off = (U[ia, a, normal_axis[a]] * s[a, normal_axis[a]]).abs().numpy() * 1000
    EPS = G.trunc_normal(n_eval_samples, 2.0, 2)
    smp_m = G.sample_points(mu, R, s, EPS, kappa).numpy()               # (m,S,3)
    smp = smp_m.reshape(-1, 3)
    ds = 1000 * data.surface_distance(smp, seq["poses"], frame)
    ds_g = ds.reshape(len(mu), -1)
    sz = np.sort(1000 * s.numpy(), axis=1)
    kap = (kappa.abs().max(1).values.numpy() if bend else np.zeros(len(mu)))
    sheet = G.sample_points(mu, R, s, EPS * torch.tensor([0., 1., 1.]), kappa).numpy().reshape(-1, 3)
    dsh = 1000 * data.surface_distance(sheet, seq["poses"], frame)
    res = dict(m=int(len(mu)),
               on_patch_mean=float(off.mean()), on_patch_median=float(np.median(off)),
               on_patch_p90=float(np.percentile(off, 90)), on_patch_max=float(off.max()),
               in3sigma_assigned=float((u_all[ia, a] <= 3).float().mean()),
               in3sigma_any=float((u_all.min(1).values <= 3).float().mean()),
               samples_in5mm=float((ds <= 5).mean()), samples_mean=float(ds.mean()),
               samples_p90=float(np.percentile(ds, 90)), samples_max=float(ds.max()),
               thin_median=float(np.median(sz[:, 0])), thin_p90=float(np.percentile(sz[:, 0], 90)),
               large_median=float(np.median(sz[:, 2])), large_max=float(sz[:, 2].max()),
               curv_median=float(np.median(kap)),
               sheet_in5mm=float((dsh <= 5).mean()), sheet_mean=float(dsh.mean()))
    arrays = dict(a=a.numpy(), off=off, smp=smp, ds=ds, ds_g=ds_g, sz=sz, mu=mu.numpy(), kap=kap)
    return res, arrays


def plot_fit(seq, frame, X, res, arr, hist, title, path, s0_mm=3.0):
    """One-page picture of a fit: assignment, samples vs surface (front, side, left-arm close-up), histograms, history."""
    m = res["m"]
    pal = plt.get_cmap("hsv")(np.linspace(0, 1, m, endpoint=False))[np.random.RandomState(0).permutation(m)]
    dense = data.sample_frame(seq["poses"], frame, 20000, np.random.default_rng(7), noise=0.0)[0]
    smp, ds, a = arr["smp"], arr["ds"], arr["a"]
    fig, ax = plt.subplots(2, 4, figsize=(22, 10.5))
    ax[0, 0].scatter(X[:, 0], X[:, 1], s=1.5, c=pal[a])
    ax[0, 0].scatter(arr["mu"][:, 0], arr["mu"][:, 1], s=8, c="k", marker="x")
    ax[0, 0].set_title(f"points coloured by assigned Gaussian (front), m={m}")
    order = np.argsort(ds)
    for c, (i, j, name) in enumerate([(0, 1, "front"), (2, 1, "side")], start=1):
        ax[0, c].scatter(dense[:, i], dense[:, j], s=0.3, c="0.85")
        sc = ax[0, c].scatter(smp[order, i], smp[order, j], s=0.6, c=np.clip(ds[order], 0, 20), cmap="turbo", vmin=0, vmax=20)
        ax[0, c].set_title(f"Gaussian samples coloured by distance to true surface ({name}), mm")
    plt.colorbar(sc, ax=ax[0, 2], fraction=0.03)
    # close-up: left arm cross-section (points with x > 0.25), viewed along the arm (y-z plane)
    sel_d = dense[:, 0] > 0.25
    sel_s = smp[:, 0] > 0.25
    ax[0, 3].scatter(dense[sel_d, 2], dense[sel_d, 1], s=0.3, c="0.8")
    ax[0, 3].scatter(smp[sel_s, 2], smp[sel_s, 1], s=1.0, c=np.clip(ds[sel_s], 0, 20), cmap="turbo", vmin=0, vmax=20)
    ax[0, 3].set_title("left arm, viewed along the arm (z-y): samples vs surface")
    for k in range(4):
        ax[0, k].set_aspect("equal")
    ax[1, 0].hist(np.clip(ds, 0, 40), bins=80, color="tab:blue")
    ax[1, 0].axvline(5, c="k", ls="--", lw=1)
    ax[1, 0].set_title(f"sample distance to surface: within 5 mm = {res['samples_in5mm']:.2f}, "
                       f"mean {res['samples_mean']:.1f}, p90 {res['samples_p90']:.1f} mm")
    ax[1, 1].hist(np.clip(arr["off"], 0, 25), bins=60, color="tab:green")
    ax[1, 1].axvline(2.4, c="k", ls="--", lw=1)
    ax[1, 1].set_title(f"on the patch: mean {res['on_patch_mean']:.2f} mm (best ~2.4), p90 {res['on_patch_p90']:.1f}")
    ax[1, 2].hist(arr["sz"][:, 0], bins=30, alpha=.7, label="smallest size")
    ax[1, 2].hist(arr["sz"][:, 2], bins=30, alpha=.7, label="largest size")
    ax[1, 2].axvline(s0_mm, c="k", ls="--", lw=1, label="s0")
    ax[1, 2].set_xlabel("mm"); ax[1, 2].legend(fontsize=8); ax[1, 2].set_title("Gaussian sizes")
    if hist:
        r = [h["round"] for h in hist]
        ax[1, 3].plot(r, [h["m"] for h in hist], "ko-", ms=3, label="m (right axis)")
        a2 = ax[1, 3].twinx()
        for k in ("stick", "thin", "cover", "explain"):
            a2.plot(r, [h[k] for h in hist], "o-", ms=2, label=k)
        a2.legend(fontsize=7, loc="upper right"); ax[1, 3].set_xlabel("round")
        ax[1, 3].set_title("count (black) and error terms per point")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(path, dpi=80)
    plt.close(fig)
