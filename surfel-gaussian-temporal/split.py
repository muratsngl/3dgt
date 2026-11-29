"""Step 1 of the new pipeline: top-down splitting of ordinary 3D Gaussians on ONE frame (frame 0).

Start with ONE Gaussian around all points. Repeatedly try to split every Gaussian in two; keep a split
only when it lowers the loss by more than the price of one extra Gaussian.

Loss (everything in nats, so the terms can be added):
    L = NLL  +  lam_cov * COV  +  lam_m * m
  NLL  (points -> Gaussians, "accuracy"): -sum_i log sum_k pi_k N(p_i ; mu_k, Sigma_k)
  COV  (Gaussians -> points, "coverage"): N * sum_k pi_k * mean_s [ d(sample_ks, nearest point)^2 / (2 h^2) ]
        samples are drawn from each Gaussian (mu + R S eps, eps ~ N(0, I)); d is the distance to the closest data point.
        It punishes Gaussians that stick out of the surface (a fat Gaussian has samples far from every point).
  m    (count): lam_m nats per Gaussian. Default lam_m = 0.5 * 10 * ln(N)  (BIC: 10 free numbers per Gaussian).

No flatness prior: these are plain 3D Gaussians. (COV will push them thin along the surface normal anyway.)
Ground truth (capsule surface) is used ONLY for the evaluation numbers and pictures.
Untested code: run the smoke test first (see the chat message).
"""
import argparse
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
from gen import make_sequence, sample_frame, capsule_dist, PARTS
from fit import rot6d_to_matrix, purity, nmi, part_integrity

LOG_2PI = float(np.log(2 * np.pi))


# ------------------------------------------------------------------ Gaussian helpers (plain tensors)
# a Gaussian set is a tuple (mu (m,3), d6 (m,6), log_s (m,3), logit (m,))
def scales(log_s, floor):
    return torch.exp(torch.clamp(log_s, min=float(np.log(floor))))


def log_prob(X, P, floor):
    """log(pi_k N(x_i; mu_k, Sigma_k)) -> (n,m)   (same maths as fit.py, with an adjustable scale floor)."""
    mu, d6, log_s, logit = P
    R = rot6d_to_matrix(d6)
    s = scales(log_s, floor)
    u = torch.einsum("nmj,mjk->nmk", X[:, None, :] - mu[None], R) / s[None]
    logN = -0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[None] - 1.5 * LOG_2PI
    return logN + torch.log_softmax(logit, 0)[None]


def coverage(X, P, floor, S, h, gen):
    """COV term: how far (in units of h) the Gaussians' own samples are from the data, in nats."""
    mu, d6, log_s, logit = P
    m = len(mu)
    R = rot6d_to_matrix(d6)
    s = scales(log_s, floor)
    eps = torch.randn(m, S, 3, generator=gen)
    smp = mu[:, None, :] + torch.einsum("mjk,msk->msj", R, s[:, None, :] * eps)       # (m,S,3)
    flat = smp.reshape(-1, 3)
    d2 = (flat ** 2).sum(1, keepdim=True) + (X ** 2).sum(1)[None] - 2 * flat @ X.T    # squared distances
    d2 = torch.clamp(d2, min=0).min(1).values.reshape(m, S)                            # nearest data point
    pi = torch.softmax(logit, 0)
    return len(X) * (pi * d2.mean(1)).sum() / (2 * h * h)


def loss_terms(X, P, floor, lam_cov, S, h, gen):
    nll = -torch.logsumexp(log_prob(X, P, floor), 1).sum()
    cov = coverage(X, P, floor, S, h, gen)
    return nll, cov


def new_opt(P):
    return torch.optim.Adam([{"params": [P[0]], "lr": 3e-3}, {"params": [P[1]], "lr": 1e-2},
                             {"params": [P[2]], "lr": 2e-2}, {"params": [P[3]], "lr": 2e-2}])


def leaf(P):
    return tuple(t.detach().clone().requires_grad_(True) for t in P)


def gaussian_from_points(Pts, floor):
    """Mean / covariance of a point set -> (mu, d6, log_s). Eigenvectors = axes, sqrt(eigenvalues) = scales."""
    mu = Pts.mean(0)
    w, V = np.linalg.eigh(np.cov(Pts.T) + 1e-9 * np.eye(3))
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1
    s = np.sqrt(np.maximum(w, floor ** 2))
    d6 = np.concatenate([V[:, 0], V[:, 1]])
    return mu, d6, np.log(s)


def make_set(parts, logits=None):
    mu = torch.tensor(np.stack([p[0] for p in parts]), dtype=torch.float32)
    d6 = torch.tensor(np.stack([p[1] for p in parts]), dtype=torch.float32)
    ls = torch.tensor(np.stack([p[2] for p in parts]), dtype=torch.float32)
    lg = torch.zeros(len(parts)) if logits is None else torch.tensor(logits, dtype=torch.float32)
    return mu, d6, ls, lg


# ------------------------------------------------------------------ local fit + split proposal
def local_fit(Xk, P0, a, seed):
    """Refit a small Gaussian set on the points Xk only. Returns (final loss incl. count price, fitted set)."""
    P = leaf(P0)
    opt = new_opt(P)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(a.local_steps):
        opt.zero_grad()
        nll, cov = loss_terms(Xk, P, a.min_s, a.lam_cov, a.S, a.h, gen)
        (nll + a.lam_cov * cov).backward()
        opt.step()
    with torch.no_grad():                                       # same fresh samples for every decision
        g2 = torch.Generator().manual_seed(12345)
        nll, cov = loss_terms(Xk, P, a.min_s, a.lam_cov, 256, a.h, g2)
        total = nll + a.lam_cov * cov + a.lam_m * len(P[0])
    return float(total), tuple(t.detach() for t in P)


def propose_split(Xk_np, a, seed):
    """Two-means split of the points of one Gaussian -> initial set of 2 Gaussians (or None if a side is tiny)."""
    _, lab = kmeans2(Xk_np, 2, minit="++", seed=seed)
    if min((lab == 0).sum(), (lab == 1).sum()) < a.min_pts:
        return None
    return make_set([gaussian_from_points(Xk_np[lab == c], a.min_s) for c in (0, 1)])


# ------------------------------------------------------------------ evaluation (ground truth used here only)
def surf_dist(x, poses0):
    """Distance of world points to the true surface of the union of capsules at frame 0."""
    d = np.full(len(x), np.inf)
    for i, (_, _, _, A, B, r) in enumerate(PARTS):
        Tinv = np.linalg.inv(poses0[i])
        q = x @ Tinv[:3, :3].T + Tinv[:3, 3]
        d = np.minimum(d, capsule_dist(q, A, B, r))
    return np.abs(d)


def evaluate(X, P, a, poses0, dense, part, n_samp=100000):
    with torch.no_grad():
        lab = log_prob(X, P, a.min_s).argmax(1).numpy()
        pi = torch.softmax(P[3], 0)
        comp = torch.multinomial(pi, n_samp, replacement=True)
        R = rot6d_to_matrix(P[1])
        s = scales(P[2], a.min_s)
        eps = torch.randn(n_samp, 3)
        smp = (P[0][comp] + torch.einsum("njk,nk->nj", R[comp], s[comp] * eps)).numpy()
        # containment: is each true surface point inside some Gaussian's 2-sigma / 3-sigma ellipsoid?
        Dn = torch.tensor(dense, dtype=torch.float32)
        u = torch.einsum("nmj,mjk->nmk", Dn[:, None, :] - P[0][None], R) / s[None]
        md2 = (u ** 2).sum(-1).min(1).values.numpy()
    ds = surf_dist(smp, poses0)
    dd, _ = cKDTree(smp).query(dense)
    mixed = np.mean([np.bincount(part[lab == k]).max() / (lab == k).sum() < 0.9 for k in np.unique(lab)])
    return dict(m=len(P[0]), purity=purity(lab, part), nmi=nmi(lab, part), integ=part_integrity(lab, part), mixed=mixed,
                s_mean=ds.mean(), s_p95=np.percentile(ds, 95), s_in5mm=(ds < 0.005).mean(),
                cov1cm=(dd < 0.01).mean(), cov_mean=dd.mean(), in2=(md2 <= 4).mean(), in3=(md2 <= 9).mean(), labels=lab, samples=smp)


def palette(m):
    if m <= 10:
        return [plt.get_cmap("tab10")(i) for i in range(m)]
    if m <= 20:
        return [plt.get_cmap("tab20")(i) for i in range(m)]
    hues = plt.get_cmap("hsv")(np.linspace(0, 1, m, endpoint=False))
    return [tuple(hues[i]) for i in np.random.RandomState(0).permutation(m)]


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_pts", type=int, default=3000)
    ap.add_argument("--max_m", type=int, default=80, help="stop when this many Gaussians exist")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--lam_cov", type=float, default=1.0, help="weight of the coverage term")
    ap.add_argument("--lam_m", type=float, default=None, help="price of one Gaussian in nats (default BIC: 5*ln N)")
    ap.add_argument("--h", type=float, default=0.01, help="coverage length scale in meters")
    ap.add_argument("--S", type=int, default=48, help="samples per Gaussian in the coverage term")
    ap.add_argument("--min_s", type=float, default=0.003, help="scale floor in meters (~ the noise level)")
    ap.add_argument("--min_pts", type=int, default=20, help="a Gaussian must keep at least this many points")
    ap.add_argument("--local_steps", type=int, default=80)
    ap.add_argument("--refine_steps", type=int, default=60)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    if a.lam_m is None:
        a.lam_m = 5.0 * float(np.log(a.n_pts))

    g = lambda x: f"{x:g}"
    tag = (f"split_N{a.n_pts}_seed{a.seed}_maxm{a.max_m}_lc{g(a.lam_cov)}_lm{g(round(a.lam_m, 1))}"
           f"_h{g(a.h)}_S{a.S}_mins{g(a.min_s)}_minp{a.min_pts}_ls{a.local_steps}_rf{a.refine_steps}")
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(outdir, exist_ok=True)

    class Tee:
        def __init__(self, *st): self.st = st
        def write(self, x):
            for s_ in self.st: s_.write(x)
        def flush(self):
            for s_ in self.st: s_.flush()
    log_path = os.path.join(outdir, tag + ".txt")
    log_file = open(log_path, "w")
    sys.stdout = Tee(sys.stdout, log_file)
    print("run:", tag)
    print("all arguments:", vars(a), "\n")

    seq = make_sequence(T=40, n_pts=a.n_pts, seed=a.seed)
    X = torch.tensor(seq["X"][0], dtype=torch.float32)
    part = seq["part"][0]                                             # scoring only
    poses0 = seq["poses"][0]
    dense = sample_frame(seq["poses"], 0, 20000, np.random.default_rng(7), noise=0.0)[0]   # true surface, scoring only
    N = len(X)

    mu0, d60, ls0 = gaussian_from_points(X.numpy(), a.min_s)
    P = make_set([(mu0, d60, ls0)])
    P = tuple(t.detach() for t in P)
    history, snaps = [], []
    print(f"N={N} points, lam_m={a.lam_m:.1f} nats per Gaussian, lam_cov={a.lam_cov}, h={a.h} m, scale floor={a.min_s} m\n")

    for rnd in range(a.rounds + 1):
        # ---- hard assignment + global refinement of the current set
        with torch.no_grad():
            lab = log_prob(X, P, a.min_s).argmax(1)
            cnt = torch.bincount(lab, minlength=len(P[0])).clamp(min=1).float()
        P = leaf((P[0], P[1], P[2], torch.log(cnt)))
        opt = new_opt(P)
        gen = torch.Generator().manual_seed(1000 + rnd)
        for _ in range(a.refine_steps):
            opt.zero_grad()
            nll, cov = loss_terms(X, P, a.min_s, a.lam_cov, a.S, a.h, gen)
            (nll + a.lam_cov * cov).backward()
            opt.step()
        P = tuple(t.detach() for t in P)
        with torch.no_grad():
            g2 = torch.Generator().manual_seed(999)
            nll, cov = loss_terms(X, P, a.min_s, a.lam_cov, 256, a.h, g2)
        ev = evaluate(X, P, a, poses0, dense, part)
        ev.update(rnd=rnd, nll_pp=float(nll) / N, cov_pp=float(cov) / N, loss=float(nll + a.lam_cov * cov) + a.lam_m * len(P[0]))
        history.append(ev)
        snaps.append((rnd, ev["labels"].copy(), P[0].numpy().copy()))
        print(f"round {rnd:2d}: m={ev['m']:3d}  nll/pt={ev['nll_pp']:7.3f}  cov/pt={ev['cov_pp']:7.3f}  loss={ev['loss']:9.1f} | "
              f"samples->surface mean={1000 * ev['s_mean']:.1f} mm p95={1000 * ev['s_p95']:.1f} mm in5mm={ev['s_in5mm']:.2f} | "
              f"surface covered within 1cm of a sample={ev['cov1cm']:.3f}, inside 2sigma={ev['in2']:.3f}, inside 3sigma={ev['in3']:.3f} | purity={ev['purity']:.3f} mixed Gaussians={ev['mixed']:.2f}")
        if rnd == a.rounds or len(P[0]) >= a.max_m:
            break

        # ---- propose a split for every Gaussian, keep those that pay for themselves
        lab_np = ev["labels"]
        cands = []
        for k in range(len(P[0])):
            idx = np.where(lab_np == k)[0]
            if len(idx) < 2 * a.min_pts:
                continue
            Xk = X[idx]
            init2 = propose_split(Xk.numpy(), a, a.seed + 17 * rnd + k)
            if init2 is None:
                continue
            single = tuple(t[k:k + 1] for t in P[:3]) + (torch.zeros(1),)
            L1, _ = local_fit(Xk, single, a, 1 + k)
            L2, P2 = local_fit(Xk, init2, a, 2 + k)
            cands.append((L1 - L2, k, P2))
        good = sorted([c for c in cands if c[0] > 0], key=lambda c: -c[0])[: max(a.max_m - len(P[0]), 0)]
        print(f"         tried {len(cands)} splits, accepted {len(good)}"
              + (f" (best gain {good[0][0]:.1f} nats, worst accepted {good[-1][0]:.1f})" if good else ""))
        if not good:
            break
        drop = {c[1] for c in good}
        keep = [k for k in range(len(P[0])) if k not in drop]
        mu = torch.cat([P[0][keep]] + [c[2][0] for c in good])
        d6 = torch.cat([P[1][keep]] + [c[2][1] for c in good])
        ls = torch.cat([P[2][keep]] + [c[2][2] for c in good])
        P = (mu, d6, ls, torch.zeros(len(mu)))

    # ------------------------------------------------------------------ pictures
    ev = history[-1]
    cols = palette(ev["m"])
    pick = np.unique(np.linspace(0, len(snaps) - 1, min(len(snaps), 6)).astype(int))
    fig, axs = plt.subplots(2, max(len(pick), 4), figsize=(3.2 * max(len(pick), 4), 7.5))
    for j, i in enumerate(pick):
        rnd, lab_, mus = snaps[i]
        pal = palette(len(mus))
        ax = axs[0, j]
        ax.scatter(X.numpy()[:, 0], X.numpy()[:, 1], s=1.2, c=[pal[int(k)] for k in lab_])
        ax.scatter(mus[:, 0], mus[:, 1], marker="x", c="k", s=18)
        ax.set_title(f"round {rnd}: m={len(mus)}", fontsize=9); ax.set_aspect("equal")
    for j in range(len(pick), axs.shape[1]):
        axs[0, j].axis("off")
    axs[1, 0].scatter(dense[:, 0], dense[:, 1], s=0.4, c="0.8")
    axs[1, 0].scatter(ev["samples"][:4000, 0], ev["samples"][:4000, 1], s=0.6, c="r")
    axs[1, 0].set_title("samples from the Gaussians (red) vs true surface", fontsize=9); axs[1, 0].set_aspect("equal")
    r_ = [h_["rnd"] for h_ in history]
    axs[1, 1].plot(r_, [h_["m"] for h_ in history], "o-"); axs[1, 1].set_title("number of Gaussians", fontsize=9)
    axs[1, 2].plot(r_, [1000 * h_["s_mean"] for h_ in history], "o-", label="sample->surface (mm)")
    axs[1, 2].plot(r_, [100 * (1 - h_["cov1cm"]) for h_ in history], "s-", label="% surface NOT covered (1 cm)")
    axs[1, 2].legend(fontsize=7); axs[1, 2].set_title("geometry quality", fontsize=9)
    axs[1, 3].plot(r_, [h_["purity"] for h_ in history], "s-", label="purity")
    axs[1, 3].plot(r_, [h_["mixed"] for h_ in history], "o-", label="share of mixed Gaussians")
    axs[1, 3].legend(fontsize=7); axs[1, 3].set_title("do Gaussians straddle parts? (info only)", fontsize=9)
    for j in range(4, axs.shape[1]):
        axs[1, j].axis("off")
    plt.tight_layout()
    p1 = os.path.join(outdir, tag + ".png")
    plt.savefig(p1, dpi=90); plt.close(fig)
    print("saved", p1)
    print("saved", log_path)
    sys.stdout = sys.stdout.st[0]
    log_file.close()
