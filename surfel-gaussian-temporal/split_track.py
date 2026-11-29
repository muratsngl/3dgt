"""Step 2: split Gaussians on frame 0, switch to ALL frames at m = m_switch, then keep splitting on pooled points.

Phase A (frame 0 only)  : start with one Gaussian, split greedily (same rule as split.py).
Switch (m = m_switch)   : copy the m Gaussians into every chosen frame, warm-start frame by frame, then optimise ALL
                          frames jointly (likelihood + coverage + cross-frame matching + acceleration + movement).
Phase B (all frames)    : keep splitting. A Gaussian's points from ALL frames are brought into its own local frame
                          (x_local = R_k(f)^T (p - mu_k(f))) and pooled; the split test runs on that pooled set.
                          Children inherit the parent's pose in every frame, so identity is kept by construction.

Samples ("consistent, error-bounded"): every Gaussian is sampled at the SAME fixed set of local coordinates u_j
(truncated to |u| <= trunc sigma, same for all Gaussians and all frames). Sample j of Gaussian k therefore means
the same place of the same Gaussian in every frame, and the sample cloud lies inside a bounded ellipsoid.

COV is a hinge: a sample costs nothing while it is within delta0 of the data, and max(d - delta0, 0)^2 / (2 h^2) beyond.

Losses (all frames f):  NLL_f + lam_cov * COV_f(hinge)  (+ lam_cross * cross + lam_smooth * accel + lam_move * move)
No point identity is used anywhere: points are unordered per frame; ground truth only scores and draws.
Untested code: run the smoke test first (see the chat message).
"""
import argparse
import copy
import os
import sys
from types import SimpleNamespace
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.spatial import cKDTree
from gen import make_sequence, sample_frame
from fit import rot6d_to_matrix, purity, LOG_2PI
from split import gaussian_from_points, make_set, surf_dist, palette, propose_split, leaf, new_opt
import track as trk

EYE6 = torch.tensor([[1., 0, 0, 0, 1, 0]])


# ------------------------------------------------------------------ model over F frames
class SeqModel(torch.nn.Module):
    """Per-frame center/rotation (F,m,.), shared scales and weights (m,.). Same interface track.py expects."""

    def __init__(self, mu, d6, log_s, logit, floor):
        super().__init__()
        self.mu = torch.nn.Parameter(mu.detach().clone())
        self.d6 = torch.nn.Parameter(d6.detach().clone())
        self.log_s = torch.nn.Parameter(log_s.detach().clone())
        self.logit_pi = torch.nn.Parameter(logit.detach().clone())
        self.floor = floor

    @staticmethod
    def from_P(P, F, floor):
        return SeqModel(P[0][None].repeat(F, 1, 1), P[1][None].repeat(F, 1, 1), P[2], P[3], floor)

    def scales(self):
        return torch.exp(torch.clamp(self.log_s, min=float(np.log(self.floor))))

    def rot(self):
        F, m = self.mu.shape[:2]
        return rot6d_to_matrix(self.d6.reshape(F * m, 6)).reshape(F, m, 3, 3)

    def log_prob_frame(self, f, X, R):
        s = self.scales()
        u = torch.einsum("nmj,mjk->nmk", X[:, None, :] - self.mu[f][None], R[f]) / s[None]
        logN = -0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[None] - 1.5 * LOG_2PI
        return logN + torch.log_softmax(self.logit_pi, 0)[None]

    def P_frame(self, f):
        return (self.mu[f].detach(), self.d6[f].detach(), self.log_s.detach(), self.logit_pi.detach())


@torch.no_grad()
def set_logits(model, Xs):
    """mixture weights = share of points each Gaussian holds (all frames)."""
    R = model.rot()
    cnt = torch.zeros(model.mu.shape[1])
    for f in range(len(Xs)):
        cnt += torch.bincount(model.log_prob_frame(f, Xs[f], R).argmax(1), minlength=model.mu.shape[1]).float()
    model.logit_pi.copy_(torch.log(cnt.clamp(min=1)))


# ------------------------------------------------------------------ fixed local samples + coverage
def trunc_normal(S, r, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    while len(out) < S:
        e = torch.randn(3, generator=g)
        if e.norm() <= r:
            out.append(e)
    return torch.stack(out)


def coverage_pp(X, mu, R, s, pi, EPS, h, delta0):
    """per-point precision cost (nats): sum_k pi_k * mean_j max(d_kj - delta0, 0)^2 / (2h^2),
    d_kj = distance of sample j of Gaussian k to the nearest data point.
    Hinge: free while a sample is within the error bound delta0, quadratic beyond it."""
    smp = mu[:, None, :] + torch.einsum("mjk,msk->msj", R, s[:, None, :] * EPS[None])
    flat = smp.reshape(-1, 3)
    d2 = (flat ** 2).sum(1, keepdim=True) + (X ** 2).sum(1)[None] - 2 * flat @ X.T
    d2 = torch.clamp(d2, min=0).min(1).values.reshape(len(mu), -1)
    over = torch.clamp(torch.sqrt(d2 + 1e-12) - delta0, min=0)                          # distance beyond the bound
    return (pi * (over ** 2).mean(1)).sum() / (2 * h * h)


def terms_sum(X, P, floor, EPS, h, delta0, ref=None):
    """(NLL, COV) as sums over the points of X, for a single frame / local set given as a tuple P.
    ref: points the precision hinge measures its distances to (default X). A local fit passes the cell's neighbourhood here,
    so a sample that reaches into a neighbouring cell is not charged as 'far from the data'."""
    mu, d6, log_s, logit = P
    R = rot6d_to_matrix(d6)
    s = torch.exp(torch.clamp(log_s, min=float(np.log(floor))))
    u = torch.einsum("nmj,mjk->nmk", X[:, None, :] - mu[None], R) / s[None]
    lp = -0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[None] - 1.5 * LOG_2PI + torch.log_softmax(logit, 0)[None]
    nll = -torch.logsumexp(lp, 1).sum()
    cov = len(X) * coverage_pp(X if ref is None else ref, mu, R, s, torch.softmax(logit, 0), EPS, h, delta0)
    return nll, cov


def local_fit(Xk, P0, a, lam_m, EPS, EPS_dec, ref=None):
    """Refit a small set on Xk with the sample set EPS; judge the result with the larger, fixed set EPS_dec.
    (With few samples the coverage of a big Gaussian is lumpy, so the split decision must not rely on them.)
    Returns (loss incl. count price, fitted set)."""
    P = leaf(P0)
    opt = new_opt(P)
    for _ in range(a.local_steps):
        opt.zero_grad()
        nll, cov = terms_sum(Xk, P, a.min_s, EPS, a.h, a.delta0, ref)
        (nll + a.lam_cov * cov).backward()
        opt.step()
    with torch.no_grad():
        nll, cov = terms_sum(Xk, P, a.min_s, EPS_dec, a.h, a.delta0, ref)
        return float(nll + a.lam_cov * cov) + lam_m * len(P[0]), tuple(t.detach() for t in P)


# ------------------------------------------------------------------ evaluation (ground truth used here only)
@torch.no_grad()
def eval_frame(model, f, ctx, a):
    R = model.rot()
    X = ctx.Xs[f]
    s = model.scales()
    lab = model.log_prob_frame(f, X, R).argmax(1).numpy()
    nll_pp = float(-torch.logsumexp(model.log_prob_frame(f, X, R), 1).mean())
    cov_pp = float(coverage_pp(X, model.mu[f], R[f], s, torch.softmax(model.logit_pi, 0), ctx.EPS, a.h, a.delta0))
    smp = (model.mu[f][:, None, :] + torch.einsum("mjk,msk->msj", R[f], s[:, None, :] * ctx.EPS_eval[None])).reshape(-1, 3).numpy()
    ds = surf_dist(smp, ctx.poses[ctx.frame_ids[f]])
    dd, _ = cKDTree(smp).query(ctx.dense[f])
    D = torch.tensor(ctx.dense[f], dtype=torch.float32)
    u = torch.einsum("nmj,mjk->nmk", D[:, None, :] - model.mu[f][None], R[f]) / s[None]
    md2 = (u ** 2).sum(-1).min(1).values.numpy()
    part = ctx.parts[f]
    mixed = float(np.mean([np.bincount(part[lab == k]).max() / (lab == k).sum() < 0.9 for k in np.unique(lab)]))
    out = dict(f=f, m=model.mu.shape[1], nll_pp=nll_pp, cov_pp=cov_pp, s_mean=ds.mean(), s_p99=np.percentile(ds, 99),
               s_max=ds.max(), in_delta=(ds <= a.delta).mean(), cov1cm=(dd < 0.01).mean(),
               in2=(md2 <= 4).mean(), in3=(md2 <= 9).mean(), purity=purity(lab, part), mixed=mixed, labels=lab)
    if f > 0:                                     # tracking drift in rest space (info only; see the limb-axis caveat)
        lab0 = model.log_prob_frame(0, ctx.Xs[0], R).argmax(1).numpy()
        dr = []
        for k in range(model.mu.shape[1]):
            i0, i1 = lab0 == k, lab == k
            if i0.sum() >= 5 and i1.sum() >= 5:
                dr.append(np.linalg.norm(ctx.rests[0][i0].mean(0) - ctx.rests[f][i1].mean(0)))
        out["drift_med"] = float(np.median(dr)) if dr else float("nan")
        out["drift_p90"] = float(np.percentile(dr, 90)) if dr else float("nan")
    return out


def summarize(model, ctx, a, frames):
    ev = [eval_frame(model, f, ctx, a) for f in frames]
    g = lambda key, fn: fn([e[key] for e in ev if key in e])
    return dict(m=model.mu.shape[1], nll_pp=g("nll_pp", np.mean), cov_pp=g("cov_pp", np.mean),
                s_mean=g("s_mean", np.mean), s_p99=g("s_p99", np.max), s_max=g("s_max", np.max),
                in_delta=g("in_delta", np.min), cov1cm=g("cov1cm", np.min), in2=g("in2", np.min), in3=g("in3", np.min),
                purity=g("purity", np.mean), mixed=g("mixed", np.mean),
                drift_med=g("drift_med", np.mean) if any("drift_med" in e for e in ev) else float("nan"),
                drift_p90=g("drift_p90", np.max) if any("drift_p90" in e for e in ev) else float("nan"))


def log_line(tag, rnd, S):
    print(f"{tag} {rnd:2d}: m={S['m']:3d} nll/pt={S['nll_pp']:6.2f} cov/pt={S['cov_pp']:6.2f} | sample->surface mean={1000 * S['s_mean']:.1f} mm "
          f"p99={1000 * S['s_p99']:.1f} max={1000 * S['s_max']:.1f} | within bound={S['in_delta']:.2f} inside2s={S['in2']:.3f} inside3s={S['in3']:.3f} "
          f"| purity={S['purity']:.3f} mixed={S['mixed']:.2f} | rest-drift med={1000 * S['drift_med']:.0f} mm p90={1000 * S['drift_p90']:.0f} mm")


# ------------------------------------------------------------------ phase A: frame 0 only
def phase_a(ctx, a, snaps, hist):
    X = ctx.Xs[0]
    N = len(X)
    P = tuple(t.detach() for t in make_set([gaussian_from_points(X.numpy(), a.min_s)]))
    for rnd in range(a.rounds_a + 1):
        with torch.no_grad():
            lab = trk_lab(P, X, a.min_s)
            cnt = torch.bincount(lab, minlength=len(P[0])).clamp(min=1).float()
        P = leaf((P[0], P[1], P[2], torch.log(cnt)))
        opt = new_opt(P)
        for _ in range(a.refine_steps):
            opt.zero_grad()
            nll, cov = terms_sum(X, P, a.min_s, ctx.EPS, a.h, a.delta0)
            (nll + a.lam_cov * cov).backward()
            opt.step()
        P = tuple(t.detach() for t in P)
        model = SeqModel.from_P(P, 1, a.min_s)
        S = summarize(model, ctx, a, [0])
        log_line("A round", rnd, S)
        hist.append(("A", rnd, S))
        snaps.append(("A", rnd, S["m"], eval_frame(model, 0, ctx, a)["labels"], P[0].numpy().copy()))
        if len(P[0]) >= a.m_switch or rnd == a.rounds_a:
            return P
        lab_np = snaps[-1][3]
        cands = []
        for k in range(len(P[0])):
            idx = np.where(lab_np == k)[0]
            if len(idx) < 2 * a.min_pts:
                continue
            Xk = X[idx]
            init2 = propose_split(Xk.numpy(), a, a.seed + 17 * rnd + k)
            if init2 is None:
                continue
            L1, _ = local_fit(Xk, tuple(t[k:k + 1] for t in P[:3]) + (torch.zeros(1),), a, a.lam_m, ctx.EPS_local, ctx.EPS_eval, ref=X)
            L2, P2 = local_fit(Xk, init2, a, a.lam_m, ctx.EPS_local, ctx.EPS_eval, ref=X)
            cands.append((L1 - L2, k, P2))
        good = sorted([c for c in cands if c[0] > 0], key=lambda c: -c[0])[: a.m_switch - len(P[0])]
        print(f"         tried {len(cands)} splits, accepted {len(good)}" + (f" (best gain {good[0][0]:.1f})" if good else "")
              + f"  gains(nats)={[int(round(c[0])) for c in sorted(cands, key=lambda c: -c[0])[:8]]}")
        if not good:
            return P
        drop = {c[1] for c in good}
        keep = [k for k in range(len(P[0])) if k not in drop]
        P = (torch.cat([P[0][keep]] + [c[2][0] for c in good]), torch.cat([P[1][keep]] + [c[2][1] for c in good]),
             torch.cat([P[2][keep]] + [c[2][2] for c in good]), torch.zeros(len(keep) + 2 * len(good)))
    return P


def trk_lab(P, X, floor):
    mu, d6, log_s, logit = P
    R = rot6d_to_matrix(d6)
    s = torch.exp(torch.clamp(log_s, min=float(np.log(floor))))
    u = torch.einsum("nmj,mjk->nmk", X[:, None, :] - mu[None], R) / s[None]
    return (-0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[None] + torch.log_softmax(logit, 0)[None]).argmax(1)


# ------------------------------------------------------------------ joint optimisation over all frames
def joint(model, ctx, a, sigmas, steps, tag=""):
    Xs, F, EPS = ctx.Xs, len(ctx.Xs), ctx.EPS
    pairs = []
    for off in a.offsets:
        for f in range(F - off):
            pairs += [(f, f + off), (f + off, f)]
    opt = torch.optim.Adam([{"params": [model.mu], "lr": a.lr_mu},
                            {"params": [model.d6, model.log_s, model.logit_pi], "lr": a.lr_rot}])
    mean_n = float(np.mean([len(x) for x in Xs]))
    mass = float("nan")
    for sg in sigmas:
        items, _, mass = trk.e_step(model, Xs, pairs, float(sg), a.eps, a.rho, a.sk_iters)
        for _ in range(steps):
            opt.zero_grad()
            nll_t = cov_t = 0.0
            for f in range(F):                        # one frame at a time: gradients add up, memory stays small
                Rf = {f: rot6d_to_matrix(model.d6[f])}
                nll = -torch.logsumexp(model.log_prob_frame(f, Xs[f], Rf), 1).mean()
                cov = coverage_pp(Xs[f], model.mu[f], Rf[f], model.scales(), torch.softmax(model.logit_pi, 0), EPS, a.h, a.delta0)
                ((nll + a.lam_cov * cov) / F).backward()
                nll_t += nll.item() / F
                cov_t += cov.item() / F
            R = model.rot()
            cross = torch.zeros(())
            for f, g, k, I, J, plan in items:
                Rel = R[g, k] @ R[f, k].T
                x = model.mu[g, k] + (Xs[f][I] - model.mu[f, k]) @ Rel.T
                C = ((x[:, None, :] - Xs[g][J][None]) ** 2).sum(-1) / float(sg) ** 2
                cross = cross + (plan * C).sum()
            cross = cross / (max(len(pairs), 1) * mean_n)
            smooth = move = torch.zeros(())
            if F > 2:
                a_mu = (model.mu[2:] - 2 * model.mu[1:-1] + model.mu[:-2]) / 0.03
                a_R = R[2:] - 2 * R[1:-1] + R[:-2]
                smooth = (a_mu ** 2).sum(-1).mean() + (a_R ** 2).sum((-1, -2)).mean()
            d_mu = (model.mu[1:] - model.mu[:-1]) / 0.03
            d_R = R[1:] - R[:-1]
            move = (d_mu ** 2).sum(-1).mean() + (d_R ** 2).sum((-1, -2)).mean()
            (a.lam_cross * cross + a.lam_smooth * smooth + a.lam_move * move).backward()
            opt.step()
        print(f"  {tag}joint sigma={sg:.3f}  nll={nll_t:6.3f} cov={cov_t:6.3f} cross={cross.item():6.3f} "
              f"smooth={smooth.item():6.3f} move={move.item():6.3f} matched-mass={mass:.2f}")
    return mass


# ------------------------------------------------------------------ phase B: split on pooled points
@torch.no_grad()
def pooled_local(model, Xs):
    R = model.rot()
    m = model.mu.shape[1]
    pools = [[] for _ in range(m)]
    for f in range(len(Xs)):
        lab = model.log_prob_frame(f, Xs[f], R).argmax(1)
        for k in range(m):
            idx = torch.where(lab == k)[0]
            if len(idx):
                pools[k].append((Xs[f][idx] - model.mu[f, k]) @ R[f, k])      # R^T (x - mu), world units
    return [torch.cat(p) if p else torch.zeros(0, 3) for p in pools]


@torch.no_grad()
def pooled_ref(model, Xs, k, rho):
    """All points of all frames within rho of Gaussian k's centre in that frame, in its local frame: the pooled cell PLUS its
    neighbours. Used only as the 'nearest data point' set of the local precision hinge."""
    R = model.rot()
    out = []
    for f in range(len(Xs)):
        idx = torch.where(((Xs[f] - model.mu[f, k]) ** 2).sum(1) < rho * rho)[0]
        if len(idx):
            out.append((Xs[f][idx] - model.mu[f, k]) @ R[f, k])
    return torch.cat(out)


@torch.no_grad()
def split_round_b(model, ctx, a, rnd):
    F, m = model.mu.shape[:2]
    pools = pooled_local(model, ctx.Xs)
    a_pool = copy.copy(a)
    a_pool.min_pts = a.min_pts * F                 # about min_pts per frame
    s_all = model.scales().detach()
    cands = []
    with torch.enable_grad():
        for k, Xk in enumerate(pools):
            if len(Xk) < 2 * a_pool.min_pts:
                continue
            init2 = propose_split(Xk.numpy(), a_pool, a.seed + 31 * rnd + k)
            if init2 is None:
                continue
            single = (torch.zeros(1, 3), EYE6.clone(), torch.log(s_all[k])[None], torch.zeros(1))
            ref = pooled_ref(model, ctx.Xs, k, float(Xk.norm(dim=1).max()) + a.ref_pad)
            L1, _ = local_fit(Xk, single, a, a.lam_m_pool, ctx.EPS_local, ctx.EPS_eval, ref=ref)
            L2, P2 = local_fit(Xk, init2, a, a.lam_m_pool, ctx.EPS_local, ctx.EPS_eval, ref=ref)
            cands.append((L1 - L2, k, P2))
    good = sorted([c for c in cands if c[0] > 0], key=lambda c: -c[0])[: max(a.max_m - m, 0)]
    print(f"         tried {len(cands)} pooled splits, accepted {len(good)}" + (f" (best gain {good[0][0]:.1f})" if good else "")
          + f"  gains(nats)={[int(round(c[0])) for c in sorted(cands, key=lambda c: -c[0])[:8]]}")
    if not good:
        return None
    R = model.rot().detach()
    mu, d6 = model.mu.detach(), model.d6.detach()
    drop = {c[1] for c in good}
    keep = [k for k in range(m) if k not in drop]
    new_mu, new_d6, new_ls = [mu[:, keep]], [d6[:, keep]], [model.log_s.detach()[keep]]
    for _, k, P2 in good:
        Rc = rot6d_to_matrix(P2[1])                                      # (2,3,3) child rotations in the parent frame
        for c in range(2):
            new_mu.append((mu[:, k] + torch.einsum("fij,j->fi", R[:, k], P2[0][c]))[:, None])
            Rcomp = R[:, k] @ Rc[c]
            new_d6.append(torch.cat([Rcomp[:, :, 0], Rcomp[:, :, 1]], -1)[:, None])
            new_ls.append(P2[2][c][None])
    new = SeqModel(torch.cat(new_mu, 1), torch.cat(new_d6, 1), torch.cat(new_ls, 0), torch.zeros(len(keep) + 2 * len(good)), a.min_s)
    set_logits(new, ctx.Xs)
    return new


# ------------------------------------------------------------------ pictures
def draw_front(ax, X, lab, mus, pal, title):
    ax.scatter(X[:, 0], X[:, 1], s=1.2, c=[pal[int(k)] for k in lab])
    ax.scatter(mus[:, 0], mus[:, 1], marker="x", c="k", s=14)
    ax.set_title(title, fontsize=8); ax.set_aspect("equal"); ax.set_xlim(-.95, .95); ax.set_ylim(0, 1.9)


def fig_to_img(fig):
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return img


def make_outputs(model, ctx, a, snaps, hist, outdir, tag):
    F, m = model.mu.shape[:2]
    pal = palette(m)
    with torch.no_grad():
        R = model.rot()
        labs = [model.log_prob_frame(f, ctx.Xs[f], R).argmax(1).numpy() for f in range(F)]
        s = model.scales()
        smp = [(model.mu[f][:, None, :] + torch.einsum("mjk,msk->msj", R[f], s[:, None, :] * ctx.EPS_eval[None, :24])).numpy() for f in range(F)]
    mu = model.mu.detach().numpy()

    # 1) the splitting process (frame 0): one image per round, colors arbitrary between rounds
    imgs = []
    for ph, rnd, mm, lab, mus in snaps:
        fig, ax = plt.subplots(figsize=(3.6, 5.2))
        draw_front(ax, ctx.Xs[0].numpy(), lab, mus, palette(mm), f"split process, phase {ph} round {rnd}: m={mm}")
        imgs.append(fig_to_img(fig))
    imgs[0].save(os.path.join(outdir, f"{tag}_splitting.gif"), save_all=True, append_images=imgs[1:] + [imgs[-1]] * 3, duration=500, loop=0)

    # 2) final model moving through all frames: data colored by Gaussian | Gaussian samples | side view
    imgs = []
    for f in range(F):
        fig, axs = plt.subplots(1, 3, figsize=(11, 5))
        draw_front(axs[0], ctx.Xs[f].numpy(), labs[f], mu[f], pal, f"frame {ctx.frame_ids[f]}: points colored by Gaussian")
        for k in range(m):
            axs[0].plot(mu[:f + 1, k, 0], mu[:f + 1, k, 1], "-", c="k", lw=0.4, alpha=.5)
        axs[1].scatter(ctx.Xs[f][:, 0], ctx.Xs[f][:, 1], s=0.8, c="0.85")
        for k in range(m):
            axs[1].scatter(smp[f][k, :, 0], smp[f][k, :, 1], s=3, c=[pal[k]])
        axs[1].set_title("fixed local samples of every Gaussian", fontsize=8); axs[1].set_aspect("equal")
        axs[1].set_xlim(-.95, .95); axs[1].set_ylim(0, 1.9)
        axs[2].scatter(ctx.Xs[f][:, 2], ctx.Xs[f][:, 1], s=1.2, c=[pal[int(k)] for k in labs[f]])
        axs[2].set_title("side view", fontsize=8); axs[2].set_aspect("equal"); axs[2].set_xlim(-.5, .5); axs[2].set_ylim(0, 1.9)
        plt.tight_layout()
        imgs.append(fig_to_img(fig))
    imgs[0].save(os.path.join(outdir, f"{tag}_motion.gif"), save_all=True, append_images=imgs[1:], duration=450, loop=0)

    # 3) contact sheet of all frames
    fig, axs = plt.subplots(2, 5, figsize=(16, 9))
    for f, ax in enumerate(axs.ravel()[:F]):
        draw_front(ax, ctx.Xs[f].numpy(), labs[f], mu[f], pal, f"frame {ctx.frame_ids[f]}")
    for ax in axs.ravel()[F:]:
        ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{tag}_frames.png"), dpi=80); plt.close(fig)

    # 4) curves
    x = np.arange(len(hist))
    ph_b = [i for i, h in enumerate(hist) if h[0] == "B"]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.6))
    axs[0].plot(x, [h[2]["m"] for h in hist], "o-"); axs[0].set_title("number of Gaussians")
    axs[1].plot(x, [1000 * h[2]["s_mean"] for h in hist], "o-", label="mean (mm)")
    axs[1].plot(x, [1000 * h[2]["s_p99"] for h in hist], "s-", label="p99 (mm)")
    axs[1].plot(x, [1000 * h[2]["s_max"] for h in hist], "^-", label="max (mm)")
    axs[1].legend(fontsize=7); axs[1].set_title("sample -> true surface distance")
    axs[2].plot(x, [h[2]["in_delta"] for h in hist], "o-", label=f"samples within {1000 * a.delta:.0f} mm")
    axs[2].plot(x, [h[2]["in2"] for h in hist], "s-", label="surface inside 2 sigma")
    axs[2].plot(x, [h[2]["cov1cm"] for h in hist], "^-", label="surface within 1 cm of a sample")
    axs[2].legend(fontsize=7); axs[2].set_title("bound / coverage (worst frame)")
    axs[3].plot(x, [h[2]["purity"] for h in hist], "o-", label="purity")
    axs[3].plot(x, [h[2]["mixed"] for h in hist], "s-", label="mixed Gaussians")
    axs[3].legend(fontsize=7); axs[3].set_title("parts (info only)")
    if ph_b:
        for ax in axs:
            ax.axvline(ph_b[0] - 0.5, c="r", ls="--", lw=0.8)
    plt.tight_layout(); plt.savefig(os.path.join(outdir, f"{tag}_curves.png"), dpi=80); plt.close(fig)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_pts", type=int, default=4000)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--m_switch", type=int, default=40, help="switch from frame 0 to all frames at this many Gaussians")
    ap.add_argument("--max_m", type=int, default=150)
    ap.add_argument("--rounds_a", type=int, default=30)
    ap.add_argument("--rounds_b", type=int, default=20)
    ap.add_argument("--lam_cov", type=float, default=1.0)
    ap.add_argument("--lam_m", type=float, default=None, help="price per Gaussian, phase A (default 5 ln N)")
    ap.add_argument("--lam_m_pool", type=float, default=None,
                    help="price per Gaussian, phase B, charged against the pooled loss SUMMED over all F frames (default F * lam_m: "
                         "the same price per frame as phase A, since the frames re-observe the same surface)")
    ap.add_argument("--ref_pad", type=float, default=0.03,
                    help="phase B local hinge: neighbours within (cell extent + this many m) count as data for the nearest-point distance")
    ap.add_argument("--h", type=float, default=0.01)
    ap.add_argument("--S", type=int, default=24, help="fixed local samples per Gaussian in the loss")
    ap.add_argument("--S_local", type=int, default=64, help="samples per Gaussian in the local split fits (small sets, so cheap)")
    ap.add_argument("--trunc", type=float, default=2.0, help="samples are truncated to this many sigma")
    ap.add_argument("--delta", type=float, default=0.005, help="error bound (m) used when REPORTING samples")
    ap.add_argument("--delta0", type=float, default=0.005, help="error bound (m) inside the loss: samples farther than this from the data are penalized")
    ap.add_argument("--min_s", type=float, default=0.003)
    ap.add_argument("--min_pts", type=int, default=12)
    ap.add_argument("--local_steps", type=int, default=80)
    ap.add_argument("--refine_steps", type=int, default=60, help="phase A global refinement steps per round")
    ap.add_argument("--b_steps", type=int, default=20, help="phase B joint steps per sigma after each split round")
    ap.add_argument("--joint_rounds", type=int, default=6, help="sigma rounds of the first joint optimisation at the switch")
    ap.add_argument("--joint_steps", type=int, default=20)
    ap.add_argument("--offsets", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2])
    ap.add_argument("--lam_cross", type=float, default=1.0)
    ap.add_argument("--lam_smooth", type=float, default=0.05)
    ap.add_argument("--lam_move", type=float, default=0.01)
    ap.add_argument("--lam_move_fw", type=float, default=0.01)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=2.0)
    ap.add_argument("--sk_iters", type=int, default=20)
    ap.add_argument("--sigma_fw", type=float, default=0.12)
    ap.add_argument("--fw_rounds", type=int, default=3)
    ap.add_argument("--fw_steps", type=int, default=25)
    ap.add_argument("--lr_mu_fw", type=float, default=1e-2)
    ap.add_argument("--lr_rot_fw", type=float, default=2e-2)
    ap.add_argument("--lr_mu", type=float, default=3e-3)
    ap.add_argument("--lr_rot", type=float, default=1e-2)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    frame_ids = list(range(0, a.T, a.stride))
    F = len(frame_ids)
    if a.lam_m is None:
        a.lam_m = 5.0 * float(np.log(a.n_pts))
    if a.lam_m_pool is None:
        a.lam_m_pool = F * a.lam_m

    g = lambda x: f"{x:.3g}"
    tag = (f"st_N{a.n_pts}_s{a.seed}_sw{a.m_switch}_mx{a.max_m}_lc{g(a.lam_cov)}_S{a.S}_tr{g(a.trunc)}_h{g(a.h)}"
           f"_d0{g(a.delta0)}_mp{a.min_pts}_ls{g(a.lam_smooth)}_lm{g(a.lam_move)}_pm{g(a.lam_m)}_pp{g(a.lam_m_pool)}_f{F}")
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
    print("all arguments:", vars(a))
    print(f"count price: phase A {a.lam_m:.1f} nats per Gaussian (frame-0 sums); phase B {a.lam_m_pool:.1f} nats (sums over {F} frames = {a.lam_m_pool / F:.1f} per frame)")
    print("local split hinge measures distances to the cell AND its neighbours (phase A: all frame-0 points; phase B: pooled points within cell extent + "
          f"{1000 * a.ref_pad:.0f} mm)")
    print("No point identity is used in any loss; ground truth (parts, rest positions, true surface) is used for scoring and pictures only.\n")

    seq = make_sequence(T=a.T, n_pts=a.n_pts, seed=a.seed)
    ctx = SimpleNamespace(
        Xs=[torch.tensor(seq["X"][t], dtype=torch.float32) for t in frame_ids], frame_ids=frame_ids,
        parts=[seq["part"][t] for t in frame_ids], rests=[seq["rest"][t] for t in frame_ids], poses=seq["poses"],
        dense=[sample_frame(seq["poses"], t, 20000, np.random.default_rng(7 + i), noise=0.0)[0] for i, t in enumerate(frame_ids)],
        EPS=trunc_normal(a.S, a.trunc, 1), EPS_eval=trunc_normal(128, a.trunc, 2),
        EPS_local=trunc_normal(a.S_local, a.trunc, 3))
    print(f"{F} frames {frame_ids}, N={a.n_pts} points each; samples truncated at {a.trunc} sigma, error bound delta={1000 * a.delta:.0f} mm\n")

    snaps, hist = [], []
    print("=== phase A: split on frame 0 only ===")
    P = phase_a(ctx, a, snaps, hist)

    print(f"\n=== switch at m={len(P[0])}: warm start through all frames, then joint optimisation ===")
    model = SeqModel.from_P(P, F, a.min_s)
    trk.forward_pass(model, ctx.Xs, a)
    sig = np.geomspace(0.10, 0.03, a.joint_rounds)
    joint(model, ctx, a, sig, a.joint_steps, "switch ")
    frames_eval = sorted({0, F // 2, F - 1})
    S = summarize(model, ctx, a, frames_eval)
    log_line("B round", 0, S)
    hist.append(("B", 0, S))
    snaps.append(("B", 0, S["m"], eval_frame(model, 0, ctx, a)["labels"], model.mu[0].detach().numpy().copy()))

    print("\n=== phase B: split on pooled points of all frames ===")
    for rb in range(1, a.rounds_b + 1):
        if model.mu.shape[1] >= a.max_m:
            break
        new = split_round_b(model, ctx, a, rb)
        if new is None:
            break
        model = new
        joint(model, ctx, a, [0.05, 0.03], a.b_steps, "")
        S = summarize(model, ctx, a, frames_eval)
        log_line("B round", rb, S)
        hist.append(("B", rb, S))
        snaps.append(("B", rb, S["m"], eval_frame(model, 0, ctx, a)["labels"], model.mu[0].detach().numpy().copy()))

    print("\n=== final, every frame ===")
    for f in range(F):
        e = eval_frame(model, f, ctx, a)
        print(f"  frame {frame_ids[f]:2d}: sample->surface mean={1000 * e['s_mean']:.1f} mm p99={1000 * e['s_p99']:.1f} max={1000 * e['s_max']:.1f} "
              f"within bound={e['in_delta']:.2f} inside2s={e['in2']:.3f} purity={e['purity']:.3f} mixed={e['mixed']:.2f}"
              + (f" rest-drift med={1000 * e['drift_med']:.0f} mm p90={1000 * e['drift_p90']:.0f} mm" if f > 0 else ""))
    make_outputs(model, ctx, a, snaps, hist, outdir, tag)
    print(f"saved {outdir}/{tag}_*.gif / _frames.png / _curves.png and {log_path}")
    sys.stdout = sys.stdout.st[0]
    log_file.close()
