"""Step 6: global refinement. All frames are optimised TOGETHER (one batched problem on the GPU, B = frames):

  E = sum_t [ data_t (explain + stick_out + thin + cover, as in step 2)  +  links_t (to the reference shape)  + priors_t ]
      + accel : sum_t |mu_{t+1} - 2 mu_t + mu_{t-1}|^2 / (2 sigma_acc^2)   and the same on rotation matrices
              (second order: constant motion is free, only jerks cost; a frame that lost a limb is pulled back by the
               frames around it, which a frame-by-frame solver can never do)
Re-annealing: the size inflation tau of step 3 is applied again (smaller tau0) at the start, so Gaussians stuck on the
wrong side of a limb can move. Assignment (inside the data term) is recomputed every step ("reassign, repeat").
The reference frame is NOT frozen; it is anchored by its own data and the links.
No ground truth is used here.
"""
import time
from dataclasses import dataclass
import numpy as np
import torch
import gaussians as G
import fit_gpu as FG
from propagate import Links, cauchy, DEV


@dataclass
class GlobalConfig:
    steps: int = 400
    lr_mu: float = 1e-3
    lr_rot: float = 5e-3
    lr_s: float = 5e-3
    lr_k: float = 0.2
    tau0: float = 0.02
    anneal_frac: float = 0.4
    sigma_acc: float = 0.004     # m, centre acceleration scale
    sigma_racc: float = 0.05     # rotation-matrix acceleration scale
    lam_acc: float = 1.0
    robust_c: float = 2.0


class BatchedSurface:
    """Per-frame nearest-data-point distance (stick_out 'nn' mode) for a batch of frames."""

    def __init__(self, Xb, Mb, fit_cfg):
        self.X = Xb.clone()
        self.X[Mb == 0] = 1e3                                     # padded points far away
        self.delta, self.h = fit_cfg.delta0, fit_cfg.h

    def dist_b(self, Y):                                          # Y (B,k,3) -> (B,k)
        return torch.cdist(Y, self.X).min(-1).values


def terms_frames(Xb, Mb, P, fc, EPS, surf, tau):
    """fit_gpu.terms_b with a per-frame data surface (nn mode)."""
    class _R:                                                     # adapter: flat dist() -> batched dist_b()
        delta, h = surf.delta, surf.h
        B = Xb.shape[0]

        def dist(self, Y):
            return surf.dist_b(Y.reshape(self.B, -1, 3)).reshape(-1)
    return FG.terms_b(Xb, Mb, P, fc, EPS, _R(), tau)


def links_b(links, mu, R, tcfg, c_rob):
    """Link costs for every frame: mu (T,m,3), R (T,m,3,3) -> (T,)"""
    nb = links.nb
    r = torch.einsum("tmji,tmkj->tmki", R, mu[:, nb] - mu[:, :, None]) - links.c[None]
    place = (cauchy((r ** 2).sum(-1) / tcfg.sigma_link ** 2, c_rob) * links.wn[None]).sum((-1, -2))
    Rrel = torch.einsum("tmji,tmkjl->tmkil", R, R[:, nb])
    turn = (cauchy(((Rrel - links.Rrel[None]) ** 2).sum((-1, -2)) / tcfg.sigma_rot ** 2, c_rob) * links.wn[None]).sum((-1, -2))
    return tcfg.lam_link * place, tcfg.lam_rot * turn


def refine(Xs, Ps, P_ref, tcfg, gcfg=None, log=print, ref_frame=None):
    gcfg = gcfg or GlobalConfig()
    fc = tcfg.fit
    fc._rho = 0.0
    T = len(Xs)
    Xb, Mb = FG.pad(Xs, DEV)
    surf = BatchedSurface(Xb, Mb, fc)
    P_ref = tuple(t.to(DEV) for t in P_ref)
    links = Links(P_ref, tcfg.K_nb, Xs[ref_frame] if ref_frame is not None else None, tcfg.link_mode)
    EPS = G.trunc_normal(fc.S, fc.trunc, 1).to(DEV)
    P = tuple(torch.stack([p[i] for p in Ps]).to(DEV).requires_grad_(True) for i in range(5))
    groups = [{"params": [P[0]], "lr": gcfg.lr_mu}, {"params": [P[1]], "lr": gcfg.lr_rot}, {"params": [P[2]], "lr": gcfg.lr_s}]
    if fc.bend:
        groups.append({"params": [P[4]], "lr": gcfg.lr_k})
    opt = torch.optim.Adam(groups)
    n_over_m = Mb.sum(1) / P[0].shape[1]                           # (T,)
    n_anneal = int(gcfg.anneal_frac * gcfg.steps)
    t0 = time.time()
    for it in range(gcfg.steps + 1):
        tau = gcfg.tau0 * (1 - it / n_anneal) ** 2 if it < n_anneal else 0.0
        mu, d6, log_s, logit, kraw = P
        R = G.rot6d_to_matrix(d6)
        Td = terms_frames(Xb, Mb, P, fc, EPS, surf, tau)
        data = FG.total_b(Td, fc)                                                     # (T,)
        place, turn = links_b(links, mu, R, tcfg, gcfg.robust_c)
        s = G.sizes(log_s)
        prior = ((log_s - P_ref[2][None]) ** 2).sum((1, 2)) / (2 * tcfg.sigma_logs ** 2)
        if fc.bend:
            k_ref = G.curv(P_ref[4], G.sizes(P_ref[2]))
            prior = prior + ((FG.curv_b(kraw, s) - k_ref[None]) ** 2).sum((1, 2)) / (2 * tcfg.sigma_k ** 2)
        acc = ((mu[2:] - 2 * mu[1:-1] + mu[:-2]) ** 2).sum((1, 2)) / (2 * gcfg.sigma_acc ** 2)
        racc = ((R[2:] - 2 * R[1:-1] + R[:-2]) ** 2).sum((1, 2, 3)) / (2 * gcfg.sigma_racc ** 2)
        per_frame = data + n_over_m * (place + turn + tcfg.lam_prior * prior)
        E = per_frame.sum() + gcfg.lam_acc * (n_over_m.mean() * (acc.sum() + racc.sum()))
        if it == gcfg.steps:
            break
        opt.zero_grad()
        E.backward()
        opt.step()
        if it % 100 == 0:
            log(f"global step {it:4d}: E/pt={float(E.detach()) / float(Mb.sum()):8.3f} explain/pt={float(Td['explain'].detach().sum() / Mb.sum()):7.3f} "
                f"place/pt={float((n_over_m * place).detach().sum() / Mb.sum()):6.3f} acc/pt={float(acc.detach().sum() * n_over_m.mean() / Mb.sum()):6.3f} "
                f"tau={1000 * tau:.1f} mm | {time.time() - t0:.0f}s")
    log(f"global refinement: {time.time() - t0:.0f} s")
    return [tuple(P[i][t].detach().cpu() for i in range(5)) for t in range(T)]
