"""Batched GPU version of step 2 (same error function and splitting loop as fit_reference.py).

Every optimisation is written for a BATCH of independent problems: problem b has its own points (padded to a common
length, with a mask) and its own g Gaussians. One split round then optimises all candidate splits of the round at
once (B = number of candidates, g = 1 for 'single', g = 2 for 'pair') instead of one after another. Adam works
element-wise, so optimising the sum over problems is exactly the same as optimising each problem on its own.
The global refinement is the same code with B = 1 and g = m; propagation (step 3) can use B = 1 or B = frames.

Parameters of a batch: mu (B,g,3), d6 (B,g,6), log_s (B,g,3), logit (B,g), kraw (B,g,3).
"""
import time
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
import gaussians as G
from fit_reference import Config, DataSurface

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOG_2PI = float(np.log(2 * np.pi))
SHEET = None


def rot6d(d6):
    return G.rot6d_to_matrix(d6)


def curv_b(kraw, s):
    """Batched curvature limit (same rule as gaussians.curv with sizes)."""
    kmax = torch.clamp(G.BEND_ANGLE / (2 * s[..., 1:].max(-1).values), max=G.KMAX)[..., None]
    return kmax * torch.tanh(kraw / kmax)


def local_coords(X, mu, R, kappa):
    """X (B,n,3) -> local coordinates w.r.t. every Gaussian of its problem (B,n,g,3), bent sheet removed."""
    l = torch.einsum("bngj,bgjk->bngk", X[:, :, None, :] - mu[:, None], R)
    if kappa is not None:
        k = kappa[:, None]
        h = 0.5 * k[..., 0] * l[..., 1] ** 2 + 0.5 * k[..., 1] * l[..., 2] ** 2 + k[..., 2] * l[..., 1] * l[..., 2]
        l = torch.stack([l[..., 0] - h, l[..., 1], l[..., 2]], -1)
    return l


def samples_b(mu, R, s, EPS, kappa):
    """(B,g,S,3) world samples of every Gaussian (bent if kappa)."""
    l = s[:, :, None, :] * EPS[None, None]
    if kappa is not None:
        k = kappa[:, :, None]
        h = 0.5 * k[..., 0] * l[..., 1] ** 2 + 0.5 * k[..., 1] * l[..., 2] ** 2 + k[..., 2] * l[..., 1] * l[..., 2]
        l = torch.stack([l[..., 0] + h, l[..., 1], l[..., 2]], -1)
    return mu[:, :, None, :] + torch.einsum("bgjk,bgsk->bgsj", R, l)


def terms_b(X, M, P, cfg, EPS, ref, tau=0.0):
    """Per-problem error terms, each (B,). X (B,n,3) padded points, M (B,n) mask (1 = real point)."""
    mu, d6, log_s, logit, kraw = P
    R, s = rot6d(d6), G.sizes(log_s)
    kappa = curv_b(kraw, s) if cfg.bend else None
    l = local_coords(X, mu, R, kappa)                                          # (B,n,g,3)
    s_e = torch.sqrt(s ** 2 + tau ** 2) if tau > 0 else s
    u_e = l / s_e[:, None]
    logw = torch.log_softmax(logit, -1)
    ld = -0.5 * (u_e ** 2).sum(-1) - torch.log(s_e).sum(-1)[:, None] - 1.5 * LOG_2PI + logw[:, None]   # (B,n,g)
    explain = -(torch.logsumexp(ld, -1) * M).sum(1)

    with torch.no_grad():                                                      # assignment: most likely Gaussian
        u0 = l / s[:, None]
        ld0 = -0.5 * (u0 ** 2).sum(-1) - torch.log(s).sum(-1)[:, None] + logw[:, None]
        a = ld0.argmax(-1)                                                     # (B,n)
    u = l / s[:, None]
    ua = torch.gather(u, 2, a[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]  # (B,n,3)
    cover = 0.5 * ((torch.clamp(ua.norm(dim=-1) - cfg.k_sigma, min=0) ** 2) * M).sum(1)

    thinnest = s[..., 0] if cfg.bend else s.min(-1).values                    # (B,g)
    rho = getattr(cfg, "_rho", 0.0)
    free = torch.clamp(rho * s.max(-1).values.detach(), min=cfg.s0) if rho > 0 else cfg.s0
    thick2 = torch.clamp(thinnest - free, min=0) ** 2 / (2 * cfg.h_thin ** 2)  # (B,g)
    thin = (torch.gather(thick2, 1, a) * M).sum(1)

    E = EPS * SHEET_MASK(EPS.device) if cfg.stick_sheet else EPS
    smp = samples_b(mu, R, s, E, kappa)                                        # (B,g,S,3)
    d = ref.dist(smp.reshape(-1, 3)).reshape(smp.shape[:3])
    over = torch.clamp(d - ref.delta, min=0)
    nb = M.sum(1)
    stick = nb * (torch.softmax(logit, -1) * (over ** 2).mean(-1)).sum(-1) / (2 * ref.h ** 2)
    return dict(explain=explain, stick=stick, thin=thin, cover=cover)


def SHEET_MASK(dev):
    return torch.tensor([0., 1., 1.], device=dev)


def total_b(T, cfg):
    return T["explain"] + cfg.lam_stick * T["stick"] + cfg.lam_thin * T["thin"] + cfg.lam_cover * T["cover"]


def optimise_b(X, M, P0, cfg, EPS, ref, steps):
    P = tuple(t.detach().clone().requires_grad_(True) for t in P0)
    groups = [{"params": [P[0]], "lr": 3e-3}, {"params": [P[1]], "lr": 1e-2},
              {"params": [P[2]], "lr": 2e-2}, {"params": [P[3]], "lr": 2e-2}]
    if cfg.bend:
        groups.append({"params": [P[4]], "lr": 0.5})
    opt = torch.optim.Adam(groups)
    for _ in range(steps):
        opt.zero_grad()
        total_b(terms_b(X, M, P, cfg, EPS, ref), cfg).sum().backward()
        opt.step()
    return tuple(t.detach() for t in P)


@torch.no_grad()
def judged_b(X, M, P, cfg, EPS, ref):
    return total_b(terms_b(X, M, P, cfg, EPS, ref), cfg) + cfg.lam_m * P[0].shape[1]


@torch.no_grad()
def assign_b(X, M, P, cfg):
    mu, d6, log_s, logit, kraw = P
    R, s = rot6d(d6), G.sizes(log_s)
    l = local_coords(X, mu, R, curv_b(kraw, s) if cfg.bend else None)
    u = l / s[:, None]
    return (-0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[:, None] + torch.log_softmax(logit, -1)[:, None]).argmax(-1)


def pad(groups, dev):
    """List of (n_i,3) arrays -> padded (B,nmax,3) tensor and mask (B,nmax)."""
    nmax = max(len(g) for g in groups)
    X = torch.zeros(len(groups), nmax, 3)
    M = torch.zeros(len(groups), nmax)
    for b, g in enumerate(groups):
        X[b, :len(g)] = torch.as_tensor(g, dtype=torch.float32)
        M[b, :len(g)] = 1
    return X.to(dev), M.to(dev)


def from_points_b(parts, dev):
    """List of (mu, d6, log_s) start values -> one problem with len(parts) Gaussians (1,g,...)."""
    f = lambda i: torch.tensor(np.stack([p[i] for p in parts]), dtype=torch.float32, device=dev)[None]
    g = len(parts)
    return f(0), f(1), f(2), torch.zeros(1, g, device=dev), torch.zeros(1, g, 3, device=dev)


def split_round_b(X1, P, cfg, EPS_local, EPS_eval, rnd, ref, dev):
    """All candidate splits of a round at once. P: (1,m,...) set. Returns new set (1,m',...) or None, and the gains."""
    a = assign_b(X1, torch.ones(1, X1.shape[1], device=dev), P, cfg)[0].cpu().numpy()
    Xn = X1[0].cpu().numpy()
    ks, groups, singles, pairs = [], [], [], []
    for k in range(P[0].shape[1]):
        idx = np.where(a == k)[0]
        if len(idx) < 2 * cfg.min_pts:
            continue
        Xk = Xn[idx]
        _, lab = kmeans2(Xk, 2, minit="++", seed=cfg.seed + 17 * rnd + k)
        if min((lab == 0).sum(), (lab == 1).sum()) < cfg.min_pts:
            continue
        init2 = from_points_b([G.from_points(Xk[lab == c]) for c in (0, 1)], dev)
        parent_thin = P[2][0, k, 0] if cfg.bend else P[2][0, k].min()
        ls = init2[2].clone()
        ls[..., 0] = torch.minimum(ls[..., 0], parent_thin)                  # fair test
        pairs.append((init2[0], init2[1], ls, init2[3], init2[4]))
        singles.append(tuple(t[:, k:k + 1] for t in P[:3]) + (torch.zeros(1, 1, device=dev), P[4][:, k:k + 1]))
        ks.append(k)
        groups.append(Xk)
    if not ks:
        return None, []
    Xb, Mb = pad(groups, dev)
    cat = lambda L, i: torch.cat([p[i] for p in L], 0)
    S0 = tuple(cat(singles, i) for i in range(5))
    P2 = tuple(cat(pairs, i) for i in range(5))
    S1 = optimise_b(Xb, Mb, S0, cfg, EPS_local, ref, cfg.local_steps)
    P2 = optimise_b(Xb, Mb, P2, cfg, EPS_local, ref, cfg.local_steps)
    gain = (judged_b(Xb, Mb, S1, cfg, EPS_eval, ref) - judged_b(Xb, Mb, P2, cfg, EPS_eval, ref)).cpu().numpy()
    order = [i for i in np.argsort(-gain) if gain[i] > 0][: max(cfg.max_m - P[0].shape[1], 0)]
    if not order:
        return None, gain
    drop = {ks[i] for i in order}
    keep = [k for k in range(P[0].shape[1]) if k not in drop]
    sel = torch.tensor(order, device=dev)
    new = []
    for i in range(5):
        if i == 3:
            new.append(torch.zeros(1, len(keep) + 2 * len(order), device=dev))
            continue
        kids = P2[i][sel].reshape(1, -1, *P2[i].shape[2:])
        new.append(torch.cat([P[i][:, keep], kids], 1))
    return tuple(new), gain


@torch.no_grad()
def weights_from_counts_b(X1, P, cfg):
    a = assign_b(X1, None, P, cfg)[0]
    cnt = torch.bincount(a, minlength=P[0].shape[1]).clamp(min=1).float()
    return P[:3] + (torch.log(cnt)[None],) + P[4:]


@torch.no_grad()
def per_point_b(X1, P, cfg, EPS, ref):
    M = torch.ones(1, X1.shape[1], device=X1.device)
    T = terms_b(X1, M, P, cfg, EPS, ref)
    out = {k: float(v[0]) / X1.shape[1] for k, v in T.items()}
    mu, d6, log_s, logit, kraw = P
    R, s = rot6d(d6), G.sizes(log_s)
    l = local_coords(X1, mu, R, curv_b(kraw, s) if cfg.bend else None)
    a = assign_b(X1, M, P, cfg)
    u = torch.gather(l / s[:, None], 2, a[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]
    out["in3sigma"] = float((u.norm(dim=-1) <= cfg.k_sigma).float().mean())
    out["thinnest_mm"] = float(1000 * (s[..., 0] if cfg.bend else s.min(-1).values).median())
    return out


def fit_reference_gpu(X_np, cfg=None, log=print, dev=DEV):
    """Same contract as fit_reference.fit_reference; returns P as CPU tensors without the batch dim."""
    cfg = cfg or Config()
    if cfg.lam_m is None:
        cfg.lam_m = cfg.count_factor * float(np.log(len(X_np)))
    torch.manual_seed(cfg.seed)
    X1 = torch.tensor(X_np, dtype=torch.float32, device=dev)[None]
    EPS = G.trunc_normal(cfg.S, cfg.trunc, 1).to(dev)
    EPS_local = G.trunc_normal(cfg.S_local, cfg.trunc, 3).to(dev)
    EPS_eval = G.trunc_normal(cfg.S_eval, cfg.trunc, 2).to(dev)
    ref = DataSurface(X1[0], cfg)
    P = from_points_b([G.from_points(X_np)], dev)
    M1 = torch.ones(1, X1.shape[1], device=dev)
    history, t0, phase = [], time.time(), 0
    cfg._rho = cfg.thin_rel[0]
    for rnd in range(cfg.max_rounds + 1):
        P = optimise_b(X1, M1, weights_from_counts_b(X1, P, cfg), cfg, EPS, ref, cfg.refine_steps)
        pp = per_point_b(X1, P, cfg, EPS, ref)
        pp.update(round=rnd, m=P[0].shape[1], seconds=time.time() - t0, rho=cfg._rho)
        history.append(pp)
        log(f"round {rnd:2d}: m={pp['m']:3d} | per point: explain={pp['explain']:7.3f} stick_out={pp['stick']:6.3f} "
            f"thin={pp['thin']:6.3f} cover={pp['cover']:6.3f} | within 3 sigma={pp['in3sigma']:.3f} "
            f"median thinnest size={pp['thinnest_mm']:.1f} mm | {pp['seconds']:.0f}s")
        if P[0].shape[1] >= cfg.max_m:
            history[-1]["stop"] = "safety limit max_m"
            break
        newP, gain = split_round_b(X1, P, cfg, EPS_local, EPS_eval, rnd, ref, dev)
        top = [int(round(g)) for g in sorted(gain, reverse=True)[:6]] if len(gain) else []
        log(f"          tried {len(gain)} splits, accepted {0 if newP is None else newP[0].shape[1] - P[0].shape[1]}; best gains {top}")
        if newP is None:
            if phase + 1 < len(cfg.thin_rel):
                phase += 1
                cfg._rho = cfg.thin_rel[phase]
                log(f"          -> thinness phase {phase}: free thickness max(s0, {cfg._rho} x largest size)")
                continue
            history[-1]["stop"] = "no split pays off"
            break
        P = newP
    else:
        history[-1]["stop"] = "max_rounds"
    log(f"stopped: {history[-1]['stop']} at m={P[0].shape[1]}")
    return tuple(t[0].cpu() for t in P), history
