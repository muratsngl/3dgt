"""Step 2: fit Gaussians to the reference frame by splitting (agreed design).

Error function (every term is a SUM over points, in the same units, "nats", so they can be added):
  1. explain   : the points should be likely under the Gaussians (negative log-likelihood of the mixture)
  2. stick_out : each Gaussian's fixed samples should lie near the data surface; a sample costs nothing within a free
                 distance and grows quadratically beyond (scale h). Weighted per Gaussian by its weight.
  3. thin      : per point, a cost when the SMALLEST size of its Gaussian is above the noise level s0 (3 mm),
                 growing quadratically (scale h_thin). Below s0 it is free.            -> surface-only
  4. cover     : per point, a cost when it lies more than 3 sigma (in its Gaussian's own units) from the Gaussian
                 it is assigned to, growing quadratically with the excess.             -> 3-sigma coverage, as a penalty
  5. count     : lam_m per Gaussian (default 10*ln(N)). A split must lower 1-4 by more than this.
Assignment (terms 3 and 4): each point belongs to the Gaussian under which it is most likely (same quantity as 'explain').
Weights of terms 2-4 default to 1 (all terms share units); every term is printed separately each round.

Splitting loop (kept from the old split.py):
  start with one Gaussian -> repeat: refine all Gaussians together (gradient) -> for each Gaussian, split its points
  in two (each child starts no thicker than the parent currently is: a fair test),
  fit "single" and "pair" on those points, gain = error(single) - error(pair) (count price included)
  -> accept every split with positive gain -> stop when none is accepted. No cap on the count
  (a safety limit max_m only guards memory).
No ground truth is used here.

Iteration A1 options (defaults keep the old behaviour exactly):
  bend=True         : Gaussians get a bent middle sheet (see gaussians.py); axis 0 is the normal axis and the
                      thinness term acts on axis 0.
  stick_mode="plane": stick_out measures how far a sample is from the LOCAL DATA SURFACE (plane through the centroid
                      of the k nearest data points, PCA normal) instead of from the nearest data point. The old
                      measure charged samples for lying between data points (spacing ~14 mm >> 5 mm allowance),
                      so it penalised spread, not lift-off. A tangential allowance t0 (2 x median spacing) still
                      charges samples that leave the data (past the end of a limb, over holes).
"""
import time
from dataclasses import dataclass
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
import gaussians as G


@dataclass
class Config:
    delta0: float = 0.005      # m, stick_out (nn mode): free distance from a sample to the data
    h: float = 0.010           # m, stick_out (nn mode): length scale of the quadratic cost
    s0: float = 0.003          # m, thin: smallest size allowed for free (about the noise level)
    h_thin: float = 0.002      # m, thin: length scale of the quadratic cost
    k_sigma: float = 3.0       # cover: allowed distance in own units
    lam_stick: float = 1.0
    lam_thin: float = 1.0
    lam_cover: float = 1.0
    lam_m: float = None        # count price per Gaussian; None -> count_factor * ln(N)
    count_factor: float = 10.0 # old code used 5; raised to keep the number of Gaussians down
    S: int = 24                # fixed samples per Gaussian (global refinement)
    S_local: int = 64          # samples per Gaussian in the small local split fits
    S_eval: int = 128          # samples used to DECIDE a split (fixed, so decisions are comparable)
    trunc: float = 2.0         # samples are kept within this many sigmas
    min_pts: int = 12          # each child of a split must get at least this many points
    refine_steps: int = 60
    local_steps: int = 80
    max_rounds: int = 40
    max_m: int = 400           # safety limit for memory only
    seed: int = 0
    bend: bool = False         # A1: bent middle sheets
    stick_mode: str = "nn"     # A1: "nn" (old) or "plane"
    k_plane: int = 8           # A1: neighbours for the local data plane
    delta_plane: float = 0.003 # A1: free normal distance from the data plane (about the noise)
    h_plane: float = 0.003     # A1: length scale beyond it (noise level: a sample is charged like a data point)
    t_factor: float = 2.0      # A1: tangential allowance = t_factor x median nearest-neighbour spacing
    thin_rel: tuple = (0.0,)   # A3: coarse-to-fine thinness. Phase p allows thickness max(s0, thin_rel[p] x largest
                               #     size) for free; when no split pays off the next phase starts. Last must be 0.
    stick_sheet: bool = False  # A2: stick_out on samples of the MIDDLE SHEET only (normal offset 0): the spread along
                               #     the normal is the noise model; stick_out is about the sheet lifting off.


def new_opt(P, bend=False):
    """Adam with separate step sizes: centres are in metres (small steps), the rest is unitless; curvature in 1/m."""
    groups = [{"params": [P[0]], "lr": 3e-3}, {"params": [P[1]], "lr": 1e-2},
              {"params": [P[2]], "lr": 2e-2}, {"params": [P[3]], "lr": 2e-2}]
    if bend:
        groups.append({"params": [P[4]], "lr": 0.5})
    return torch.optim.Adam(groups)


def leaf(P):
    return tuple(t.detach().clone().requires_grad_(True) for t in P)


class DataSurface:
    """What 'stick_out' measures distances to. Built once per frame from the data points only (no ground truth)."""

    def __init__(self, X, cfg):
        self.X, self.mode = X, cfg.stick_mode
        self.delta, self.h = (cfg.delta0, cfg.h) if self.mode == "nn" else (cfg.delta_plane, cfg.h_plane)
        if self.mode == "plane":
            Xn = X.cpu().numpy()
            d, nb = cKDTree(Xn).query(Xn, cfg.k_plane)
            C = Xn[nb].mean(1)
            Q = Xn[nb] - C[:, None]
            _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
            self.C = torch.tensor(C, dtype=X.dtype, device=X.device)
            self.N = torch.tensor(V[:, :, 0], dtype=X.dtype, device=X.device)   # smallest-spread direction = normal
            self.t0 = cfg.t_factor * float(np.median(d[:, 1]))

    def dist(self, Y):
        """Distance of points Y (k,3) to the data surface."""
        if self.mode == "nn":
            return torch.cdist(Y, self.X).min(1).values
        with torch.no_grad():
            q = torch.cdist(Y, self.X).argmin(1)
        N = self.N[q]
        v = Y - self.X[q]
        dn = ((Y - self.C[q]) * N).sum(-1)
        vt = v - (v * N).sum(-1, keepdim=True) * N
        dt = torch.clamp(vt.norm(dim=-1) - self.t0, min=0)
        return torch.sqrt(dn ** 2 + dt ** 2 + 1e-12)


# ------------------------------------------------------------------ the error function
def terms(X, P, cfg, EPS, ref):
    """The four terms (sums over the points of X) for the Gaussian set P.
    ref: the DataSurface that 'stick_out' measures distances to (built from the whole frame, so a sample reaching into
    a neighbouring region is not charged as being far from data)."""
    mu, d6, log_s, logit, kraw = P
    R = G.rot6d_to_matrix(d6)
    s = G.sizes(log_s)
    kappa = G.curv(kraw, s) if cfg.bend else None
    n = len(X)

    explain = -torch.logsumexp(G.log_density(X, mu, R, s, logit, kappa), 1).sum()

    E = EPS * torch.tensor([0., 1., 1.]) if cfg.stick_sheet else EPS
    smp = G.sample_points(mu, R, s, E, kappa)                                           # (m,S,3) fixed samples
    d = ref.dist(smp.reshape(-1, 3)).reshape(len(mu), -1)                               # to the data surface
    over = torch.clamp(d - ref.delta, min=0)
    stick = n * (torch.softmax(logit, 0) * (over ** 2).mean(1)).sum() / (2 * ref.h ** 2)

    a = G.assign(X, P)                                                                  # assignment, no gradient
    thinnest = s[:, 0] if cfg.bend else s.min(1).values                                 # bent: axis 0 is the normal
    free = torch.clamp(cfg._rho * s.max(1).values.detach(), min=cfg.s0) if getattr(cfg, "_rho", 0.0) > 0 else cfg.s0
    thick = torch.clamp(thinnest - free, min=0)                                         # per Gaussian
    thin = (thick[a] ** 2).sum() / (2 * cfg.h_thin ** 2)

    l = torch.einsum("nj,njk->nk", X - mu[a], R[a])                                     # local coords, assigned one
    if kappa is not None:
        l = torch.stack([l[:, 0] - G.bend_height(l[:, 1], l[:, 2], kappa[a]), l[:, 1], l[:, 2]], -1)
    u = l / s[a]                                                                        # own units of the assigned one
    excess = torch.clamp(u.norm(dim=1) - cfg.k_sigma, min=0)
    cover = 0.5 * (excess ** 2).sum()
    return dict(explain=explain, stick=stick, thin=thin, cover=cover)


def total(T, cfg):
    return T["explain"] + cfg.lam_stick * T["stick"] + cfg.lam_thin * T["thin"] + cfg.lam_cover * T["cover"]


def optimise(X, P0, cfg, EPS, ref, steps):
    P = leaf(P0)
    opt = new_opt(P, cfg.bend)
    for _ in range(steps):
        opt.zero_grad()
        total(terms(X, P, cfg, EPS, ref), cfg).backward()
        opt.step()
    return tuple(t.detach() for t in P)


@torch.no_grad()
def judged(X, P, cfg, EPS_eval, ref):
    """Error used for DECISIONS (fixed, larger sample set), count price included."""
    return float(total(terms(X, P, cfg, EPS_eval, ref), cfg)) + cfg.lam_m * len(P[0])


# ------------------------------------------------------------------ splitting
def propose_split(Xk, cfg, seed):
    """Two-group clustering of one Gaussian's points -> start values for the two children, or None if a side is tiny."""
    _, lab = kmeans2(Xk, 2, minit="++", seed=seed)
    if min((lab == 0).sum(), (lab == 1).sum()) < cfg.min_pts:
        return None
    return G.make_set([G.from_points(Xk[lab == c]) for c in (0, 1)])


def split_round(X, P, cfg, EPS_local, EPS_eval, rnd, ref):
    """Try to split every Gaussian; return the new set and a log of the attempts."""
    a = G.assign(X, P).numpy()
    cands = []
    for k in range(len(P[0])):
        idx = np.where(a == k)[0]
        if len(idx) < 2 * cfg.min_pts:
            continue
        Xk = X[idx]
        init2 = propose_split(Xk.numpy(), cfg, cfg.seed + 17 * rnd + k)
        if init2 is None:
            continue
        # fair test: each child starts NO THICKER than the parent currently is.
        # (children come straight from their points and are fat; the parent has already been flattened by refinement)
        # from_points stores sizes in ascending order, so axis 0 is each child's thinnest axis.
        parent_thin = P[2][k, 0] if cfg.bend else P[2][k].min()
        ls = init2[2].clone()
        ls[:, 0] = torch.minimum(ls[:, 0], parent_thin)
        init2 = (init2[0], init2[1], ls, init2[3], init2[4])
        single = optimise(Xk, tuple(t[k:k + 1] for t in P[:3]) + (torch.zeros(1), P[4][k:k + 1]), cfg, EPS_local,
                          ref, cfg.local_steps)
        pair = optimise(Xk, init2, cfg, EPS_local, ref, cfg.local_steps)
        gain = judged(Xk, single, cfg, EPS_eval, ref) - judged(Xk, pair, cfg, EPS_eval, ref)
        cands.append((gain, k, pair))
    good = sorted([c for c in cands if c[0] > 0], key=lambda c: -c[0])[: max(cfg.max_m - len(P[0]), 0)]
    if not good:
        return None, cands, good
    drop = {c[1] for c in good}
    keep = [k for k in range(len(P[0])) if k not in drop]
    cat = lambda i: torch.cat([P[i][keep]] + [c[2][i] for c in good])
    return (cat(0), cat(1), cat(2), torch.zeros(len(keep) + 2 * len(good)), cat(4)), cands, good


@torch.no_grad()
def weights_from_counts(X, P):
    """Mixture weights = share of points each Gaussian holds (as in the old code)."""
    cnt = torch.bincount(G.assign(X, P), minlength=len(P[0])).clamp(min=1).float()
    return P[:3] + (torch.log(cnt),) + P[4:]


@torch.no_grad()
def per_point(X, P, cfg, EPS, ref):
    """The four terms divided by the number of points, plus coverage share, for the log."""
    T = terms(X, P, cfg, EPS, ref)
    out = {k: float(v) / len(X) for k, v in T.items()}
    mu, d6, log_s, _, kraw = P
    R, s = G.rot6d_to_matrix(d6), G.sizes(log_s)
    a = G.assign(X, P)
    u = G.own_units(X, mu, R, s, G.curv(kraw, s) if cfg.bend else None)[torch.arange(len(X)), a]
    out["in3sigma"] = float((u.norm(dim=1) <= cfg.k_sigma).float().mean())
    out["thinnest_mm"] = float(1000 * (s[:, 0] if cfg.bend else s.min(1).values).median())
    return out


def fit_reference(X_np, cfg=None, log=print):
    """Main entry. X_np: (n,3) points of the reference frame. Returns (P, history)."""
    cfg = cfg or Config()
    if cfg.lam_m is None:
        cfg.lam_m = cfg.count_factor * float(np.log(len(X_np)))
    torch.manual_seed(cfg.seed)
    X = torch.tensor(X_np, dtype=torch.float32)
    EPS = G.trunc_normal(cfg.S, cfg.trunc, 1)
    EPS_local = G.trunc_normal(cfg.S_local, cfg.trunc, 3)
    EPS_eval = G.trunc_normal(cfg.S_eval, cfg.trunc, 2)

    P = G.make_set([G.from_points(X_np)])
    ref = DataSurface(X, cfg)
    history = []
    t0 = time.time()
    phase = 0
    cfg._rho = cfg.thin_rel[0]
    for rnd in range(cfg.max_rounds + 1):
        P = optimise(X, weights_from_counts(X, P), cfg, EPS, ref, cfg.refine_steps)
        pp = per_point(X, P, cfg, EPS, ref)
        pp.update(round=rnd, m=len(P[0]), seconds=time.time() - t0, rho=cfg._rho)
        history.append(pp)
        log(f"round {rnd:2d}: m={pp['m']:3d} | per point: explain={pp['explain']:7.3f} stick_out={pp['stick']:6.3f} "
            f"thin={pp['thin']:6.3f} cover={pp['cover']:6.3f} | within 3 sigma={pp['in3sigma']:.3f} "
            f"median thinnest size={pp['thinnest_mm']:.1f} mm | {pp['seconds']:.0f}s")
        if len(P[0]) >= cfg.max_m:
            history[-1]["stop"] = "safety limit max_m"
            break
        newP, cands, good = split_round(X, P, cfg, EPS_local, EPS_eval, rnd, ref)
        top = [int(round(c[0])) for c in sorted(cands, key=lambda c: -c[0])[:6]]
        log(f"          tried {len(cands)} splits, accepted {len(good)}; best gains {top}")
        if newP is None:
            if phase + 1 < len(cfg.thin_rel):                 # coarse phase finished: tighten thinness, go on
                phase += 1
                cfg._rho = cfg.thin_rel[phase]
                log(f"          -> thinness phase {phase}: free thickness max(s0, {cfg._rho} x largest size)")
                continue
            history[-1]["stop"] = "no split pays off"
            break
        P = newP
    else:
        history[-1]["stop"] = "max_rounds"
    log(f"stopped: {history[-1]['stop']} at m={len(P[0])}")
    return P, history
