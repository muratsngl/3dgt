"""Steps 3-5: carry the reference-frame Gaussians through the sequence, keep neighbours together, and map points
between any two frames through the Gaussians (never chained).

Step 3, propagation. Frames are visited outward from the reference frame (r+1, r+2, ... then r-1, r-2, ...). Each
frame starts from the solution of the frame next to it (towards the reference) and is fitted with the step-2 error
(explain + stick_out + thin + cover; the count and the mixture weights stay fixed) plus the terms below.
  Annealing: during the first part of the steps every size is inflated as sqrt(s^2 + tau^2) inside 'explain', with tau
  decaying from tau0 to 0. A 3 mm-thin Gaussian only "sees" data a few mm along its normal; the inflated one sees
  data within ~tau, so it can follow motion of a few centimetres between frames (as in Coherent Point Drift).

Step 4, neighbour links (fixed list from the reference frame, K nearest centres):
  place : neighbour j's centre, expressed in Gaussian k's own axes, stays where it was in the reference frame:
          r_kj = R_k^T (mu_j - mu_k) - c_kj        (c_kj from the reference frame), length scale sigma_link
  turn  : the relative rotation R_k^T R_j stays as in the reference frame (Frobenius distance), scale sigma_rot.
          This also pins the spin of nearly round Gaussians about their normal.
  Both use a robust (Cauchy) cost, so links between neighbours that really move differently (across a joint,
  between two limbs that touched in the reference frame) weaken instead of pulling. "Strict first, then relaxed":
  the robust scale starts large (links act almost quadratically) and shrinks to robust_c.
  Weighting: a Gaussian's links together count as much as its share of the points (n / m).
Priors: log sizes and curvatures stay near their reference values (shape may change, but as little as possible).

Step 5, correspondence: a frame-i point is described in its Gaussian's own units in frame i and read back out of the
same Gaussian in frame j; then snapped to the nearest frame-j data point. Mode 'hard' uses the most likely Gaussian;
mode 'blend' averages the read-back positions of the top-3 Gaussians weighted by their posterior in frame i.
No ground truth is used here.
"""
import time
from dataclasses import dataclass, field
import numpy as np
import torch
from scipy.spatial import cKDTree
import gaussians as G
from fit_reference import Config, DataSurface
import fit_gpu as FG

DEV = FG.DEV


@dataclass
class TrackConfig:
    steps: int = 200
    lr_mu: float = 2e-3
    lr_rot: float = 1e-2
    lr_s: float = 1e-2
    lr_k: float = 0.3
    tau0: float = 0.03          # m, start of the annealing
    anneal_frac: float = 0.6    # share of the steps over which tau decays to 0
    K_nb: int = 8
    sigma_link: float = 0.005   # m
    sigma_rot: float = 0.1      # Frobenius units (~ radians for small angles)
    lam_link: float = 0.3       # B4: 0.3 beats 1.0 on correspondence AND surface quality
    lam_rot: float = 0.3
    robust_c: float = 2.0       # Cauchy scale, in sigmas (relaxed stage)
    robust_c0: float = 2.0      # Cauchy scale at the start (B3: no strict stage; 20 = old strict start)
    sigma_logs: float = 0.1     # prior on log sizes
    sigma_k: float = 10.0       # 1/m, prior on curvature
    lam_prior: float = 1.0
    link_mode: str = "surface"  # B3: "knn" or "surface" (links only along the surface, see Links)
    order: str = "mst"          # R2: "time" (r+1, r+2, ...; r-1, ...) or "mst": propagate along the minimum spanning tree
                                #     of the frame-to-frame Chamfer matrix (step 1's matrix), so every frame starts from its
                                #     most similar solved frame (one gallop cycle away instead of the previous frame).
                                #     Only the START of each frame changes; correspondence stays direct i -> j.
    lam_still: float = 0.0      # R6: tangential stillness: displacement of a centre ALONG its own sheet, away from where the
    sigma_still: float = 0.01   #     frame started, costs lam_still x (n/m) |t|^2 / (2 sigma_still^2). The data fixes the
                                #     normal direction well and the tangential one poorly (sliding on smooth regions).
    multistart: int = 1         # R5: solve each frame from this many of its most similar solved frames, keep the lowest energy
    extrap: float = 0.0         # B2: start a frame from constant-velocity extrapolation of the two previous frames
                                #     (centres 2mu1 - mu2, rotations R1 (R2^T R1)); 0 = copy the previous frame
    fit: Config = field(default_factory=Config)


def cauchy(x, c):
    """Robust cost of a squared, normalised residual x: 0.5 c^2 log(1 + x / c^2) (~0.5 x for small x)."""
    return 0.5 * c ** 2 * torch.log1p(x / c ** 2)


class Links:
    """Neighbour links from the reference frame.
    mode 'knn'    : K nearest centres (Euclidean).
    mode 'surface': B3. Links follow the surface: a data-point graph (k nearest points) keeps only edges that run ALONG
                    the surface (offset from each end's tangent plane < max_ratio x edge length; an edge jumping across a
                    gap between two limbs points along the normal, ratio ~1). Gaussians k and j are linked when at least
                    min_edges such edges join a point of k to a point of j. Neighbour lists are padded (mask w)."""

    def __init__(self, P_ref, K, X_ref=None, mode="knn", k_graph=8, max_ratio=0.5, min_edges=2):
        mu, d6 = P_ref[0], P_ref[1]
        dev = mu.device
        R = G.rot6d_to_matrix(d6)
        m = len(mu)
        if mode == "knn":
            _, nb = cKDTree(mu.cpu().numpy()).query(mu.cpu().numpy(), K + 1)
            nb = nb[:, 1:]
            w = np.ones(nb.shape, np.float32)
        else:
            Xn = np.asarray(X_ref)
            a = G.assign(torch.tensor(Xn, dtype=torch.float32), tuple(t.cpu() for t in P_ref)).numpy()
            _, nbp = cKDTree(Xn).query(Xn, k_graph + 1)
            C = Xn[nbp].mean(1)
            Q = Xn[nbp] - C[:, None]
            _, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))
            nrm = V[:, :, 0]
            i = np.repeat(np.arange(len(Xn)), k_graph)
            j = nbp[:, 1:].reshape(-1)
            e = Xn[j] - Xn[i]
            L = np.linalg.norm(e, axis=1) + 1e-12
            ok = (np.abs((e * nrm[i]).sum(1)) / L < max_ratio) & (np.abs((e * nrm[j]).sum(1)) / L < max_ratio)
            A = np.zeros((m, m), np.int64)
            np.add.at(A, (a[i[ok]], a[j[ok]]), 1)
            A = A + A.T
            np.fill_diagonal(A, 0)
            lists = [np.where(A[k] >= min_edges)[0] for k in range(m)]
            self.n_dropped = int((~ok).sum())
            Kmax = max(1, max(len(l) for l in lists))
            nb = np.zeros((m, Kmax), np.int64)
            w = np.zeros((m, Kmax), np.float32)
            for k, l in enumerate(lists):
                if len(l) == 0:                                   # isolated: fall back to its nearest centre
                    l = cKDTree(mu.cpu().numpy()).query(mu[k].cpu().numpy(), 2)[1][1:]
                nb[k, :len(l)] = l
                w[k, :len(l)] = 1
        self.nb = torch.tensor(nb, dtype=torch.long, device=dev)
        self.w = torch.tensor(w, device=dev)
        self.wn = self.w / self.w.sum(1, keepdim=True)               # each Gaussian's links average to 1
        self.c = torch.einsum("mji,mkj->mki", R, mu[self.nb] - mu[:, None])               # (m,K,3) R_k^T (mu_j - mu_k)
        self.Rrel = torch.einsum("mji,mkjl->mkil", R, R[self.nb])                         # (m,K,3,3) R_k^T R_j

    def cost(self, mu, R, cfg, c_rob):
        r = torch.einsum("mji,mkj->mki", R, mu[self.nb] - mu[:, None]) - self.c
        place = cauchy((r ** 2).sum(-1) / cfg.sigma_link ** 2, c_rob)
        Rrel = torch.einsum("mji,mkjl->mkil", R, R[self.nb])
        turn = cauchy(((Rrel - self.Rrel) ** 2).sum((-1, -2)) / cfg.sigma_rot ** 2, c_rob)
        return cfg.lam_link * (place * self.wn).sum(), cfg.lam_rot * (turn * self.wn).sum()

    def residuals(self, mu, R):
        r = torch.einsum("mji,mkj->mki", R, mu[self.nb] - mu[:, None]) - self.c
        return r.norm(dim=-1)[self.w > 0]


def frame_energy(X, P, P_ref, links, cfg, EPS, ref, tau, c_rob, n_over_m):
    """X (n,3) on the device, P a set of m Gaussians (no batch dim). Data terms come from fit_gpu.terms_b (B = 1),
    with the annealed explain when tau > 0."""
    fc = cfg.fit
    M = torch.ones(1, len(X), device=X.device)
    T = {k: v[0] for k, v in FG.terms_b(X[None], M, tuple(t[None] for t in P), fc, EPS, ref, tau).items()}
    mu, d6, log_s, _, kraw = P
    R = G.rot6d_to_matrix(d6)
    place, turn = links.cost(mu, R, cfg, c_rob)
    prior = (((log_s - P_ref[2]) ** 2).sum() / (2 * cfg.sigma_logs ** 2)
             + (((G.curv(kraw, G.sizes(log_s)) - G.curv(P_ref[4], G.sizes(P_ref[2]))) ** 2).sum() / (2 * cfg.sigma_k ** 2)
                if fc.bend else 0.0))
    T.update(place=n_over_m * place, turn=n_over_m * turn, prior=cfg.lam_prior * n_over_m * prior)
    return T


def fit_frame(X_np, P_init, P_ref, links, cfg, EPS):
    X = torch.tensor(X_np, dtype=torch.float32, device=P_init[0].device)
    ref = DataSurface(X, cfg.fit)
    P = tuple(t.detach().clone().requires_grad_(True) for t in P_init)
    groups = [{"params": [P[0]], "lr": cfg.lr_mu}, {"params": [P[1]], "lr": cfg.lr_rot},
              {"params": [P[2]], "lr": cfg.lr_s}]
    if cfg.fit.bend:
        groups.append({"params": [P[4]], "lr": cfg.lr_k})
    opt = torch.optim.Adam(groups)
    n_over_m = len(X) / len(P[0])
    n_anneal = int(cfg.anneal_frac * cfg.steps)
    mu0 = P_init[0].detach().clone()
    n0 = G.rot6d_to_matrix(P_init[1].detach())[:, :, 0]                 # starting normals (axis 0)
    for it in range(cfg.steps):
        f = min(it / max(n_anneal, 1), 1.0)
        tau = cfg.tau0 * (1 - f) ** 2 if it < n_anneal else 0.0
        c_rob = cfg.robust_c0 * (cfg.robust_c / cfg.robust_c0) ** f           # strict -> relaxed
        opt.zero_grad()
        T = frame_energy(X, P, P_ref, links, cfg, EPS, ref, tau, c_rob, n_over_m)
        E = FG.total_b(T, cfg.fit) + T["place"] + T["turn"] + T["prior"]
        if cfg.lam_still > 0:
            dmu = P[0] - mu0
            tang = dmu - (dmu * n0).sum(-1, keepdim=True) * n0
            E = E + cfg.lam_still * n_over_m * (tang ** 2).sum() / (2 * cfg.sigma_still ** 2)
        E.backward()
        opt.step()
    with torch.no_grad():
        T = frame_energy(X, P, P_ref, links, cfg, EPS, ref, 0.0, cfg.robust_c, n_over_m)
    return tuple(t.detach() for t in P), {k: float(v) / len(X) for k, v in T.items()}


def frame_order(Xs, ref_frame, mode):
    """List of (frame, start-from frame) in solving order."""
    T = len(Xs)
    if mode == "time":
        return [(t, t - 1) for t in range(ref_frame + 1, T)] + [(t, t + 1) for t in range(ref_frame - 1, -1, -1)]
    from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order
    from reference import distance_matrix
    D = distance_matrix(Xs, centre=True)
    tree = minimum_spanning_tree(D + 1e-9 * (1 - np.eye(T)))
    order, pred = breadth_first_order(tree, ref_frame, directed=False)
    frame_order.D = D
    return [(int(t), int(pred[t])) for t in order[1:]]


@torch.no_grad()
def extrapolate(P1, P2, a):
    """Constant-velocity guess for the next frame from the last two (P1 newer). a scales the step (1 = full)."""
    mu = P1[0] + a * (P1[0] - P2[0])
    R1, R2 = G.rot6d_to_matrix(P1[1]), G.rot6d_to_matrix(P2[1])
    dR = R1 @ R2.transpose(1, 2)                                   # world-frame rotation from frame 2 to frame 1
    if a != 1.0:                                                   # scale the rotation angle by a (axis-angle)
        ang = torch.arccos(torch.clamp((dR.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2, -1, 1))
        w = torch.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], -1)
        axis = w / (2 * torch.sin(ang)[:, None] + 1e-9)
        K = torch.zeros_like(dR)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
        K = K - K.transpose(1, 2)
        th = (a * ang)[:, None, None]
        dR = torch.eye(3, device=dR.device) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K
    R = dR @ R1
    d6 = torch.cat([R[:, :, 0], R[:, :, 1]], -1)
    return (mu, d6) + tuple(P1[2:])


def propagate(Xs, P_ref, ref_frame, cfg=None, log=print):
    """Xs: list of (n_t,3) arrays. P_ref: Gaussians fitted on frame ref_frame. Returns list of per-frame Gaussian sets."""
    cfg = cfg or TrackConfig()
    cfg.fit._rho = 0.0                                             # strict thinness while tracking
    P_ref = tuple(t.detach().clone().to(DEV) for t in P_ref)
    links = Links(P_ref, cfg.K_nb, Xs[ref_frame], cfg.link_mode)
    if cfg.link_mode == "surface":
        deg = (links.w > 0).sum(1).float()
        log(f"surface links: {int(deg.sum()) // 2} links, degree mean {float(deg.mean()):.1f} min {int(deg.min())} max "
            f"{int(deg.max())}; data edges dropped as off-surface: {links.n_dropped}")
    EPS = G.trunc_normal(cfg.fit.S, cfg.fit.trunc, 1).to(DEV)
    Ps = [None] * len(Xs)
    Ps[ref_frame] = P_ref
    parent = frame_order(Xs, ref_frame, cfg.order)
    t0 = time.time()
    info = {}
    cents = [x.mean(0) for x in Xs]
    for t, prev in parent:
        prev2 = prev - 1 if t > prev else prev + 1
        init = Ps[prev]
        if cfg.order == "mst":                                   # parent may be far in time: move to this frame's centroid
            shift = torch.tensor(cents[t] - cents[prev], dtype=torch.float32, device=init[0].device)
            init = (init[0] + shift,) + tuple(init[1:])
        elif cfg.extrap > 0 and 0 <= prev2 < len(Xs) and Ps[prev2] is not None:
            init = extrapolate(Ps[prev], Ps[prev2], cfg.extrap)
        Ps[t], info[t] = fit_frame(Xs[t], init, P_ref, links, cfg, EPS)
        if cfg.order == "mst" and cfg.multistart > 1:                # R5: other starts, keep the lowest energy
            D = frame_order.D
            energy = lambda I: sum(I[k] for k in ("explain", "stick", "thin", "cover", "place", "turn", "prior"))
            best = energy(info[t])
            cands = [c for c in np.argsort(D[t]) if c != t and c != prev and Ps[c] is not None][: cfg.multistart - 1]
            for c in cands:
                shift = torch.tensor(cents[t] - cents[c], dtype=torch.float32, device=Ps[c][0].device)
                P_c, I_c = fit_frame(Xs[t], (Ps[c][0] + shift,) + tuple(Ps[c][1:]), P_ref, links, cfg, EPS)
                if energy(I_c) < best:
                    best, Ps[t], info[t], prev = energy(I_c), P_c, I_c, int(c)
        with torch.no_grad():
            lr = links.residuals(Ps[t][0], G.rot6d_to_matrix(Ps[t][1]))
        info[t]["link_res_mm"] = float(1000 * lr.median())
        log(f"frame {t:3d} (from {prev:3d}): explain={info[t]['explain']:7.3f} stick={info[t]['stick']:6.3f} "
            f"thin={info[t]['thin']:6.3f} cover={info[t]['cover']:6.3f} place={info[t]['place']:6.3f} "
            f"turn={info[t]['turn']:6.3f} prior={info[t]['prior']:6.3f} | link residual median "
            f"{info[t]['link_res_mm']:.1f} mm | {time.time() - t0:.0f}s")
    return [tuple(t.cpu() for t in P) for P in Ps], info


# ------------------------------------------------------------------ step 5: correspondence
class Mapper:
    def __init__(self, Xs, Ps, bend, mode="hard", topk=3):
        self.Xs, self.Ps, self.bend, self.mode, self.topk = Xs, Ps, bend, mode, topk
        self.trees = [cKDTree(x) for x in Xs]

    def _geom(self, t):
        mu, d6, log_s, logit, kraw = self.Ps[t]
        s = G.sizes(log_s)
        return mu, G.rot6d_to_matrix(d6), s, logit, (G.curv(kraw, s) if self.bend else None)

    @torch.no_grad()
    def transfer(self, Y, i, j):
        """Positions Y (n,3) in frame i -> predicted positions in frame j (no snapping)."""
        Y = torch.tensor(Y, dtype=torch.float32)
        mu_i, R_i, s_i, logit, k_i = self._geom(i)
        mu_j, R_j, s_j, _, k_j = self._geom(j)
        ld = G.log_density(Y, mu_i, R_i, s_i, logit, k_i)                     # (n,m)
        kk = 1 if self.mode == "hard" else self.topk
        top = ld.topk(kk, dim=1)
        w = torch.softmax(top.values, 1)                                        # (n,kk)
        out = torch.zeros_like(Y)
        U = G.own_units(Y, mu_i, R_i, s_i, k_i)                                 # (n,m,3)
        for c in range(kk):
            g = top.indices[:, c]
            u = U[torch.arange(len(Y)), g]                                      # own units in frame i
            l = u * s_j[g]
            if k_j is not None:
                l = torch.stack([l[:, 0] + G.bend_height(l[:, 1], l[:, 2], k_j[g]), l[:, 1], l[:, 2]], -1)
            x = mu_j[g] + torch.einsum("njk,nk->nj", R_j[g], l)
            out += w[:, c:c + 1] * x
        return out.numpy()

    def __call__(self, i, j):
        pred = self.transfer(self.Xs[i], i, j)
        return self.trees[j].query(pred)[1], pred
