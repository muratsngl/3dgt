"""Step 2: fit m Gaussians to ONE frame of points (no time yet).

We fit a Gaussian mixture model (GMM) by gradient descent in PyTorch, using the
parameterization we will reuse over time: center mu, rotation R, scale s.
    covariance  Sigma = R diag(s^2) R^T
    local coord u     = S^-1 R^T (p - mu)        <- the same u as in our point-identity design
No rendering / splatting is involved: "Gaussian" here just means a Gaussian distribution.
"""
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from gen import make_sequence

LOG_2PI = float(np.log(2 * np.pi))
MIN_LOG_S = float(np.log(0.01))   # scale floor: 1 cm (see note in Gaussians.log_prob)


# ---------------------------------------------------------------- rotation helper
def rot6d_to_matrix(d6):
    """(m,6) -> (m,3,3). 6D rotation representation (Zhou et al., CVPR 2019, also used by Chao et al.).
    Why: a raw 3x3 matrix is not guaranteed to be a rotation after a gradient step. Here we let the
    optimizer move any 6 numbers, and Gram-Schmidt turns them into a valid rotation every time."""
    a1, a2 = d6[:, :3], d6[:, 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)                          # unit first axis
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)  # remove b1 part
    b3 = torch.cross(b1, b2, dim=-1)                                        # third axis, right-handed
    return torch.stack([b1, b2, b3], dim=-1)                                # columns of R


# ---------------------------------------------------------------- the model
class Gaussians(torch.nn.Module):
    """m Gaussians. Each has: center mu (3), rotation (6D), log-scales (3), mixture-weight logit (1)."""

    def __init__(self, mu, d6, log_s):
        super().__init__()
        self.mu = torch.nn.Parameter(mu)                  # (m,3) centers
        self.d6 = torch.nn.Parameter(d6)                  # (m,6) rotation
        self.log_s = torch.nn.Parameter(log_s)            # (m,3) log of the 3 axis scales
        self.logit_pi = torch.nn.Parameter(torch.zeros(len(mu)))  # (m,) mixture weights before softmax

    def scales(self):
        """Axis scales s = exp(clamp(log_s)). The ONLY place the 1 cm floor is applied,
        so the Mahalanobis term and the volume term always use the same scale."""
        return torch.exp(torch.clamp(self.log_s, min=MIN_LOG_S))

    def local_coords(self, X):
        """u = S^-1 R^T (x - mu) for every point and every Gaussian -> (n,m,3).
        Units: 'standard deviations along each Gaussian axis'. |u|^2 is the squared Mahalanobis distance."""
        R = rot6d_to_matrix(self.d6)                                   # (m,3,3)
        diff = X[:, None, :] - self.mu[None]                           # (n,m,3)
        u = torch.einsum("nmj,mjk->nmk", diff, R)                      # R^T diff (R columns are axes)
        return u / self.scales()[None]

    def log_prob(self, X):
        """log( pi_k * N(x_i ; mu_k, Sigma_k) ) -> (n,m).
        N in local coords: -0.5|u|^2 - sum(log s) - (3/2) log 2pi   (log|Sigma|^0.5 = sum log s).
        Note: a GMM likelihood is unbounded if one Gaussian collapses onto few points (s -> 0), so we
        clamp log-scales from below. This is standard GMM regularization (Bishop, PRML ch. 9)."""
        log_s = torch.log(self.scales())
        u = self.local_coords(X)
        logN = -0.5 * (u ** 2).sum(-1) - log_s.sum(-1)[None] - 1.5 * LOG_2PI
        return logN + torch.log_softmax(self.logit_pi, 0)[None]

    def nll(self, X):
        """Negative log-likelihood of the points under the mixture (the loss).
        logsumexp over Gaussians = log of the sum of probabilities, computed stably."""
        return -torch.logsumexp(self.log_prob(X), dim=1).mean()

    @torch.no_grad()
    def assign(self, X):
        """Hard assignment: each point goes to the Gaussian with the highest posterior (responsibility)."""
        return self.log_prob(X).argmax(1).numpy()


# ---------------------------------------------------------------- initialization
def init_from_kmeans(X, m, seed=0):
    """k-means++ centers, then each cluster's own covariance is turned into (R, s).
    Why start here: gradient descent on a GMM is sensitive to initialization (local minima)."""
    cen, lab = kmeans2(X, m, minit="++", seed=seed)
    mu, d6, log_s = [], [], []
    glob = np.cov(X.T)
    for k in range(m):
        P = X[lab == k]
        C = np.cov(P.T) if len(P) > 5 else glob
        ev, evec = np.linalg.eigh(C + 1e-6 * np.eye(3))        # eigenvectors = principal axes
        if np.linalg.det(evec) < 0:                            # make it a proper rotation (det=+1)
            evec[:, -1] *= -1
        mu.append(P.mean(0) if len(P) else cen[k])
        d6.append(np.concatenate([evec[:, 0], evec[:, 1]]))    # first two columns = 6D rep
        log_s.append(0.5 * np.log(np.maximum(ev, 1e-4)))       # s = sqrt(eigenvalue), floored at 1 cm
    f = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
    return Gaussians(f(mu), f(d6), f(log_s))


# ---------------------------------------------------------------- optimization
def fit(X, m, steps=600, seed=0, verbose=True):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32)
    g = init_from_kmeans(X, m, seed)
    init_labels, init_nll = g.assign(Xt), g.nll(Xt).item()
    # Different learning rates: centers are in meters (small steps), log-scales/rotations are unitless.
    opt = torch.optim.Adam([
        {"params": [g.mu], "lr": 2e-3},
        {"params": [g.d6, g.log_s], "lr": 1e-2},
        {"params": [g.logit_pi], "lr": 1e-2},
    ])
    for it in range(steps + 1):
        opt.zero_grad()
        loss = g.nll(Xt)          # full batch: 3000 points x m Gaussians is tiny
        loss.backward()           # autograd computes d loss / d (mu, d6, log_s, logit_pi)
        opt.step()
        if verbose and it % 150 == 0:
            print(f"  m={m:2d} step {it:4d}  nll={loss.item():8.3f}")
    return g, init_labels, init_nll


# ---------------------------------------------------------------- metrics (use GT labels, scoring only)
def purity(pred, truth):
    """Fraction of points whose Gaussian's majority part equals their own part. 1.0 = every Gaussian is one part."""
    tot = 0
    for k in np.unique(pred):
        tot += np.bincount(truth[pred == k]).max()
    return tot / len(pred)


def part_integrity(pred, truth):
    """Mean over GT parts of the fraction of that part's points held by its single biggest Gaussian.
    1.0 = no part is split across Gaussians. (Low value = a part is split into several Gaussians.)"""
    fr = [np.bincount(pred[truth == p]).max() / (truth == p).sum() for p in np.unique(truth)]
    return float(np.mean(fr))


def nmi(a, b):
    """Normalized mutual information between two labelings (symmetric, 0..1, invariant to label names)."""
    n = len(a)
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    C = np.zeros((ia.max() + 1, ib.max() + 1))
    np.add.at(C, (ia, ib), 1)
    P = C / n
    pa, pb = P.sum(1), P.sum(0)
    nz = P > 0
    mi = (P[nz] * np.log(P[nz] / np.outer(pa, pb)[nz])).sum()
    ha, hb = -(pa[pa > 0] * np.log(pa[pa > 0])).sum(), -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return mi / np.sqrt(ha * hb)


# ---------------------------------------------------------------- run
if __name__ == "__main__":
    import os
    seq = make_sequence()
    X, part = seq["X"][0], seq["part"][0]
    print(f"frame 0: {len(X)} points, {len(np.unique(part))} true parts\n")
    cols = plt.get_cmap("tab20")
    ms = (10, 16)
    fig, ax = plt.subplots(2, len(ms), figsize=(5.5 * len(ms), 9))
    for c, m in enumerate(ms):
        g, lab0, nll0 = fit(X, m)
        lab = g.assign(torch.tensor(X, dtype=torch.float32))
        print(f"m={m}: nll {nll0:.3f} -> {g.nll(torch.tensor(X, dtype=torch.float32)).item():.3f}")
        for name, l in (("k-means init", lab0), ("after fit", lab)):
            print(f"   {name:13s} purity={purity(l, part):.3f}  NMI={nmi(l, part):.3f}  "
                  f"part-integrity={part_integrity(l, part):.3f}  gaussians-used={len(np.unique(l))}")
        mu = g.mu.detach().numpy()
        for r, (u, v) in enumerate([(0, 1), (2, 1)]):
            ax[r, c].scatter(X[:, u], X[:, v], s=1.5, c=[cols(k % 20) for k in lab])
            ax[r, c].scatter(mu[:, u], mu[:, v], marker="x", c="k", s=40)
            ax[r, c].set_aspect("equal"); ax[r, c].set_title(f"m={m} after fit, {'front' if r == 0 else 'side'}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fit_frame0.png")
    plt.tight_layout(); plt.savefig(out, dpi=110)
    print("saved", out)
