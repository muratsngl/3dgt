"""What a Gaussian is in 3dg-new (shared by every later step).

A set of m Gaussians is four tensors:
    mu     (m,3)  centre, in metres (world frame)
    d6     (m,6)  orientation, stored as two 3-vectors (the "6D" representation); always turned into a valid rotation
    log_s  (m,3)  log of the three sizes (standard deviations along the three axes), in log-metres
    logit  (m,)   mixture weight before softmax (the share of points the Gaussian should explain)
    kraw   (m,3)  bending (optional 5th tensor, added in iteration A1): curvature of the middle sheet, raw values.
                  Axis 0 is the NORMAL axis; the sheet is  l0 = h(l1,l2) = 0.5*k1*l1^2 + 0.5*k2*l2^2 + k12*l1*l2.
                  The map (l0,l1,l2) -> (l0-h, l1, l2) has Jacobian determinant 1, so the bent density is still
                  exactly normalised. kraw = 0 gives the flat Gaussian (all old behaviour).

Reused from the old fit.py: rot6d_to_matrix (unchanged) and the size floor idea.
"""
import numpy as np
import torch

LOG_2PI = float(np.log(2 * np.pi))
SIZE_FLOOR = 0.002   # metres. Sizes never go below 2 mm (the noise is 3 mm, so the floor should not bind in practice).


def rot6d_to_matrix(d6):
    """(...,6) -> (...,3,3) rotation matrices whose COLUMNS are the Gaussian's three axes.
    The optimizer may move the 6 numbers anywhere; Gram-Schmidt always turns them into a valid rotation.
    (Zhou et al., CVPR 2019. Copied unchanged from the old fit.py.)"""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def sizes(log_s):
    """Sizes in metres, with the floor applied. The only place the floor is applied."""
    return torch.exp(torch.clamp(log_s, min=float(np.log(SIZE_FLOOR))))


KMAX = 60.0          # 1/m. Largest curvature a sheet may take (radius ~17 mm, below the thinnest limb, 50 mm).
BEND_ANGLE = 1.0     # rad. A2: the sheet may turn by at most ~this angle between its centre and 2 sigma along it,
                     # i.e. |k| <= BEND_ANGLE / (2 * largest tangential size). Stops big coarse Gaussians from folding.


def curv(kraw, s=None):
    """Raw bending values -> curvatures (1/m), smoothly limited to +-kmax, where kmax = KMAX or, if the sizes s (m,3)
    are given, min(KMAX, BEND_ANGLE / (2 * max(s1, s2))) per Gaussian."""
    if s is None:
        return KMAX * torch.tanh(kraw / KMAX)
    kmax = torch.clamp(BEND_ANGLE / (2 * s[:, 1:].max(1).values), max=KMAX)[:, None]
    return kmax * torch.tanh(kraw / kmax)


def bend_height(l1, l2, k):
    """Height of the bent middle sheet above the tangent plane, at tangent coordinates (l1,l2) (metres)."""
    return 0.5 * k[..., 0] * l1 ** 2 + 0.5 * k[..., 1] * l2 ** 2 + k[..., 2] * l1 * l2


def sample_points(mu, R, s, EPS, kappa=None):
    """Fixed offsets EPS (S,3) in own units -> world samples (m,S,3), following the bent sheet if kappa is given."""
    l = s[:, None, :] * EPS[None]
    if kappa is not None:
        l = torch.stack([l[..., 0] + bend_height(l[..., 1], l[..., 2], kappa[:, None, :]), l[..., 1], l[..., 2]], -1)
    return mu[:, None, :] + torch.einsum("mjk,msk->msj", R, l)


def own_units(X, mu, R, s, kappa=None):
    """Every point described in every Gaussian's own units -> (n,m,3).
    Component a = (distance from the centre along axis a) / (size along axis a).
    Its length is 'how many sigmas away' (the Mahalanobis distance); the 3-sigma rule uses this length."""
    diff = X[:, None, :] - mu[None]                       # (n,m,3) offset from each centre, world frame
    l = torch.einsum("nmj,mjk->nmk", diff, R)             # rotate into each Gaussian's axes
    if kappa is not None:                                 # measure the normal offset from the bent sheet
        l = torch.stack([l[..., 0] - bend_height(l[..., 1], l[..., 2], kappa[None]), l[..., 1], l[..., 2]], -1)
    return l / s[None]                                    # divide by sizes


def log_density(X, mu, R, s, logit, kappa=None):
    """log( weight_k * GaussianDensity_k(x) ) for every point and Gaussian -> (n,m)."""
    u = own_units(X, mu, R, s, kappa)
    return (-0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[None] - 1.5 * LOG_2PI
            + torch.log_softmax(logit, 0)[None])


def nearest_world(X, mu):
    """Each point -> the Gaussian whose CENTRE is closest in world distance -> (n,).
    No longer the assignment rule (it left ~15% of points outside 3 sigma of their Gaussian); kept for diagnostics."""
    return torch.cdist(X, mu).argmin(1)


def assign(X, P):
    """Assignment rule (agreed): each point belongs to the Gaussian under which it is MOST LIKELY
    (highest weight x density; the same quantity the 'explain' term uses) -> (n,). No gradient."""
    mu, d6, log_s, logit = P[:4]
    kappa = curv(P[4], sizes(log_s)) if len(P) > 4 else None
    with torch.no_grad():
        return log_density(X, mu, rot6d_to_matrix(d6), sizes(log_s), logit, kappa).argmax(1)


def from_points(P, floor=SIZE_FLOOR):
    """Start values (mu, d6, log_s) from a set of points: their mean, their principal axes, and the spread along each axis."""
    mu = P.mean(0)
    w, V = np.linalg.eigh(np.cov(P.T) + 1e-9 * np.eye(3))      # eigenvalues ascending: axis 0 = smallest spread
    if np.linalg.det(V) < 0:
        V[:, 2] *= -1                                           # keep a right-handed frame (a proper rotation)
    s = np.sqrt(np.maximum(w, floor ** 2))
    return mu, np.concatenate([V[:, 0], V[:, 1]]), np.log(s)


def make_set(parts):
    """List of (mu, d6, log_s) -> tuple of tensors (mu, d6, log_s, logit, kraw) with equal weights, flat sheets."""
    f = lambda i: torch.tensor(np.stack([p[i] for p in parts]), dtype=torch.float32)
    return f(0), f(1), f(2), torch.zeros(len(parts)), torch.zeros(len(parts), 3)


def trunc_normal(S, r, seed):
    """S fixed sample offsets in own units, each of length <= r sigmas (rejection sampling).
    Every Gaussian uses the SAME offsets, so sample j means the same spot of every Gaussian."""
    g = torch.Generator().manual_seed(seed)
    out = []
    while len(out) < S:
        e = torch.randn(3, generator=g)
        if e.norm() <= r:
            out.append(e)
    return torch.stack(out)
