"""Synthetic articulated capsule figure -> per-frame noisy point clouds.

Every frame is sampled independently: no point persists between frames, so there is no
point correspondence in the input. Ground truth is kept only for scoring:
  part : index of the capsule the point lies on
  rest : the point's position on the rest (T-pose) figure; two points in different frames
         are the "same material point" iff their rest positions are close (same part).
"""
import numpy as np

# name, parent, pivot, capsule end a, capsule end b, radius
PARTS = [
    ("torso",   -1, (0, 1.17, 0),   (0, .90, 0),    (0, 1.45, 0),   .17),
    ("head",     0, (0, 1.50, 0),   (0, 1.67, 0),   (0, 1.675, 0),  .11),
    ("L_uarm",   0, (.20, 1.4, 0),  (.20, 1.4, 0),  (.50, 1.4, 0),  .06),
    ("L_farm",   2, (.50, 1.4, 0),  (.50, 1.4, 0),  (.78, 1.4, 0),  .05),
    ("R_uarm",   0, (-.20, 1.4, 0), (-.20, 1.4, 0), (-.50, 1.4, 0), .06),
    ("R_farm",   4, (-.50, 1.4, 0), (-.50, 1.4, 0), (-.78, 1.4, 0), .05),
    ("L_thigh",  0, (.09, .90, 0),  (.09, .90, 0),  (.09, .50, 0),  .08),
    ("L_shin",   6, (.09, .50, 0),  (.09, .50, 0),  (.09, .10, 0),  .065),
    ("R_thigh",  0, (-.09, .90, 0), (-.09, .90, 0), (-.09, .50, 0), .08),
    ("R_shin",   8, (-.09, .50, 0), (-.09, .50, 0), (-.09, .10, 0), .065),
]
NP = len(PARTS)

# joint motion: angle(t) = bias + amp * sin(2*pi*freq*t/T + phase)   (degrees)
# entries: (axis, amp, bias, freq, phase)
MOTION = {
    0: [("y", 12, 0, 1, 0.0)],
    1: [("y", 25, 0, 1, 1.0), ("x", 8, 0, 1, 2.0)],
    2: [("z", 35, -10, 1, 0.5), ("y", 20, 0, 1, 1.5)],
    3: [("y", -35, -35, 1, 0.3)],
    4: [("z", -35, 10, 1, 2.0), ("y", -20, 0, 1, 3.0)],
    5: [("y", 35, 35, 1, 1.3)],
    6: [("x", 30, 0, 1, 0.0)],
    7: [("x", -35, -35, 1, 0.4)],
    8: [("x", -30, 0, 1, 0.0)],
    9: [("x", -35, -35, 1, 3.5)],
}


def rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rigid(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def make_poses(T=40, seed=0):
    """T[t, i] = 4x4 rigid map from the rest figure to the posed figure, part i, frame t."""
    rng = np.random.default_rng(seed)
    spec = {i: [(ax, amp * rng.uniform(.8, 1.2), b, f, ph + rng.uniform(0, .6))
                for ax, amp, b, f, ph in MOTION[i]] for i in range(NP)}
    poses = np.zeros((T, NP, 4, 4))
    for t in range(T):
        for i, (_, parent, pivot, *_r) in enumerate(PARTS):
            R = np.eye(3)
            for ax, amp, b, f, ph in spec[i]:
                R = R @ rot(ax, b + amp * np.sin(2 * np.pi * f * t / T + ph))
            pv = np.array(pivot, float)
            local = rigid(np.eye(3), pv) @ rigid(R, 0 * pv) @ rigid(np.eye(3), -pv)
            if i == 0:  # root also sways
                sway = np.array([.03 * np.sin(2 * np.pi * t / T), .02 * np.sin(4 * np.pi * t / T), 0])
                local = rigid(np.eye(3), sway) @ local
            poses[t, i] = local if parent < 0 else poses[t, parent] @ local
    return poses


def capsule_dist(x, a, b, r):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    h = np.clip(((x - a) @ ba) / (ba @ ba), 0, 1)
    return np.linalg.norm(x - a - h[:, None] * ba, axis=1) - r


def _sample_capsule(i, n, rng):
    _, _, _, a, b, r = PARTS[i]
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    e = (b - a) / L
    helper = np.array([1., 0, 0]) if abs(e[0]) < .9 else np.array([0, 1., 0])
    u = np.cross(e, helper); u /= np.linalg.norm(u)
    w = np.cross(e, u)
    p_cyl = 2 * np.pi * r * L / (2 * np.pi * r * L + 4 * np.pi * r * r)
    on_cyl = rng.random(n) < p_cyl
    out = np.zeros((n, 3))
    nc = on_cyl.sum()
    s, phi = rng.uniform(0, L, nc), rng.uniform(0, 2 * np.pi, nc)
    out[on_cyl] = a + s[:, None] * e + r * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * w)
    v = rng.normal(size=(n - nc, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    cen = np.where((v @ e >= 0)[:, None], b, a)
    out[~on_cyl] = cen + r * v
    return out


def sample_frame(poses, t, n_pts, rng, noise=0.003):
    """Fresh noisy surface samples of the union of the capsules at frame t."""
    areas = np.array([2 * np.pi * p[5] * np.linalg.norm(np.array(p[4]) - np.array(p[3]))
                      + 4 * np.pi * p[5] ** 2 for p in PARTS])
    cand = rng.multinomial(4 * n_pts, areas / areas.sum())
    X, rest, part = [], [], []
    for i in range(NP):
        pr = _sample_capsule(i, cand[i], rng)
        x = pr @ poses[t, i][:3, :3].T + poses[t, i][:3, 3]
        keep = np.ones(len(x), bool)
        for j in range(NP):          # drop points buried inside another capsule
            if j == i:
                continue
            Tinv = np.linalg.inv(poses[t, j])
            q = x @ Tinv[:3, :3].T + Tinv[:3, 3]
            keep &= capsule_dist(q, PARTS[j][3], PARTS[j][4], PARTS[j][5]) >= 0
        X.append(x[keep]); rest.append(pr[keep]); part.append(np.full(keep.sum(), i))
    X, rest, part = map(np.concatenate, (X, rest, part))
    sel = rng.permutation(len(X))[:n_pts]
    X, rest, part = X[sel], rest[sel], part[sel]
    return X + noise * rng.normal(size=X.shape), rest, part


def make_sequence(T=40, n_pts=3000, seed=0, noise=0.003):
    rng = np.random.default_rng(seed + 1000)
    poses = make_poses(T, seed)
    frames = [sample_frame(poses, t, n_pts, rng, noise) for t in range(T)]
    return dict(poses=poses,
                X=[f[0] for f in frames], rest=[f[1] for f in frames], part=[f[2] for f in frames])


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree

    seq = make_sequence()
    T = len(seq["X"])
    # scale check: how far do material points move per frame vs. point spacing?
    rng = np.random.default_rng(0)
    _, rest0, part0 = sample_frame(seq["poses"], 0, 2000, rng, 0.0)
    disp = []
    for t in range(T - 1):
        xs = []
        for tt in (t, t + 1):
            xs.append(np.stack([seq["poses"][tt, p][:3, :3] @ r + seq["poses"][tt, p][:3, 3]
                                for r, p in zip(rest0, part0)]))
        disp.append(np.linalg.norm(xs[1] - xs[0], axis=1))
    disp = np.array(disp)
    nn = cKDTree(seq["X"][0]).query(seq["X"][0], k=2)[0][:, 1]
    print(f"frames={T}, points/frame={len(seq['X'][0])}")
    print(f"mean NN spacing within a frame: {nn.mean():.4f}")
    print(f"material-point motion per frame: mean {disp.mean():.4f}, 95th pct {np.percentile(disp, 95):.4f}, max {disp.max():.4f}")

    cols = plt.get_cmap("tab10")
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for c, t in enumerate([0, T // 3, 2 * T // 3]):
        for r, (u, v, name) in enumerate([(0, 1, "front (x,y)"), (2, 1, "side (z,y)")]):
            ax[r, c].scatter(seq["X"][t][:, u], seq["X"][t][:, v], s=1.5, c=[cols(p) for p in seq["part"][t]])
            ax[r, c].set_aspect("equal"); ax[r, c].set_title(f"frame {t}  {name}")
    import os
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames.png")
    plt.tight_layout(); plt.savefig(out, dpi=110)
    print("saved", out)
