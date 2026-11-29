"""Step 3 (coarse level): fit m Gaussians jointly to a *subsampled* sequence of frames.

What is optimized (one loss over all chosen frames):
    shared over time : scales s_k, mixture weights pi_k         (identity of Gaussian k = same shape every frame)
    per frame        : center mu_k(f), rotation R_k(f)           (the Gaussian's motion)

    total = mean_f NLL(f)  +  lam_cross * cross-frame  +  lam_smooth * acceleration  +  lam_move * movement

Two alternating levels (EM-like), repeated for several rounds:
  E-step (no gradient): 1) assign every point of every frame to its most likely Gaussian,
                        2) inside each Gaussian, softly match frame f's points to frame g's points with
                           unbalanced optimal transport (Sinkhorn) after carrying f's points along the
                           Gaussian's motion.  Points with no counterpart simply stay unmatched.
  M-step (gradient)   : adjust poses / shared shape so the matched points land together AND every frame
                        is still explained by the mixture.  Because all frames share one loss, evidence
                        from later frames pulls on earlier frames: that is the "go back in time" part.

Carrying a point with Gaussian k from frame f to g:   x = mu_k(g) + R_k(g) R_k(f)^T (p - mu_k(f))
(the scales cancel, so this is just a rigid motion).  Ground-truth labels are used ONLY in report/plots.

NOT in this step: merging / splitting Gaussians (discussed separately), temporal fine levels.
Untested code: run the smoke test first (see bottom of the chat message).
"""
import argparse
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from gen import make_sequence
from fit import rot6d_to_matrix, fit as fit_single, purity, nmi, part_integrity, LOG_2PI, MIN_LOG_S


# ------------------------------------------------------------------ model
class Track(torch.nn.Module):
    def __init__(self, F, g0):
        """F frames; g0 = single-frame Gaussians (from fit.py) used to initialise every frame."""
        super().__init__()
        m = len(g0.mu)
        self.mu = torch.nn.Parameter(g0.mu.detach().clone()[None].repeat(F, 1, 1))     # (F,m,3)
        self.d6 = torch.nn.Parameter(g0.d6.detach().clone()[None].repeat(F, 1, 1))     # (F,m,6)
        self.log_s = torch.nn.Parameter(g0.log_s.detach().clone())                      # (m,3) shared
        self.logit_pi = torch.nn.Parameter(g0.logit_pi.detach().clone())                # (m,)  shared

    def scales(self):
        return torch.exp(torch.clamp(self.log_s, min=MIN_LOG_S))

    def rot(self):
        F, m = self.mu.shape[:2]
        return rot6d_to_matrix(self.d6.reshape(F * m, 6)).reshape(F, m, 3, 3)

    def log_prob_frame(self, f, X, R):
        """log(pi_k N_k(x)) for the points X of frame f -> (n,m). Same maths as fit.py, with frame-f pose."""
        s = self.scales()
        diff = X[:, None, :] - self.mu[f][None]
        u = torch.einsum("nmj,mjk->nmk", diff, R[f]) / s[None]
        logN = -0.5 * (u ** 2).sum(-1) - torch.log(s).sum(-1)[None] - 1.5 * LOG_2PI
        return logN + torch.log_softmax(self.logit_pi, 0)[None]


# ------------------------------------------------------------------ unbalanced Sinkhorn (log domain)
def unbalanced_sinkhorn(C, eps, rho, iters):
    """Entropic optimal transport where row/column masses are NOT forced to match (KL-relaxed, strength rho).
    Every point has mass 1. Returns the transport plan (n x n'): plan[i,j] ~ how much point i is matched to j.
    Rows that have no good counterpart get little mass -> they are 'unmatched' (handles missing regions).
    Log-domain updates for numerical stability; c = rho/(rho+eps) is the unbalanced-OT damping factor."""
    n, n2 = C.shape
    f = torch.zeros(n)
    g = torch.zeros(n2)
    c = rho / (rho + eps)
    for _ in range(iters):
        f = -c * eps * torch.logsumexp((g[None, :] - C) / eps, dim=1)
        g = -c * eps * torch.logsumexp((f[:, None] - C) / eps, dim=0)
    return torch.exp((f[:, None] + g[None, :] - C) / eps)


# ------------------------------------------------------------------ E-step
@torch.no_grad()
def e_step(model, Xs, pairs, sigma, eps, rho, iters):
    """Hard-assign points, then match inside each Gaussian for every directed frame pair (f -> g)."""
    R = model.rot()
    m = model.mu.shape[1]
    need = sorted({a for p in pairs for a in p})
    labels = {f: model.log_prob_frame(f, Xs[f], R).argmax(1) for f in need}
    items, mass, src = [], 0.0, 0
    for f, g in pairs:
        for k in range(m):
            I = torch.where(labels[f] == k)[0]
            J = torch.where(labels[g] == k)[0]
            if len(I) < 3 or len(J) < 3:
                continue
            Rel = R[g, k] @ R[f, k].T
            x = model.mu[g, k] + (Xs[f][I] - model.mu[f, k]) @ Rel.T          # f's points carried to frame g
            C = ((x[:, None, :] - Xs[g][J][None]) ** 2).sum(-1) / sigma ** 2    # distance in units of sigma
            plan = unbalanced_sinkhorn(C, eps, rho, iters)
            items.append((f, g, k, I, J, plan))
            mass += plan.sum().item()
            src += len(I)
    return items, labels, mass / max(src, 1)


# ------------------------------------------------------------------ M-step loss
def total_loss(model, Xs, items, frames, lam_cross, lam_smooth, sigma, n_pairs, lam_move=0.0, move_pairs=()):
    R = model.rot()
    nll = 0.0
    for f in frames:
        nll = nll - torch.logsumexp(model.log_prob_frame(f, Xs[f], R), 1).mean()
    nll = nll / len(frames)
    cross = torch.zeros(())
    for f, g, k, I, J, plan in items:                    # plan is fixed (no gradient); poses get the gradient
        Rel = R[g, k] @ R[f, k].T
        x = model.mu[g, k] + (Xs[f][I] - model.mu[f, k]) @ Rel.T
        C = ((x[:, None, :] - Xs[g][J][None]) ** 2).sum(-1) / sigma ** 2
        cross = cross + (plan * C).sum()
    cross = cross / (max(n_pairs, 1) * float(np.mean([len(x) for x in Xs])))
    smooth = torch.zeros(())
    if lam_smooth > 0 and len(frames) > 2:
        a_mu = (model.mu[2:] - 2 * model.mu[1:-1] + model.mu[:-2]) / 0.03        # acceleration, in units of 3 cm
        a_R = R[2:] - 2 * R[1:-1] + R[:-2]
        smooth = (a_mu ** 2).sum(-1).mean() + (a_R ** 2).sum((-1, -2)).mean()
    # movement (first difference) between consecutive chosen frames: how far each Gaussian moves / turns
    move = torch.zeros(())
    if lam_move > 0 and len(move_pairs) > 0:
        a_idx = torch.tensor([p[0] for p in move_pairs]); b_idx = torch.tensor([p[1] for p in move_pairs])
        d_mu = (model.mu[b_idx] - model.mu[a_idx]) / 0.03                            # center shift, in units of 3 cm
        d_R = R[b_idx] - R[a_idx]                                                    # rotation-matrix difference
        move = (d_mu ** 2).sum(-1).mean() + (d_R ** 2).sum((-1, -2)).mean()
    return (nll + lam_cross * cross + lam_smooth * smooth + lam_move * move,
            (nll.item(), cross.item(), smooth.item(), move.item()))


# ------------------------------------------------------------------ stage A: forward warm start
def forward_pass(model, Xs, a):
    """Frame by frame: copy the previous frame's poses, then adjust ONLY this frame's poses
    using its likelihood + matching with the previous frame. A rough initial guess for the joint stage."""
    F = len(Xs)
    for f in range(1, F):
        with torch.no_grad():
            model.mu[f] = model.mu[f - 1]
            model.d6[f] = model.d6[f - 1]
        opt = torch.optim.Adam([{"params": [model.mu], "lr": a.lr_mu_fw}, {"params": [model.d6], "lr": a.lr_rot_fw}])
        for r in range(a.fw_rounds):
            items, _, mass = e_step(model, Xs, [(f - 1, f), (f, f - 1)], a.sigma_fw, a.eps, a.rho, a.sk_iters)
            for _ in range(a.fw_steps):
                opt.zero_grad()
                loss, parts = total_loss(model, Xs, items, [f], a.lam_cross, 0.0, a.sigma_fw, 2,
                                         a.lam_move_fw, [(f - 1, f)])
                loss.backward()
                model.mu.grad[torch.arange(F) != f] = 0       # only frame f may move
                model.d6.grad[torch.arange(F) != f] = 0
                opt.step()
        print(f"  forward frame {f:2d}: nll={parts[0]:7.3f} cross={parts[1]:7.3f} move={parts[3]:7.3f} matched-mass={mass:.2f}")


# ------------------------------------------------------------------ stage B: joint optimisation
def joint(model, Xs, a):
    F = len(Xs)
    pairs = []
    for off in a.offsets:
        for f in range(F - off):
            pairs += [(f, f + off), (f + off, f)]
    sigmas = np.geomspace(a.sigma_start, a.sigma_end, a.rounds)       # match tolerance shrinks over rounds
    opt = torch.optim.Adam([{"params": [model.mu], "lr": a.lr_mu},
                            {"params": [model.d6, model.log_s, model.logit_pi], "lr": a.lr_rot}])
    for r, sg in enumerate(sigmas):
        items, labels, mass = e_step(model, Xs, pairs, float(sg), a.eps, a.rho, a.sk_iters)
        for _ in range(a.steps):
            opt.zero_grad()
            loss, parts = total_loss(model, Xs, items, list(range(F)), a.lam_cross, a.lam_smooth, float(sg), len(pairs),
                                     a.lam_move, [(f, f + 1) for f in range(F - 1)])
            loss.backward()
            opt.step()
        print(f"  joint round {r + 1:2d}/{a.rounds}  sigma={sg:.3f}  nll={parts[0]:7.3f}  cross={parts[1]:7.3f}  "
              f"smooth={parts[2]:7.3f}  move={parts[3]:7.3f}  matched-mass={mass:.2f}")


# ------------------------------------------------------------------ report (uses ground truth, scoring only)
def report(labels, parts):
    F = len(labels)
    print("\nper-frame part metrics (ground truth used for scoring only):")
    for f in range(F):
        print(f"  frame {f:2d}: purity={purity(labels[f], parts[f]):.3f}  NMI={nmi(labels[f], parts[f]):.3f}  "
              f"part-integrity={part_integrity(labels[f], parts[f]):.3f}")
    # identity consistency: does a true part keep the same dominant Gaussian over time?
    dom = [{p: np.bincount(labels[f][parts[f] == p]).argmax() for p in np.unique(parts[f])} for f in range(F)]
    same = [np.mean([dom[f][p] == dom[0][p] for p in dom[0] if p in dom[f]]) for f in range(1, F)]
    print(f"\nidentity consistency (share of parts whose dominant Gaussian equals the frame-0 one): "
          f"mean {np.mean(same):.3f}, per frame {np.round(same, 2).tolist()}")


# ------------------------------------------------------------------ pictures
def make_pictures(model, Xs, labels, frame_ids, outdir, m, tag=""):
    if m <= 10:
        palette = [plt.get_cmap("tab10")(i) for i in range(m)]
    elif m <= 20:
        palette = [plt.get_cmap("tab20")(i) for i in range(m)]
    else:                                                          # many Gaussians: spread hues, shuffled so neighbours differ
        hues = plt.get_cmap("hsv")(np.linspace(0, 1, m, endpoint=False))
        palette = [tuple(hues[i]) for i in np.random.RandomState(0).permutation(m)]
    cols = lambda k: palette[k]
    allX = np.concatenate([x.numpy() for x in Xs])
    lim = {"x": (allX[:, 0].min() - .1, allX[:, 0].max() + .1), "z": (allX[:, 2].min() - .1, allX[:, 2].max() + .1),
           "y": (allX[:, 1].min() - .1, allX[:, 1].max() + .1)}
    mu = model.mu.detach().numpy()
    F = len(Xs)

    def draw(ax, f, u, v, key):
        X = Xs[f].numpy()
        ax.scatter(X[:, u], X[:, v], s=1.2, c=[cols(int(k)) for k in labels[f]])
        for k in range(m):                                         # trail of each Gaussian's center up to frame f
            ax.plot(mu[:f + 1, k, u], mu[:f + 1, k, v], "-", c="k", lw=0.6, alpha=.6)
        ax.scatter(mu[f, :, u], mu[f, :, v], marker="x", c="k", s=30)
        ax.set_xlim(*lim["x" if u == 0 else "z"]); ax.set_ylim(*lim["y"]); ax.set_aspect("equal")

    # 1) contact sheet of all frames (front view)
    ncol = 5
    nrow = int(np.ceil(F / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 4.2 * nrow))
    for i, ax in enumerate(np.atleast_1d(axs).ravel()):
        if i < F:
            draw(ax, i, 0, 1, "x"); ax.set_title(f"frame {frame_ids[i]}", fontsize=9)
        else:
            ax.axis("off")
    plt.tight_layout()
    p1 = os.path.join(outdir, f"track_frames_{tag}.png" if tag else "track_frames.png"); plt.savefig(p1, dpi=90); plt.close(fig)

    # 2) animated GIF (front + side), colors = Gaussian identity
    imgs = []
    for f in range(F):
        fig, axs = plt.subplots(1, 2, figsize=(8, 5))
        draw(axs[0], f, 0, 1, "x"); draw(axs[1], f, 2, 1, "z")
        fig.suptitle(f"frame {frame_ids[f]}  (same color = same Gaussian)")
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    p2 = os.path.join(outdir, f"track_{tag}.gif" if tag else "track.gif")
    imgs[0].save(p2, save_all=True, append_images=imgs[1:], duration=400, loop=0)
    print("saved", p1, "\nsaved", p2)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=20, help="number of Gaussians (over-segment first; merging comes later)")
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--stride", type=int, default=4, help="use every stride-th frame (coarse level)")
    ap.add_argument("--offsets", type=lambda s: [int(x) for x in s.split(",")], default=[1, 2],
                    help="frame-index offsets (in coarse frames) used for cross-frame pairs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--fw_rounds", type=int, default=3)
    ap.add_argument("--fw_steps", type=int, default=25)
    ap.add_argument("--lam_cross", type=float, default=1.0)
    ap.add_argument("--lam_smooth", type=float, default=0.05)
    ap.add_argument("--lam_move", type=float, default=0.01, help="movement penalty (first difference) in the joint stage")
    ap.add_argument("--lam_move_fw", type=float, default=0.01, help="movement penalty in the forward warm start")
    ap.add_argument("--eps", type=float, default=0.5, help="Sinkhorn entropy (in units of sigma^2)")
    ap.add_argument("--rho", type=float, default=2.0, help="how strongly masses must be matched (higher = fewer unmatched)")
    ap.add_argument("--sk_iters", type=int, default=20)
    ap.add_argument("--sigma_fw", type=float, default=0.12)
    ap.add_argument("--sigma_start", type=float, default=0.10)
    ap.add_argument("--sigma_end", type=float, default=0.03)
    ap.add_argument("--lr_mu_fw", type=float, default=1e-2)
    ap.add_argument("--lr_rot_fw", type=float, default=2e-2)
    ap.add_argument("--lr_mu", type=float, default=3e-3)
    ap.add_argument("--lr_rot", type=float, default=1e-2)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    # every run writes its log, picture and gif into runs/, named after its parameters
    g = lambda x: f"{x:g}"
    tag = (f"m{a.m}_T{a.T}_st{a.stride}_off{'-'.join(map(str, a.offsets))}_seed{a.seed}"
           f"_r{a.rounds}x{a.steps}_fw{a.fw_rounds}x{a.fw_steps}"
           f"_lc{g(a.lam_cross)}_ls{g(a.lam_smooth)}_lm{g(a.lam_move)}_lmfw{g(a.lam_move_fw)}"
           f"_sg{g(a.sigma_start)}-{g(a.sigma_end)}_eps{g(a.eps)}_rho{g(a.rho)}")
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, f"track_{tag}.txt")

    class Tee:                                   # print to the terminal and to the log file at once
        def __init__(self, *streams): self.streams = streams
        def write(self, x):
            for st in self.streams: st.write(x)
        def flush(self):
            for st in self.streams: st.flush()
    import sys
    log_file = open(log_path, "w")
    sys.stdout = Tee(sys.stdout, log_file)
    print("run:", tag)
    print("all arguments:", vars(a), "\n")

    seq = make_sequence(T=a.T, seed=a.seed)
    frame_ids = list(range(0, a.T, a.stride))
    Xs = [torch.tensor(seq["X"][t], dtype=torch.float32) for t in frame_ids]       # points only: unordered, no identity
    parts = [seq["part"][t] for t in frame_ids]                                      # scoring only
    print(f"coarse frames: {frame_ids}  (stride {a.stride}), m={a.m}")

    # how far do material points really move between consecutive chosen frames? (GT, for information only)
    P, rest, pt = seq["poses"], seq["rest"][0], seq["part"][0]
    pos = lambda t: np.einsum("nij,nj->ni", P[t, pt][:, :3, :3], rest) + P[t, pt][:, :3, 3]
    d = np.concatenate([np.linalg.norm(pos(b) - pos(a_), axis=1) for a_, b in zip(frame_ids[:-1], frame_ids[1:])])
    print(f"true motion between chosen frames: mean {d.mean():.3f} m, 95th pct {np.percentile(d, 95):.3f} m, max {d.max():.3f} m\n")

    print("frame 0: single-frame fit (same as fit.py)")
    g0, _, _ = fit_single(seq["X"][0], a.m, steps=300, seed=a.seed, verbose=False)
    model = Track(len(Xs), g0)
    print("stage A: forward warm start")
    forward_pass(model, Xs, a)
    print("stage B: joint optimisation over all chosen frames")
    joint(model, Xs, a)

    R = model.rot()
    with torch.no_grad():
        labels = [model.log_prob_frame(f, Xs[f], R).argmax(1).numpy() for f in range(len(Xs))]
    report(labels, parts)
    make_pictures(model, Xs, labels, frame_ids, outdir, a.m, tag)
    print("saved", log_path)
    sys.stdout = sys.stdout.streams[0]
    log_file.close()
