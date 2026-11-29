"""Bednarik et al. (ICCV 2021) correspondence metrics, re-implemented from their released code
(tcsr/evaluate/eval.py + metrics.py; see bednarik_benchmark.md). Ground truth is used only here.

Per pair (A, B), drawn as in their loader: A = randint(T), B uniform over the other frames of the same sequence.
  query    : all GT vertices of A
  predict  : transfer(A, B, vertsA) -> positions in B (any method), then snapped to the NEAREST GT vertex of B
  d_k      : Euclidean distance between the snapped vertex and vertex k of B (the true match)
  msL2     : mean of d over all vertices and pairs                     (reported x1e3; their code takes sqrt, so
                                                                         this is a mean distance, not squared)
  rank     : #{l : |q_l - q_k|^2 < d_k^2} / N_B, mean                  (reported x100)
  AUC      : PCK on d^2 at 100 thresholds linspace(0, 0.02), mean       (reported x100)
Their '±' is the std over all per-vertex d (msL2), over per-vertex ranks (rank) and over per-pair AUCs.
"""
import numpy as np
import torch
from scipy.spatial import cKDTree

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def draw_pairs(T, n=500, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = int(rng.integers(T))
        b = a
        while b == a:
            b = int(rng.integers(T))
        out.append((a, b))
    return out


@torch.no_grad()
def pair_metrics(VB, pred_idx, steps=100, d_max=0.02, chunk=4096):
    """VB (V,3) GT vertices of B, pred_idx (V,) index of the predicted vertex for every true vertex k."""
    Q = torch.as_tensor(VB, dtype=torch.float32, device=DEV)
    pi = torch.as_tensor(pred_idx, dtype=torch.long, device=DEV)
    d2 = ((Q[pi] - Q) ** 2).sum(1)                                        # (V,)
    ranks = torch.empty_like(d2)
    for s in range(0, len(Q), chunk):
        D = torch.cdist(Q[s:s + chunk], Q) ** 2                            # (c,V) squared distances to all vertices
        ranks[s:s + chunk] = (d2[s:s + chunk, None] > D).float().sum(1) / len(Q)
    ths = torch.linspace(0, d_max, steps, device=DEV)
    pck = (d2[:, None] <= ths[None]).float().mean(0)
    return d2.sqrt().cpu().numpy(), ranks.cpu().numpy(), float(pck.mean()), pck.cpu().numpy()


def evaluate(verts, transfer, pairs, log=None):
    """verts (T,V,3) GT; transfer(i, j, Y) -> (V,3) predicted positions in frame j. Returns summary dict (their units)."""
    trees = {}
    dists, ranks, aucs, pcks, per_pair = [], [], [], [], []
    for n, (a, b) in enumerate(pairs):
        if b not in trees:
            trees[b] = cKDTree(verts[b])
        pred = transfer(a, b, verts[a])
        idx = trees[b].query(pred)[1]
        d, r, auc, pck = pair_metrics(verts[b], idx)
        dists.append(d); ranks.append(r); aucs.append(auc); pcks.append(pck)
        per_pair.append(dict(a=a, b=b, gap=abs(a - b), msl2=float(d.mean()) * 1e3, rank=float(r.mean()) * 100, auc=auc * 100))
        if log and (n + 1) % 100 == 0:
            log(f"  pair {n + 1}/{len(pairs)}")
    d, r = np.concatenate(dists), np.concatenate(ranks)
    return dict(msL2=float(d.mean()) * 1e3, msL2_std=float(d.std()) * 1e3, rank=float(r.mean()) * 100,
                rank_std=float(r.std()) * 100, auc=float(np.mean(aucs)) * 100, auc_std=float(np.std(aucs)) * 100,
                pck=np.mean(pcks, 0).tolist(), per_pair=per_pair)


def fmt(s):
    return (f"msL2 {s['msL2']:.2f}±{s['msL2_std']:.2f}  rank {s['rank']:.2f}±{s['rank_std']:.2f}  "
            f"mAUC {s['auc']:.2f}±{s['auc_std']:.2f}")
