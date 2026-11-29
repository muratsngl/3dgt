"""Step 1: choose the reference frame (agreed rule).

  1. Distance between two frames: Chamfer with plain (unsquared) distances, averaged in both directions:
       for every point of A the distance to the closest point of B, averaged; the same from B to A; then the mean of the two.
  2. Every frame is centred first (its mean position removed), so overall placement does not count, only pose.
  3. Each frame's score = its average Chamfer distance to all other frames. Lower = more typical pose.
  4. Near-ties: every frame whose score is within `margin` (2%) of the best score is a candidate;
     among the candidates take the one closest to the middle of the sequence in time
     (shorter propagation chains in both directions). Remaining ties: lower score wins.
  5. This frame is also the frame where the Gaussians are split ("middle frame").
Uses only the observed points: no ground truth.
Open points are recorded in uncertainties.md.
"""
import numpy as np
from scipy.spatial import cKDTree


def chamfer(A, B, tree_A=None, tree_B=None):
    """Symmetric Chamfer distance with unsquared distances (same units as the points)."""
    tA = tree_A if tree_A is not None else cKDTree(A)
    tB = tree_B if tree_B is not None else cKDTree(B)
    return 0.5 * (tB.query(A)[0].mean() + tA.query(B)[0].mean())


def distance_matrix(Xs, centre=True):
    """(T,T) symmetric matrix of Chamfer distances between all frames."""
    Ys = [x - x.mean(0) for x in Xs] if centre else list(Xs)
    trees = [cKDTree(y) for y in Ys]
    T = len(Ys)
    D = np.zeros((T, T))
    for i in range(T):
        for j in range(i + 1, T):
            D[i, j] = D[j, i] = chamfer(Ys[i], Ys[j], trees[i], trees[j])
    return D


def choose_reference(Xs, margin=0.02, centre=True):
    """Returns (ref, info). info holds the scores, the candidate set and the plain best frame, for reporting."""
    D = distance_matrix(Xs, centre)
    T = len(Xs)
    score = D.sum(1) / (T - 1)
    best = int(np.argmin(score))
    cand = np.where(score <= score[best] * (1 + margin))[0]
    mid = (T - 1) / 2
    ref = int(min(cand, key=lambda t: (abs(t - mid), score[t])))
    return ref, dict(score=score, D=D, best=best, candidates=cand.tolist(), middle=mid, margin=margin)
