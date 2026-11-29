# fit.py — annotated walkthrough

Purpose of this file: explain every part of `fit.py` (what it does, why it is there) so you can fact-check it later.
Status labels used throughout:
- **[ran]** — you ran it and I saw the output.
- **[reasoned]** — follows from the code/math, but not separately tested.
- **[from memory]** — standard background knowledge I did not look up this session. Verify before citing.
- **[read this session]** — read in a paper during this project (via a fetch tool that summarises pages, so re-check exact wording).

---

## 0. What problem this script solves

Input: 3000 noisy surface points of one frame of the capsule figure (`gen.py`).
Goal: describe those points with `m` Gaussians (m = 10 or 16), and see whether each Gaussian ends up covering one true body part.

"Gaussian" here means a **Gaussian probability distribution** (an ellipsoid-shaped blob of probability), not a rendered splat. There is no camera, no image, no alpha blending. Chao et al. use the word the same way (their poster says "Gaussian" is shorthand for Gaussian distribution) **[read this session]**. In 3D Gaussian Splatting proper, Gaussians are projected to 2D and blended to make pictures; none of that happens here.

Each Gaussian is defined by:
- a center `mu` (3 numbers) — where the blob sits,
- a rotation `R` (3×3) — which way its axes point,
- three scales `s = (s1, s2, s3)` — how far it extends along each axis,
- a mixture weight `pi` — how much of the data it is responsible for.

The covariance (the matrix that describes the ellipsoid) is `Sigma = R · diag(s²) · Rᵀ`. **[from memory: standard]**

---

## 1. Imports and constants

```python
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.vq import kmeans2
from gen import make_sequence
```
- `numpy`: array math on the CPU; used for metrics and initialization.
- `torch`: PyTorch. We use it for two things only: **tensors** (arrays that remember how they were computed) and **autograd** (automatic differentiation: it computes the derivative of the loss with respect to every parameter). No neural network is involved.
- `matplotlib.use("Agg")`: tells matplotlib to draw into image files instead of opening a window, so the script works without a display.
- `kmeans2`: scipy's k-means, used only to get a starting point.
- `make_sequence`: the generator from `gen.py`.

```python
LOG_2PI = float(np.log(2 * np.pi))
MIN_LOG_S = float(np.log(0.01))
```
- `LOG_2PI`: the constant `log(2π)`, needed by the Gaussian density formula (section 4).
- `MIN_LOG_S`: the natural log of 0.01 m = 1 cm. It is a **lower limit on how thin a Gaussian may get** (explained in section 4, and see "Known issue" at the end).

---

## 2. `rot6d_to_matrix` — how rotation is stored

```python
def rot6d_to_matrix(d6):
    a1, a2 = d6[:, :3], d6[:, 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)
```
**Why it exists.** The optimizer changes numbers by small amounts. If we stored a 3×3 rotation matrix directly, one update would break its rules (orthonormal columns, determinant +1) and it would stop being a rotation. The **6D representation** stores any 6 numbers and rebuilds a valid rotation from them every time. It comes from Zhou et al., CVPR 2019, "On the continuity of rotation representations in neural networks" **[from memory]**; Chao et al. use it too **[read this session]**.

Line by line:
- `d6` has shape `(m, 6)`: 6 numbers per Gaussian.
- `a1, a2`: split into two 3-vectors. Python slicing: `[:, :3]` = first three columns, `[:, 3:]` = last three.
- `b1 = normalize(a1)`: scale the first vector to length 1. This is the first axis.
- `b2 = normalize(a2 − (b1·a2) b1)`: take `a2`, subtract the part of it that points along `b1`, then normalize. What is left is perpendicular to `b1`. This is **Gram–Schmidt orthogonalization**. `(b1 * a2).sum(-1, keepdim=True)` is the dot product `b1·a2`.
- `b3 = cross(b1, b2)`: the cross product is perpendicular to both and (by the right-hand rule) makes the frame right-handed, so determinant is +1 (a proper rotation, not a mirror).
- `torch.stack([...], dim=-1)`: puts `b1, b2, b3` side by side as the **columns** of R. So `R[:, :, 0] = b1`, etc. This matters in section 4.

Shapes: input `(m,6)` → output `(m,3,3)`.

---

## 3. The `Gaussians` class — the parameters

```python
class Gaussians(torch.nn.Module):
    def __init__(self, mu, d6, log_s):
        super().__init__()
        self.mu = torch.nn.Parameter(mu)
        self.d6 = torch.nn.Parameter(d6)
        self.log_s = torch.nn.Parameter(log_s)
        self.logit_pi = torch.nn.Parameter(torch.zeros(len(mu)))
```
- `torch.nn.Module`: PyTorch's base class for anything that owns trainable parameters.
- `torch.nn.Parameter(x)`: marks a tensor as "trainable", so the optimizer will update it and autograd will track its gradient.
- `mu` `(m,3)`: centers, in meters.
- `d6` `(m,6)`: rotation, in the 6D form from section 2.
- `log_s` `(m,3)`: **the log of the scales**, not the scales. Why log: scales must be positive, and `exp(log_s)` is always positive no matter what number the optimizer picks. It also lets scales change multiplicatively (a step of 0.1 in log-space is a ~10% size change).
- `logit_pi` `(m,)`: mixture weights before normalization. Initialized to zeros, so after softmax all `m` Gaussians start with equal weight `1/m`. The weights are learned.

### `scales` (added in version 2)

```python
def scales(self):
    return torch.exp(torch.clamp(self.log_s, min=MIN_LOG_S))
```
Returns the three axis scales with the 1 cm floor applied. Both `local_coords` and `log_prob` use it, so they can no longer disagree. Side effect of a hard clamp: if the optimizer pushes a `log_s` value below the floor, that value stops receiving gradient (the clamp passes none) and just sits there, while the effective scale stays at the floor. **[reasoned, not tested]**

### `local_coords`

```python
def local_coords(self, X):
    R = rot6d_to_matrix(self.d6)
    diff = X[:, None, :] - self.mu[None]
    u = torch.einsum("nmj,mjk->nmk", diff, R)
    return u / self.scales()[None]
```
This computes **`u = S⁻¹ Rᵀ (p − μ)`** for every point `p` and every Gaussian. This is the "local coordinate" in our point-identity design.
- `X` is `(n,3)`, n = 3000 points. `X[:, None, :]` is `(n,1,3)` and `self.mu[None]` is `(1,m,3)`. PyTorch **broadcasting** expands them to `(n,m,3)`: every point minus every center. `diff[i,k]` = point i relative to Gaussian k.
- `einsum("nmj,mjk->nmk", diff, R)`: for each point n and Gaussian m, sum over j: `Σ_j diff[n,m,j] · R[m,j,k]`. Since `R[m,j,k]` is row j, column k, this equals `(Rᵀ · diff)[k]`: the coordinates of the offset **along each of the Gaussian's own axes** (the columns of R are the axes — see section 2).
- Dividing by `self.scales()` = `exp(clamp(log_s))` (shape `(1,m,3)` after `[None]`) scales each axis by that axis's scale.
- Result `u` `(n,m,3)`: units are "standard deviations along each Gaussian axis". `|u|²` is the **squared Mahalanobis distance** (distance measured in units of the Gaussian's own spread) **[from memory: standard]**.

### `log_prob`

```python
def log_prob(self, X):
    log_s = torch.log(self.scales())
    u = self.local_coords(X)
    logN = -0.5 * (u ** 2).sum(-1) - log_s.sum(-1)[None] - 1.5 * LOG_2PI
    return logN + torch.log_softmax(self.logit_pi, 0)[None]
```
The density of a 3D Gaussian is
`N(x) = (2π)^(-3/2) · |Σ|^(-1/2) · exp(−½ uᵀu)`.
Take the log:
`log N = −½|u|² − log|Σ|^(1/2) − (3/2) log 2π`.
Because `Σ = R diag(s²) Rᵀ` and R is a rotation, `|Σ|^(1/2) = s1·s2·s3`, so `log|Σ|^(1/2) = Σ log s_i` **[from memory: standard linear algebra]**. That is exactly the three terms in `logN`:
- `-0.5 * (u**2).sum(-1)`: the Mahalanobis term (sum over the 3 axes).
- `- log_s.sum(-1)[None]`: the volume term `−Σ log s_i`. Bigger Gaussians are less peaked, so they get a penalty here.
- `- 1.5 * LOG_2PI`: the constant.
- `torch.log_softmax(self.logit_pi, 0)`: `log π_k`, with the π's forced to sum to 1. Adding it gives `log(π_k · N_k(x))`.
- Output `(n,m)`: for each point, the log of how much each Gaussian "claims" it.

**Why the clamp.** A Gaussian mixture likelihood has no maximum if one Gaussian shrinks onto a handful of points: its density goes to infinity. This is a textbook problem with GMMs (Bishop, *Pattern Recognition and Machine Learning*, ch. 9) **[from memory]**. Clamping the scale from below at 1 cm prevents that. It also means a Gaussian cannot become thinner than 1 cm even though our surface noise is only 3 mm — see the plot discussion in section 9.

### `nll` — the loss

```python
def nll(self, X):
    return -torch.logsumexp(self.log_prob(X), dim=1).mean()
```
- A mixture's density at point x is `Σ_k π_k N_k(x)`. Its log is `log Σ_k exp(log π_k N_k)`. `torch.logsumexp` computes that stably (plain `exp` would underflow).
- `dim=1` sums over the Gaussians; the result is one number per point.
- `.mean()` averages over points, and the minus sign makes it a loss to **minimize**. This is the **negative log-likelihood (NLL)**: low = the Gaussians explain the points well.
- Your output: m=10 went from −1.167 to −1.632 **[ran]**. Lower is better. The values are negative because the density is measured per cubic meter and our points are on a thin shell, so the densities exceed 1.

### `assign`

```python
@torch.no_grad()
def assign(self, X):
    return self.log_prob(X).argmax(1).numpy()
```
- `@torch.no_grad()`: do not record gradients here (we are only reading results, so it is faster and uses less memory).
- `argmax(1)`: for each point, the index of the Gaussian with the largest `log(π N)`. Since the posterior probability that a Gaussian "owns" a point is proportional to `π N` (Bayes' rule), this is the **hard assignment by highest responsibility**.
- `.numpy()`: back to a NumPy array for the metrics.

---

## 4. `init_from_kmeans` — the starting point

```python
cen, lab = kmeans2(X, m, minit="++", seed=seed)
```
k-means splits the points into m groups by proximity. `minit="++"` is k-means++ seeding (Arthur & Vassilvitskii, 2007) **[from memory]**, which picks spread-out initial centers. **Why start here:** fitting a GMM by gradient descent is non-convex, so the result depends heavily on the start.

```python
for k in range(m):
    P = X[lab == k]
    C = np.cov(P.T) if len(P) > 5 else glob
    ev, evec = np.linalg.eigh(C + 1e-6 * np.eye(3))
    if np.linalg.det(evec) < 0:
        evec[:, -1] *= -1
    mu.append(P.mean(0) if len(P) else cen[k])
    d6.append(np.concatenate([evec[:, 0], evec[:, 1]]))
    log_s.append(0.5 * np.log(np.maximum(ev, 1e-4)))
```
For each cluster `P`:
- `np.cov(P.T)`: the 3×3 covariance of its points.
- `eigh`: eigen-decomposition. The eigenvectors are the cluster's principal axes (they become R); the eigenvalues are the variances along those axes (so `s = sqrt(eigenvalue)`).
- `det < 0` fix: eigenvectors can come out as a mirrored frame; flipping one axis makes it a proper rotation.
- `d6` = the first two columns of R (that is exactly the 6D representation).
- `log_s = 0.5·log(max(ev, 1e-4))` = `log(sqrt(ev))`, floored at `sqrt(1e-4) = 0.01` m, matching the 1 cm limit.
- Fallbacks: tiny clusters (≤5 points) use the global covariance.

```python
f = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
return Gaussians(f(mu), f(d6), f(log_s))
```
Converts lists to float32 PyTorch tensors and builds the model.

---

## 5. `fit` — the optimization loop

```python
torch.manual_seed(seed)
Xt = torch.tensor(X, dtype=torch.float32)
g = init_from_kmeans(X, m, seed)
init_labels, init_nll = g.assign(Xt), g.nll(Xt).item()
```
Seeds the random generator (reproducibility), converts the data to a tensor, builds the initial model, and **records its labels and loss before any training**. These are the "k-means init" rows in your output.

```python
opt = torch.optim.Adam([
    {"params": [g.mu], "lr": 2e-3},
    {"params": [g.d6, g.log_s], "lr": 1e-2},
    {"params": [g.logit_pi], "lr": 1e-2},
])
```
- **Adam** (Kingma & Ba, 2015) **[from memory]**: a gradient-descent variant that adapts the step size per parameter.
- `lr` = learning rate = how big each step is. Centers are in meters, so a step of 0.002 m is small and safe; the other parameters are unitless, so 0.01 is used. These numbers are my guesses, not tuned.

```python
for it in range(steps + 1):
    opt.zero_grad()
    loss = g.nll(Xt)
    loss.backward()
    opt.step()
```
One iteration:
1. `zero_grad()`: PyTorch **accumulates** gradients, so clear last iteration's.
2. `loss = g.nll(Xt)`: forward pass; compute the loss over all 3000 points at once (**full batch**; it is tiny).
3. `loss.backward()`: autograd computes d(loss)/d(parameter) for every parameter.
4. `opt.step()`: Adam moves every parameter a small step downhill.
The `print` every 150 steps is what you saw. Your loss was still falling slowly at step 600, so it had nearly but not fully converged **[ran]**.

---

## 6. The metrics (use ground-truth labels for scoring only)

```python
def purity(pred, truth):
    tot = 0
    for k in np.unique(pred):
        tot += np.bincount(truth[pred == k]).max()
    return tot / len(pred)
```
For each Gaussian, count its points per true part (`bincount`); take the biggest count (the majority part); sum over Gaussians; divide by N. **1.0 means every Gaussian contains only one part.** Weakness: more Gaussians always raises purity (m = N gives 1.0), so never compare purity across different m on its own.

```python
def part_integrity(pred, truth):
    fr = [np.bincount(pred[truth == p]).max() / (truth == p).sum() for p in np.unique(truth)]
    return float(np.mean(fr))
```
The mirror image: for each true part, the fraction of its points held by its single biggest Gaussian; averaged over parts. **1.0 means no part is split.** A low value means parts are cut across several Gaussians. This is a metric I defined for this project, not a standard one.

```python
def nmi(a, b): ...
```
**Normalized mutual information** between two labelings, 0 to 1, insensitive to the label names. `P` is the joint distribution of (Gaussian, part); `mi = Σ P log(P / (pa·pb))` is the mutual information; `ha`, `hb` are the entropies; dividing by `sqrt(ha·hb)` is one common normalization (others divide by the mean or max) **[from memory]**. Note it can also rise just from having more clusters, though more slowly than purity.

---

## 7. The main block and the plot

```python
seq = make_sequence()
X, part = seq["X"][0], seq["part"][0]
```
Generates the sequence and keeps **frame 0 only**; `part` holds the true part index of each point.

For each `m` in `(10, 16)`: fit, assign, print the loss before/after and the three metrics before/after, then plot front view `(x,y)` and side view `(z,y)` with points colored by Gaussian (`tab20` palette, `k % 20` so 16 colors fit) and black × at the centers.

---

## 8. What your run showed (tied to the code) **[ran]**

| | init loss → fit loss | purity | NMI | part-integrity |
|---|---|---|---|---|
| m=10 | −1.167 → −1.632 | 0.653 → 0.596 | 0.621 → 0.553 | 0.710 → 0.699 |
| m=16 | −1.425 → −1.917 | 0.821 → 0.755 | 0.678 → 0.616 | 0.712 → 0.689 |

- The optimizer did exactly what the code asks: lower NLL. It was never asked to align Gaussians with parts, and the part metrics got slightly worse.
- In the plot: the torso shell is cut into back / front / middle slabs; at m=10 both legs share one Gaussian and each arm's two segments share one; at m=16 the limbs separate but extra Gaussians still go to the torso.

## 9. Interpretations (hypotheses — **[reasoned]**, not tested)
1. **Nothing in the loss knows about parts.** The likelihood rewards covering point density, so Gaussians go where points are many (torso).
2. **Points lie on a surface.** A Gaussian fits a surface best as a flat patch, so a cylinder shell gets tiled with patches instead of covered by one blob.
3. **One frame cannot show joints.** A straight arm is one smooth shape; parts are defined by how they *move*, which is why the temporal steps matter.
4. **The 1 cm scale floor** may stop Gaussians from flattening as much as the 3 mm noise would allow. **Not checked** — we have not printed the fitted scales.
5. Chao et al. report a merging step after assignment at evaluation and note that under heavy occlusion a rigid part can be split across several Gaussians **[read this session, via a summarising fetch tool]**.

## 10. Change history

**Version 2 (applied):** `log_prob` used a clamped scale but `local_coords` did not, so below the 1 cm floor the two loss terms used different scales. Both now use `Gaussians.scales()`. I have **not** compared results before and after; `fit_v1_backup.py` is the old version, so you can rerun both and compare.

Other limits still true: one frame, one seed, no repeated runs, learning rates untuned.

## 11. Fact-check list

| Claim | Where it comes from | Status |
|---|---|---|
| 6D rotation representation | Zhou et al., CVPR 2019 | from memory; Chao et al. use it (read) |
| GMM likelihood is unbounded when a component collapses | Bishop PRML ch. 9 | from memory |
| k-means++ seeding | Arthur & Vassilvitskii 2007 | from memory |
| Adam optimizer | Kingma & Ba 2015 | from memory |
| NMI normalization options | standard | from memory |
| Chao et al. use "Gaussian" for a distribution, hard assignment by Mahalanobis, a merging step | arXiv 2506.22718 | read via fetch-summary this session; re-check exact wording |
| purity / part-integrity as defined here | this project | defined by us, not standard |
