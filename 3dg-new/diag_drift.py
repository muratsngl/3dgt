"""Diagnosis of tracking errors (ground truth for scoring only).

For every Gaussian k: its points in the reference frame (assignment rule) -> their true positions in frame t ->
'true centre' c_k(t) = mean of those, and 'true normal' = the reference normal rotated by the majority part's motion.
Error of the tracked centre mu_k(t) - c_k(t) is split into the normal part (lost the surface) and the tangential part
(sliding along the surface). Reported per frame and per body part.
  python diag_drift.py runs/B/B2_base     -> runs/B/B2_base_diag.png
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
import gaussians as G

here = os.path.dirname(os.path.abspath(__file__))
stem = sys.argv[1]
F = np.load(os.path.join(here, stem + "_tracks.npz"))
ref, bend = int(F["ref"]), bool(F["bend"])
seq = data.make_sequence(T=40, n_pts=3000, seed=0)
T = len(seq["X"])
P = lambda t: tuple(torch.tensor(F[f"{k}_{t}"]) for k in ("mu", "d6", "log_s", "logit", "kraw"))
Pr = P(ref)
a = G.assign(torch.tensor(seq["X"][ref], dtype=torch.float32), Pr).numpy()
m = len(Pr[0])
rest, part = seq["rest"][ref], seq["part"][ref]
maj = np.array([np.bincount(part[a == k], minlength=data.NP).argmax() if (a == k).any() else 0 for k in range(m)])
R_ref = G.rot6d_to_matrix(Pr[1]).numpy()
n_ref = R_ref[:, :, 0] if bend else R_ref[np.arange(m), :, G.sizes(Pr[2]).argmin(1).numpy()]
poses = seq["poses"]
en, et = np.zeros((T, m)), np.zeros((T, m))
for t in range(T):
    truth = data.true_position(rest, part, poses, t)
    c = np.stack([truth[a == k].mean(0) if (a == k).any() else np.zeros(3) for k in range(m)])
    Rrel = np.stack([poses[t, p, :3, :3] @ np.linalg.inv(poses[ref, p, :3, :3]) for p in maj])
    n_t = np.einsum("mij,mj->mi", Rrel, n_ref)
    e = P(t)[0].numpy() - c
    en[t] = np.abs((e * n_t).sum(1)) * 1000
    et[t] = np.linalg.norm(e - (e * n_t).sum(1, keepdims=True) * n_t, axis=1) * 1000
names = [p[0] for p in data.PARTS]
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
ax[0].plot(np.median(et, 1), "o-", ms=3, label="tangential (sliding), median")
ax[0].plot(np.median(en, 1), "o-", ms=3, label="normal (off surface), median")
ax[0].plot(np.percentile(et, 90, 1), "--", label="tangential p90")
ax[0].axvline(ref, c="gray"); ax[0].set_xlabel("frame"); ax[0].set_ylabel("centre error (mm)"); ax[0].legend(fontsize=8)
far = [t for t in range(T) if abs(t - ref) >= 10]
pe = [et[far][:, maj == p].mean() if (maj == p).any() else np.nan for p in range(data.NP)]
pn = [en[far][:, maj == p].mean() if (maj == p).any() else np.nan for p in range(data.NP)]
x = np.arange(data.NP)
ax[1].bar(x - 0.2, pe, 0.4, label="tangential"); ax[1].bar(x + 0.2, pn, 0.4, label="normal")
ax[1].set_xticks(x); ax[1].set_xticklabels(names, rotation=40, fontsize=8); ax[1].legend()
ax[1].set_title("mean centre error per body part, frames >= 10 from reference (mm)")
for p in range(data.NP):
    if (maj == p).any():
        ax[2].plot(et[:, maj == p].mean(1), label=names[p])
ax[2].axvline(ref, c="gray"); ax[2].legend(fontsize=7, ncol=2); ax[2].set_title("tangential error per part over frames (mm)")
fig.suptitle(f"{os.path.basename(stem)}: where the tracked Gaussians go wrong")
plt.tight_layout(); plt.savefig(os.path.join(here, stem + "_diag.png"), dpi=85)
print("parts (n Gaussians):", {names[p]: int((maj == p).sum()) for p in range(data.NP)})
print("far frames: tangential", np.round(pe, 1).tolist())
print("far frames: normal    ", np.round(pn, 1).tolist())
