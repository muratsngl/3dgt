"""Step 1 test: pick the reference frame on the capsule sequence and show why.

Prints the five best frames, the near-tie candidates and the chosen frame, then saves step1_reference.png:
  left : every frame's score (average Chamfer distance to all others), candidates and the chosen frame marked
  right: the full frame-to-frame distance matrix
Run:  python test_step1.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
from reference import choose_reference

seq = data.make_sequence(T=40, n_pts=3000, seed=0)
ref, info = choose_reference(seq["X"])
s = info["score"]
order = np.argsort(s)
print("five most typical frames (score = average Chamfer distance to all others, mm):")
for t in order[:5]:
    print(f"  frame {t:2d}: {1000 * s[t]:.1f}")
print(f"least typical: frame {order[-1]} ({1000 * s[order[-1]]:.1f} mm)")
print(f"candidates within {100 * info['margin']:.0f}% of the best: {info['candidates']}")
print(f"time middle of the sequence: {info['middle']:.1f}")
print(f"CHOSEN reference frame: {ref}  (score {1000 * s[ref]:.1f} mm; plain best was frame {info['best']})")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].plot(range(len(s)), 1000 * s, "o-", ms=3, c="0.4")
ax[0].scatter(info["candidates"], 1000 * s[info["candidates"]], c="orange", s=40, zorder=3, label="near-tie candidates")
ax[0].scatter([ref], [1000 * s[ref]], c="red", s=80, marker="*", zorder=4, label=f"chosen: frame {ref}")
ax[0].axvline(info["middle"], c="gray", ls="--", lw=0.8, label="time middle")
ax[0].set_xlabel("frame"); ax[0].set_ylabel("average Chamfer distance to all other frames (mm)"); ax[0].legend(fontsize=8)
im = ax[1].imshow(1000 * info["D"], cmap="viridis")
ax[1].set_title("frame-to-frame Chamfer distance (mm)"); ax[1].set_xlabel("frame"); ax[1].set_ylabel("frame")
plt.colorbar(im, ax=ax[1])
plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step1_reference.png")
plt.savefig(out, dpi=100)
print("saved", out)
