"""Side-by-side picture of several step-2 fits: front view of Gaussian samples coloured by distance to the true surface,
plus bars of the headline numbers.  python compare_runs.py out.png runs/A1/A1_flat_nn_p10 runs/A1/A1_bend_nn_p5 ...
"""
import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data
from eval_fit import evaluate_fit

here = os.path.dirname(os.path.abspath(__file__))


def load(stem):
    F = np.load(os.path.join(here, stem + ".npz"))
    P = tuple(torch.tensor(F[k]) for k in ("mu", "d6", "log_s", "logit", "kraw"))
    return P, int(F["ref"]), bool(F["bend"])


def main(out, stems):
    seq = data.make_sequence(T=40, n_pts=3000, seed=0)
    n = len(stems)
    fig = plt.figure(figsize=(4.2 * n, 10.5))
    gs = fig.add_gridspec(2, n, height_ratios=[3, 1.1])
    dense = None
    rows = []
    for c, stem in enumerate(stems):
        P, ref, bend = load(stem)
        if dense is None:
            dense = data.sample_frame(seq["poses"], ref, 20000, np.random.default_rng(7), noise=0.0)[0]
        res, arr = evaluate_fit(seq, ref, seq["X"][ref], P, bend)
        rows.append((os.path.basename(stem), res))
        ax = fig.add_subplot(gs[0, c])
        ax.scatter(dense[:, 0], dense[:, 1], s=0.3, c="0.85")
        o = np.argsort(arr["ds"])
        sc = ax.scatter(arr["smp"][o, 0], arr["smp"][o, 1], s=0.5, c=np.clip(arr["ds"][o], 0, 20), cmap="turbo", vmin=0, vmax=20)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{os.path.basename(stem)}\nm={res['m']}  in5mm={res['samples_in5mm']:.2f}  on-patch={res['on_patch_mean']:.2f} mm",
                     fontsize=10)
    cb = fig.colorbar(sc, ax=fig.axes[:n], fraction=0.015, pad=0.01)
    cb.set_label("sample distance to true surface (mm)")
    names = [r[0].replace("A1_", "").replace("A2_", "").replace("A3_", "") for r in rows]
    x = np.arange(n)
    for k, (key, lab, ref_line) in enumerate([("samples_in5mm", "samples within 5 mm (higher better)", None),
                                               ("on_patch_mean", "on-patch mean, mm (best ~2.4)", 2.4),
                                               ("m", "number of Gaussians", None)]):
        ax = fig.add_subplot(gs[1, :][0] if False else fig.add_gridspec(2, 3, height_ratios=[3, 1.1])[1, k])
        ax.bar(x, [r[1][key] for r in rows], color=plt.get_cmap("tab10")(x % 10))
        if ref_line:
            ax.axhline(ref_line, c="k", ls="--", lw=1)
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8); ax.set_title(lab, fontsize=10)
    plt.savefig(out, dpi=80, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
