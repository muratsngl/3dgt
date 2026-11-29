"""Step 2 test: fit Gaussians on the reference frame and check them against ground truth.

Reports (ground truth used for scoring only; see eval_fit.py):
  count and why it stopped, run time
  on the patch : HEADLINE for "points lie on their Gaussian": distance of every data point to the (flat or bent)
                 middle sheet of its assigned Gaussian, mm. Noise alone gives about 2.4 mm mean.
  samples      : HEADLINE for "samples lie on the surface": share of Gaussian samples (within 2 sigma) within 5 mm
                 of the true surface; mean and p90
  coverage, thinness
Saves step2_gaussians.npz (for the next steps), step2_fit.png and step2_log.txt.
Run:  python test_step2.py            (add --quick for a smoke test; --bend / --stick plane / --price for options)
"""
import argparse
import os
import numpy as np
import data
from reference import choose_reference
from fit_reference import Config, fit_reference
from eval_fit import evaluate_fit, plot_fit

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="few rounds, few steps: only checks that everything runs")
ap.add_argument("--n_pts", type=int, default=3000)
ap.add_argument("--price", type=float, default=None)
ap.add_argument("--bend", action="store_true")
ap.add_argument("--stick", default=None)
args = ap.parse_args()

here = os.path.dirname(os.path.abspath(__file__))
log_file = open(os.path.join(here, "step2_log.txt"), "w")


def log(msg):
    print(msg)
    log_file.write(msg + "\n")
    log_file.flush()


seq = data.make_sequence(T=40, n_pts=args.n_pts, seed=0)
ref, _ = choose_reference(seq["X"])
X = seq["X"][ref]
cfg = Config()
if args.price is not None:
    cfg.count_factor = args.price
if args.bend:
    cfg.bend = True
if args.stick:
    cfg.stick_mode = args.stick
if args.quick:
    cfg.max_rounds, cfg.refine_steps, cfg.local_steps = 3, 10, 10
log(f"reference frame {ref}, {len(X)} points; config: {cfg}")

P, hist = fit_reference(X, cfg, log)
r, arr = evaluate_fit(seq, ref, X, P, cfg.bend)

log("\n=== step 2 result (ground truth used for scoring only) ===")
log(f"Gaussians: {r['m']}   stopped because: {hist[-1]['stop']}   time: {hist[-1]['seconds']:.0f} s")
log(f"on the patch: mean = {r['on_patch_mean']:.1f} mm, median = {r['on_patch_median']:.1f} mm, p90 = {r['on_patch_p90']:.1f} mm, "
    f"max = {r['on_patch_max']:.1f} mm   (noise alone: about 2.4 mm mean)")
log(f"coverage: within 3 sigma of assigned Gaussian = {r['in3sigma_assigned']:.3f}, of any Gaussian = {r['in3sigma_any']:.3f}")
log(f"samples: within 5 mm of true surface = {r['samples_in5mm']:.3f}; distance mean = {r['samples_mean']:.1f} mm, "
    f"p90 = {r['samples_p90']:.1f} mm, max = {r['samples_max']:.1f} mm")
log(f"thinness: smallest size median = {r['thin_median']:.1f} mm, p90 = {r['thin_p90']:.1f} mm; "
    f"largest size median = {r['large_median']:.1f} mm")

np.savez(os.path.join(here, "step2_gaussians.npz"), ref=ref, bend=cfg.bend,
         **{k: t.numpy() for k, t in zip(("mu", "d6", "log_s", "logit", "kraw"), P)})
plot_fit(seq, ref, X, r, arr, hist, f"step 2: m={r['m']}", os.path.join(here, "step2_fit.png"))
log(f"saved step2_gaussians.npz, step2_fit.png, step2_log.txt in {here}")
log_file.close()
