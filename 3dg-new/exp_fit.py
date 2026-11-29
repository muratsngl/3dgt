"""Run one step-2 fit with a given configuration and score it. Used by the experiment sweeps.

  python exp_fit.py --tag A1_flat_nn_p10 --price 10 [--bend] [--stick plane] [--out runs/A1]
Writes <out>/<tag>.json (metrics + config + history), <tag>.png (picture), <tag>.npz (Gaussians), <tag>.log.
"""
import argparse
import dataclasses
import json
import os
import time
import numpy as np
import torch
import data
from reference import choose_reference
from fit_reference import Config, fit_reference
from eval_fit import evaluate_fit, plot_fit

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--out", default="runs/A1")
ap.add_argument("--price", type=float, default=10.0)
ap.add_argument("--bend", action="store_true")
ap.add_argument("--stick", default="nn")
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--gpu", action="store_true", help="batched GPU fit (fit_gpu.py)")
ap.add_argument("--set", nargs="*", default=[], help="extra Config fields, e.g. h_plane=0.002")
args = ap.parse_args()
torch.set_num_threads(args.threads)

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, args.out)
os.makedirs(out, exist_ok=True)
logf = open(os.path.join(out, args.tag + ".log"), "w")


def log(msg):
    logf.write(msg + "\n"); logf.flush()


seq = data.make_sequence(T=40, n_pts=3000, seed=0)
ref, _ = choose_reference(seq["X"])
X = seq["X"][ref]
cfg = Config(count_factor=args.price, bend=args.bend, stick_mode=args.stick)
for kv in args.set:
    k, v = kv.split("=")
    typ = type(getattr(cfg, k))
    if typ is tuple:
        setattr(cfg, k, tuple(float(x) for x in v.split(",")))
    else:
        setattr(cfg, k, (v.lower() == "true") if typ is bool else typ(v))
log(f"reference frame {ref}; {cfg}")
t0 = time.time()
if args.gpu:
    from fit_gpu import fit_reference_gpu
    P, hist = fit_reference_gpu(X, cfg, log)
else:
    P, hist = fit_reference(X, cfg, log)
secs = time.time() - t0
res, arr = evaluate_fit(seq, ref, X, P, cfg.bend)
res.update(seconds=secs, stop=hist[-1]["stop"], tag=args.tag)
log(json.dumps(res, indent=1))
json.dump(dict(result=res, config=dataclasses.asdict(cfg), history=hist), open(os.path.join(out, args.tag + ".json"), "w"),
          indent=1)
np.savez(os.path.join(out, args.tag + ".npz"), ref=ref, bend=cfg.bend, *[], **{k: t.numpy() for k, t in
         zip(("mu", "d6", "log_s", "logit", "kraw"), P)})
plot_fit(seq, ref, X, res, arr, hist,
         f"{args.tag}: m={res['m']}, on-patch {res['on_patch_mean']:.2f} mm, samples within 5 mm {res['samples_in5mm']:.2f}, "
         f"{secs:.0f} s", os.path.join(out, args.tag + ".png"))
print(json.dumps(res))
