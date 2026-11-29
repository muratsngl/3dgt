"""Run run_real.py on several sequences in parallel and tabulate against Bednarik et al.
  python run_real_all.py anim R4 [extra run_real args...]
  python run_real_all.py ama  R4
"""
import json
import os
import subprocess
import sys
import time
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SETS = {
    "anim": ["horse_gallop", "camel_gallop", "elephant_gallop", "cat_walk", "horse_collapse", "camel_collapse"],
    "ama": ["ama_bouncing", "ama_crane", "ama_handstand", "ama_jumping", "ama_march_1", "ama_march_2", "ama_samba",
            "ama_squat_1", "ama_squat_2", "ama_swing"],
}
# rows that make up the dataset mean in their Table 1 (validation sequences excluded: cat for ANIM, crane for AMA)
MEAN_OVER = {"anim": ["horse_gallop", "camel_gallop", "elephant_gallop"],
             "ama": [s for s in SETS["ama"] if s != "ama_crane"]}
THEIRS = {"anim": (11.93, 0.30, 98.10), "ama": (57.12, 1.55, 82.29)}


def main(dset, tag, extra, par=4):
    seqs = SETS[dset]
    t0 = time.time()
    running, done = [], []
    queue = list(seqs)
    while queue or running:
        while queue and len(running) < par:
            s = queue.pop(0)
            log = open(os.path.join(here, "runs", "real", f"_{s}_{tag}.out"), "w")
            running.append((s, subprocess.Popen([PY, os.path.join(here, "run_real.py"), s, "--tag", tag] + extra, cwd=here,
                                                stdout=log, stderr=subprocess.STDOUT)))
        for s, p in list(running):
            if p.poll() is not None:
                running.remove((s, p)); done.append(s)
        time.sleep(2)
    rows = []
    for s in seqs:
        f = os.path.join(here, "runs", "real", f"{s}_{tag}.json")
        if not os.path.exists(f):
            rows.append((s, None)); continue
        rows.append((s, json.load(open(f))))
    lines = [f"{'sequence':18s} {'m':>4s} {'msL2':>8s} {'rank':>6s} {'mAUC':>7s} | {'stay msL2':>9s} {'stay AUC':>8s} | {'time s':>6s}"]
    for s, J in rows:
        if J is None:
            lines.append(f"{s:18s} FAILED"); continue
        o, st = J["results"]["ours"], J["results"]["stay"]
        lines.append(f"{s:18s} {J['m']:4d} {o['msL2']:8.2f} {o['rank']:6.2f} {o['auc']:7.2f} | {st['msL2']:9.2f} {st['auc']:8.2f} | {J['t_method']:6.0f}")
    sel = [J for s, J in rows if J and s in MEAN_OVER[dset]]
    if sel:
        m = [np.mean([J["results"]["ours"][k] for J in sel]) for k in ("msL2", "rank", "auc")]
        lines.append(f"{'MEAN (' + str(len(sel)) + ' seq)':18s} {'':4s} {m[0]:8.2f} {m[1]:6.2f} {m[2]:7.2f}")
        th = THEIRS[dset]
        lines.append(f"{'Bednarik ICCV':18s} {'':4s} {th[0]:8.2f} {th[1]:6.2f} {th[2]:7.2f}")
    txt = "\n".join(lines) + f"\nwall {time.time() - t0:.0f} s"
    print(txt)
    open(os.path.join(here, "runs", "real", f"summary_{dset}_{tag}.txt"), "w").write(txt)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
