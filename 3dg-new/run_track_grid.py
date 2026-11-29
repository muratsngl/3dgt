"""Run several test_step3.py configurations in parallel (GPU) and print a summary table.
  python run_track_grid.py B2
"""
import json
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
FIT = "runs/A3/A3_bend_nn_p5_GPU.npz"
GRIDS = {
    "B2": [("B2_base", []),
           ("B2_tau8", ["tau0=0.08"]),
           ("B2_extrap", ["extrap=1.0"]),
           ("B2_extrap_tau8", ["extrap=1.0", "tau0=0.08"]),
           ("B2_extrap_tau8_s400", ["extrap=1.0", "tau0=0.08", "steps=400"])],
}


def main(name):
    t0 = time.time()
    procs = [(tag, subprocess.Popen([PY, os.path.join(here, "test_step3.py"), "--fit", FIT, "--tag", tag, "--threads", "4",
                                     "--gif", "--set"] + sets, cwd=here, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=True)) for tag, sets in GRIDS[name]]
    lines = [f"{'tag':24s} {'ref->all snap':>13s} {'cont':>6s} {'random snap':>11s} {'cont':>6s} {'right':>6s} "
             f"{'surf5mm mean/min':>16s} {'onpatch':>7s} {'secs':>5s}"]
    for tag, p in procs:
        o, e = p.communicate()
        if p.returncode != 0:
            lines.append(f"{tag}: FAILED {e[-1500:]}")
            continue
        J = json.load(open(os.path.join(here, "runs", "B", tag + ".json")))
        a, r = J["summary"]["reference->all|ours_blend"], J["summary"]["random 500|ours_blend"]
        sf = J["surface"]
        lines.append(f"{tag:24s} {a['snap_mean']:13.1f} {a['cont_mean']:6.1f} {r['snap_mean']:11.1f} {r['cont_mean']:6.1f} "
                     f"{r['right_part']:6.3f} {sum(x['samples_in5mm'] for x in sf) / len(sf):8.3f}/{min(x['samples_in5mm'] for x in sf):.3f} "
                     f"{sum(x['on_patch'] for x in sf) / len(sf):7.2f} {J['seconds']:5.0f}")
    txt = "\n".join(lines) + f"\nwall {time.time() - t0:.0f} s"
    print(txt)
    open(os.path.join(here, "runs", "B", f"summary_{name}.txt"), "w").write(txt)


if __name__ == "__main__":
    main(sys.argv[1])
