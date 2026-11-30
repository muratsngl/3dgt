"""Run a named batch of experiments, at most PAR at a time, waiting for free RAM before each start.
  python run_queue.py R5
(R5's first attempt ran four jobs at once and was stopped for low system memory.) Prints a table and writes
runs/real/summary_<batch>.txt. A job is (tag, sequence, extra run_real args); sequence "capsule" runs test_step3.
"""
import ctypes
import json
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
PAR = 2
MIN_FREE_GB = 8.0
FIT = "runs/A3/A3_bend_nn_p5_GPU.npz"
SEQS = ("horse_gallop", "elephant_gallop")
STILL = (0.03, 0.1)
BATCHES = {
    # one change each against R4
    "R5": [(f"R5_{n}", s, x) for n, x in (("n10k", ["--n_in", "10000"]), ("ms3", ["--trackset", "multistart=3"])) for s in SEQS],
    "R6cap": [(f"R6_still{v}", "capsule", ["--set", f"lam_still={v}"]) for v in (0.0,) + STILL],
    "R6": [(f"R6_still{v}", s, ["--trackset", f"lam_still={v}"]) for v in STILL for s in SEQS],
}


def free_gb():
    class S(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ax")]
    s = S(); s.len = ctypes.sizeof(S)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return min(s.avail, s.ap) / 2 ** 30                      # physical and commit headroom, whichever is smaller


def command(tag, seq, extra):
    if seq == "capsule":
        return [PY, "test_step3.py", "--fit", FIT, "--tag", tag, "--threads", "4", "--gif"] + extra
    return [PY, "run_real.py", seq, "--tag", tag, "--gif"] + extra


def row(tag, seq):
    if seq == "capsule":
        J = json.load(open(os.path.join(here, "runs", "B", tag + ".json")))
        a, r, sf = J["summary"]["reference->all|ours_blend"], J["summary"]["random 500|ours_blend"], J["surface"]
        return (f"{seq:18s} {tag:14s} ref->all {a['snap_mean']:.1f} random {r['snap_mean']:.1f} right {r['right_part']:.3f} "
                f"in5mm mean/min {sum(x['samples_in5mm'] for x in sf) / len(sf):.3f}/{min(x['samples_in5mm'] for x in sf):.3f}")
    J = json.load(open(os.path.join(here, "runs", "real", f"{seq}_{tag}.json")))
    o = J["results"]["ours"]
    return (f"{seq:18s} {tag:14s} m {J['m']:4d} ref {J['ref']:3d} msL2 {o['msL2']:7.2f} rank {o['rank']:5.2f} "
            f"mAUC {o['auc']:6.2f} time {J['t_method']:.0f} s")


def main(batch):
    t0, running, queue, codes = time.time(), [], list(BATCHES[batch]), {}
    low = free_gb()
    while queue or running:
        low = min(low, free_gb())
        for job in list(running):
            if job[1].poll() is not None:
                running.remove(job); codes[job[0]] = job[1].returncode
                print(f"done {job[0]} exit {job[1].returncode} at {time.time() - t0:.0f} s, free {free_gb():.1f} GB", flush=True)
        if queue and len(running) < PAR and free_gb() > MIN_FREE_GB:
            tag, seq, extra = queue.pop(0)
            out = open(os.path.join(here, "runs", "real", f"_{seq}_{tag}.out"), "w")
            running.append(((tag, seq), subprocess.Popen(command(tag, seq, extra), cwd=here, stdout=out, stderr=subprocess.STDOUT)))
            print(f"start {tag} {seq}, free {free_gb():.1f} GB", flush=True)
            time.sleep(20)                                    # let it allocate before judging the next start
        time.sleep(2)
    lines = [row(t, s) if codes.get((t, s)) == 0 else f"{s:18s} {t:14s} FAILED exit {codes.get((t, s))}"
             for t, s, _ in BATCHES[batch]]
    txt = "\n".join(lines) + f"\nwall {time.time() - t0:.0f} s, lowest free memory {low:.1f} GB"
    print(txt)
    open(os.path.join(here, "runs", "real", f"summary_{batch}.txt"), "w").write(txt)


if __name__ == "__main__":
    main(sys.argv[1])
