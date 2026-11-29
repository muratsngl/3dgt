"""Run several exp_fit.py configurations in parallel and print a summary table.

  python run_grid.py A1        (grids are defined below)
"""
import json
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

GRIDS = {
    "A1": [dict(tag=f"A1_{'bend' if b else 'flat'}_{st}_p{p}", price=p, bend=b, stick=st)
           for p in (5, 7.5, 10) for b in (False, True) for st in ("nn", "plane")],
    # A2: curvature cap (always on now) + stick on the middle sheet
    "A2": [dict(tag=f"A2_{'bend' if b else 'flat'}_{st}_sheet_p{p}", price=p, bend=b, stick=st, set=["stick_sheet=true"])
           for p in (5, 10) for b, st in ((True, "nn"), (True, "plane"), (False, "plane"))]
          + [dict(tag="A2_bend_nn_p5_caponly", price=5, bend=True, stick="nn")],
    # A3: coarse-to-fine thinness (phase 1 free thickness 0.1 x largest size, then strict)
    "A3": [dict(tag=f"A3_bend_plane_sheet_p{p}", price=p, bend=True, stick="plane", set=["stick_sheet=true", "thin_rel=0.1,0"])
           for p in (5, 7.5, 10)]
          + [dict(tag="A3_bend_nn_p5", price=5, bend=True, stick="nn", set=["thin_rel=0.1,0"]),
             dict(tag="A3_bend_nn_p10", price=10, bend=True, stick="nn", set=["thin_rel=0.1,0"]),
             dict(tag="A3_flat_plane_sheet_p5", price=5, bend=False, stick="plane", set=["stick_sheet=true", "thin_rel=0.1,0"])],
}


def cmd(spec, out):
    c = [PY, os.path.join(here, "exp_fit.py"), "--tag", spec["tag"], "--out", out, "--price", str(spec["price"]),
         "--stick", spec["stick"], "--threads", str(spec.get("threads", 2))]
    if spec["bend"]:
        c.append("--bend")
    if spec.get("gpu"):
        c.append("--gpu")
    if spec.get("set"):
        c += ["--set"] + spec["set"]
    return c


def main(name):
    out = os.path.join("runs", name)
    specs = GRIDS[name]
    t0 = time.time()
    procs = [(s, subprocess.Popen(cmd(s, out), cwd=here, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
             for s in specs]
    rows = []
    for s, p in procs:
        o, e = p.communicate()
        if p.returncode != 0:
            print("FAILED", s["tag"], e[-2000:])
            continue
        rows.append(json.loads(o.strip().splitlines()[-1]))
    rows.sort(key=lambda r: r["tag"])
    hdr = f"{'tag':30s} {'m':>4s} {'onpatch':>8s} {'p90':>6s} {'in5mm':>6s} {'smp_mean':>8s} {'smp_p90':>8s} {'3sig':>5s} {'thin':>5s} {'large':>6s} {'secs':>5s}"
    lines = [hdr]
    for r in rows:
        lines.append(f"{r['tag']:30s} {r['m']:4d} {r['on_patch_mean']:8.2f} {r['on_patch_p90']:6.1f} {r['samples_in5mm']:6.3f} "
                     f"{r['samples_mean']:8.1f} {r['samples_p90']:8.1f} {r['in3sigma_assigned']:5.3f} {r['thin_median']:5.1f} "
                     f"{r['large_median']:6.1f} {r['seconds']:5.0f} sheet5mm={r.get('sheet_in5mm', float('nan')):.3f}")
    txt = "\n".join(lines) + f"\nwall time {time.time() - t0:.0f} s"
    print(txt)
    open(os.path.join(here, out, "summary.txt"), "w").write(txt)
    json.dump(rows, open(os.path.join(here, out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
