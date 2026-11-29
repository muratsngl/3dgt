"""Step 0 test: check the data and the scoring with three hand-made mappers (no method yet).

  oracle : uses ground truth: pred = true position, snapped to the nearest frame-j point.
           Its snapped error must equal the floor exactly, its before-snapping error must be 0.
  stay   : assumes nothing moves: a point is matched to the frame-j point nearest its OWN frame-i position.
           A real method has to beat this.
  random : random frame-j point. Sets the "nothing learned" level.

Run:  python test_step0.py      (writes step0_vs_gap.png next to this file)
"""
import os
import numpy as np
from scipy.spatial import cKDTree
import data
import metrics as M

seq = data.make_sequence(T=40, n_pts=3000, seed=0)
T = len(seq["X"])
REF = 0          # placeholder: step 1 will choose the reference frame properly

# ---- sanity check 1: a frame's own points, moved to their own frame, should sit within the noise (3 mm per axis)
d = np.linalg.norm(data.true_position(seq["rest"][5], seq["part"][5], seq["poses"], 5) - seq["X"][5], axis=1)
print(f"self-check frame 5: observed vs true position, mean {1000 * d.mean():.2f} mm "
      f"(expected about {1000 * 0.003 * np.sqrt(8 / np.pi):.2f} mm for 3 mm noise)")

# ---- sanity check 2: a frame's own points are never buried in their own frame (sample_frame already removed those)
print(f"self-check frame 5: buried in own frame = "
      f"{data.is_buried(data.true_position(seq['rest'][5], seq['part'][5], seq['poses'], 5), seq['poses'], 5, seq['part'][5]).sum()}")

trees = [cKDTree(x) for x in seq["X"]]


def oracle(i, j):
    truth = data.true_position(seq["rest"][i], seq["part"][i], seq["poses"], j)
    return trees[j].query(truth)[1], truth


def stay(i, j):
    return trees[j].query(seq["X"][i])[1], seq["X"][i]


rng = np.random.default_rng(0)


def random_map(i, j):
    return rng.integers(0, len(seq["X"][j]), len(seq["X"][i])), None


mappers = {"oracle": oracle, "stay": stay, "random": random_map}
pair_sets = {"reference->all": M.pairs_from_reference(T, REF),
             "random 500": M.pairs_random(T, 500, seed=0),
             "neighbours": M.pairs_neighbours(T)}

ref_rows = {}
for pname, pairs in pair_sets.items():
    print(f"\n=== {pname} ({len(pairs)} pairs) ===")
    for mname, f in mappers.items():
        rows = M.evaluate(seq, f, pairs)
        M.print_summary(mname, M.summarize(rows))
        if pname == "reference->all":
            ref_rows[mname] = rows

# ---- the oracle must hit the floor exactly
o = M.summarize(ref_rows["oracle"])
assert abs(o["snap_mean"] - o["floor_mean"]) < 1e-6 and o["cont_mean"] < 1e-6, "oracle should sit exactly at the floor"
print("\noracle check passed: snapped error == floor, before-snapping error == 0")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step0_vs_gap.png")
M.plot_vs_gap({k: v for k, v in ref_rows.items() if k != "random"}, REF, out)
print("saved", out)
