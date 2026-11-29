"""Real data. AMA (Vlasic et al. 2008, 10 sequences, metres, no scaling; Bednarik only centres each frame, which does
not change any correspondence distance) is prepared the same way with normalisation switched off.

ANIM (Sumner deformation-transfer gallops/collapses + walking cat), prepared as in Bednarik et al.
(tcsr/process_datasets/anim.py):
  * per frame, 10k points sampled uniformly (area-weighted) on the mesh surface,
  * the whole sequence centred on frame 0's vertex centroid and divided by frame 0's largest bounding-box side,
  * ground truth = all mesh vertices (same vertex index = same material point in every frame).
Our sampling uses our own seeded generator (pytorch3d's random stream cannot be reproduced; the distribution is the same).

  python anim_data.py            -> writes datasets/anim/<seq>.npz for every sequence found
  load(seq) -> dict(pts10k (T,10000,3), verts (T,V,3), faces (F,3), scale, centroid)
"""
import glob
import os
import sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "datasets")
RAW = {
    "horse_gallop": "anim_raw/horse-gallop/horse-gallop/*.obj",
    "horse_collapse": "anim_raw/horse-collapse/horse-collapse/*.obj",
    "camel_gallop": "anim_raw/camel-gallop/camel-gallop/*.obj",
    "camel_collapse": "anim_raw/camel-collapse/camel-collapse/*.obj",
    "elephant_gallop": "anim_raw/elephant-gallop/elephant-gallop/*.obj",
    "cat_walk": "tcsr_repo/data/walking_cat/OBJ/*.obj",
}
AMA = {"bouncing": "D_bouncing", "crane": "I_crane", "handstand": "D_handstand", "jumping": "I_jumping",
       "march_1": "D_march", "march_2": "I_march", "samba": "T_samba", "squat_1": "D_squat", "squat_2": "I_squat",
       "swing": "T_swing"}
RAW.update({f"ama_{k}": f"ama_raw/{v}/meshes/*.obj" for k, v in AMA.items()})
OUT = os.path.join(ROOT, "anim")


def load_obj(path):
    V, F = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for k in range(1, len(idx) - 1):          # fan-triangulate polygons
                    F.append([idx[0], idx[k], idx[k + 1]])
    return np.array(V, np.float64), np.array(F, np.int64)


def sample_surface(V, F, n, rng):
    """n points uniformly on the triangle mesh (area-weighted triangle choice, uniform barycentric)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    t = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t])


def prepare(seq, n=10000, seed=0):
    files = sorted(f for f in glob.glob(os.path.join(ROOT, RAW[seq])) if "reference" not in os.path.basename(f))
    # Sumner's archives also hold the rest pose (*-reference.obj); it is not an animation frame (uncertainties R.1)
    rng = np.random.default_rng(seed)
    verts, pts, faces = [], [], None
    for f in files:
        V, F = load_obj(f)
        if faces is None:
            faces = F
        assert len(F) == len(faces), f"face count changes in {f}"
        verts.append(V)
        pts.append(sample_surface(V, F, n, rng))
    verts, pts = np.stack(verts), np.stack(pts)
    centroid = verts[0].mean(0)
    scale = float((verts[0].max(0) - verts[0].min(0)).max())
    if seq.startswith("ama_"):                                    # AMA: raw metres, no normalisation
        centroid, scale = np.zeros(3), 1.0
    verts = (verts - centroid) / scale
    pts = (pts - centroid) / scale
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, seq + ".npz"), pts10k=pts.astype(np.float32), verts=verts.astype(np.float32),
                        faces=faces.astype(np.int32), scale=scale, centroid=centroid, files=np.array(files))
    return len(files), verts.shape[1], len(faces)


def load(seq):
    d = np.load(os.path.join(OUT, seq + ".npz"))
    return {k: d[k] for k in d.files}


if __name__ == "__main__":
    for s in (sys.argv[1:] or RAW):
        T, nv, nf = prepare(s)
        print(f"{s}: {T} frames, {nv} vertices, {nf} faces")
