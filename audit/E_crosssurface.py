"""E: which surface the benchmark scores on decides the winner.

The evaluation surface is the grid: ``d`` torsions ALL restrained, 4 starts,
lowest-E_ref node.  That is the joint method's native object -- its training
points are evaluation nodes.  A v1-style relaxed 1-D scan samples a different
surface: one torsion restrained, the rest relaxed.  So the published
comparison asks "how well does each method reproduce the fully-restrained
d-dimensional surface", which is not the object a 1-D scan is built to
reproduce.

This scores both models on BOTH surfaces:

  A = the grid (joint fit held out on its own draw; separate fit held out
      except for the fixed slice, whose lines are excluded)
  B = the relaxed scan points (the separate fit's own surface; TRAINING-
      INCLUSIVE for the separate side and fully held out for the joint side,
      which is stated rather than hidden)
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L
from parametrizani2.fitting import amber_correction

REPO = L.REPO
DRAWS = 25
CASES = [
    ("butanol", "singlestart", "reports/data/relaxed_scans_butanol.json",
     "reports/data/relaxed_scans_v1chain_butanol.json"),
    ("ccssco", "singlestart", "reports/data/relaxed_scans_ccssco.json",
     "reports/data/relaxed_scans_v1chain_ccssco.json"),
    ("butanol", "default", "audit/data/E_scans_butanol_default_ms4.json",
     "audit/data/E_scans_butanol_default_v1chain.json"),
    ("ccssco", "default", "audit/data/E_scans_ccssco_default_ms4.json",
     "audit/data/E_scans_ccssco_default_v1chain.json"),
]


def surface_b(g, by_dim, design_mode):
    """e_ref, e_mm and angle blocks on the relaxed scan points."""
    pts = [p for v in by_dim.values() for p in v]
    e_ref = np.array([p.e_ref for p in pts], dtype=float)
    e_mm = np.array([p.e_mm for p in pts], dtype=float)
    if design_mode == "nominal":
        acc = {}
        for i, s in enumerate(L.specs_of(g)):
            acc.setdefault(s.quartet_key, []).append(
                np.array([p.angles_mm[i] for p in pts], dtype=float))
        blocks = {k: np.column_stack(v) for k, v in acc.items()}
    else:
        inst = L.instances_of(g)
        acc = {}
        for j, ins in enumerate(inst):
            acc.setdefault(ins.quartet_key, []).append(
                np.array([p.angles_instances[j] for p in pts], dtype=float))
        blocks = {k: np.column_stack(v) for k, v in acc.items()}
    return e_ref, e_mm, blocks


out = {}
for mol, variant, sp, cp in CASES:
    if not os.path.exists(os.path.join(REPO, sp)):
        continue
    g = L.load_grid(mol, variant=variant)
    base = g.mask(); usable = np.flatnonzero(base)
    scans = json.load(open(os.path.join(REPO, sp)))
    chain = json.load(open(os.path.join(REPO, cp)))
    ns = int(scans["n_starts"])
    arms = {
        f"relaxed_multistart_{ns}": L.scan_points(scans, "lowest_e_ref", ns),
        "relaxed_singlestart": L.scan_points(scans, "first", 1),
        "relaxed_v1_chain": L.scan_points(chain, "first", 1),
    }
    for dm in ("nominal", "shared"):
        blocksA = L.blocks_of(g, dm, "mm")
        nb = sum(len(v) for v in arms["relaxed_singlestart"].values())
        picks = [np.sort(np.random.default_rng(s).choice(
            usable, size=min(nb, usable.size), replace=False))
            for s in range(DRAWS)]
        jps = [L.joint_fit(g, p, dm).parameter_sets for p in picks]
        jA = np.array([L.score_on(g, ps, blocksA, L.exclude(base, p))
                       for ps, p in zip(jps, picks)])
        for tag, by_dim in arms.items():
            s = L.separate_fit(g, by_dim, dm)
            sA = L.score_on(g, s["parameter_sets"], blocksA, base)
            e_ref, e_mm, blocksB = surface_b(g, by_dim, dm)
            sB = L.centred_rmse(e_ref, e_mm + amber_correction(
                s["parameter_sets"], blocksB))
            jB = np.array([L.centred_rmse(e_ref, e_mm + amber_correction(
                ps, blocksB)) for ps in jps])
            gaffB = None
            key = f"{mol}|{variant}|{dm}|{tag}"
            out[key] = {
                "joint_budget": nb,
                "surfaceA_grid": {"joint_median": float(np.median(jA)),
                                  "separate": sA,
                                  "gap": sA - float(np.median(jA)),
                                  "joint_win_rate": float(np.mean(jA < sA))},
                "surfaceB_relaxed_scan_points": {
                    "n_points": int(e_ref.size),
                    "joint_median": float(np.median(jB)),
                    "separate_TRAINING_INCLUSIVE": sB,
                    "gap": sB - float(np.median(jB)),
                    "joint_win_rate": float(np.mean(jB < sB))},
            }
            a = out[key]["surfaceA_grid"]; b = out[key]["surfaceB_relaxed_scan_points"]
            print(f"{mol:8s} {variant:11s} {dm:8s} {tag:22s} | "
                  f"A(grid): sep {a['separate']:7.4f} joint {a['joint_median']:7.4f} "
                  f"gap {a['gap']:+7.4f} win {a['joint_win_rate']:4.0%} | "
                  f"B(scan pts, n={b['n_points']:3d}): sep {b['separate_TRAINING_INCLUSIVE']:7.4f} "
                  f"joint {b['joint_median']:7.4f} gap {b['gap']:+7.4f} "
                  f"win {b['joint_win_rate']:4.0%}", flush=True)
json.dump(out, open(os.path.join(REPO, "audit/data/E_crosssurface.json"), "w"),
          indent=2)
print("wrote audit/data/E_crosssurface.json")
