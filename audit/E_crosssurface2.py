"""E: a FAIR held-out comparison on the separate method's own surface.

Surface B (the relaxed 1-D scan points) is the object a v1-style scan is built
to reproduce; the grid is the object the joint fit is built to reproduce.  The
published comparison only ever scores on the grid.  To score on B without
giving the separate side its own training points:

  for each start k, fit the separate model on start k's scan and evaluate on
  start j = (k+1) % n_starts's scan points -- same requested angles, DIFFERENT
  geometries and energies, so genuinely held out;
  the joint model (trained on random grid nodes, never on any scan point) is
  evaluated on exactly those same points.

Both sides therefore get an identical, held-out evaluation set on surface B,
and the separate side spends ``n_angles * d`` reference optimizations while
the joint side gets the matching point budget on each cost axis.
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
    ("butanol", "singlestart", "reports/data/relaxed_scans_butanol.json"),
    ("ccssco", "singlestart", "reports/data/relaxed_scans_ccssco.json"),
    ("butanol", "default", "audit/data/E_scans_butanol_default_ms4.json"),
    ("ccssco", "default", "audit/data/E_scans_ccssco_default_ms4.json"),
]


def arm(scans, k):
    sub = {"records": [dict(r, start=0) for r in scans["records"]
                       if int(r["start"]) == k],
           "slice_origin": scans["slice_origin"]}
    return L.scan_points(sub, rule="first", max_starts=1)


def surface(g, by_dim, dm):
    pts = [p for v in by_dim.values() for p in v]
    e_ref = np.array([p.e_ref for p in pts], dtype=float)
    e_mm = np.array([p.e_mm for p in pts], dtype=float)
    if dm == "nominal":
        acc = {}
        for i, s in enumerate(L.specs_of(g)):
            acc.setdefault(s.quartet_key, []).append(
                np.array([p.angles_mm[i] for p in pts], dtype=float))
    else:
        acc = {}
        for j, ins in enumerate(L.instances_of(g)):
            acc.setdefault(ins.quartet_key, []).append(
                np.array([p.angles_instances[j] for p in pts], dtype=float))
    return e_ref, e_mm, {k: np.column_stack(v) for k, v in acc.items()}


out = {}
for mol, variant, sp in CASES:
    if not os.path.exists(os.path.join(REPO, sp)):
        continue
    g = L.load_grid(mol, variant=variant)
    base = g.mask(); usable = np.flatnonzero(base)
    scans = json.load(open(os.path.join(REPO, sp)))
    ns = int(scans["n_starts"])
    arms = {k: arm(scans, k) for k in range(ns)}
    npts = sum(len(v) for v in arms[0].values())
    for dm in ("nominal", "shared"):
        for axis, nb in (("equal_points", min(usable.size, npts)),
                         ("equal_calls", min(usable.size,
                                             max(1, npts // g.n_starts)))):
            picks = [np.sort(np.random.default_rng(s).choice(
                usable, size=nb, replace=False)) for s in range(DRAWS)]
            jps = [L.joint_fit(g, p, dm).parameter_sets for p in picks]
            sep_vals, joint_vals, wins = [], [], []
            for k in range(ns):
                j = (k + 1) % ns
                s = L.separate_fit(g, arms[k], dm)
                e_ref, e_mm, blocks = surface(g, arms[j], dm)
                sv = L.centred_rmse(e_ref, e_mm + amber_correction(
                    s["parameter_sets"], blocks))
                jv = np.array([L.centred_rmse(e_ref, e_mm + amber_correction(
                    ps, blocks)) for ps in jps])
                sep_vals.append(sv); joint_vals.append(float(np.median(jv)))
                wins.append(float(np.mean(jv < sv)))
            key = f"{mol}|{variant}|{dm}|{axis}"
            out[key] = {"joint_budget": nb, "n_eval_points": int(e_ref.size),
                        "separate_per_start": sep_vals,
                        "separate_mean": float(np.mean(sep_vals)),
                        "separate_best": float(np.min(sep_vals)),
                        "joint_median_per_eval_set": joint_vals,
                        "joint_mean": float(np.mean(joint_vals)),
                        "gap_mean": float(np.mean(sep_vals) - np.mean(joint_vals)),
                        "joint_win_rate_mean": float(np.mean(wins))}
            o = out[key]
            print(f"{mol:8s} {variant:11s} {dm:8s} {axis:13s} J@{nb:<4d} "
                  f"sep(held out on another start's scan) "
                  f"{o['separate_mean']:7.4f} [best {o['separate_best']:7.4f}] "
                  f"joint {o['joint_mean']:7.4f}  gap {o['gap_mean']:+7.4f}  "
                  f"Jwin {o['joint_win_rate_mean']:4.0%}", flush=True)
json.dump(out, open(os.path.join(REPO, "audit/data/E_crosssurface2.json"), "w"),
          indent=2)
print("wrote audit/data/E_crosssurface2.json")
