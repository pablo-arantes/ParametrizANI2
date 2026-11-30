"""E: grid metadata for every available grid variant (read-only)."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from benchmarks.ground_truth.loader import load_ground_truth

out = {}
for variant in ("default", "singlestart"):
    for name in ("butane", "butanol", "ccssco"):
        try:
            gt = load_ground_truth(name, variant=variant)
        except Exception as exc:
            out[f"{variant}/{name}"] = {"error": repr(exc)}
            continue
        geo = gt.meta.get("geometry", {})
        out[f"{variant}/{name}"] = {
            "d": gt.d, "step_deg": gt.step_deg, "n_points": gt.n_points,
            "n_usable": int(np.sum(gt.mask())),
            "gaff2_baseline_rmse": float(gt.gaff2_baseline_rmse()),
            "geometry_strategy": geo.get("strategy"),
            "geometry_n_starts": geo.get("n_starts"),
            "geometry_keys": sorted(geo.keys()),
            "geometry_detail": (geo.get("detail") or "")[:200],
            "n_instances": len(gt.meta.get("instances", [])),
            "meta_keys": sorted(gt.meta.keys()),
            "arrays": sorted(gt.arrays.keys()),
            "dihedrals": [list(map(int, q)) for q in gt.meta["dihedrals"]],
            "labels": list(gt.meta.get("dihedral_labels", [])),
            "quartet_keys": list(gt.meta.get("quartet_keys", [])),
        }
with open(os.path.join(ROOT, "audit/data/E_grid_meta.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2))
