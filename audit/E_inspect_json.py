"""E: inspect the stored joint-vs-separate / relaxed-scan JSON provenance.

Read-only.  Writes audit/data/E_stored_provenance.json
"""
import hashlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


out = {"grids_on_disk": {}, "files": {}}
for d, tag in ((os.path.join(ROOT, "benchmarks/ground_truth"), "default"),
               (os.path.join(ROOT, "benchmarks/ground_truth/singlestart"), "singlestart")):
    for name in ("butanol", "ccssco", "butane"):
        p = os.path.join(d, f"{name}_grid.npz")
        if os.path.exists(p):
            out["grids_on_disk"][f"{tag}/{name}"] = {
                "sha256": sha(p), "path": os.path.relpath(p, ROOT)}

for fn in ("joint_vs_separate_butanol.json", "joint_vs_separate_ccssco.json",
           "joint_vs_separate_fair_butanol.json", "joint_vs_separate_fair_ccssco.json",
           "relaxed_scans_butanol.json", "relaxed_scans_ccssco.json",
           "relaxed_scans_v1chain_butanol.json", "relaxed_scans_v1chain_ccssco.json",
           "relaxed_scans_check_butanol.json", "relaxed_scans_check_ccssco.json"):
    p = os.path.join(ROOT, "reports/data", fn)
    with open(p) as fh:
        j = json.load(fh)
    rec = {k: j.get(k) for k in (
        "molecule", "d", "e_mm_field", "e_mm_zeroing", "instance_list",
        "n_starts", "n_starts_in_scans", "grid_n_starts", "n_points", "n_ok",
        "draws", "command", "scans_file", "v1_chain_scans_file",
        "rmse_gaff2_baseline", "n_grid_nodes", "n_usable_nodes",
        "slice_origin", "minimum_slice", "scan_mode", "zeroing",
        "relaxed_scan_points", "relaxed_scan_reference_calls",
        "n_reference_optimizations", "wall_s",
    ) if k in j}
    if "grid" in j and isinstance(j["grid"], dict):
        rec["grid"] = j["grid"]
    if "scan_grid" in j and isinstance(j["scan_grid"], dict):
        rec["scan_grid"] = j["scan_grid"]
    if "training_overlap" in j:
        rec["training_overlap"] = j["training_overlap"]
    if "cost_model" in j:
        rec["cost_model"] = j["cost_model"]
    rec["mtime"] = os.path.getmtime(p)
    out["files"][fn] = rec

with open(os.path.join(ROOT, "audit/data/E_stored_provenance.json"), "w") as fh:
    json.dump(out, fh, indent=2)
print(json.dumps(out, indent=2)[:12000])
