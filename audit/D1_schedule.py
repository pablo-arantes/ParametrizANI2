"""D1: is the replacement crossing number censored too?

Reads only the committed JSON *data* of the two studies (reports/data/*.json)
and recomputes every schedule quantity with my own arithmetic (D_lib).
No benchmark code is imported.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, HERE)
import D_lib as L  # noqa: E402

RD = "/Users/pabloarantes/Downloads/ParametrizANI2/reports/data"
out = {}

# ---------------------------------------------------------------- the schedules
out["cv_column_cap_schedule"] = {
    str(n): L.cv_column_cap(n, 5) for n in range(2, 45)
}
out["smallest_fittable_n"] = {
    "n_columns_3_k5": L.smallest_fittable_n(5, 3),
    "note": "offset + one cos/sin pair = 3 columns; cv_rmse returns inf when "
            "any fold's training set has fewer rows than the candidate has "
            "columns, so n - ceil(n/k) >= 3 is the first N schedulable",
}

# -------------------------------- the WITHDRAWN study (convergence.py, Phase 3)
withdrawn = {}
for m in ("butanol", "ccssco"):
    d = json.load(open(f"{RD}/convergence_{m}.json"))
    cell = {}
    for dm, modes in d["design_modes"].items():
        for sm, v in modes.items():
            beats = [b for b in v["n_beats_gaff2"]]
            cell[f"{dm}/{sm}"] = {
                "n_beats_values": beats,
                "median": float(np.median([b for b in beats if b])),
                "min": min(b for b in beats if b),
                "n_runs_at_n_min": sum(1 for b in beats if b == d["n_min"]),
                "n_within_values": v["n_within_full"],
                "n_within_median_survivors_only": v["n_within_full_median"],
                "n_within_failed": v["n_within_full_failed"],
                "n_runs": d["runs"],
            }
    withdrawn[m] = {
        "n_min": d["n_min"], "batch": d["batch"], "n_max": d["n_max"],
        "runs": d["runs"], "nmax": d["nmax"], "d": d["d"],
        "n_grid": sorted({n for dm in d["design_modes"].values()
                          for v in dm.values() for n in v["n"]})[:8],
        "term_set": "gaff {1,2,3,4,6} (FitSettings default)",
        "cells": cell,
    }
out["withdrawn_study_convergence_py"] = withdrawn

# ------------------------------ the REPLACEMENT study (linearity.py, item 3)
repl = {}
for m in ("butane", "butanol", "ccssco"):
    d = json.load(open(f"{RD}/linearity_{m}.json"))
    c = d["crossing"]
    cells = {}
    for tc, dms in c["by_term_config"].items():
        for dm, sms in dms.items():
            for sm, r in sms.items():
                b = r["n_beats_gaff2"]
                w = r["n_within_full"]
                cells[f"{tc}/{dm}/{sm}"] = {
                    "median": b["median"], "p25": b["p25"], "p75": b["p75"],
                    "min": b["min"], "max": b["max"],
                    "n_crossed": b["n_crossed"], "n_runs": b["n_runs"],
                    "values": b["values"],
                    "within_median": w["median"], "within_min": w["min"],
                    "within_max": w["max"], "within_n_crossed": w["n_crossed"],
                }
    repl[m] = {
        "grid_sha256": d["grid"]["sha256"],
        "grid_geometry_strategy": d["grid"]["geometry_strategy"],
        "grid_n_nodes": d["grid"]["n_nodes"],
        "e_mm_field": d["grid"].get("e_mm_field"),
        "n_min_used": c["n_min_used"],
        "batch": c["batch"], "n_max": c["n_max"], "runs": c["runs"],
        "within_kcal": c["within_kcal"],
        "gaff2_bar_used": c["rmse_gaff2_baseline"],
        "floors_used": c["rmse_full_grid_fit"],
        "command": d.get("command"),
        "cells": cells,
    }
out["replacement_study_linearity_py"] = repl

# ------------------------------------------------------- the headline questions
hl = {}
# which cell does SUMMARY quote?
for m, reported in (("butane", 12.0), ("butanol", 14.5)):
    cells = repl[m]["cells"]
    match = [k for k, v in cells.items() if v["median"] == reported]
    hl[m] = {
        "SUMMARY_reported_median": reported,
        "cells_with_that_median": match,
        "gaff_nominal_sobol": cells["gaff/nominal/sobol"],
        "gaff_shared_sobol_median": cells["gaff/shared/sobol"]["median"],
        "gaff_nominal_gridrandom_median":
            cells["gaff/nominal/grid-random"]["median"],
        "gaff_shared_gridrandom_median":
            cells["gaff/shared/grid-random"]["median"],
        "median_equals_first_N_attempted":
            reported == repl[m]["n_min_used"],
        "min_equals_schedule_floor":
            cells["gaff/nominal/sobol"]["min"] == repl[m]["n_min_used"],
        "min_over_all_gaff_cells": min(
            v["min"] for k, v in cells.items() if k.startswith("gaff/")
            and v["min"] is not None),
        "n_draws": cells["gaff/nominal/sobol"]["n_runs"],
        "n_crossed": cells["gaff/nominal/sobol"]["n_crossed"],
        "truncated_above": cells["gaff/nominal/sobol"]["n_crossed"]
            != cells["gaff/nominal/sobol"]["n_runs"],
    }
# did the withdrawn medians equal their own n_min?
hl["withdrawn_medians_equal_n_min"] = {
    m: {
        "n_min": withdrawn[m]["n_min"],
        "median_nominal_sobol":
            withdrawn[m]["cells"]["nominal/sobol"]["median"],
        "equal": withdrawn[m]["cells"]["nominal/sobol"]["median"]
            == withdrawn[m]["n_min"],
        "runs_exactly_at_n_min":
            withdrawn[m]["cells"]["nominal/sobol"]["n_runs_at_n_min"],
    }
    for m in ("butanol", "ccssco")
}
out["headline"] = hl

# ----------------- are the N=4..7 fits actually below the bar?  (not censored)
early = {}
for m in ("butane", "butanol", "ccssco"):
    d = json.load(open(f"{RD}/linearity_{m}.json"))
    cell = d["crossing"]["by_term_config"]["gaff"]["nominal"]["sobol"]
    bar = d["crossing"]["rmse_gaff2_baseline"]
    rows = []
    for s, cur in cell["curves"].items():
        rows.append({
            "seed": int(s),
            "n_first": cur["n"][0],
            "rmse_at_n4_7": [round(x, 4) for x in cur["rmse"][:4]],
            "rank_at_n4_7": cur["rank"][:4],
            "any_below_bar_before_8": any(
                r < bar for n, r in zip(cur["n"], cur["rmse"]) if n < 8),
        })
    early[m] = {"bar": bar, "n_runs_with_a_sub8_crossing":
                sum(1 for r in rows if r["any_below_bar_before_8"]),
                "rows": rows}
out["early_N_behaviour"] = early

with open(os.path.join(HERE, "data", "D1_schedule.json"), "w") as fh:
    json.dump(out, fh, indent=1)

# --------------------------------------------------------------- short printout
print("cv_column_cap(N,5):",
      {n: L.cv_column_cap(n, 5) for n in (4, 8, 10, 12, 14, 20, 30)})
print("smallest schedulable N (3 columns, k=5):", out["smallest_fittable_n"])
print()
for m in ("butanol", "ccssco"):
    w = withdrawn[m]
    print(f"WITHDRAWN {m}: n_min={w['n_min']} batch={w['batch']} "
          f"N grid starts {w['n_grid']}")
    for k, v in w["cells"].items():
        print(f"   {k:22s} median={v['median']} min={v['min']} "
              f"at_n_min={v['n_runs_at_n_min']}/{v['n_runs']} | "
              f"within med(survivors)={v['n_within_median_survivors_only']} "
              f"failed={v['n_within_failed']}/{v['n_runs']}")
print()
for m in ("butane", "butanol", "ccssco"):
    r = repl[m]
    print(f"REPLACEMENT {m}: n_min={r['n_min_used']} batch={r['batch']} "
          f"n_max={r['n_max']} grid={r['grid_geometry_strategy']} "
          f"bar={r['gaff2_bar_used']:.4f}")
    for k in ("gaff/nominal/sobol", "gaff/shared/sobol",
              "gaff/nominal/grid-random", "gaff/shared/grid-random",
              "n123/nominal/sobol"):
        v = r["cells"][k]
        print(f"   {k:28s} median={v['median']} IQR={v['p25']}-{v['p75']} "
              f"min={v['min']} max={v['max']} crossed={v['n_crossed']}/"
              f"{v['n_runs']}")
print()
print(json.dumps(hl, indent=1))
print()
for m, v in early.items():
    print(m, "runs that crossed before N=8:", v["n_runs_with_a_sub8_crossing"],
          "/ 20")
