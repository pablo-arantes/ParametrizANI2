"""Auditor B, item 8 + item 1 (pure layer): periodic seams, PHASE rendering,
reversal-invariance of every key the package builds.

Run from the repo root:
  cd /Users/pabloarantes/Downloads/ParametrizANI2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/B_01_seams.py

Writes audit/data/B_01_seams.json.  No seeds needed (deterministic, no RNG).
"""
import json, math, os, sys
# repo root on sys.path (the package is NOT installed; see audit brief)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import wrap_deg, periodic_distance, FitTerm, ParameterSet
from parametrizani2.topology import (
    canonical_quartet_key, canonical_bond_key, phase_in_range,
    format_dihe_line, format_type_field, fold_to_positive_pk,
    write_frcmod, read_frcmod, parameter_set_lines, parse_dihe_line,
)
from parametrizani2 import fitting

OUT = {}
TMP = os.path.join("audit", "tmp_B")
os.makedirs(TMP, exist_ok=True)

# ---------------------------------------------------------------- wrap_deg
probes = [180.0, -180.0, 179.99999999, 180.0 - 1e-9, 180.0 - 1e-13,
          -1e-13, 1e-13, 0.0, -0.0, 360.0, -360.0, 540.0, -540.0,
          180.0 + 1e-13, -180.0 - 1e-13, 719.9999999999999, 1e300]
OUT["wrap_deg"] = {repr(x): float(wrap_deg(x)) for x in probes}
OUT["wrap_deg_in_range"] = {
    repr(x): bool(-180.0 <= float(wrap_deg(x)) < 180.0) for x in probes
}

# periodic_distance across the seam
pairs = [(179.99999999, -180.0), (180.0, -180.0), (-1e-13, 0.0),
         (179.9999999, -179.9999999), (-179.9, 179.9), (0.0, 360.0),
         (180.0, 180.0), (1e-13, -1e-13)]
OUT["periodic_distance"] = {f"{a!r}|{b!r}": periodic_distance(a, b) for a, b in pairs}

# ------------------------------------------------------- phase_in_range etc
phases = [359.99996, 359.99994, 359.9999999999996, 360.0, 360.0 - 1e-13,
          -1e-13, -1e-9, -0.0, 0.0, 180.0, 540.0, -180.0, 719.99999,
          359.99995, 359.9999500000001]
OUT["phase_in_range_d4"] = {repr(p): phase_in_range(p, 4) for p in phases}
OUT["phase_rendered_d4"] = {
    repr(p): f"{phase_in_range(p, 4):.4f}" for p in phases
}
OUT["phase_rendered_d6"] = {
    repr(p): f"{phase_in_range(p, 6):.6f}" for p in phases
}
# the thing bug 8 is about: does any probe render as 360.0000 / -0.0000 ?
OUT["phase_renders_360_d4"] = sorted(
    repr(p) for p in phases if f"{phase_in_range(p, 4):.4f}" in ("360.0000", "-0.0000")
)
OUT["phase_renders_360_d6"] = sorted(
    repr(p) for p in phases if f"{phase_in_range(p, 6):.6f}" in ("360.000000", "-0.000000")
)
# the same probe through the actual line writer (default 4 dp) and through
# fitting.frcmod_dihe_lines (6 dp, a *different* writer)
lines_topo, lines_fit = {}, {}
for p in phases:
    lines_topo[repr(p)] = format_dihe_line(("c3", "c3", "c3", "c3"), 1, 1.0, p, 3.0)
    ps = ParameterSet(quartet_key="c3-c3-c3-c3", atom_types=("c3",) * 4,
                      terms=[FitTerm(periodicity=3, pk=1.0, phase=p, idivf=1)])
    lines_fit[repr(p)] = fitting.frcmod_dihe_lines({"c3-c3-c3-c3": ps})[0]
OUT["format_dihe_line"] = lines_topo
OUT["frcmod_dihe_lines"] = lines_fit
OUT["frcmod_dihe_lines_bad_phase"] = sorted(
    k for k, v in lines_fit.items()
    if "360.000000" in v or "-0.000000" in v or "-0." in v.split()[-2]
)

# does the written phase survive read_frcmod?  (text round trip, 4 dp)
rt = {}
for p in phases:
    ps = ParameterSet(quartet_key="c3-c3-c3-c3", atom_types=("c3",) * 4,
                      terms=[FitTerm(periodicity=3, pk=1.0, phase=p, idivf=1)])
    path = os.path.join(TMP, "seam.frcmod")
    write_frcmod(path, {"c3-c3-c3-c3": ps})
    back = read_frcmod(path)["c3-c3-c3-c3"].terms[0]
    # energy difference between intended and read-back term, over a fine grid
    g = np.linspace(-180, 180, 721)
    e0 = (1.0) * (1.0 + np.cos(np.radians(3 * g - p)))
    e1 = (back.pk / back.idivf) * (1.0 + np.cos(np.radians(back.periodicity * g - back.phase)))
    rt[repr(p)] = {"phase_back": back.phase,
                   "max_abs_dE": float(np.max(np.abs(e0 - e1)))}
OUT["write_read_phase_round_trip"] = rt
OUT["write_read_worst_dE"] = max(v["max_abs_dE"] for v in rt.values())

# fold_to_positive_pk at the signed-zero boundary
folds = {}
for pk, ph in [(-0.0, 180.0), (0.0, 180.0), (-1e-18, 0.0), (-1.0, 0.0),
               (-1.0, 180.0), (-1.0, 359.9999999)]:
    t = fold_to_positive_pk(FitTerm(periodicity=3, pk=pk, phase=ph))
    folds[f"pk={pk!r},phase={ph!r}"] = {"pk": t.pk, "phase": t.phase,
                                        "renders": f"{phase_in_range(t.phase,4):.4f}"}
OUT["fold_to_positive_pk"] = folds

# ------------------------------------------------- reversal of every key
quartets = [("c3", "c3", "c3", "oh"), ("oh", "c3", "c3", "c3"),
            ("hc", "c3", "c3", "hc"), ("c3", "ns", "c", "o"),
            ("o", "c", "ns", "c3"), ("X", "c3", "c3", "X"),
            ("X", "c3", "oh", "X"), ("c3", "oh", "c3", "X"),
            ("h1", "c3", "oh", "ho"), ("ho", "oh", "c3", "h1")]
OUT["canonical_quartet_key"] = {"-".join(q): canonical_quartet_key(q) for q in quartets}
OUT["reversal_pairs_agree"] = {
    "-".join(q): canonical_quartet_key(q) == canonical_quartet_key(tuple(reversed(q)))
    for q in quartets
}
bonds = [("c3", "oh"), ("oh", "c3"), ("c3", "c3"), ("ns", "c"), ("c", "ns"),
         ("X", "c3"), ("c3", "X")]
OUT["canonical_bond_key"] = {f"{a}-{b}": canonical_bond_key(a, b) for a, b in bonds}

# a reversed line in a file: does read_frcmod canonicalize AND keep the energy?
path = os.path.join(TMP, "reversed.frcmod")
with open(path, "w") as fh:
    fh.write("title\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n")
    fh.write(format_dihe_line(("oh", "c3", "c3", "c3"), 1, 1.25, 43.75, -1.0) + "\n")
    fh.write(format_dihe_line(("c3", "c3", "c3", "oh"), 1, 0.62, 135.0, 2.0) + "\n")
    fh.write("\nIMPROPER\n\nNONBON\n")
sets = read_frcmod(path)
OUT["reversed_lines_merge"] = {
    "keys": sorted(sets),
    "n_terms": {k: len(v.terms) for k, v in sets.items()},
    "terms": {k: [(t.periodicity, t.pk, t.phase, t.idivf) for t in v.terms]
              for k, v in sets.items()},
}

# ---------------------------------------- dedup at the seam, via public fit
def dedup_probe(angles, tol=1e-6, mode="first"):
    a = np.asarray(angles, dtype=float).reshape(-1, 1)
    e = np.arange(a.shape[0], dtype=float)  # distinct energies -> visible collapse
    data = fitting.fit_data_from_arrays(a, e, keys=["q"], atom_types={"q": ("c3",) * 4})
    st = fitting.FitSettings(dedup_tol_deg=tol, dedup_mode=mode, term_search="none",
                             model_selection="fixed", design_mode="nominal",
                             ridge_auto=False)
    import warnings as W
    with W.catch_warnings():
        W.simplefilter("ignore")
        pre = fitting.preprocess(data, st)
    return {"n_in": a.shape[0], "n_out": pre.n_points,
            "dropped": pre.n_dropped.get("periodic_duplicate", 0)}

seam_cases = {
    "180_vs_-180": [180.0, -180.0],
    "179.99999999_vs_-180": [179.99999999, -180.0],
    "-180+1e-9_vs_-180": [-180.0 + 1e-9, -180.0],
    "180-1e-7_vs_-180+1e-7": [180.0 - 1e-7, -180.0 + 1e-7],
    "360_vs_0": [360.0, 0.0],
    "-1e-13_vs_0": [-1e-13, 0.0],
    "179.999_vs_-179.999": [179.999, -179.999],
    "0.4e-6_vs_0.6e-6(bucket)": [0.4e-6, 0.6e-6],
    "0.49e-6_vs_0.51e-6(bucket)": [0.49e-6, 0.51e-6],
    "three_names_of_the_node": [180.0, -180.0, 179.999999995],
}
OUT["dedup_seam"] = {k: dedup_probe(v) for k, v in seam_cases.items()}
OUT["dedup_seam_tol1"] = {k: dedup_probe(v, tol=1.0) for k, v in seam_cases.items()}

print(json.dumps(OUT, indent=1, default=float)[:200])
with open(os.path.join("audit", "data", "B_01_seams.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print("wrote audit/data/B_01_seams.json")
