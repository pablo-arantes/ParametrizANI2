"""Auditor B, leftover probes that belong to items 8 and 4 but did not fit in
B_01/B_03: signed-zero PK, the de-dup bucket boundary created by the seam snap,
and whether update_frcmod tells the caller when a fitted set cannot reach AMBER.

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python audit/B_09_leftovers.py
Writes audit/data/B_09_leftovers.json.  Deterministic; no RNG.
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T, fitting
from parametrizani2.types import FitTerm, ParameterSet, FitSettings

warnings.simplefilter("ignore")
OUT = {}
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "left"))
os.makedirs(TMP, exist_ok=True)

# ---- signed zero in PK -------------------------------------------------
line = T.format_dihe_line(("c3",) * 4, 1, -0.0, 0.0, 1.0)
rec = T.parse_dihe_line(line)
folded = T.fold_to_positive_pk(FitTerm(3, -0.0, 180.0, 1))
ps = ParameterSet("c3-c3-c3-c3", ("c3",) * 4, [FitTerm(1, -0.0, 0.0, 1)])
path = os.path.join(TMP, "negzero.frcmod")
T.write_frcmod(path, {"c3-c3-c3-c3": ps})
back = T.read_frcmod(path)["c3-c3-c3-c3"].terms[0]
OUT["signed_zero_pk"] = {
    "format_dihe_line(-0.0)": line,
    "renders_minus_zero": "-0.0000" in line,
    "parses_back_to": rec.pk,
    "parsed_is_negative_zero": np.signbit(rec.pk),
    "is_zero_property": rec.is_zero,
    "fold_to_positive_pk_leaves_minus_zero": np.signbit(folded.pk),
    "written_file_dihe": [l for l in open(path).read().splitlines() if "c3-" in l],
    "read_back_pk": back.pk,
    "round_trip_text_stable": open(path).read()
        == (T.write_frcmod(os.path.join(TMP, "negzero2.frcmod"),
                           {"c3-c3-c3-c3": T.read_frcmod(path)["c3-c3-c3-c3"]})
            and open(os.path.join(TMP, "negzero2.frcmod")).read()),
}

# ---- the bucket boundary the seam snap introduces ----------------------
def dedup(angles, tol):
    a = np.asarray(angles, dtype=float).reshape(-1, 1)
    data = fitting.fit_data_from_arrays(a, np.arange(a.shape[0], dtype=float),
                                        keys=["q"], atom_types={"q": ("c3",) * 4})
    st = FitSettings(dedup_tol_deg=tol, dedup_mode="first", term_search="none",
                     model_selection="fixed", design_mode="nominal", ridge_auto=False)
    pre = fitting.preprocess(data, st)
    return {"n_in": a.shape[0], "n_out": pre.n_points,
            "collapsed": pre.n_dropped.get("periodic_duplicate", 0)}

cases = {
    # within tol of each other but straddling the 180-tol snap boundary
    "tol1.0: 178.9 vs 179.2 (0.3 deg apart)": (([178.9, 179.2]), 1.0),
    "tol1.0: 179.2 vs 179.9 (0.7 deg apart)": (([179.2, 179.9]), 1.0),
    "tol1.0: 178.2 vs 178.9 (0.7 deg apart)": (([178.2, 178.9]), 1.0),
    "tol1e-6: 179.9999985 vs 179.9999995":    (([179.9999985, 179.9999995]), 1e-6),
    "tol1e-6: 0.0 vs 0.0000009":              (([0.0, 0.0000009]), 1e-6),
    "tol1e-6: 0.0000004 vs 0.0000006":        (([0.0000004, 0.0000006]), 1e-6),
}
OUT["dedup_bucket_vs_within_tol"] = {k: dedup(v[0], v[1]) for k, v in cases.items()}

# ---- a FITTED wildcard parameter set: does anything say it cannot land? --
TOPO = os.path.abspath(os.path.join("benchmarks", "ground_truth", "topology"))
from parametrizani2.types import DihedralSpec
mol2 = os.path.join(TOPO, "butane.mol2")
topo = T.read_mol2(mol2)
specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
inv = T.build_torsion_inventory(topo, specs)
wc = ParameterSet("X-c3-c3-X", ("X", "c3", "c3", "X"), [FitTerm(3, 1.5, 0.0, 1)])
out = os.path.join(TMP, "wc_only.frcmod")
rep = T.update_frcmod(os.path.join(TOPO, "butane.frcmod"), {"X-c3-c3-X": wc}, out,
                      inventory=inv)
OUT["fitted_wildcard_set"] = {
    "fitted_quartets": list(rep.fitted_quartets),
    "zeroed_quartets": list(rep.zeroed_quartets),
    "warnings": list(rep.warnings),
    "n_warnings": len(rep.warnings),
    "dihe_lines": [l for l in open(out).read().splitlines()
                   if "-" in l[:11] and l.strip() and not l.strip()[0].isupper()
                   or l.startswith("X -")],
    "note": ("a wildcard cannot override gaff2.dat's specific c3-c3 entries, "
             "so this fit reaches no torsion in the molecule; see B_03 "
             "wildcard_and_specific_both_fitted for the prmtop proof"),
}

with open(os.path.join("audit", "data", "B_09_leftovers.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str))
