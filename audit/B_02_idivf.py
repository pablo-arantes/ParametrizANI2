"""Auditor B, item 5: is IDIVF ever applied twice, or not at all?

Three boundaries are probed, all through the public API only:
  (1) fitting.amber_terms_from_coefficients(idivf=k)  -> PK = amp*k, IDIVF = k
  (2) fitting.to_frcmod(result, idivf=k) / frcmod_dihe_lines(..., idivf=k)
      -- the OVERRIDE path: does it rescale PK with the IDIVF it substitutes?
  (3) frcmod -> tleap -> prmtop at IDIVF 1 and 3, against the shared-mode sum
      (the claim: "<1e-5 kcal/mol at IDIVF 1 and 3").

Run from the repo root with
  OMP_NUM_THREADS=2 ... python audit/B_02_idivf.py
Writes audit/data/B_02_idivf.json.  Deterministic; no RNG.
"""
import json, os, sys, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import fitting, topology
from parametrizani2.types import FitTerm, ParameterSet, FitResult, DihedralSpec

OUT = {}
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "idivf"))
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)

GRID = np.linspace(-180.0, 180.0, 361)

def amber_energy(pk, per, phase, idivf):
    return (pk / idivf) * (1.0 + np.cos(np.radians(per * GRID - phase)))

# ---- (1) the fitted-term constructor ---------------------------------
cos_c = {1: 0.7, 3: -0.3}
sin_c = {1: 0.2, 3: 0.0}
target = sum(a * np.cos(np.radians(n * GRID)) for n, a in cos_c.items()) \
       + sum(b * np.sin(np.radians(n * GRID)) for n, b in sin_c.items())
rows = {}
for k in (1, 2, 3, 6):
    terms = fitting.amber_terms_from_coefficients(cos_c, sin_c, idivf=k)
    e = sum(amber_energy(t.pk, t.periodicity, t.phase, t.idivf) for t in terms)
    rows[k] = {
        "terms": [(t.periodicity, t.pk, t.phase, t.idivf) for t in terms],
        "max_abs_dev_from_target_after_centering":
            float(np.max(np.abs((e - e.mean()) - (target - target.mean())))),
    }
OUT["amber_terms_from_coefficients"] = rows

# ---- (2) the to_frcmod / frcmod_dihe_lines IDIVF override -------------
# a parameter set built the normal way (settings.idivf = 1)
terms1 = fitting.amber_terms_from_coefficients(cos_c, sin_c, idivf=1)
ps = ParameterSet(quartet_key="c3-c3-c3-c3", atom_types=("c3",) * 4, terms=terms1,
                  cos_coeffs=cos_c, sin_coeffs=sin_c)
res = FitResult(parameter_sets={"c3-c3-c3-c3": ps}, constant=0.0, rmse_train=0.0,
                instances_per_set={"c3-c3-c3-c3": 1})
intended = sum(amber_energy(t.pk, t.periodicity, t.phase, t.idivf) for t in terms1)
over = {}
for k in (1, 2, 3):
    lines = fitting.frcmod_dihe_lines({"c3-c3-c3-c3": ps}, idivf=k)
    # read the lines back exactly as AMBER would
    tot = np.zeros_like(GRID)
    parsed = []
    for ln in lines:
        rec = topology.parse_dihe_line(ln)
        parsed.append((rec.atom_types, rec.idivf, rec.pk, rec.phase, rec.pn))
        tot += amber_energy(rec.pk, rec.periodicity, rec.phase, rec.idivf)
    over[k] = {
        "lines": lines,
        "parsed": [[list(p[0])] + list(p[1:]) for p in parsed],
        "range_written": float(tot.max() - tot.min()),
        "range_intended": float(intended.max() - intended.min()),
        "ratio_written_over_intended":
            float((tot.max() - tot.min()) / (intended.max() - intended.min())),
        "max_abs_dE_centered":
            float(np.max(np.abs((tot - tot.mean()) - (intended - intended.mean())))),
    }
OUT["frcmod_dihe_lines_idivf_override"] = over

# the same through the documented public entry point to_frcmod
tf = {}
for k in (1, 3):
    text = fitting.to_frcmod(res, idivf=k)
    path = os.path.join(TMP, f"to_frcmod_idivf{k}.frcmod")
    with open(path, "w") as fh:
        fh.write(text)
    back = topology.read_frcmod(path)["c3-c3-c3-c3"]
    tot = sum(amber_energy(t.pk, t.periodicity, t.phase, t.idivf) for t in back.terms)
    rt = topology.verify_frcmod_round_trip({"c3-c3-c3-c3": ps}, frcmod_file=path)
    tf[k] = {
        "dihe_lines": [l for l in text.splitlines() if l.startswith("c3-")],
        "ratio_written_over_intended":
            float((tot.max() - tot.min()) / (intended.max() - intended.min())),
        "max_abs_dE_centered":
            float(np.max(np.abs((tot - tot.mean()) - (intended - intended.mean())))),
        "verify_round_trip_ok": bool(rt.ok),
        "verify_round_trip_max_pk_error": float(rt.max_pk_error),
        "verify_round_trip_messages": list(rt.messages),
    }
OUT["to_frcmod_idivf_override"] = tf

# ---- (3) butane methyl through tleap, at IDIVF 1 and 3 ---------------
have_amber = topology.ambertools_available(("tleap",))
OUT["ambertools_available"] = bool(have_amber)
if have_amber:
    mol2 = os.path.abspath("benchmarks/ground_truth/topology/butane.mol2")
    base = os.path.abspath("benchmarks/ground_truth/topology/butane.frcmod")
    specs = [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC")]
    inv = topology.build_torsion_inventory(mol2, specs)
    n_inst = {k: len(inv.instances_for(k)) for k in sorted(inv.by_quartet)}
    OUT["butane_instances_per_quartet"] = n_inst
    tl = {}
    for k in (1, 3):
        terms = fitting.amber_terms_from_coefficients(cos_c, sin_c, idivf=k)
        pset = ParameterSet(quartet_key="c3-c3-c3-c3", atom_types=("c3",) * 4,
                            terms=terms)
        wd = os.path.join(TMP, f"tleap{k}")
        os.makedirs(wd, exist_ok=True)
        frc = os.path.join(wd, "fit.frcmod")
        upd = topology.update_frcmod(base, {"c3-c3-c3-c3": pset}, frc, inventory=inv)
        out = topology.generate_amber(mol2, frc, wd, prefix="SYS")
        got = topology.amber_torsion_parameter_sets(out["prmtop"])
        # what the prmtop assigns to ONE instance of the driven quartet
        e_prm = np.asarray(topology.torsion_energy_at_angles(
            out["prmtop"], "c3-c3-c3-c3", GRID))
        e_fit = sum(amber_energy(t.pk, t.periodicity, t.phase, t.idivf) for t in terms)
        tl[k] = {
            "frcmod_lines": [l for l in open(frc).read().splitlines()
                             if l.startswith("c3-c3-c3-c3")],
            "prmtop_terms": [(t.periodicity, t.pk, t.phase, t.idivf)
                             for t in got["c3-c3-c3-c3"].terms],
            "max_abs_dE_centered_one_instance":
                float(np.max(np.abs((e_prm - e_prm.mean()) - (e_fit - e_fit.mean())))),
            "zeroed_quartets": list(upd.zeroed_quartets),
            "warnings": list(upd.warnings),
        }
    OUT["tleap_idivf"] = tl

with open(os.path.join("audit", "data", "B_02_idivf.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print(json.dumps({k: v for k, v in OUT.items()
                  if k in ("frcmod_dihe_lines_idivf_override", "to_frcmod_idivf_override")},
                 indent=1, default=float))
print("wrote audit/data/B_02_idivf.json")
