"""Auditor B, items 1 / 4 / 6 / 7 at the frcmod -> tleap -> prmtop boundary.

Everything here is measured with my own code through the package's public API
plus my own tleap invocations; nothing from tests/ or benchmarks/ is imported.

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  export AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit
  export PATH=$AMBERHOME/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/B_03_frcmod_tleap.py

Writes audit/data/B_03_frcmod_tleap.json.  Deterministic; no RNG.
"""
import json, os, shutil, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T
from parametrizani2.types import DihedralSpec, FitTerm, ParameterSet

OUT = {}
ROOT = os.path.abspath(".")
TOPO = os.path.join(ROOT, "benchmarks", "ground_truth", "topology")
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "frcmod"))
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)

WILDCARD = "X -c3-c3-X   9   9.900         0.000           3.000"
FIT = ParameterSet("c3-c3-c3-c3", ("c3",) * 4,
                   [FitTerm(1, 0.7310, 12.5, 1), FitTerm(3, 0.2061, 0.0, 1)])


def baseline_with(lines, name):
    """A minimal frcmod carrying the given extra DIHE lines."""
    path = os.path.join(TMP, name)
    with open(path, "w") as fh:
        fh.write("Remark line goes here\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n")
        for ln in lines:
            fh.write(ln + "\n")
        fh.write("\nIMPROPER\n\nNONBON\n\n\n")
    return path


def prmtop_terms(prmtop, include_impropers=False):
    """Per-torsion-instance (path -> terms) table, read with ParmEd directly."""
    import parmed
    st = parmed.load_file(prmtop)
    rows = []
    for d in st.dihedrals:
        if d.improper and not include_impropers:
            continue
        atoms = (d.atom1, d.atom2, d.atom3, d.atom4)
        rows.append({
            "key": T.canonical_quartet_key(tuple(a.type for a in atoms)),
            "path": [a.idx for a in atoms],
            "improper": bool(d.improper),
            "per": int(round(float(d.type.per))),
            "phi_k": float(d.type.phi_k),
            "phase": float(d.type.phase),
        })
    return rows


def c3c3_residual(prmtop):
    """Every non-zero proper term on a c3-c3 central bond, as AMBER assigned it."""
    rows = [r for r in prmtop_terms(prmtop)
            if T.canonical_bond_key(*r["key"].split("-")[1:3]) == "c3-c3"]
    nz = [r for r in rows if abs(r["phi_k"]) > 1e-9]
    return {
        "n_terms_on_c3c3": len(rows),
        "n_nonzero": len(nz),
        "nonzero_phi_k": sorted({round(r["phi_k"], 6) for r in nz}),
        "nonzero_keys": sorted({r["key"] for r in nz}),
        "n_nonzero_by_key": {k: sum(1 for r in nz if r["key"] == k)
                             for k in sorted({r["key"] for r in nz})},
    }


def my_tleap(mol2, frcmods, out_dir, prefix="SYS", ff="gaff2"):
    """My own two-stage tleap run, so that the ORDER of loadamberparams and the
    NUMBER of frcmods are under my control (generate_amber takes exactly one)."""
    os.makedirs(out_dir, exist_ok=True)
    lib = os.path.join(out_dir, prefix + ".lib")
    prmtop = os.path.join(out_dir, prefix + ".prmtop")
    inpcrd = os.path.join(out_dir, prefix + ".inpcrd")
    loads = "\n".join(f"loadamberparams {os.path.abspath(f)}" for f in frcmods)
    s1 = os.path.join(out_dir, "s1.in")
    with open(s1, "w") as fh:
        fh.write(f"source leaprc.{ff}\nLIG = loadmol2 {os.path.abspath(mol2)}\n"
                 f"{loads}\nsaveoff LIG {lib}\nquit\n")
    s2 = os.path.join(out_dir, "s2.in")
    with open(s2, "w") as fh:
        fh.write(f"source leaprc.{ff}\n{loads}\nloadoff {lib}\n"
                 f"saveamberparm LIG {prmtop} {inpcrd}\nquit\n")
    for script in (s1, s2):
        p = subprocess.run([T.amber_executable("tleap"), "-f", script],
                           cwd=out_dir, capture_output=True, text=True)
        log = p.stdout + p.stderr
        if "Fatal Error" in log or p.returncode != 0:
            raise RuntimeError(f"tleap failed on {script}:\n{log[-2000:]}")
    if not os.path.exists(prmtop):
        raise RuntimeError(f"tleap produced no prmtop for {script}")
    return prmtop


butane_mol2 = os.path.join(TOPO, "butane.mol2")
butanol_mol2 = os.path.join(TOPO, "butanol.mol2")
specs_butane = [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC")]
inv_butane = T.build_torsion_inventory(butane_mol2, specs_butane)

# =====================================================================
# item 4: the wildcard merge.  Verify the reported 1.100 kcal/mol leak,
# then attack the DEFAULT from three directions.
# =====================================================================
base_wc = baseline_with([WILDCARD], "base_wildcard.frcmod")
leak = {}
for zw in (True, False):
    wd = os.path.join(TMP, f"wc_zero{int(zw)}")
    os.makedirs(wd, exist_ok=True)
    frc = os.path.join(wd, "updated.frcmod")
    upd = T.update_frcmod(base_wc, {"c3-c3-c3-c3": FIT}, frc,
                          inventory=inv_butane, zero_wildcards=zw)
    built = T.generate_amber(butane_mol2, frc, wd)
    leak[f"zero_wildcards={zw}"] = {
        "dihe_block": [l for l in open(frc).read().splitlines()
                       if l and not l[0].isupper() and "-" in l[:11]],
        "zeroed_wildcards": list(upd.zeroed_wildcards),
        "n_warnings": len(upd.warnings),
        "warning_mentions_1.100": any("1.100" in w for w in upd.warnings),
        "prmtop": c3c3_residual(built["prmtop"]),
    }
OUT["wildcard_leak"] = leak

# (4a) the same leaking file with the baseline wildcard moved ABOVE the
# inserted zeros: if file order decides the merge, the leak must vanish.
src = os.path.join(TMP, "wc_zero0", "updated.frcmod")
lines = open(src).read().splitlines()
wc_idx = [i for i, l in enumerate(lines) if l.startswith("X -c3-c3-X")]
dihe_idx = [i for i, l in enumerate(lines) if l.strip() == "DIHE"][0]
reordered = [l for i, l in enumerate(lines) if i not in wc_idx]
for off, i in enumerate(wc_idx):
    reordered.insert(dihe_idx + 1 + off, lines[i])
path = os.path.join(TMP, "wc_reordered.frcmod")
open(path, "w").write("\n".join(reordered) + "\n")
wd = os.path.join(TMP, "wc_reordered")
built = T.generate_amber(butane_mol2, path, wd)
OUT["wildcard_file_order"] = {
    "wildcard_line_index_before": wc_idx,
    "wildcard_moved_to_top_of_DIHE": True,
    "prmtop": c3c3_residual(built["prmtop"]),
}

# (4b) the DEFAULT file, with a non-zero wildcard arriving in a SECOND frcmod
# loaded AFTER it (and, as a control, BEFORE it).
frc_default = os.path.join(TMP, "wc_zero1", "updated.frcmod")
wc_only = baseline_with([WILDCARD], "wildcard_only.frcmod")
second = {}
for label, order in (("default_then_wildcard", [frc_default, wc_only]),
                     ("wildcard_then_default", [wc_only, frc_default])):
    wd = os.path.join(TMP, "second_" + label)
    pr = my_tleap(butane_mol2, order, wd)
    second[label] = c3c3_residual(pr)
# control: my own tleap on the default file alone, to show the harness agrees
second["default_alone_my_tleap"] = c3c3_residual(
    my_tleap(butane_mol2, [frc_default], os.path.join(TMP, "second_alone")))
OUT["wildcard_second_frcmod"] = second

# (4c) a wildcard that is itself FITTED, next to a fitted specific quartet
wc_fit = ParameterSet("X-c3-c3-X", ("X", "c3", "c3", "X"),
                      [FitTerm(3, 1.5, 0.0, 1)])
wd = os.path.join(TMP, "wc_fitted")
frc = os.path.join(wd, "updated.frcmod")
os.makedirs(wd, exist_ok=True)
upd = T.update_frcmod(base_wc, {"c3-c3-c3-c3": FIT, "X-c3-c3-X": wc_fit}, frc,
                      inventory=inv_butane)
built = T.generate_amber(butane_mol2, frc, wd)
OUT["wildcard_and_specific_both_fitted"] = {
    "dihe_block": [l for l in open(frc).read().splitlines()
                   if l and "-" in l[:11] and not l[0].isupper() or l.startswith("X -")],
    "fitted_quartets": list(upd.fitted_quartets),
    "zeroed_quartets": list(upd.zeroed_quartets),
    "warnings": list(upd.warnings),
    "prmtop": c3c3_residual(built["prmtop"]),
    "prmtop_terms_by_key": {
        k: sorted({(r["per"], round(r["phi_k"], 6), round(r["phase"], 3))
                   for r in prmtop_terms(built["prmtop"]) if r["key"] == k})
        for k in sorted({r["key"] for r in prmtop_terms(built["prmtop"])})
    },
}

# =====================================================================
# item 1: reversed quartets at the *file* boundary
# =====================================================================
# (1a) a non-zero baseline line spelled BACKWARDS on a bond being zeroed
base_rev = baseline_with(["hc-c3-c3-c3   1    5.000         0.000           3.000"],
                         "base_reversed.frcmod")
wd = os.path.join(TMP, "rev_baseline")
frc = os.path.join(wd, "updated.frcmod")
os.makedirs(wd, exist_ok=True)
upd = T.update_frcmod(base_rev, {"c3-c3-c3-c3": FIT}, frc, inventory=inv_butane)
built = T.generate_amber(butane_mol2, frc, wd)
OUT["reversed_baseline_line"] = {
    "removed_lines": [l.strip() for l in upd.removed_lines],
    "zeroed_quartets": list(upd.zeroed_quartets),
    "prmtop": c3c3_residual(built["prmtop"]),
}

# (1b) a FITTED set spelled backwards relative to the canonical key
rev_fit = ParameterSet("oh-c3-c3-c3", ("oh", "c3", "c3", "c3"),
                       [FitTerm(1, 1.2475, 43.75, 1), FitTerm(2, 0.6188, 135.0, 1)])
fwd_fit = ParameterSet("c3-c3-c3-oh", ("c3", "c3", "c3", "oh"),
                       [FitTerm(1, 1.2475, 43.75, 1), FitTerm(2, 0.6188, 135.0, 1)])
specs_ol = [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC"),
            DihedralSpec(indices=(1, 2, 3, 4), name="CCCO")]
inv_ol = T.build_torsion_inventory(butanol_mol2, specs_ol)
rev = {}
GRID = np.linspace(-180, 180, 181)
for label, pset in (("forward", fwd_fit), ("reversed", rev_fit)):
    wd = os.path.join(TMP, "rev_fit_" + label)
    os.makedirs(wd, exist_ok=True)
    frc = os.path.join(wd, "updated.frcmod")
    upd = T.update_frcmod(os.path.join(TOPO, "butanol.frcmod"),
                          {pset.quartet_key: pset}, frc, inventory=inv_ol)
    built = T.generate_amber(butanol_mol2, frc, wd)
    e = np.asarray(T.torsion_energy_at_angles(built["prmtop"], "c3-c3-c3-oh", GRID))
    rev[label] = {
        "dihe_lines": [l for l in open(frc).read().splitlines() if "-c3-" in l[:11]],
        "fitted_quartets": list(upd.fitted_quartets),
        "prmtop_terms": [(t.periodicity, t.pk, t.phase, t.idivf) for t in
                         T.amber_torsion_parameter_sets(built["prmtop"])["c3-c3-c3-oh"].terms],
        "energy_range": float(e.max() - e.min()),
        "e_centered": (e - e.mean()).tolist(),
    }
a = np.asarray(rev["forward"]["e_centered"]); b = np.asarray(rev["reversed"]["e_centered"])
OUT["reversed_fitted_set"] = {
    k: {kk: vv for kk, vv in v.items() if kk != "e_centered"} for k, v in rev.items()
}
OUT["reversed_fitted_set"]["max_abs_dE_forward_vs_reversed"] = float(np.max(np.abs(a - b)))

with open(os.path.join("audit", "data", "B_03_frcmod_tleap.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print("wrote audit/data/B_03_frcmod_tleap.json")
for k in OUT:
    print("==", k)
