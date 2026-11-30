"""A4: export fidelity, checked OUTSIDE the package's own validation machinery.

What is used from the package: only the exporter under test
(`parametrizani2.topology.update_frcmod`) and `fitting.constant_offset` /
`to_frcmod` for the stated unexportable constant.  Nothing from benchmarks/**
or tests/**.  The fit itself is my own (audit/A_mylib.py).  Everything that
*measures* is mine: my own tleap input, OpenMM driven directly through
`openmm.app.AmberPrmtopFile`, my own dihedral geometry, my own statistics.

Two prmtops are built per case:
  <tag>_fit   : the fitted frcmod (what ships)
  <tag>_flat  : the same quartets with every PK set to 0, i.e. the force field
                whose energy E_MM is supposed to be
so that  E_fit_predicted = E_flat + c0 + fitted_correction  can be compared
with  E_fitted_prmtop  without ever relying on the grid's stored e_mm.

Writes audit/data/A4_export.json
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRATCH = os.path.join(HERE, "scratch")
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from A_mylib import (GT, TOPO, Grid, centred_rmse, dihedrals_on_stack,  # noqa
                     instances_type_level, make_problem, score_full_grid)

ENV = "/Users/pabloarantes/miniforge3/envs/pani2-audit"
os.environ["AMBERHOME"] = ENV
os.environ["PATH"] = os.path.join(ENV, "bin") + os.pathsep + os.environ["PATH"]

HELDOUT_SEED = 20261130
N_HELDOUT = 30


# ------------------------------------------------------------------ openmm
def openmm_energies(prmtop, stack):
    """Total potential energy (kcal/mol) at every geometry in `stack` (Angstrom)."""
    import openmm
    from openmm import app, unit

    top = app.AmberPrmtopFile(prmtop)
    system = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                              rigidWater=False, removeCMMotion=False)
    integ = openmm.VerletIntegrator(0.001)
    ctx = openmm.Context(system, integ, openmm.Platform.getPlatformByName("Reference"))
    out = np.full(stack.shape[0], np.nan)
    for i in range(stack.shape[0]):
        p = np.asarray(stack[i], dtype=float)
        if not np.all(np.isfinite(p)):
            continue
        ctx.setPositions(p * 0.1)              # Angstrom -> nm
        st = ctx.getState(getEnergy=True)
        out[i] = st.getPotentialEnergy().value_in_unit(
            unit.kilocalorie_per_mole)
    del ctx, integ, system
    return out


def prmtop_dihedral_table(prmtop, atom_types):
    """Every proper-torsion term in the prmtop, as
    {(i,j,k,l): [(per, pk/idivf, phase_deg), ...]}, read with ParmEd."""
    import parmed
    st = parmed.load_file(prmtop)
    out = {}
    for d in st.dihedrals:
        if d.improper or d.ignore_end:
            # ignore_end only drops the 1-4 pair; the torsion term still acts.
            pass
        if d.improper:
            continue
        q = (d.atom1.idx, d.atom2.idx, d.atom3.idx, d.atom4.idx)
        t = d.type
        out.setdefault(min(q, tuple(reversed(q))), []).append(
            (int(t.per), float(t.phi_k / (t.scnb and 1.0 or 1.0)), float(t.phase))
        )
    return out


# ------------------------------------------------------------------- tleap
TLEAP_1 = """source leaprc.gaff2
LIG = loadmol2 {mol2}
loadamberparams {frcmod}
saveoff LIG {lib}
quit
"""
TLEAP_2 = """source leaprc.gaff2
loadamberparams {frcmod}
loadoff {lib}
SYS = loadmol2 {mol2}
check SYS
charge SYS
saveamberparm SYS {prmtop} {inpcrd}
quit
"""


def run_tleap(mol2, frcmod, out_dir, prefix):
    os.makedirs(out_dir, exist_ok=True)
    paths = {k: os.path.join(out_dir, f"{prefix}.{k}")
             for k in ("prmtop", "inpcrd", "lib")}
    s1 = os.path.join(out_dir, f"{prefix}_stage1.in")
    s2 = os.path.join(out_dir, f"{prefix}_stage2.in")
    with open(s1, "w") as fh:
        fh.write(TLEAP_1.format(mol2=mol2, frcmod=frcmod, lib=paths["lib"]))
    with open(s2, "w") as fh:
        fh.write(TLEAP_2.format(mol2=mol2, frcmod=frcmod, lib=paths["lib"],
                                prmtop=paths["prmtop"], inpcrd=paths["inpcrd"]))
    for s in (s1, s2):
        r = subprocess.run([shutil.which("tleap"), "-f", s], cwd=out_dir,
                           capture_output=True, text=True)
        if "FATAL" in r.stdout or "FATAL" in r.stderr:
            raise RuntimeError(f"tleap FATAL for {s}:\n{r.stdout[-3000:]}")
    if not os.path.exists(paths["prmtop"]):
        raise RuntimeError(f"tleap produced no prmtop for {prefix}")
    paths["tleap_stage1"] = s1
    paths["tleap_stage2"] = s2
    return paths


# -------------------------------------------------------------- the exporter
def write_frcmods(name, params, out_dir, tag):
    """Fitted frcmod and an all-zero ('flat') frcmod, both via update_frcmod."""
    from parametrizani2 import topology as tp
    from parametrizani2.types import DihedralSpec, FitTerm, ParameterSet

    g = Grid(name, zeroing="type")
    at = g.atom_types
    specs = [DihedralSpec(indices=q, atom_types=tuple(at[i] for i in q),
                          name=str(lab))
             for q, lab in zip(g.driven, g.meta["dihedral_labels"])]
    mol2 = os.path.join(TOPO, f"{name}.mol2")
    inv = tp.build_torsion_inventory(mol2, specs)
    base = os.path.join(TOPO, f"{name}.frcmod")

    def psets(zero):
        out = {}
        for key, terms in params.items():
            types = tuple(key.split("-"))
            tl = [] if zero else [FitTerm(periodicity=n, pk=pk, phase=ph, idivf=1)
                                  for (n, pk, ph) in terms]
            out[key] = ParameterSet(quartet_key=key, atom_types=types, terms=tl)
        return out

    os.makedirs(out_dir, exist_ok=True)
    fit_f = os.path.join(out_dir, f"{tag}_fit.frcmod")
    flat_f = os.path.join(out_dir, f"{tag}_flat.frcmod")
    r1 = tp.update_frcmod(base, psets(False), fit_f, inventory=inv,
                          dihedrals=specs, zero_scope="central_bond",
                          zero_wildcards=True)
    r2 = tp.update_frcmod(base, psets(True), flat_f, inventory=inv,
                          dihedrals=specs, zero_scope="central_bond",
                          zero_wildcards=True)
    return fit_f, flat_f, r1, r2, mol2, inv


# ------------------------------------------------------------------- driver
def one_case(name, variant):
    g = Grid(name, zeroing="type")
    quartets, keys = instances_type_level(g)
    prob, _ = make_problem(g, "consistent")
    mine = prob.fit()
    if variant == "ridge":
        f = prob.fit(term_sets={k: tuple(v) for k, v in mine["term_sets"].items()},
                     ridge_auto=True)
    else:
        f = mine
    params = {k: v for k, v in f["params"].items() if v}
    empty = sorted(k for k, v in f["params"].items() if not v)

    tag = f"{name}_{variant}"
    out_dir = os.path.join(SCRATCH, tag)
    fit_f, flat_f, r1, r2, mol2, inv = write_frcmods(name, f["params"], out_dir, tag)
    p_fit = run_tleap(mol2, fit_f, out_dir, f"{tag}_fit")
    p_flat = run_tleap(mol2, flat_f, out_dir, f"{tag}_flat")

    m = g.mask()
    stack = np.asarray(g.geoms["geom_mm"], float)
    e_new = openmm_energies(p_fit["prmtop"], stack)
    e_flat = openmm_energies(p_flat["prmtop"], stack)

    # my analytic quantities on the SAME geometries
    table = dihedrals_on_stack(stack, quartets)
    blocks = {}
    for j, k in enumerate(keys):
        blocks.setdefault(k, []).append(table[:, j])
    blocks = {k: np.column_stack(v) for k, v in blocks.items()}
    corr_amber = prob.amber_correction(f["params"], blocks)
    corr_fit = prob.fitted_correction(
        {k: tuple(v) for k, v in f["term_sets"].items()}, f["coeffs"], blocks)

    inst_counts = {}
    for k in keys:
        inst_counts[k] = inst_counts.get(k, 0) + 1
    unexportable = float(f["constant"]) - sum(
        inst_counts.get(k, 1) * sum(pk for (_n, pk, _p) in v)
        for k, v in f["params"].items())

    rng = np.random.default_rng(HELDOUT_SEED)
    usable = np.flatnonzero(m & np.isfinite(e_new) & np.isfinite(e_flat))
    pick = np.sort(rng.choice(usable, size=min(N_HELDOUT, usable.size),
                              replace=False))

    def spread(x, idx):
        v = np.asarray(x)[idx]
        v = v[np.isfinite(v)]
        return {"n": int(v.size), "mean": float(v.mean()),
                "sd": float(v.std(ddof=0)),
                "max_abs_dev_from_mean": float(np.max(np.abs(v - v.mean()))),
                "peak_to_peak": float(v.max() - v.min())}

    # (1) does the prmtop implement exactly the exported series?
    d_series = (e_new - e_flat) - corr_amber
    # (2) "E_fit and the exported AMBER energy differ by a pure constant",
    #     measured through tleap with NO reliance on the stored e_mm
    d_pure = (e_flat + corr_fit) - e_new
    # (3) the same using the grid's STORED e_mm (what a user would do)
    d_stored = (np.asarray(g.a["e_mm"], float) + corr_fit) - e_new

    res = {
        "molecule": name, "variant": variant,
        "lambda": f["ridge_used"],
        "n_usable": int(m.sum()),
        "n_exported_terms": f["n_terms"],
        "sum_abs_pk": f["sum_abs_pk"], "max_abs_pk": f["max_abs_pk"],
        "cancellation_ratio": f["cancellation_ratio"],
        "constant_c0": f["constant"],
        "unexportable_constant_mine": unexportable,
        "instances_per_set": inst_counts,
        "empty_parameter_sets": empty,
        "frcmod_fit": fit_f, "frcmod_flat": flat_f,
        "prmtop_fit": p_fit["prmtop"], "prmtop_flat": p_flat["prmtop"],
        "update_frcmod_fit": {"fitted": r1.fitted_quartets,
                              "zeroed": r1.zeroed_quartets,
                              "added_zero": r1.added_zero_quartets,
                              "zeroed_wildcards": r1.zeroed_wildcards,
                              "warnings": r1.warnings},
        "update_frcmod_flat": {"fitted": r2.fitted_quartets,
                               "zeroed": r2.zeroed_quartets,
                               "added_zero": r2.added_zero_quartets,
                               "warnings": r2.warnings},
        # --- the three fidelity measurements, full grid and 30 held-out ---
        "series_implemented_fullgrid": spread(d_series, usable),
        "series_implemented_heldout30": spread(d_series, pick),
        "pure_constant_fullgrid": spread(d_pure, usable),
        "pure_constant_heldout30": spread(d_pure, pick),
        "with_stored_emm_fullgrid": spread(d_stored, usable),
        "with_stored_emm_heldout30": spread(d_stored, pick),
        # --- accuracy, analytic vs on the rebuilt prmtop ---
        "rmse_vs_ani2x_analytic": score_full_grid(g, prob, f),
        "rmse_vs_ani2x_rebuilt_prmtop": centred_rmse(
            np.asarray(g.a["e_ref"], float)[usable], e_new[usable]),
        "rmse_vs_ani2x_flat_prmtop_plus_analytic_corr": centred_rmse(
            np.asarray(g.a["e_ref"], float)[usable],
            (e_flat + corr_amber)[usable]),
        "stored_emm_minus_flat_prmtop": spread(
            np.asarray(g.a["e_mm"], float) - e_flat, usable),
        "heldout_point_ids": [int(g.a["point_id"][i]) for i in pick],
        "heldout_seed": HELDOUT_SEED,
    }
    # ---- the package's own stated unexportable constant, for comparison
    try:
        from dataclasses import replace  # noqa
        from parametrizani2 import fitting as pf
        from parametrizani2.types import FitResult, FitTerm, ParameterSet
        psets = {k: ParameterSet(quartet_key=k, atom_types=tuple(k.split("-")),
                                 terms=[FitTerm(n, pk, ph, 1) for n, pk, ph in v])
                 for k, v in f["params"].items()}
        fr = FitResult(parameter_sets=psets, constant=f["constant"],
                       rmse_train=f["rmse_train"],
                       instances_per_set=inst_counts)
        res["constant_offset_package"] = float(pf.constant_offset(fr))
        res["constant_offset_package_one_instance"] = float(
            pf.constant_offset(fr, {k: 1 for k in inst_counts}))
        head = pf.to_frcmod(fr).splitlines()[0]
        res["to_frcmod_title_line"] = head
    except Exception as exc:
        res["constant_offset_package"] = f"error: {exc}"

    # ---- prmtop torsion audit: are leftover GAFF terms present?
    try:
        tbl_fit = prmtop_dihedral_table(p_fit["prmtop"], g.atom_types)
        tbl_flat = prmtop_dihedral_table(p_flat["prmtop"], g.atom_types)
        want = {min(q, tuple(reversed(q))) for q in quartets}
        res["prmtop_terms_on_zeroed_bonds_fit"] = {
            str(k): v for k, v in tbl_fit.items() if k in want}
        res["prmtop_nonzero_pk_on_zeroed_bonds_flat"] = {
            str(k): [t for t in v if abs(t[1]) > 1e-9]
            for k, v in tbl_flat.items() if k in want
            and any(abs(t[1]) > 1e-9 for t in v)}
        res["n_instances_in_prmtop_on_zeroed_bonds"] = sum(
            1 for k in tbl_fit if k in want)
        res["n_instances_expected"] = len(want)
    except Exception as exc:
        res["prmtop_audit_error"] = f"{type(exc).__name__}: {exc}"
    return res


def main():
    cases = [("butanol", "raw"), ("butanol", "ridge"),
             ("butane", "raw"), ("butane", "ridge"),
             ("ccssco", "raw"), ("ccssco", "ridge")]
    if len(sys.argv) > 1:
        cases = [tuple(a.split(":")) for a in sys.argv[1:]]
    out = {}
    for name, variant in cases:
        print("=== %s / %s" % (name, variant), flush=True)
        try:
            r = one_case(name, variant)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            out[f"{name}_{variant}"] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        out[f"{name}_{variant}"] = r
        print("   lam=%g  rmse analytic=%.4f  rebuilt prmtop=%.4f"
              % (r["lambda"], r["rmse_vs_ani2x_analytic"],
                 r["rmse_vs_ani2x_rebuilt_prmtop"]), flush=True)
        print("   series implemented: max|dev from mean| = %.3g (30 held-out %.3g)"
              % (r["series_implemented_fullgrid"]["max_abs_dev_from_mean"],
                 r["series_implemented_heldout30"]["max_abs_dev_from_mean"]),
              flush=True)
        print("   pure-constant: sd=%.3g max|dev|=%.3g (30 held-out sd=%.3g "
              "max|dev|=%.3g)"
              % (r["pure_constant_fullgrid"]["sd"],
                 r["pure_constant_fullgrid"]["max_abs_dev_from_mean"],
                 r["pure_constant_heldout30"]["sd"],
                 r["pure_constant_heldout30"]["max_abs_dev_from_mean"]), flush=True)
        print("   with stored e_mm: sd=%.3g max|dev|=%.3g | unexportable const "
              "mine=%.4f package=%s"
              % (r["with_stored_emm_fullgrid"]["sd"],
                 r["with_stored_emm_fullgrid"]["max_abs_dev_from_mean"],
                 r["unexportable_constant_mine"],
                 r.get("constant_offset_package")), flush=True)
        path = os.path.join(HERE, "data", "A4_export.json")
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    print("wrote", os.path.join(HERE, "data", "A4_export.json"))


if __name__ == "__main__":
    main()
