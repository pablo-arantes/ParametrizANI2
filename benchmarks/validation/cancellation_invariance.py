"""Audit item 4: is the cancellation ratio a property of the force field, and
what does it predict?  Three measurements, one JSON.

``--part invariance``
    The audit's attack (M-F2) on the shipped 1-butanol ridge export, measured
    two ways: in memory, where terms are additive (the fit's own evaluator,
    ``amber_correction``, and the auditor's), and **through tleap**, by
    building a prmtop from each rewritten frcmod and single-pointing it with
    OpenMM at every usable grid geometry.  Plus the attack that does preserve
    a tleap force field (dead duplicate records).

``--part remeasure``
    Every fit with a recorded MD outcome, re-run under the current code, its
    ratio classified by the shipped thresholds against the outcomes the
    project has recorded -- under the protocol the audit read them at
    (0.5 ps equilibration) and under the corrected one (5 ps, SUMMARY -1).

``--part force``
    Direct force diagnostics for the same legs -- the largest single-torsion
    torque the exported correction exerts on the sampled geometries, that
    torque relative to the reference surface's own torsional gradient, and the
    largest Cartesian force the correction puts on any atom -- and whether any
    of them predicts the recorded outcomes better than the ratio does.

Run (CPU only, deterministic, no seeds consumed)::

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONPATH=$PWD python benchmarks/validation/cancellation_invariance.py \\
        --part all --out reports/data/cancellation_invariance.json

``invariance`` needs AmberTools (tleap) and OpenMM; the other two need only
the committed grids and topologies.  ~1 minute in all.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: the audit's split factors (M-F2 used 0, 1, 5, 50, 500)
SPLITS = (1.0, 5.0, 50.0, 500.0)

#: every leg with a recorded MD outcome.  ``raw`` is the unregularised
#: ``shared`` fit (``forcefield.reference_fit``), ``ridge`` the production
#: ``shared`` + ``ridge_auto`` fit, ``nominal`` the ``nominal`` fit.  Butane's
#: ridge leg is omitted: since A-P1 its ridge is 0 and it *is* the raw fit.
LEGS: Tuple[Tuple[str, str], ...] = (
    ("butane", "raw_preAP1"),
    ("butane", "raw"),
    ("butane", "nominal"),
    ("butanol", "raw"),
    ("butanol", "ridge"),
    ("butanol", "nominal"),
    ("ccssco", "raw"),
    ("ccssco", "ridge"),
    ("ccssco", "nominal"),
    ("glycol", "raw"),
    ("glycol", "ridge"),
    ("acetanilide", "raw"),
    ("acetanilide", "ridge"),
    ("acetanilide24", "raw"),
    ("acetanilide24", "ridge"),
    ("acetanilide24s8", "raw"),
    ("acetanilide24s8", "ridge"),
)

#: The butane ``shared`` fit before the A-P1 sidecar fix (2026-12-08) blew up
#: in MD (``md_populations_butane_stability_preAP1.json``, audit M3g 12/12).
#: Its frcmod is read from git.  The current one has its own record since
#: 2026-12-09 (``md_populations_butane_stability.json``, re-run against the
#: export of the branch-consistency regeneration,
#: ``reports/changes/branch_consistent_emm.md``); until then it had none.
PRE_AP1_COMMIT = "032f66a^"
PRE_AP1_FRCMOD = "benchmarks/md_populations/exported/butane_fitted.frcmod"

#: Recorded outcomes, by explicit source.  ``blew_up`` is the only failure
#: that survives SUMMARY -1's retraction; ``excess_05`` is the leg's paired
#: 12-replica mean minus GAFF2's at the 0.5 ps equilibration the audit's
#: "declared failure" came from (the start-geometry transient, not a thermal
#: defect); ``excess_5`` the same at the corrected 5 ps.  ``None``: no record
#: for **this** export.
OUTCOME_SOURCES = {
    "blew_up": "reports/data/item9b_md_{butanol,glycol}.json verdict.*.integrable; "
               "md_populations_{butane,butanol,ccssco}_stability.json ladders; "
               "md_populations_butane_stability_preAP1.json; "
               "audit/data/M3g_butane.json",
    "excess": "reports/data/item9d_md_acetanilide{30,24,24s8}_eqsweep.json "
              "(project, 12 paired replicas); audit/data/"
              "M3f_equilibration_ccssco_glycol.json (auditor, 12 paired "
              "replicas; ccssco and glycol exports unchanged by A-P1)",
}


def _quiet():
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)


# ==========================================================================
# shared helpers
# ==========================================================================


def _git_show(rev_path: str) -> str:
    return subprocess.run(
        ["git", "-C", REPO, "show", rev_path],
        check=True, capture_output=True, text=True,
    ).stdout


def leg_fit(molecule: str, leg: str):
    """``(gt, sysinfo, parameter_sets, fit_result_or_None)`` for one leg."""
    from benchmarks.md_populations import forcefield as ff

    if leg == "raw":
        gt, sysinfo, res, _ = ff.reference_fit(molecule)
    elif leg == "ridge":
        gt, sysinfo, res, _ = ff.ridged_fit(molecule)
    elif leg == "nominal":
        gt, sysinfo, res, _ = ff.nominal_fit(molecule)
    elif leg == "raw_preAP1":
        from benchmarks.validation.cancellation_table import tleap_dihedral_series

        gt, sysinfo = ff.md_grid(molecule), ff.md_system(molecule)
        with tempfile.NamedTemporaryFile("w", suffix=".frcmod", delete=False) as fh:
            fh.write(_git_show(f"{PRE_AP1_COMMIT}:{PRE_AP1_FRCMOD}"))
            tmp = fh.name
        try:
            sets, _ = tleap_dihedral_series(tmp)
        finally:
            os.unlink(tmp)
        return gt, sysinfo, sets, None
    else:
        raise ValueError(leg)
    return gt, sysinfo, res.parameter_sets, res


def exported_instances(gt, sysinfo):
    """Every torsion the exported frcmod reaches: the type-level instance list.

    The same list for every leg, ``nominal`` included -- an AMBER parameter
    applies to every instance of its type whatever design mode fitted it.
    """
    from benchmarks.validation.gtfit import instances_on_zeroed_type_bonds

    return instances_on_zeroed_type_bonds(gt, sysinfo)


def _terms_by_key(parameter_sets) -> Dict[str, List[Tuple[int, float, float]]]:
    """``{canonical type key: [(|n|, PK/IDIVF, PHASE rad)]}``."""
    from parametrizani2.fitting import _canonical_type_key

    out: Dict[str, List[Tuple[int, float, float]]] = {}
    for ps in parameter_sets.values():
        key = _canonical_type_key(ps)
        for t in ps.terms:
            n = abs(int(t.periodicity))
            if n:
                out.setdefault(key, []).append(
                    (n, float(t.pk) / max(1, int(t.idivf or 1)), math.radians(float(t.phase)))
                )
    return out


def _dihedral_and_gradient(x: np.ndarray, quads: np.ndarray):
    """Dihedral (rad) and its Cartesian gradient, vectorised over instances.

    Blondel & Karplus (1996) form, which is singularity-free.  Returns
    ``phi (n_inst,)`` and ``grad (n_inst, 4, 3)`` in rad/Angstrom.  The sign
    convention is checked against ``topology.measure_dihedrals`` by
    :func:`self_check`.
    """
    ri, rj, rk, rl = (x[quads[:, a]] for a in range(4))
    F = ri - rj
    G = rj - rk
    H = rl - rk
    A = np.cross(F, G)
    B = np.cross(H, G)
    gn = np.linalg.norm(G, axis=1)
    a2 = np.einsum("ij,ij->i", A, A)
    b2 = np.einsum("ij,ij->i", B, B)
    sin_ = np.einsum("ij,ij->i", np.cross(B, A), G) / gn
    cos_ = np.einsum("ij,ij->i", A, B)
    phi = np.arctan2(sin_, cos_)
    fg = np.einsum("ij,ij->i", F, G)
    hg = np.einsum("ij,ij->i", H, G)
    gi = -(gn / a2)[:, None] * A
    gl = (gn / b2)[:, None] * B
    gj = (gn / a2 + fg / (a2 * gn))[:, None] * A - (hg / (b2 * gn))[:, None] * B
    gk = -(gn / b2 - hg / (b2 * gn))[:, None] * B - (fg / (a2 * gn))[:, None] * A
    grad = np.stack([gi, gj, gk, gl], axis=1)
    return phi, grad


def self_check(gt, instances, sign: float) -> Dict[str, float]:
    """The analytic gradient against finite differences of the project's own
    ``measure_dihedrals``, at the first usable node."""
    from parametrizani2.topology import measure_dihedrals

    i0 = int(np.flatnonzero(gt.mask())[0])
    x = np.asarray(gt.geometries["geom_mm"][i0], dtype=float)
    quads = np.array([ins.indices for ins in instances], dtype=int)
    phi, grad = _dihedral_and_gradient(x, quads)
    ref = np.radians(measure_dihedrals(x, [tuple(q) for q in quads]))
    d_angle = float(np.max(np.abs(np.angle(np.exp(1j * (sign * phi - ref))))))
    h = 1e-5
    worst = 0.0
    for a in range(4):
        for c in range(3):
            for s in range(len(quads)):
                atom = quads[s, a]
                xp, xm = x.copy(), x.copy()
                xp[atom, c] += h
                xm[atom, c] -= h
                fp = math.radians(measure_dihedrals(xp, [tuple(quads[s])])[0])
                fm = math.radians(measure_dihedrals(xm, [tuple(quads[s])])[0])
                fd = math.remainder(fp - fm, 2 * math.pi) / (2 * h)
                worst = max(worst, abs(fd - sign * grad[s, a, c]))
    return {"max_angle_mismatch_rad": d_angle, "max_gradient_fd_error": worst}


def _sign_convention(gt, instances) -> float:
    from parametrizani2.topology import measure_dihedrals

    i0 = int(np.flatnonzero(gt.mask())[0])
    x = np.asarray(gt.geometries["geom_mm"][i0], dtype=float)
    quads = np.array([ins.indices for ins in instances], dtype=int)
    phi, _ = _dihedral_and_gradient(x, quads)
    ref = np.radians(measure_dihedrals(x, [tuple(q) for q in quads]))
    plus = np.max(np.abs(np.angle(np.exp(1j * (phi - ref)))))
    minus = np.max(np.abs(np.angle(np.exp(1j * (-phi - ref)))))
    return 1.0 if plus <= minus else -1.0


# ==========================================================================
# part 1: invariance
# ==========================================================================


def _split(parameter_sets, s: float):
    from parametrizani2.types import FitTerm, ParameterSet

    out = {}
    for key, ps in parameter_sets.items():
        terms = []
        for t in ps.terms:
            terms.append(FitTerm(t.periodicity, t.pk * (1.0 + s), t.phase, t.idivf))
            terms.append(FitTerm(t.periodicity, t.pk * s, (t.phase + 180.0) % 360.0, t.idivf))
        out[key] = ParameterSet(ps.quartet_key, ps.atom_types, terms)
    return out


def _prmtop_energies(prmtop: str, gt, sysinfo) -> np.ndarray:
    """Single points on a built prmtop at every usable stored geometry."""
    from parametrizani2.mm import MMSettings, RestrainedMinimizer

    mini = RestrainedMinimizer(
        prmtop, inventory=sysinfo.inventory, zero_driven=False,
        settings=MMSettings(check_structure=False),
    )
    geoms = gt.geometries["geom_mm"]
    ok = gt.mask()
    out = np.full(geoms.shape[0], np.nan)
    for i in range(geoms.shape[0]):
        if not ok[i]:
            continue
        mini.set_targets([float(v) for v in gt.arrays["angles_mm"][i]])
        mini._set_positions(np.asarray(geoms[i], dtype=float))
        total, penalty, _ = mini._state()
        out[i] = float(total - penalty)
    return out


def _shape_dev(a: np.ndarray, b: np.ndarray) -> float:
    good = np.isfinite(a) & np.isfinite(b)
    a, b = a[good], b[good]
    return float(np.max(np.abs((a - a.mean()) - (b - b.mean()))))


def part_invariance(molecule: str = "butanol") -> Dict[str, Any]:
    from benchmarks.md_populations.forcefield import EXPORTED_DIR
    from benchmarks.validation.cancellation_table import pk_from_frcmod
    from benchmarks.validation.gtfit import angle_blocks_for, measure_instance_angles
    from parametrizani2 import fitting
    from parametrizani2.topology import generate_amber, read_frcmod, update_frcmod
    from parametrizani2.types import FitSettings

    gt, sysinfo, _sets, _res = leg_fit(molecule, "ridge")
    src = os.path.join(EXPORTED_DIR, f"{molecule}_fitted_ridge.frcmod")
    sets = read_frcmod(src)
    instances = exported_instances(gt, sysinfo)
    blocks = angle_blocks_for(instances, measure_instance_angles(gt, instances, "mm"))
    ok = gt.mask()
    blocks = {k: v[ok] for k, v in blocks.items()}

    def diag(ps):
        corr = fitting.amber_correction(ps, blocks)
        return fitting._cancellation_diagnostics(ps, corr, FitSettings(), quiet=True), corr

    base, corr0 = diag(sets)
    memory = [{
        "s": 0.0, "shape_dev": 0.0,
        "ratio_canonical": base["cancellation_ratio"],
        "ratio_as_written": base["sum_abs_pk_as_written"] / base["correction_range"],
        "sum_abs_pk": base["sum_abs_pk"],
        "sum_abs_pk_as_written": base["sum_abs_pk_as_written"],
    }]
    for s in SPLITS:
        d, corr = diag(_split(sets, s))
        memory.append({
            "s": s,
            "shape_dev": _shape_dev(corr0, corr),
            "ratio_canonical": d["cancellation_ratio"],
            "ratio_as_written": d["sum_abs_pk_as_written"] / d["correction_range"],
            "sum_abs_pk": d["sum_abs_pk"],
            "sum_abs_pk_as_written": d["sum_abs_pk_as_written"],
        })

    # ---- through tleap ---------------------------------------------------
    work = tempfile.mkdtemp(prefix="pani2_cancel_")
    variants: Dict[str, Any] = {"original": sets}
    for s in (1.0, 50.0, 500.0):
        variants[f"split_s{int(s)}"] = _split(sets, s)
    tleap: Dict[str, Any] = {}
    energies: Dict[str, np.ndarray] = {}
    for name, ps in variants.items():
        frc = os.path.join(work, f"{molecule}_{name}.frcmod")
        update_frcmod(sysinfo.frcmod, ps, frc, inventory=sysinfo.inventory,
                      zero_scope="central_bond")
        built = generate_amber(sysinfo.mol2, frc, os.path.join(work, f"amber_{name}"),
                               prefix=f"{molecule}_{name}", force_field="gaff2")
        energies[name] = _prmtop_energies(built["prmtop"], gt, sysinfo)
        tleap[name] = {"witness": pk_from_frcmod(frc)}
    # dead records: a second record for every (type, |n|), PK = 999, appended
    # after the real ones -- tleap ignores them all
    orig_frc = os.path.join(work, f"{molecule}_original.frcmod")
    lines = open(orig_frc).read().splitlines()
    i = lines.index("DIHE")
    j = i + 1
    while j < len(lines) and lines[j].strip():
        j += 1
    from parametrizani2.topology import format_dihe_line

    dead = [
        format_dihe_line(ps.atom_types or tuple(ps.quartet_key.split("-")),
                         1, 999.0, 0.0, float(t.periodicity), comment="dead record")
        for ps in sets.values() for t in ps.terms
    ]
    padded = os.path.join(work, f"{molecule}_dead.frcmod")
    with open(padded, "w") as fh:
        fh.write("\n".join(lines[:j] + dead + lines[j:]) + "\n")
    built = generate_amber(sysinfo.mol2, padded, os.path.join(work, "amber_dead"),
                           prefix=f"{molecule}_dead", force_field="gaff2")
    energies["dead_records"] = _prmtop_energies(built["prmtop"], gt, sysinfo)
    tleap["dead_records"] = {"witness": pk_from_frcmod(padded), "n_dead": len(dead)}
    for name in tleap:
        tleap[name]["prmtop_shape_dev_vs_original"] = _shape_dev(
            energies["original"], energies[name]
        )
        w = tleap[name]["witness"]
        rng = base["correction_range"]
        tleap[name]["ratio_as_written_over_original_range"] = w["sum_abs_pk_as_written"] / rng
        tleap[name]["ratio_witness_over_original_range"] = w["sum_abs_pk"] / rng
    import shutil

    shutil.rmtree(work, ignore_errors=True)
    return {
        "molecule": molecule,
        "frcmod": os.path.relpath(src, REPO),
        "n_nodes": int(ok.sum()),
        "in_memory_additive": memory,
        "through_tleap": tleap,
        "tleap_rule": "first DIHE record per (reversal-invariant type, |PN|) wins; "
                      "later duplicates silently ignored; distinct |PN| accumulate",
    }


# ==========================================================================
# part 2: re-measure, and the recorded outcomes
# ==========================================================================


def _load(rel: str):
    with open(os.path.join(REPO, rel)) as fh:
        return json.load(fh)


def recorded_outcomes() -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Every recorded MD outcome, keyed by (molecule, leg), with its source."""
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def put(key, **kw):
        out.setdefault(key, {}).update(kw)

    # integrability
    for mol in ("butanol", "glycol", "ccssco", "acetanilide"):
        v = _load(f"reports/data/item9b_md_{mol}.json")["verdict"]
        for leg, name in (("raw", "fitted"), ("ridge", "fitted_ridge")):
            put((mol, leg), blew_up=not bool(v[name]["integrable"]),
                blew_up_source=f"item9b_md_{mol}.json",
                node_force_recorded=v[name]["max_abs_force_at_node_kcal_per_A"],
                bond_strain_excess_recorded=v[name]["bond_strain"] - 1.0,
                ratio_recorded=v[name]["cancellation_ratio"])
    for mol, f in (("acetanilide24", "item9c_md_acetanilide24.json"),
                   ("acetanilide24s8", "item9c_md_acetanilide24s8.json")):
        v = _load(f"reports/data/{f}")["verdict"]
        for leg, name in (("raw", "fitted"), ("ridge", "fitted_ridge")):
            put((mol, leg), blew_up=not bool(v[name]["integrable"]), blew_up_source=f,
                node_force_recorded=v[name]["max_abs_force_at_node_kcal_per_A"],
                bond_strain_excess_recorded=v[name]["bond_strain"] - 1.0,
                ratio_recorded=v[name]["cancellation_ratio"])
    for mol in ("butane", "butanol", "ccssco"):
        st = _load(f"reports/data/md_populations_{mol}_stability.json")
        legs = st["temperature_ladder"]["legs"]
        put((mol, "nominal"), blew_up=legs["fitted_nominal"]["lowest_failed_K"] is not None,
            blew_up_source=f"md_populations_{mol}_stability.json",
            bond_strain_excess_recorded=st["minimization"]["legs"]["fitted_nominal"][
                "max_bond_ratio"] - 1.0)
    st = _load("reports/data/md_populations_butane_stability_preAP1.json")
    put(("butane", "raw_preAP1"),
        blew_up=st["temperature_ladder"]["legs"]["fitted"]["lowest_failed_K"] is not None,
        blew_up_source="md_populations_butane_stability_preAP1.json (pre-A-P1 export) "
                       "+ audit M3g",
        node_force_recorded=_load("audit/data/M3g_butane.json")["node_forces"]["fitted"],
        bond_strain_excess_recorded=st["minimization"]["legs"]["fitted"]["max_bond_ratio"] - 1.0)
    st = _load("reports/data/md_populations_butane_stability.json")
    put(("butane", "raw"),
        blew_up=st["temperature_ladder"]["legs"]["fitted"]["lowest_failed_K"] is not None,
        blew_up_source="md_populations_butane_stability.json (current export, "
                       "5/10 ps equilibration)",
        bond_strain_excess_recorded=st["minimization"]["legs"]["fitted"]["max_bond_ratio"] - 1.0)

    # the 0.5 ps transient and the 5 ps residual, paired on the replica seed
    for mol, f in (("acetanilide", "item9d_md_acetanilide30_eqsweep.json"),
                   ("acetanilide24", "item9d_md_acetanilide24_eqsweep.json"),
                   ("acetanilide24s8", "item9d_md_acetanilide24s8_eqsweep.json")):
        rows = _load(f"reports/data/{f}")["equilibration_sweep"]["rows"]
        by = {r["equilibration_ps"]: r["legs"] for r in rows}
        for leg, name in (("raw", "fitted"), ("ridge", "fitted_ridge")):
            put((mol, leg),
                excess_05=by[0.5][name]["mean_K"] - by[0.5]["gaff2"]["mean_K"],
                excess_5=by[5.0][name]["mean_K"] - by[5.0]["gaff2"]["mean_K"],
                ratio_5_to_target=by[5.0][name]["mean_K"] / 300.0,
                excess_source=f)
    m3f = _load("audit/data/M3f_equilibration_ccssco_glycol.json")
    for mol in ("ccssco", "glycol"):
        for leg, name in (("raw", "fitted"), ("ridge", "fitted_ridge")):
            r05, r5 = m3f[mol]["eq0.5"], m3f[mol]["eq5"]
            if r05[name]["mean_K"] is None:
                continue
            put((mol, leg),
                excess_05=r05[name]["mean_K"] - r05["gaff2"]["mean_K"],
                excess_5=r5[name]["mean_K"] - r5["gaff2"]["mean_K"],
                ratio_5_to_target=r5[name]["mean_K"] / 300.0,
                excess_source="audit/data/M3f_equilibration_ccssco_glycol.json")
    # the project's own published single-run 0.5 ps verdicts -- what the audit
    # called "declared" -- for the rows it classified
    declared = {
        ("ccssco", "raw"): False, ("acetanilide", "raw"): False,
        ("acetanilide", "ridge"): False, ("acetanilide24", "raw"): False,
        ("acetanilide24", "ridge"): True, ("acetanilide24s8", "raw"): True,
        ("acetanilide24s8", "ridge"): True, ("ccssco", "ridge"): True,
        ("glycol", "ridge"): True, ("butanol", "ridge"): True,
    }
    for key, faithful in declared.items():
        put(key, faithful_declared_05=faithful)
    return out


def tier(ratio: float) -> str:
    from parametrizani2.types import FitSettings

    s = FitSettings()
    if ratio > s.cancellation_severe:
        return "severe"
    if ratio > s.cancellation_warn:
        return "warn"
    return "clean"


def part_remeasure(force_rows: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    from parametrizani2 import fitting
    from parametrizani2.types import FitSettings

    outcomes = recorded_outcomes()
    rows = []
    for mol, leg in LEGS:
        gt, sysinfo, sets, res = leg_fit(mol, leg)
        instances = exported_instances(gt, sysinfo)
        from benchmarks.validation.gtfit import angle_blocks_for, measure_instance_angles

        if res is not None:
            ratio = float(res.cancellation_ratio)
            d = fitting._cancellation_diagnostics(
                sets, np.array([0.0, res.correction_range]), FitSettings(), quiet=True
            )
            row = {"ratio": ratio, "max_abs_pk": float(res.max_abs_pk),
                   "sum_abs_pk": float(res.sum_abs_pk),
                   "sum_abs_pk_as_written": d["sum_abs_pk_as_written"],
                   "ridge_used": float(res.ridge_used),
                   "n_parameter_sets": len(sets),
                   "warnings": [m for m in res.warnings if "cancellation" in m]}
        else:
            blocks = angle_blocks_for(instances, measure_instance_angles(gt, instances, "mm"))
            ok = gt.mask()
            corr = fitting.amber_correction(sets, {k: v[ok] for k, v in blocks.items()})
            d = fitting._cancellation_diagnostics(sets, corr, FitSettings(), quiet=True)
            row = {"ratio": d["cancellation_ratio"], "max_abs_pk": d["max_abs_pk"],
                   "sum_abs_pk": d["sum_abs_pk"],
                   "sum_abs_pk_as_written": d["sum_abs_pk_as_written"],
                   "ridge_used": 0.0, "n_parameter_sets": len(sets),
                   "warnings": list(d["messages"])}
        row.update({"molecule": mol, "leg": leg, "tier": tier(row["ratio"])})
        row["canonical_equals_as_written"] = bool(
            row["sum_abs_pk"] == row["sum_abs_pk_as_written"]
        )
        row.update(outcomes.get((mol, leg), {}))
        rows.append(row)

    def classify(rows, positive_key, positive_value, label):
        tp, fp, fn, tn, untested = [], [], [], [], []
        for r in rows:
            val = r.get(positive_key)
            name = f"{r['molecule']}/{r['leg']} ({r['ratio']:.2f})"
            if val is None:
                untested.append(name)
                continue
            failed = (val == positive_value)
            flagged = r["tier"] in label
            (tp if failed and flagged else fn if failed else fp if flagged else tn).append(name)
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "untested": untested}

    # criterion A: blow-up (the failure that survives the retraction), severe tier
    crit_blowup = classify(rows, "blew_up", True, ("severe",))
    # criterion B: the audit's reading -- warn-or-severe vs the published
    # 0.5 ps single-run verdict
    crit_05 = classify(rows, "faithful_declared_05", False, ("warn", "severe"))
    # criterion C: warn-or-severe vs unfaithful at 5 ps (|ratio-1| > 0.15)
    for r in rows:
        if "ratio_5_to_target" in r:
            r["unfaithful_5"] = bool(abs(r["ratio_5_to_target"] - 1.0) > 0.15)
    crit_5 = classify(rows, "unfaithful_5", True, ("warn", "severe"))
    return {"rows": rows,
            "classification": {
                "blowup_vs_severe": crit_blowup,
                "declared_05ps_vs_warn": crit_05,
                "unfaithful_5ps_vs_warn": crit_5,
            }}


# ==========================================================================
# part 3: direct force diagnostics
# ==========================================================================


def _grid_gradient(gt, values: np.ndarray) -> float:
    """Max |dV/dtheta| over the grid, periodic central differences, kcal/mol/rad.

    Only where both neighbours are usable.  The reference surface's own
    torsional gradient when ``values`` is ``E_ref - E_MM``.
    """
    step = float(gt.step_deg)
    target = np.asarray(gt.arrays["target"], dtype=float)
    ok = gt.mask()
    keyed = {tuple(np.round(t, 6)): i for i, t in enumerate(target)}

    def wrap(a):
        return ((a + 180.0) % 360.0) - 180.0

    best = 0.0
    for i in np.flatnonzero(ok):
        for ax in range(target.shape[1]):
            up, dn = target[i].copy(), target[i].copy()
            up[ax] = wrap(up[ax] + step)
            dn[ax] = wrap(dn[ax] - step)
            iu = keyed.get(tuple(np.round(up, 6)))
            idn = keyed.get(tuple(np.round(dn, 6)))
            if iu is None or idn is None or not (ok[iu] and ok[idn]):
                continue
            g = (values[iu] - values[idn]) / (2.0 * math.radians(step))
            best = max(best, abs(float(g)))
    return best


def leg_forces(gt, sysinfo, sets) -> Dict[str, Any]:
    """Torque and Cartesian force of the exported correction, every usable node."""
    from parametrizani2 import fitting
    from benchmarks.validation.gtfit import angle_blocks_for, measure_instance_angles

    instances = exported_instances(gt, sysinfo)
    terms = _terms_by_key(sets)
    keep = [s for s, ins in enumerate(instances) if ins.quartet_key in terms]
    instances = [instances[s] for s in keep]
    quads = np.array([ins.indices for ins in instances], dtype=int)
    sign = _sign_convention(gt, instances)
    ok = np.flatnonzero(gt.mask())
    geoms = gt.geometries["geom_mm"]
    natoms = geoms.shape[1]
    t_max = 0.0
    f_max = 0.0
    f_node0 = None
    for row, i in enumerate(ok):
        x = np.asarray(geoms[i], dtype=float)
        phi, grad = _dihedral_and_gradient(x, quads)
        phi = sign * phi
        grad = sign * grad
        dE = np.zeros(len(instances))
        for s, ins in enumerate(instances):
            for n, amp, delta in terms[ins.quartet_key]:
                dE[s] += -n * amp * math.sin(n * phi[s] - delta)
        t_max = max(t_max, float(np.max(np.abs(dE))))
        forces = np.zeros((natoms, 3))
        for a in range(4):
            np.add.at(forces, quads[:, a], -dE[:, None] * grad[:, a, :])
        fm = float(np.max(np.linalg.norm(forces, axis=1)))
        f_max = max(f_max, fm)
        if row == 0:
            f_node0 = fm
    blocks = angle_blocks_for(instances, measure_instance_angles(gt, instances, "mm"))
    corr = np.full(gt.mask().shape, np.nan)
    corr[gt.mask()] = fitting.amber_correction(
        sets, {k: v[gt.mask()] for k, v in blocks.items()}
    )
    target = np.asarray(gt.e_ref, dtype=float) - np.asarray(gt.e_mm, dtype=float)
    g_target = _grid_gradient(gt, target)
    g_corr = _grid_gradient(gt, corr)
    return {
        "torque_max_kcal_per_rad": t_max,
        "target_gradient_max_kcal_per_rad": g_target,
        "correction_gradient_max_kcal_per_rad": g_corr,
        "torque_over_target_gradient": t_max / g_target if g_target > 0 else float("inf"),
        "correction_gradient_over_target_gradient":
            g_corr / g_target if g_target > 0 else float("inf"),
        "cartesian_force_max_kcal_per_A": f_max,
        "cartesian_force_node0_kcal_per_A": f_node0,
        "n_instances": len(instances),
        "dihedral_sign": sign,
    }


def _spearman(x: Sequence[float], y: Sequence[float]) -> float:
    xr = np.argsort(np.argsort(np.asarray(x, dtype=float)))
    yr = np.argsort(np.argsort(np.asarray(y, dtype=float)))
    return float(np.corrcoef(xr, yr)[0, 1])


DIAGNOSTICS = (
    ("ratio", "cancellation ratio (canonical)"),
    ("max_abs_pk", "max |PK|/IDIVF (canonical)"),
    ("torque_max_kcal_per_rad", "max single-torsion torque, kcal/mol/rad"),
    ("torque_over_target_gradient", "that torque / the reference surface's max torsional gradient"),
    ("correction_gradient_over_target_gradient",
     "max gradient of the summed correction along a driven angle on the grid / "
     "the same for E_ref - E_MM (the brief's literal example)"),
    ("cartesian_force_max_kcal_per_A", "max Cartesian force of the correction, any node, kcal/mol/A"),
    ("cartesian_force_node0_kcal_per_A", "the same at the MD start node, kcal/mol/A"),
    ("node_force_recorded", "recorded total force at the MD start node, kcal/mol/A"),
    ("bond_strain_excess_recorded",
     "recorded max bond stretch under L-BFGS from the MD start node, minus 1 "
     "(needs a built topology and a minimiser: not a fit-time quantity)"),
)


def evaluate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    blow = [r for r in rows if r.get("blew_up") is not None]
    for key, label in DIAGNOSTICS:
        have = [r for r in blow if r.get(key) is not None]
        pos = [r[key] for r in have if r["blew_up"]]
        neg = [r[key] for r in have if not r["blew_up"]]
        sep = None
        if pos and neg:
            sep = min(pos) / max(neg)
        exc = [r for r in rows if r.get("excess_05") is not None and r.get(key) is not None]
        out[key] = {
            "label": label,
            "blowup_n_pos": len(pos), "blowup_n_neg": len(neg),
            "blowup_separation_min_pos_over_max_neg": sep,
            "blowup_perfectly_separated": bool(sep is not None and sep > 1.0),
            "excess_05_n": len(exc),
            "excess_05_spearman": _spearman([r[key] for r in exc], [r["excess_05"] for r in exc])
            if len(exc) >= 3 else None,
        }
    force_vs_ratio = [r for r in rows if r.get("cartesian_force_max_kcal_per_A") is not None]
    out["ratio_vs_cartesian_force_spearman"] = _spearman(
        [r["ratio"] for r in force_vs_ratio],
        [r["cartesian_force_max_kcal_per_A"] for r in force_vs_ratio],
    )
    return out


def part_force(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    checks = {}
    for r in rows:
        gt, sysinfo, sets, _res = leg_fit(r["molecule"], r["leg"])
        r.update(leg_forces(gt, sysinfo, sets))
        if r["molecule"] not in checks:
            checks[r["molecule"]] = self_check(
                gt, exported_instances(gt, sysinfo), r["dihedral_sign"]
            )
    return {"evaluation": evaluate(rows), "gradient_self_check": checks}


# ==========================================================================


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("invariance", "remeasure", "force", "all"),
                    default="all")
    ap.add_argument("--out", default="reports/data/cancellation_invariance.json")
    args = ap.parse_args(argv)
    _quiet()

    try:
        commit = subprocess.run(
            ["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        commit = None
    result: Dict[str, Any] = {
        "what": __doc__.split("\n\n")[0],
        "outcome_sources": OUTCOME_SOURCES,
        "measured_at_commit": commit,
        "note": "a snapshot of the current grids and fits; the MM side of the "
                "ground-truth grids is being regenerated, after which this "
                "file must be re-run, not hand-edited",
    }
    if args.part in ("invariance", "all"):
        result["invariance"] = part_invariance()
    if args.part in ("remeasure", "force", "all"):
        rem = part_remeasure()
        if args.part in ("force", "all"):
            result["force"] = part_force(rem["rows"])
        result["remeasure"] = rem

    out = os.path.join(REPO, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True, default=float)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
