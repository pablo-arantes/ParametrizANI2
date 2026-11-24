#!/usr/bin/env python
"""Why the reference fit runs 0.22 kcal/mol in energy and still cannot do MD.

    python benchmarks/md_populations/forces.py --molecule butanol

A least-squares fit to **energies** on a grid of relaxed geometries
constrains exactly that: the energies, at those geometries.  It never sees a
gradient.  When the design matrix is near-degenerate the residual freedom
goes somewhere, and the only place left is the derivative.

This module measures that directly.  At every one of the 576 stored relaxed
geometries it evaluates the analytic gradient of each potential and compares
it with ANI-2x's at the same geometry, which gives three numbers per
potential that can be put next to the energy RMSE:

* ``force_rms_error`` -- RMS over all 576 x 15 x 3 force components of
  ``F_mm - F_ani`` (kcal/mol/A).  The honest force-accuracy counterpart of
  the energy RMSE, on the same geometries.
* ``force_max_abs`` -- the largest single force component the potential
  produces anywhere on the grid.  This is the one that decides whether MD
  survives.
* ``torsion_cancellation`` -- for each fitted quartet series, the sum of the
  exported terms' absolute ``PK`` against the peak-to-peak range of the
  total torsion energy they produce over the grid.  The ratio is how much
  cancellation the parameterisation relies on, and therefore the factor by
  which any geometric distortion is amplified.

Why the cancellation happens is geometry, not numerics.  On a central
``c3-c3`` bond the nine torsions about it are, in the ideal tetrahedral
limit, the *same* angle shifted by multiples of 120 degrees.  So the n = 1
column of ``c3-c3-c3-oh`` (one instance, ``+cos(phi)``) and that of
``hc-c3-c3-oh`` (two instances at ``phi +- 120``, summing to ``-cos(phi)``)
are linearly dependent, and a ``shared`` design matrix is free to put
``+1633`` on one and ``-1517`` on the other.  The cancellation then holds
only as far as the 120 degree offsets hold -- and they are what a thermal
bond-angle fluctuation changes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA_DIR = os.path.join(REPO, "reports", "data")

__all__ = ["force_comparison", "main"]


def _forces_on(calc, numbers, geoms, mask) -> np.ndarray:
    """``(n_nodes, n_atoms, 3)`` forces in kcal/mol/A, ``nan`` where unusable."""
    from ase import Atoms

    from benchmarks.md_populations.engine import EV_TO_KCAL, OpenMMCalculator

    out = np.full(geoms.shape, np.nan)
    for i in range(geoms.shape[0]):
        if not mask[i]:
            continue
        at = Atoms(numbers=[int(z) for z in numbers],
                   positions=np.asarray(geoms[i], dtype=float))
        at.calc = calc
        if isinstance(calc, OpenMMCalculator):
            calc.atoms = at
        out[i] = np.asarray(at.get_forces(), dtype=float) * EV_TO_KCAL
    return out


def _instance_offsets(instances, table) -> Dict[str, Any]:
    """How close the torsions on one central bond are to 0 / +-120 degrees.

    This is where the near-degeneracy comes from, and it is geometry rather
    than numerics.  On a central bond, every torsion about it is the *same*
    dihedral shifted by the angle between the substituents, which in the
    ideal tetrahedral limit is a multiple of 120 degrees.  When that holds
    exactly, the ``shared`` design matrix's low-``n`` columns for the
    different quartet keys on the bond are linear combinations of each other
    -- e.g. two hydrogens at ``phi +- 120`` sum to ``-cos(phi)``, exactly
    anti-proportional to the one-instance ``+cos(phi)`` column.

    Reported per central bond: each instance's nominal offset from the first
    instance on that bond, and the spread of its actual offset about the
    nearest multiple of 120 degrees over every grid node.  A small spread is
    a near-degeneracy; the residual is what the huge coefficients multiply.
    """
    from parametrizani2.types import wrap_deg

    groups: Dict[tuple, List[int]] = {}
    for j, ins in enumerate(instances):
        q = ins.indices
        groups.setdefault(tuple(sorted((q[1], q[2]))), []).append(j)

    out: Dict[str, Any] = {}
    worst = 0.0
    for key, cols in sorted(groups.items()):
        j0 = cols[0]
        rows = []
        for j in cols:
            off = wrap_deg(table[:, j] - table[:, j0])
            nominal = 120.0 * np.round(off / 120.0)
            dev = wrap_deg(off - nominal)
            sd = float(np.nanstd(dev))
            worst = max(worst, sd)
            rows.append(
                {
                    "quartet": [int(i) for i in instances[j].indices],
                    "quartet_key": instances[j].quartet_key,
                    "nominal_offset_deg": float(np.nanmedian(nominal)),
                    "deviation_sd_deg": sd,
                    "deviation_max_abs_deg": float(np.nanmax(np.abs(dev))),
                }
            )
        out[f"bond_{key[0]}_{key[1]}"] = {
            "n_instances": len(cols), "instances": rows
        }
    out["__summary__"] = {
        "worst_deviation_sd_deg": worst,
        "note": (
            "the torsions on one central bond hold their ideal 0/+-120 degree "
            "offsets to this spread on the geometries the fit was trained "
            "on, which is why the shared design matrix is near-collinear "
            "while remaining formally full rank"
        ),
    }
    return out


def _torsion_only_forces(prmtop: str, numbers, geoms, mask) -> np.ndarray:
    """Forces from the ``PeriodicTorsionForce`` **alone**, kcal/mol/A.

    Attribution, not inference: the whole claim is that the exported torsion
    terms are what produce the huge gradient, so the torsion force group is
    evaluated on its own rather than argued about.
    """
    import openmm
    from openmm import Context, VerletIntegrator, unit
    from openmm.app import AmberPrmtopFile

    from benchmarks.md_populations.engine import EV_TO_KCAL

    system = AmberPrmtopFile(prmtop).createSystem(
        constraints=None, rigidWater=False, removeCMMotion=False
    )
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        force.setForceGroup(1 if isinstance(force, openmm.PeriodicTorsionForce) else 0)
    context = Context(
        system, VerletIntegrator(1.0 * unit.femtosecond),
        openmm.Platform.getPlatformByName("Reference"),
    )
    out = np.full(geoms.shape, np.nan)
    conv = (1.0 / 96.48533212331001) * 0.1 * EV_TO_KCAL
    for i in range(geoms.shape[0]):
        if not mask[i]:
            continue
        context.setPositions(np.asarray(geoms[i], dtype=float) * 0.1)
        state = context.getState(getForces=True, groups={1})
        out[i] = np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
            dtype=float,
        ) * conv
    return out


def _cancellation(parameter_sets, blocks) -> Dict[str, Any]:
    """Per-series ``sum|PK|`` against the energy range that series produces."""
    from parametrizani2.fitting import amber_correction

    out: Dict[str, Any] = {}
    total_abs = 0.0
    for key, ps in sorted(parameter_sets.items()):
        if key not in blocks:
            continue
        e = amber_correction({key: ps}, {key: blocks[key]})
        amp = float(np.nanmax(e) - np.nanmin(e))
        s = float(sum(abs(t.pk) for t in ps.terms))
        total_abs += s
        out[key] = {
            "sum_abs_pk": s,
            "n_instances": int(blocks[key].shape[1]),
            "energy_range_over_grid": amp,
            "cancellation_ratio": float(s / amp) if amp > 0 else float("inf"),
        }
    e_all = amber_correction(parameter_sets, blocks)
    amp_all = float(np.nanmax(e_all) - np.nanmin(e_all))
    out["__total__"] = {
        "sum_abs_pk": total_abs,
        "energy_range_over_grid": amp_all,
        "cancellation_ratio": float(total_abs / amp_all) if amp_all > 0 else float("inf"),
        "note": (
            "sum|PK| over every exported term, against the peak-to-peak range "
            "of the whole exported torsion correction on the grid.  The ratio "
            "is the amplification factor any geometric distortion gets."
        ),
    }
    return out


def force_comparison(name: str = "butanol") -> Dict[str, Any]:
    """Energy RMSE and force error of every MM leg against ANI-2x, same geometries."""
    from parametrizani2.fitting import amber_correction, rmse_relative
    from benchmarks.md_populations.engine import make_potential
    from benchmarks.md_populations.forcefield import (
        LEG_DESCRIPTIONS,
        build_force_fields,
        nominal_fit,
        reference_fit,
    )
    from benchmarks.validation.gtfit import (
        angle_blocks,
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
    )

    gt, sysinfo, shared_res, shared_rmse = reference_fit(name)
    _, _, nom_res, nom_rmse = nominal_fit(name)
    ffs = build_force_fields(name, check_grid=False)
    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    table = measure_instance_angles(gt, instances, side="mm")
    shared_blocks = angle_blocks_for(instances, table)
    nom_blocks = angle_blocks(gt, "nominal", "mm")

    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    mask = gt.mask()
    numbers = sysinfo.numbers

    ani_calc, _ = make_potential("ani2x")
    f_ani = _forces_on(ani_calc, numbers, geoms, mask)
    good = mask & np.all(np.isfinite(f_ani.reshape(f_ani.shape[0], -1)), axis=1)

    e_mm = np.asarray(gt.e_mm, dtype=float)
    e_ref = np.asarray(gt.e_ref, dtype=float)
    surfaces = {
        "gaff2": np.asarray(gt.e_gaff2, dtype=float),
        "fitted": e_mm + amber_correction(shared_res.parameter_sets, shared_blocks),
        "fitted_nominal": e_mm + amber_correction(nom_res.parameter_sets, nom_blocks),
    }

    out: Dict[str, Any] = {
        "molecule": name,
        "n_nodes": int(good.sum()),
        "what": (
            "energy RMSE and force error against ANI-2x, both evaluated at "
            "the SAME 576 stored relaxed geometries.  The fit saw the "
            "energies and never a gradient."
        ),
        "ani2x_force_rms_kcal_per_A": float(
            np.sqrt(np.mean(f_ani[good] ** 2))
        ),
        "ani2x_force_max_abs_kcal_per_A": float(np.max(np.abs(f_ani[good]))),
        "legs": {},
        "cancellation": {
            "fitted": _cancellation(shared_res.parameter_sets, shared_blocks),
            "fitted_nominal": _cancellation(nom_res.parameter_sets, nom_blocks),
        },
        "instance_offsets": _instance_offsets(instances, table),
        "condition_numbers": {
            "fitted": float(shared_res.condition_number),
            "fitted_nominal": float(nom_res.condition_number),
        },
    }
    for leg in ("gaff2", "fitted", "fitted_nominal"):
        calc, _ = make_potential(leg, prmtop=ffs[leg].prmtop)
        f = _forces_on(calc, numbers, geoms, mask)
        d = f[good] - f_ani[good]
        ft = _torsion_only_forces(ffs[leg].prmtop, numbers, geoms, mask)
        out["legs"][leg] = {
            "description": LEG_DESCRIPTIONS[leg],
            "energy_rmse_vs_ani_kcal": float(
                rmse_relative(e_ref[good], surfaces[leg][good])
            ),
            "force_rms_error_kcal_per_A": float(np.sqrt(np.mean(d ** 2))),
            "force_max_abs_error_kcal_per_A": float(np.max(np.abs(d))),
            "force_rms_kcal_per_A": float(np.sqrt(np.mean(f[good] ** 2))),
            "force_max_abs_kcal_per_A": float(np.max(np.abs(f[good]))),
            "torsion_only_force_rms_kcal_per_A": float(
                np.sqrt(np.mean(ft[good] ** 2))
            ),
            "torsion_only_force_max_abs_kcal_per_A": float(
                np.max(np.abs(ft[good]))
            ),
        }
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    res = force_comparison(args.molecule)
    out = args.out or os.path.join(
        DATA_DIR, f"md_populations_{args.molecule}_forces.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=str)
    print(f"wrote {out}\n")
    print(f"{res['n_nodes']} relaxed grid geometries; ANI-2x itself: "
          f"RMS |F| {res['ani2x_force_rms_kcal_per_A']:.2f}, "
          f"max |F| {res['ani2x_force_max_abs_kcal_per_A']:.2f} kcal/mol/A")
    print(f"{'leg':16s} {'E RMSE':>8s} {'F RMS err':>10s} {'F max err':>10s} "
          f"{'F max':>10s} {'tors RMS':>9s} {'tors max':>9s}")
    for leg, d in res["legs"].items():
        print(
            f"{leg:16s} {d['energy_rmse_vs_ani_kcal']:8.4f} "
            f"{d['force_rms_error_kcal_per_A']:10.2f} "
            f"{d['force_max_abs_error_kcal_per_A']:10.2f} "
            f"{d['force_max_abs_kcal_per_A']:10.2f} "
            f"{d['torsion_only_force_rms_kcal_per_A']:9.2f} "
            f"{d['torsion_only_force_max_abs_kcal_per_A']:9.2f}"
        )
    print("\ncancellation ratio (sum|PK| / range of the exported correction):")
    for leg, c in res["cancellation"].items():
        t = c["__total__"]
        print(
            f"  {leg:16s} {t['sum_abs_pk']:10.2f} / {t['energy_range_over_grid']:7.3f}"
            f" = {t['cancellation_ratio']:8.1f}x   cond "
            f"{res['condition_numbers'][leg]:.3g}"
        )
    print(
        "\nthe torsions on one central bond hold their ideal 0/+-120 deg "
        f"offsets to {res['instance_offsets']['__summary__']['worst_deviation_sd_deg']:.2f}"
        " deg sd (worst instance) on the fitted geometries"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
