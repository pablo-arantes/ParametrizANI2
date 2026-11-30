#!/usr/bin/env python
"""How fragile is the exported reference fit?  Two cheap, decisive probes.

    python benchmarks/md_populations/stability.py --molecule butanol

**1. Minimization.**  Before asking whether a force field can do dynamics,
ask whether the geometry it was fitted at is near one of its minima at all.
Each leg is L-BFGS-minimised from a stored relaxed grid geometry, and the
result is reported as the energy drop, the final maximum force, and -- the
part that matters -- whether the molecule is still 1-butanol afterwards
(every bond within 25% of its starting length).

**2. The temperature at which integration fails.**  The same Langevin
protocol as the production run, at a ladder of targets from 1 K to 300 K,
judged against one **absolute** kinetic-temperature cap so the criterion does
not tighten as the target falls.  The question it settles is whether the
failure is *thermal* -- a cancellation undone by thermal distortion, with a
temperature below which the force field would be usable -- or
unconditional.

Both probes are MM-only and take seconds, so they are cheap enough to rerun.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA_DIR = os.path.join(REPO, "reports", "data")

__all__ = [
    "bonds_of",
    "minimization_probe",
    "ladder_settings",
    "temperature_ladder",
    "sustained_replica",
    "main",
]


def bonds_of(sysinfo) -> List[tuple]:
    """The molecule's covalent bonds, read from its own mol2.

    Used as the "is it still the same molecule" test, so it has to come from
    the topology rather than be hard-coded for one molecule.
    """
    from parametrizani2.topology import read_mol2

    return [tuple(int(i) for i in b) for b in read_mol2(sysinfo.mol2).bonds]


def _atoms(numbers, positions, calc):
    from ase import Atoms

    from benchmarks.md_populations.engine import OpenMMCalculator

    at = Atoms(numbers=[int(z) for z in numbers],
               positions=np.asarray(positions, dtype=float))
    at.calc = calc
    if isinstance(calc, OpenMMCalculator):
        calc.atoms = at
    return at


def _bond_lengths(pos, bonds) -> np.ndarray:
    pos = np.asarray(pos, dtype=float)
    return np.array([np.linalg.norm(pos[i] - pos[j]) for i, j in bonds])


def minimization_probe(
    legs: Sequence[str], ffs, numbers, positions, bonds, fmax: float = 0.05,
    steps: int = 500,
) -> Dict[str, Any]:
    from ase.optimize import LBFGS

    from benchmarks.md_populations.engine import EV_TO_KCAL, make_potential

    start_bonds = _bond_lengths(positions, bonds)
    out: Dict[str, Any] = {
        "what": (
            "L-BFGS from a stored relaxed grid geometry; fmax in eV/A. "
            "'intact' means every bond stayed within 25% of its starting "
            "length, i.e. the result is still the same molecule."
        ),
        "n_bonds": len(bonds),
        "fmax_eV_per_A": float(fmax),
        "max_steps": int(steps),
        "legs": {},
    }
    for leg in legs:
        calc, _ = make_potential(
            leg, prmtop=ffs[leg].prmtop if leg in ffs else None
        )
        at = _atoms(numbers, positions, calc)
        e0 = float(at.get_potential_energy()) * EV_TO_KCAL
        opt = LBFGS(at, logfile=None)
        try:
            converged = bool(opt.run(fmax=fmax, steps=steps))
            err = ""
        except Exception as exc:  # noqa: BLE001
            converged, err = False, f"{type(exc).__name__}: {exc}"
        pos = at.get_positions()
        finite = bool(np.all(np.isfinite(pos)))
        lengths = (
            _bond_lengths(pos, bonds) if finite else np.full(len(bonds), np.nan)
        )
        ratio = lengths / start_bonds
        e1 = (
            float(at.get_potential_energy()) * EV_TO_KCAL
            if finite else float("nan")
        )
        maxf = (
            float(np.abs(at.get_forces()).max()) * EV_TO_KCAL
            if finite else float("nan")
        )
        out["legs"][leg] = {
            "converged": converged,
            "error": err,
            "n_steps": int(opt.get_number_of_steps()),
            "energy_drop_kcal": float(e0 - e1) if finite else float("nan"),
            "final_max_force_kcal_per_A": maxf,
            "max_bond_ratio": float(np.nanmax(ratio)) if finite else float("nan"),
            "intact": bool(finite and np.all(np.abs(ratio - 1.0) <= 0.25)),
        }
    return out


#: the absolute kinetic-temperature cap used to judge the ladder.  It must be
#: absolute, not a multiple of the target: the production run's "20x the
#: target" criterion is 20 K at a 1 K target, which any force field with a
#: non-zero gradient at the starting geometry would trip, so a relative
#: criterion would say "fails at 1 K" about a perfectly usable potential.
LADDER_CAP_K = 6000.0


#: The equilibration every published item 9 / 9b / 9c number was measured at.
#: **The independent audit's blocking finding 18 is that it is too short**, and
#: that every "runs N% too hot" verdict in this project is an artefact of it:
#: the stored grid-node geometry is not a stationary point of the *exported*
#: potential (section 7 item 9: re-minimising moves the driven angles 1-7 deg),
#: so each fitted leg releases a start-geometry transient that 0.5 ps does not
#: dissipate.  Measured by the auditor at a 1 K target, mean kinetic
#: temperature per 5 ps window: the 30 deg ridged acetanilide export reads
#: 91.33 K in 0-5 ps and 1.63, 0.94, 1.11 thereafter -- and 0.87 K from the
#: start if the geometry is minimised first.  Kept as a named constant so that
#: the old number is reproducible and the comparison is a one-line change.
PUBLISHED_EQUILIBRATION_PS = 0.5

#: What the audit shows is actually needed, on the same force fields, the same
#: geometries and the same seeds: at 5 ps the acetanilide 30 deg ridged leg is
#: +4.9 K against GAFF2 (paired t = +0.94) where at 0.5 ps it was +38.1 K
#: (t = +7.02).  10 ps changes little further (+2.7 K, t = +0.35), so 5 ps is
#: the cheapest adequate value rather than the largest tried.
DEFAULT_EQUILIBRATION_PS = 5.0


#: What a **cold** target needs, measured.  The start-geometry transient is a
#: fixed amount of *energy*, so the colder the target the more of it the
#: thermostat has to remove and the longer that takes.  At a 1 K target on
#: acetanilide 30 deg, mean kinetic temperature against a +-15% band of
#: +-0.15 K (12 replicas, `reports/data/item9e_md_acetanilide30_1K.json`):
#:
#: ========= ========== ============== ==============
#: eq        GAFF2      raw export     ridged export
#: ========= ========== ============== ==============
#: 0.5 ps    0.94 K     48.03 K        29.19 K
#: 2 ps      0.95 K     11.52 K        7.25 K
#: **5 ps**  0.99 K     **1.51 K**     **1.31 K**
#: 10 ps     1.00 K     1.00 K         0.98 K
#: ========= ========== ============== ==============
#:
#: Every fitted leg is **12/12 replicas out of band at 5 ps** and 0/12 at
#: 10 ps, while GAFF2 -- which starts near its own minimum -- is inside at
#: every length.  So :data:`DEFAULT_EQUILIBRATION_PS` is validated at 300 K
#: and is **not** enough below ~100 K.  Audit M 5.6 is right that
#: "thermostat-faithful" was only ever evaluated at 300 K, which is the least
#: sensitive place to look.
COLD_EQUILIBRATION_PS = 10.0

#: Below this target, use :data:`COLD_EQUILIBRATION_PS`.
COLD_TARGET_K = 100.0


def recommended_equilibration_ps(temperature_K: float) -> float:
    """The equilibration a target needs, from the measurement above.

    5 ps at 100 K and above, 10 ps below.  Making it a function of the target
    rather than one constant keeps a 300 K run cheap while not inviting the
    1 K verdict that audit M 5.6 found -- where the published 0.5 ps protocol
    reads 48 K at a 1 K target and even 5 ps reads 1.5 K.
    """
    return (
        DEFAULT_EQUILIBRATION_PS
        if float(temperature_K) >= COLD_TARGET_K
        else COLD_EQUILIBRATION_PS
    )


def ladder_settings(
    temperature_K: float,
    production_ps: float,
    equilibration_ps: Optional[float] = None,
):
    """The one place the ladder's MD protocol is defined.

    Factored out of :func:`temperature_ladder` (behaviour unchanged) so that a
    *sustained* run can be made from bit-identical settings instead of a
    re-typed copy of them.  The seed is :class:`MDSettings`' default and the
    replica index is 0 in both, so a sustained run at a target the ladder also
    visited reproduces the ladder's first ``production_ps`` exactly.

    ``equilibration_ps`` **now defaults to 5.0, not to the 0.5 every published
    item 9 number was measured at** (:data:`PUBLISHED_EQUILIBRATION_PS`).  The
    audit showed 0.5 ps leaves a start-geometry transient that is read as
    "this force field runs too hot": lengthening it alone, on the same force
    fields and seeds, removes the effect.  Pass
    ``equilibration_ps=PUBLISHED_EQUILIBRATION_PS`` to reproduce a published
    number.
    """
    from benchmarks.md_populations import engine

    if equilibration_ps is None:
        equilibration_ps = recommended_equilibration_ps(temperature_K)
    return engine.MDSettings(
        temperature_K=float(temperature_K),
        production_ps=float(production_ps),
        equilibration_ps=float(equilibration_ps),
        sample_interval_fs=20.0,
        abort_temperature_factor=LADDER_CAP_K / float(temperature_K),
    )


def temperature_ladder(
    legs: Sequence[str], ffs, sysinfo, positions,
    temperatures: Sequence[float] = (1.0, 10.0, 30.0, 100.0, 200.0, 300.0),
    production_ps: float = 2.0,
    equilibration_ps: Optional[float] = None,
) -> Dict[str, Any]:
    from benchmarks.md_populations import engine

    out: Dict[str, Any] = {
        "what": (
            "the production Langevin protocol (dt = 1 fs, gamma = 1 ps^-1, "
            f"fixcm=False) at a ladder of targets; failure is the SAME "
            f"absolute cap at every target, {LADDER_CAP_K:.0f} K, so the "
            "criterion does not get stricter as the target falls"
        ),
        "cap_K": LADDER_CAP_K,
        "production_ps": float(production_ps),
        "equilibration_ps": (
            None if equilibration_ps is None else float(equilibration_ps)
        ),
        "legs": {},
    }
    for leg in legs:
        calc, _ = engine.make_potential(
            leg, prmtop=ffs[leg].prmtop if leg in ffs else None
        )
        rows = []
        for T in temperatures:
            st = ladder_settings(T, production_ps, equilibration_ps)
            traj = engine.run_replica(
                calc, sysinfo.numbers, positions, sysinfo.dihedrals, st,
                potential=leg, replica=0,
            )
            rows.append(
                {
                    "temperature_K": float(T),
                    "ok": bool(traj.ok),
                    "reason": traj.reason,
                    "n_frames": int(traj.angles.shape[0]),
                    "mean_temperature_K": traj.diagnostics["mean_temperature_K"],
                    "max_temperature_K": (
                        float(np.max(traj.temperature))
                        if traj.temperature.size else float("nan")
                    ),
                }
            )
        ok_T = [r["temperature_K"] for r in rows if r["ok"]]
        out["legs"][leg] = {
            "ladder": rows,
            "highest_ok_K": max(ok_T) if ok_T else None,
            "lowest_failed_K": min(
                (r["temperature_K"] for r in rows if not r["ok"]), default=None
            ),
        }
    return out


def sustained_replica(
    leg: str, ffs, sysinfo, positions, *,
    temperature_K: float = 300.0, production_ps: float = 10.0,
    replica: int = 0, equilibration_ps: Optional[float] = None,
) -> Dict[str, Any]:
    """One long Langevin replica, reported like a ladder row plus the angles.

    Same settings as :func:`temperature_ladder` (through
    :func:`ladder_settings`), same seed, same replica index, so the mean and
    maximum kinetic temperature are directly comparable with a ladder row --
    this is how the 1-butanol sustained numbers were produced.  The driven
    torsion trace comes back as well, because the only extra question a long
    run answers is whether the torsions moved at all.

    ``replica`` selects the RNG stream (``seed + 1000 * replica``, see
    ``engine.run_replica``) and defaults to ``0``, which is the replica index
    every published sustained number was measured at.  It is exposed so that
    "is this mean temperature a property of the force field or of one
    trajectory?" can be answered by measurement (item 9c) instead of assumed.
    """
    from benchmarks.md_populations import engine

    calc, _ = engine.make_potential(
        leg, prmtop=ffs[leg].prmtop if leg in ffs else None
    )
    st = ladder_settings(temperature_K, production_ps, equilibration_ps)
    traj = engine.run_replica(
        calc, sysinfo.numbers, positions, sysinfo.dihedrals, st,
        potential=leg, replica=int(replica),
    )
    from benchmarks.md_populations.analyze import count_transitions

    labels = [str(x) for x in sysinfo.labels]
    angles = np.asarray(traj.angles, dtype=float)
    return {
        "leg": leg,
        "temperature_K": float(temperature_K),
        "production_ps": float(production_ps),
        "replica": int(replica),
        "equilibration_ps": float(st.equilibration_ps),
        "settings": st.as_dict(),
        "ok": bool(traj.ok),
        "reason": traj.reason,
        "n_frames": int(angles.shape[0]),
        "mean_temperature_K": traj.diagnostics["mean_temperature_K"],
        "max_temperature_K": (
            float(np.max(traj.temperature)) if traj.temperature.size
            else float("nan")
        ),
        "mean_potential_energy_kcal": (
            float(np.mean(traj.potential_energy))
            if traj.potential_energy.size else float("nan")
        ),
        "torsions": {
            labels[k] if k < len(labels) else f"phi{k}": {
                "min_deg": float(np.min(angles[:, k])),
                "max_deg": float(np.max(angles[:, k])),
                "std_deg": float(np.std(angles[:, k])),
                **count_transitions(angles[:, k]),
            }
            for k in range(angles.shape[1] if angles.ndim == 2 else 0)
        },
        "transitions_note": (
            "count_transitions uses the three-fold anti/gauche C-C well "
            "template of analyze.py, so for a two-fold amide torsion the "
            "counts are a 'did it leave its basin' indicator rather than a "
            "well population. Stability, not populations, is what this probe "
            "is for."
        ),
    }


def main(argv: Optional[List[str]] = None) -> int:
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.md_populations import engine
    from benchmarks.md_populations.forcefield import build_force_fields
    from benchmarks.validation.systems import cached_only

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    legs = ("gaff2", "fitted", "fitted_nominal")
    sysinfo = cached_only(args.molecule)
    ffs = build_force_fields(args.molecule, check_grid=False)
    gt = load_ground_truth(args.molecule, zeroing="type", with_geometries=True)
    pos = np.asarray(gt.geometries["geom_mm"][0], dtype=float)

    res: Dict[str, Any] = {
        "molecule": args.molecule,
        "start": "stored relaxed geometry of grid node 0",
        "minimization": minimization_probe(
            legs, ffs, sysinfo.numbers, pos, bonds_of(sysinfo)
        ),
        "temperature_ladder": temperature_ladder(
            legs, ffs, sysinfo,
            engine.rotamer_start(
                sysinfo, (180.0,) * len(sysinfo.dihedrals), seed=1700,
                rotamer_presets=(180.0,) * 3,
            )[0],
        ),
    }
    out = args.out or os.path.join(
        DATA_DIR, f"md_populations_{args.molecule}_stability.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=str)
    print(f"wrote {out}\n")

    print("minimization from a stored relaxed grid geometry:")
    print(f"  {'leg':16s} {'conv':>5s} {'steps':>6s} {'dE':>10s} {'maxF':>9s} "
          f"{'maxbond':>8s}  intact")
    for leg, d in res["minimization"]["legs"].items():
        print(
            f"  {leg:16s} {str(d['converged']):>5s} {d['n_steps']:6d} "
            f"{d['energy_drop_kcal']:10.2f} {d['final_max_force_kcal_per_A']:9.3f} "
            f"{d['max_bond_ratio']:8.2f}  {d['intact']}"
        )
    print(f"\nLangevin temperature ladder "
          f"(ok = kinetic temperature stayed under {LADDER_CAP_K:.0f} K):")
    for leg, d in res["temperature_ladder"]["legs"].items():
        marks = "  ".join(
            f"{r['temperature_K']:.0f}K:{'ok' if r['ok'] else 'FAIL'}"
            f"(maxT {r['max_temperature_K']:.3g})"
            for r in d["ladder"]
        )
        print(f"  {leg:16s} {marks}")
        print(f"      highest ok {d['highest_ok_K']}, lowest failed {d['lowest_failed_K']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
