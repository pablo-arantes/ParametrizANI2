#!/usr/bin/env python
"""Item 9b: the 1-butanol MD stability confirmation, extended to three molecules.

    python benchmarks/md_populations/md_extension.py --molecule ccssco
    python benchmarks/md_populations/md_extension.py --molecule acetanilide
    python benchmarks/md_populations/md_extension.py --molecule glycol

What item 9 established, and what it did not
--------------------------------------------

Item 9 showed that the **unregularised** ``shared`` export of 1-butanol cannot
be integrated at all -- 3.9e12 K at a *1 K* target -- and the follow-up showed
that the production ``ridge_auto`` export of the same molecule is stable and in
fact marginally better behaved than GAFF2.  Both results are **one molecule at
d = 2**.  Nothing was tested in MD at d = 3, and nothing on a molecule the
project had not been developed against.

This script runs exactly that protocol, through exactly that harness, on:

``ccssco`` (CH3CH2SSCH2OH, d = 3)
    in ``generate.GRIDS``, so it needs no plumbing.  The interesting case: its
    unregularised ``shared`` fit has a cancellation ratio of only 18.2 against
    1,043 for butanol, so the raw d = 3 fit may be integrable already.  If it
    is, that bounds *when* the pathology bites rather than merely repeating
    that it does.

``acetanilide`` (d = 2) and ``glycol`` (d = 3)
    the pre-audit item 7 molecules, deliberately **not** in
    ``loader.available()``.  Reached through
    ``forcefield.md_grid`` / ``forcefield.md_system``, which dispatch to
    ``load_ground_truth(root=UNSEEN_DIR)`` and
    ``benchmarks.unseen.export_grid.unseen_system``.

The protocol, mirroring 1-butanol so the numbers are comparable
---------------------------------------------------------------

1. ``build_force_fields(legs=["gaff2", "fitted", "fitted_ridge"])`` -- real
   topologies, through ``update_frcmod`` + ``generate_amber``, with the frcmod
   round trip verified and the whole-grid export check on.
2. :func:`node_forces` -- the force the exported potential exerts **at the
   stored relaxed grid geometry it was fitted at**.  Cheap, and the quantity
   the alias audit below predicts.
3. ``stability.minimization_probe`` from that same geometry: is the fitted
   point near a minimum, and is the molecule intact afterwards.
4. ``stability.temperature_ladder`` at (1, 100, 300) K, 0.5 ps, judged against
   one absolute 6000 K cap so the criterion does not tighten as the target
   falls.
5. ``stability.sustained_replica`` -- 10 ps at 300 K, dt = 1 fs -- for every
   leg that survived the ladder.
6. :func:`alias_audit` -- ``PK |sin(PHASE)|`` of every exported ``n = 6`` term,
   read back out of the committed frcmod.  At a 30 deg step
   ``cos(6 phi - PHASE) = (-1)^k cos(PHASE)`` on every node, so that half of
   each ``n = 6`` term is fitted to nothing and scored on nothing (item 7).
   The *derivative* is the other way round: ``d/dphi`` of the same term at a
   node is ``+- 6 PK sin(PHASE) / IDIVF``, i.e. **entirely** the unscored
   half.  So the alias is specifically a dynamics hazard, and this is the
   number that says how big.

Caveats this script records in its own output, because the report must carry
them: the d = 3 reference noise floor is about 0.12 kcal/mol (ccssco mirror
violation 0.1248 RMS), and acetanilide's grid fails the mirror guard at 0.4805
RMS from 2 of its 144 nodes, so absolute claims below those thresholds are not
supportable on those molecules even though paired comparisons are.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA_DIR = os.path.join(REPO, "reports", "data")

#: the legs item 9b compares.  ``fitted_nominal`` is deliberately absent: the
#: shared-versus-nominal question was settled before this item (ship ``shared``
#: with an auto ridge), so the live question is only whether that shipped
#: force field integrates.
LEGS = ("gaff2", "fitted", "fitted_ridge")

#: the ladder, as 1-butanol's was run
LADDER_K = (1.0, 100.0, 300.0)
LADDER_PS = 0.5

#: the sustained run, as 1-butanol's was run
SUSTAINED_K = 300.0
SUSTAINED_PS = 10.0

#: Resolution limits that bound what a difference on these molecules can mean.
#: Both are measured elsewhere in the project and are quoted, not re-derived.
#: **Corrected for audit finding 2.**  These were quoted on ``e_ref``, but the
#: quantity the fit minimises is ``delta = e_ref - e_mm``, and ``e_mm`` is a
#: *separate* restrained GAFF2 minimisation that makes its own branch choice
#: (``driver.PointComputer`` hands it ``positions``, not ``geom_ref``, and the
#: start was selected for lowest ``e_ref``).  Where ``e_mm`` is mirror-clean
#: the two agree; on ccssco it was not, and the floor was **4.4x** what was
#: quoted.  Measured per surface by
#: ``benchmarks/validation/mirror_by_surface.py`` into
#: ``reports/data/mirror_by_surface.json``:
#:
#: =============== ================ =============== ==================
#: molecule        e_ref            e_mm            delta
#: =============== ================ =============== ==================
#: butane          0.0000           0.0006          0.0006
#: butanol         0.0001 [0.0076]  0.0011          0.0011 [0.0075]
#: **ccssco**      0.0006 [0.1249]  0.0021 (0.5436) 0.0021 [0.1249] (0.5442)
#: acetanilide     0.0006 [0.4873]  0.0006          0.0008 [0.4872]
#: acetanilide24   0.0006 [1.0071]  0.0006          0.0009 [1.0071]
#: acetanilide24s8 0.0006 [0.4015]  0.0007 (0.0055) 0.0009 [0.4015] (0.4016)
#: **glycol**      0.0001           0.0002          **0.0002**
#: =============== ================ =============== ==================
#:
#: Parenthesised: before the branch-consistency fix of 2026-12-09
#: (``benchmarks/ground_truth/branch_consistent_emm.py``,
#: ``reports/changes/branch_consistent_emm.md``), which made every grid's
#: ``e_mm`` the lowest restrained MM minimum at its node.  That removed
#: ccssco's ``e_mm`` violation outright (0.5436 -> 0.0021), so its ``delta``
#: floor became the ``e_ref`` one, 0.1249: the 4.4x was the MM side's defect,
#: not the reference's.  (The butane and butanol rows moved earlier, at the
#: A-P1 sidecar change, by <= 4e-4; the table was last written before it.)
#:
#: In brackets: before the fourth floor change of 2026-12-10
#: (``benchmarks/ground_truth/branch_consistent_eref.py``,
#: ``reports/changes/branch_consistent_eref.md``), which made every grid's
#: ``e_ref`` the lowest constrained ANI-2x minimum at its node, from its own,
#: its MM and its neighbours' geometries.  Every row is now below 0.003, so
#: every ``do_not_resolve_below_kcal`` is the 0.05 minimum.  The bracketed
#: values are in ``reports/data/mirror_by_surface_pre_eref_fix.json``.  The
#: change also showed how little the mirror test sees: of acetanilide's 42
#: replaced nodes, 38 had a mirror partner wrong by the same amount, including
#: the largest error (5.49 kcal/mol at (+-120, +-120)).
#:
#: Two of these entries were wrong, in opposite directions: ccssco's was 4.4x
#: too small, and glycol's had ccssco's number assigned to it by analogy when
#: glycol is in fact the cleanest grid in the project.
#:
#: A caveat that applies to every row: the mirror test is a **detector**, so a
#: small violation bounds one class of reference error (an inconsistent branch
#: choice between mirror-image targets) and says nothing about error that is
#: itself mirror-symmetric.  ``do_not_resolve_below_kcal`` is therefore not
#: allowed below 0.05 however clean the mirror test is.
NOISE_FLOORS: Dict[str, Dict[str, Any]] = {
    "ccssco": {
        "reference_noise_kcal": 0.0021,
        "source": "mirror-symmetry violation of the FITTED quantity "
                  "delta = e_ref - e_mm on the shipped d=3 grid (0.0021 RMS, "
                  "max 0.032, 0 of 5824 mirror pairs above 0.05), measured "
                  "after the fourth floor change of 2026-12-10 made e_ref "
                  "the lowest constrained ANI-2x minimum at every node (860 "
                  "of 5832 replaced, by up to 4.056). Before it, e_ref's own "
                  "violation made delta 0.1249 (max 4.054, 90 pairs above "
                  "0.05); before the MM-side branch-consistency fix of "
                  "2026-12-09, e_mm's separate branch choice made delta "
                  "0.5442 (max 4.776, 276 above 0.05). The floor is the 0.05 "
                  "minimum: 806 of the 860 replaced nodes had a mirror "
                  "partner wrong by the same amount, so the mirror test "
                  "cannot certify the rest",
        "do_not_resolve_below_kcal": 0.05,
    },
    "glycol": {
        "reference_noise_kcal": 0.0002,
        "source": "measured on glycol itself, not inherited from ccssco: all "
                  "three surfaces are mirror-clean (e_ref 0.0001, e_mm "
                  "0.0002, delta 0.0002), and the fourth floor change "
                  "replaced none of its nodes. This entry previously carried "
                  "ccssco's 0.1248 by analogy, which penalised glycol by "
                  "600x. The floor below is kept at 0.05 regardless: the "
                  "mirror test cannot see reference error that is itself "
                  "mirror-symmetric",
        "do_not_resolve_below_kcal": 0.05,
    },
    "acetanilide": {
        "reference_noise_kcal": 0.0008,
        "source": "mirror-symmetry violation of delta on the 30 deg grid "
                  "(0.0008 RMS, max 0.003) after the fourth floor change "
                  "replaced 42 of its 144 reference nodes (by up to 5.490). "
                  "Before it the grid FAILED the mirror guard at 0.4805 RMS "
                  "on e_ref (limit 0.178, max 3.121), visibly from only 2 "
                  "nodes: 38 of the 42 had a mirror partner wrong by the same "
                  "amount. The floor is the 0.05 minimum",
        "do_not_resolve_below_kcal": 0.05,
    },
    # item 9c: the same molecule at the coarsest ALIAS-FREE step.  Before the
    # fourth floor change its branch defect looked **worse** than the 30 deg
    # grid's: 1.0049 kcal/mol mirror RMS from 5 of 225 nodes against 0.4805
    # from 2 of 144, worst excess 9.756 against 3.121 kcal/mol.
    # item 9c follow-up: the same alias-free grid at n_starts = 8.  5 visible
    # defects became 2 and the mirror RMS fell 1.0049 -> 0.4006.  The fourth
    # change showed that 8 starts bought mirror symmetry, not correctness: 71
    # of 225 nodes were off the lowest branch at 4 starts, 69 at 8.  After it
    # the two 24 deg grids agree to 0.0003 kcal/mol RMS.
    "acetanilide24s8": {
        "reference_noise_kcal": 0.0009,
        "source": "mirror-symmetry violation of delta on the 8-start 24 deg "
                  "grid (0.0009 RMS, max 0.005) after the fourth floor "
                  "change replaced 69 of its 225 reference nodes (by up to "
                  "4.128). Before it: 0.4006 RMS on e_ref (limit 0.178, max "
                  "4.126), visibly from 2 nodes. The floor is the 0.05 "
                  "minimum",
        "do_not_resolve_below_kcal": 0.05,
    },
    "acetanilide24": {
        "reference_noise_kcal": 0.0009,
        "source": "mirror-symmetry violation of delta on the 4-start 24 deg "
                  "grid (0.0009 RMS, max 0.006) after the fourth floor "
                  "change replaced 71 of its 225 reference nodes (by up to "
                  "9.755). Before it the grid FAILED the mirror guard at "
                  "1.0049 RMS on e_ref (limit 0.178, max 9.756), visibly "
                  "from 5 nodes. The floor is the 0.05 minimum",
        "do_not_resolve_below_kcal": 0.05,
    },
}

__all__ = [
    "node_forces",
    "alias_audit",
    "amplitude_content",
    "sustained_spread",
    "equilibration_sweep",
    "run_molecule",
    "main",
    "LEGS",
    "LADDER_K",
    "LADDER_PS",
    "SUSTAINED_K",
    "SUSTAINED_PS",
]


# ==========================================================================
# the force at the node the fit was made at
# ==========================================================================


def node_forces(
    legs: Sequence[str], ffs, numbers, positions
) -> Dict[str, Any]:
    """``max|F|`` and ``rms|F|`` at the stored relaxed grid geometry, per leg.

    One force evaluation per leg.  It is the cheapest statement of "how rough
    is this potential where it was fitted", and unlike the minimization probe
    it is not confounded by how far L-BFGS wandered.
    """
    from benchmarks.md_populations.engine import EV_TO_KCAL, make_potential
    from benchmarks.md_populations.stability import _atoms

    out: Dict[str, Any] = {
        "what": (
            "forces of the exported potential at the SAME stored relaxed grid "
            "geometry the fit was scored at, kcal/mol/A. A fit that reproduces "
            "the energies but not the gradients shows up here and nowhere in "
            "the RMSE."
        ),
        "legs": {},
    }
    for leg in legs:
        calc, _ = make_potential(
            leg, prmtop=ffs[leg].prmtop if leg in ffs else None
        )
        at = _atoms(numbers, positions, calc)
        f = np.asarray(at.get_forces(), dtype=float) * EV_TO_KCAL
        out["legs"][leg] = {
            "max_abs_force_kcal_per_A": float(np.abs(f).max()),
            "rms_force_kcal_per_A": float(np.sqrt(np.mean(f ** 2))),
            "energy_kcal": float(at.get_potential_energy()) * EV_TO_KCAL,
        }
    return out


# ==========================================================================
# the aliased n = 6 content, read out of the shipped frcmod
# ==========================================================================


def alias_audit(frcmod: str, step_deg: float = 30.0) -> Dict[str, Any]:
    """``PK |sin(PHASE)|`` per exported ``n = 6`` term, and the node torque.

    Read from the committed frcmod rather than from an in-memory fit, so this
    is a property of the file the package ships.

    With ``E = PK (1 + cos(n phi - PHASE)) / IDIVF`` and a 30 deg step:

    * ``n = 6`` at ``phi = k * 30``:  ``cos(6 phi - PHASE) = (-1)^k cos(PHASE)``
      -- the grid sees the ``cos(PHASE)`` half only, so ``PK |sin(PHASE)|`` is
      neither fitted nor scored;
    * ``dE/dphi = PK (n/IDIVF) sin(n phi - PHASE)``, and at the same node
      ``sin(6 phi - PHASE) = -(-1)^k sin(PHASE)``, so the node *gradient* is
      ``-+ 6 PK sin(PHASE) / IDIVF`` -- **all** of it the unscored half.

    ``node_torque_kcal_per_rad`` is that sum.  It is the number that makes the
    alias a dynamics problem specifically.
    """
    from parametrizani2.topology import read_frcmod

    # every periodicity the step aliases, not just the first: n * step must be
    # a multiple of 180 deg for cos(n phi - PHASE) to collapse onto cos(PHASE)
    # at every node.  30 deg aliases 6, 12, ...; 20 deg aliases 9, 18, ...
    step = float(step_deg)
    aliased = sorted(n for n in range(1, 25) if abs((n * step) % 180.0) < 1e-9)
    sets = read_frcmod(frcmod)
    rows: List[Dict[str, Any]] = []
    for key, ps in sorted(sets.items()):
        for term in ps.terms:
            if int(term.periodicity) not in aliased:
                continue
            pk = float(term.pk) / max(1, int(term.idivf))
            phase = float(term.phase)
            rows.append(
                {
                    "quartet_key": key,
                    "periodicity": int(term.periodicity),
                    "pk_over_idivf": pk,
                    "phase_deg": phase,
                    "on_node_amplitude": abs(pk * np.cos(np.radians(phase))),
                    "unconstrained_amplitude": abs(pk * np.sin(np.radians(phase))),
                    "node_torque_kcal_per_rad": (
                        int(term.periodicity) * abs(pk * np.sin(np.radians(phase)))
                    ),
                }
            )
    total = float(sum(r["unconstrained_amplitude"] for r in rows))
    return {
        "frcmod": os.path.relpath(frcmod, REPO),
        "aliased_periodicities": aliased,
        "aliased_periodicities_present": sorted({r["periodicity"] for r in rows}),
        "grid_step_deg": step,
        "n_terms": len(rows),
        "terms": rows,
        "total_unconstrained_amplitude_kcal": total,
        "node_torque_kcal_per_rad": float(
            sum(r["node_torque_kcal_per_rad"] for r in rows)
        ),
        "note": (
            "unconstrained_amplitude = PK|sin(PHASE)|/IDIVF, the half of each "
            f"aliased term (n in {aliased}) that is identically zero at every "
            f"node of a {step:.0f} deg grid. node_torque is n times it: at a "
            "node the term's entire contribution to dE/dphi comes from "
            "exactly that unscored half, so the alias costs nothing in the "
            "reported RMSE and everything in the forces MD integrates. "
            "No aliased term in the basis means the step costs nothing here."
        ),
    }


def amplitude_content(
    frcmod: str, periodicities: Sequence[int] = (6,)
) -> Dict[str, Any]:
    """Every exported term at the given periodicities, aliased or not.

    :func:`alias_audit` reports only what the grid *step* aliases, which is
    the right question for "what can this grid not see".  It is the wrong
    question for "what did changing the step do to the model": at 24 deg no
    periodicity of the ``gaff`` basis is aliased, so ``alias_audit`` returns
    an empty list and the ``n = 6`` amplitudes -- the ones that were 10-16
    kcal/mol apiece on the 30 deg export -- would go unreported.

    Added for item 9c, and additive: nothing reads it unless it asks.
    """
    from parametrizani2.topology import read_frcmod

    want = {int(n) for n in periodicities}
    rows: List[Dict[str, Any]] = []
    for key, ps in sorted(read_frcmod(frcmod).items()):
        for term in ps.terms:
            n = int(term.periodicity)
            if n not in want:
                continue
            pk = float(term.pk) / max(1, int(term.idivf))
            phase = float(term.phase)
            rows.append(
                {
                    "quartet_key": key,
                    "periodicity": n,
                    "pk_over_idivf": pk,
                    "phase_deg": phase,
                    "sin_amplitude": abs(pk * np.sin(np.radians(phase))),
                    "torque_amplitude_kcal_per_rad": n * pk,
                }
            )
    return {
        "frcmod": os.path.relpath(frcmod, REPO),
        "periodicities": sorted(want),
        "n_terms": len(rows),
        "terms": rows,
        "sum_abs_pk": float(sum(r["pk_over_idivf"] for r in rows)),
        "max_abs_pk": float(max((r["pk_over_idivf"] for r in rows), default=0.0)),
        "sum_sin_amplitude": float(sum(r["sin_amplitude"] for r in rows)),
        "note": "PK/IDIVF and PHASE of every exported term at these "
                "periodicities, whatever the grid step. torque_amplitude is "
                "n*PK/IDIVF, the largest |dE/dphi| the term can exert.",
    }


# ==========================================================================
# is the aliased content what the dynamics is feeling?  a causal test
# ==========================================================================


def snap_aliased_phases(parameter_sets, step_deg: float):
    """Move every aliased term's phase onto the axis the grid can see.

    ``PK (1 + cos(n phi - PHASE))`` is replaced by
    ``PK|cos(PHASE)| (1 + cos(n phi - PHASE'))`` with ``PHASE'`` 0 or 180, so
    that ``PK cos(PHASE)`` -- the *only* part of the term any node of the grid
    ever saw -- is preserved **exactly** while ``PK sin(PHASE)`` is set to
    zero.  The term's additive constant changes, which is not physics (DESIGN
    3.3, relative energies only).

    This is a **diagnostic**, not a proposed fix: it exists to answer whether
    the unscored half of the aliased terms is what the dynamics is feeling.
    The right fix for the alias is a step that does not alias the basis
    (item 7 recommends 24 deg), not a post-hoc edit of the exported file.
    """
    from copy import deepcopy

    from parametrizani2.topology import phase_in_range

    step = float(step_deg)
    aliased = {n for n in range(1, 25) if abs((n * step) % 180.0) < 1e-9}
    out = deepcopy(parameter_sets)
    snapped = []
    for key, ps in out.items():
        for term in ps.terms:
            if int(term.periodicity) not in aliased:
                continue
            c = float(np.cos(np.radians(float(term.phase))))
            before = {"pk": float(term.pk), "phase_deg": float(term.phase)}
            term.pk = abs(float(term.pk) * c)
            term.phase = float(phase_in_range(0.0 if c >= 0.0 else 180.0))
            snapped.append(
                {
                    "quartet_key": key,
                    "periodicity": int(term.periodicity),
                    "before": before,
                    "after": {"pk": float(term.pk), "phase_deg": float(term.phase)},
                }
            )
    return out, snapped


def grid_rmse_of(parameter_sets, gt, sysinfo) -> float:
    """Full-grid RMSE against ANI-2x of an arbitrary set of ``shared`` parameters.

    The same evaluation ``gtfit.consistent_full_grid_fit`` scores its own
    result with, factored so that a *modified* parameter set can be scored on
    the identical grid.  Needed to show that the de-alias diagnostic costs
    nothing in the reported number.
    """
    from benchmarks.validation.gtfit import (
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
    )
    from parametrizani2.fitting import amber_correction

    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    table = measure_instance_angles(gt, instances, side="mm")
    blocks = angle_blocks_for(instances, table)
    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        parameter_sets, blocks
    )
    return float(gt.rmse_against_reference(model))


def dealias_probe(
    name: str, sysinfo, parameter_sets, step_deg: float, positions, work: str,
    *, label: str = "fitted_ridge_dealiased", gt=None,
    ladder_K: Sequence[float] = (1.0, 300.0), ladder_ps: float = LADDER_PS,
) -> Dict[str, Any]:
    """Re-export one leg with the aliased phases snapped, and re-measure.

    If the molecule's roughness is the unscored aliased content, the node
    force and the 1 K ladder row collapse here; if it is anything else, they
    do not.  One extra ``tleap`` call and two 0.5 ps replicas.
    """
    from benchmarks.md_populations import engine, stability
    from parametrizani2.topology import generate_amber, update_frcmod

    sets, snapped = snap_aliased_phases(parameter_sets, step_deg)
    if not snapped:
        return {"applicable": False, "reason": "no aliased term in this export"}

    os.makedirs(work, exist_ok=True)
    frcmod = os.path.join(work, f"{sysinfo.name}_{label}.frcmod")
    update_frcmod(
        sysinfo.frcmod, sets, frcmod,
        inventory=sysinfo.inventory, zero_scope="central_bond",
    )
    built = generate_amber(
        sysinfo.mol2, frcmod, os.path.join(work, f"amber_{label}"),
        prefix=f"{sysinfo.name}_{label}", force_field="gaff2",
    )

    class _FF:
        prmtop = built["prmtop"]

    ffs = {label: _FF()}
    nf = node_forces([label], ffs, sysinfo.numbers, positions)
    ladder = stability.temperature_ladder(
        [label], ffs, sysinfo, positions,
        temperatures=tuple(float(t) for t in ladder_K),
        production_ps=float(ladder_ps),
    )
    del engine  # imported only to assert the harness is importable here
    return {
        "applicable": True,
        "what": (
            "the same exported force field with every aliased term's phase "
            "snapped onto the identifiable axis: PK cos(PHASE) preserved "
            "exactly, PK sin(PHASE) set to zero. A DIAGNOSTIC, not a fix."
        ),
        "frcmod": os.path.relpath(frcmod, REPO),
        "n_terms_snapped": len(snapped),
        "snapped": snapped,
        "alias_audit": alias_audit(frcmod, step_deg),
        # the point of the whole probe: the grid RMSE is unchanged, because
        # every node of the grid is blind to exactly what was removed
        "grid_rmse_before": (
            None if gt is None else grid_rmse_of(parameter_sets, gt, sysinfo)
        ),
        "grid_rmse_after": (
            None if gt is None else grid_rmse_of(sets, gt, sysinfo)
        ),
        "node_forces": nf["legs"][label],
        "ladder": ladder["legs"][label]["ladder"],
    }


# ==========================================================================
# is the sustained mean a property of the force field or of one trajectory?
# ==========================================================================


def sustained_spread(
    legs: Sequence[str], ffs, sysinfo, positions, *,
    temperature_K: float = SUSTAINED_K,
    production_ps: float = SUSTAINED_PS,
    n_replicas: int = 4,
    equilibration_ps: Optional[float] = None,
) -> Dict[str, Any]:
    """The sustained mean temperature over ``n_replicas`` RNG streams, per leg.

    Every published sustained number in item 9/9b is **one** 10 ps replica at
    replica index 0.  That is enough to say "this force field cannot be
    integrated" (3.9e12 K is not a seed effect) but not enough to compare two
    means that differ by 10%, which is exactly what the 30-versus-24 deg
    comparison asks of it.  So the same run is repeated over the replica
    index -- ``seed + 1000 * replica``, a disjoint RNG stream per replica,
    same start geometry and same settings otherwise -- and the spread is
    reported next to the mean.

    ``n_replicas = 4`` at 10 ps and 19 atoms is seconds, so this is cheap
    insurance, not a budget item.
    """
    from benchmarks.md_populations import stability

    eq = (
        stability.DEFAULT_EQUILIBRATION_PS
        if equilibration_ps is None else float(equilibration_ps)
    )
    out: Dict[str, Any] = {
        "equilibration_ps": float(eq),
        "what": (
            f"{n_replicas} independent {production_ps:g} ps Langevin replicas "
            f"at {temperature_K:g} K per leg (RNG stream = seed + 1000*r, same "
            "start geometry), so that a difference between two means can be "
            "read against the spread of each"
        ),
        "temperature_K": float(temperature_K),
        "production_ps": float(production_ps),
        "n_replicas": int(n_replicas),
        "legs": {},
    }
    for leg in legs:
        rows = []
        for r in range(int(n_replicas)):
            res = stability.sustained_replica(
                leg, ffs, sysinfo, positions,
                temperature_K=float(temperature_K),
                production_ps=float(production_ps),
                replica=r,
                equilibration_ps=eq,
            )
            rows.append(
                {
                    "replica": r,
                    "ok": bool(res["ok"]),
                    "mean_temperature_K": res["mean_temperature_K"],
                    "max_temperature_K": res["max_temperature_K"],
                }
            )
        means = np.asarray(
            [r["mean_temperature_K"] for r in rows if r["ok"]], dtype=float
        )
        out["legs"][leg] = {
            "replicas": rows,
            "n_ok": int(np.sum([r["ok"] for r in rows])),
            "mean_of_means_K": float(np.mean(means)) if means.size else None,
            "std_of_means_K": (
                float(np.std(means, ddof=1)) if means.size > 1 else None
            ),
            "min_mean_K": float(np.min(means)) if means.size else None,
            "max_mean_K": float(np.max(means)) if means.size else None,
            "worst_max_temperature_K": float(
                max(r["max_temperature_K"] for r in rows)
            ),
            "mean_of_means_over_target": (
                float(np.mean(means)) / float(temperature_K)
                if means.size else None
            ),
            "every_replica_faithful_vs_target": bool(
                means.size == len(rows)
                and bool(
                    np.all(
                        np.abs(means / float(temperature_K) - 1.0)
                        <= THERMOSTAT_BAND
                    )
                )
            ),
        }
    return out


def equilibration_sweep(
    legs: Sequence[str], ffs, sysinfo, positions, *,
    temperature_K: float = SUSTAINED_K,
    production_ps: float = SUSTAINED_PS,
    n_replicas: int = 12,
    equilibrations_ps: Sequence[float] = (0.5, 2.0, 5.0, 10.0),
    reference_leg: str = "gaff2",
) -> Dict[str, Any]:
    """Is a "runs N% too hot" verdict a property of the force field, or of the
    equilibration?  **The independent audit's blocking finding 18.**

    Every item 9 / 9b / 9c thermostat verdict was measured at 0.5 ps of
    equilibration from a stored grid-node geometry.  That geometry is a
    stationary point of the *reference* surface, not of the **exported**
    potential, so each fitted leg starts with strain that has to go somewhere;
    read as a kinetic temperature over the next 10 ps it looks exactly like
    "this force field runs hot".  The auditor showed that lengthening the
    equilibration alone -- same force fields, same geometries, same seeds --
    removes the effect: acetanilide 30 deg ridged goes from **+38.1 K against
    GAFF2 (paired t = +7.02)** at 0.5 ps to **+4.9 K (t = +0.94)** at 5 ps.

    This runs the same sweep through the project's own harness, so the finding
    is confirmed or refuted with the instrument that produced the original
    numbers rather than with the auditor's.  Everything is paired on the
    replica seed, and the reference leg (GAFF2) is swept too -- it is not
    equilibrated at 0.5 ps either, which is *why* the bias is not symmetric.
    """
    from benchmarks.md_populations import stability

    out: Dict[str, Any] = {
        "what": (
            "the same force fields, geometries and replica seeds at several "
            "equilibration lengths. A verdict that moves with the "
            "equilibration is a property of the start geometry, not of the "
            "force field."
        ),
        "temperature_K": float(temperature_K),
        "production_ps": float(production_ps),
        "n_replicas": int(n_replicas),
        "reference_leg": reference_leg,
        "published_equilibration_ps": stability.PUBLISHED_EQUILIBRATION_PS,
        "equilibrations_ps": [float(x) for x in equilibrations_ps],
        "rows": [],
    }
    for eq in equilibrations_ps:
        means: Dict[str, np.ndarray] = {}
        for leg in legs:
            vals = []
            for r in range(int(n_replicas)):
                res = stability.sustained_replica(
                    leg, ffs, sysinfo, positions,
                    temperature_K=float(temperature_K),
                    production_ps=float(production_ps),
                    replica=r, equilibration_ps=float(eq),
                )
                vals.append(
                    res["mean_temperature_K"] if res["ok"] else float("nan")
                )
            means[leg] = np.asarray(vals, dtype=float)
        ref = means.get(reference_leg)
        row: Dict[str, Any] = {"equilibration_ps": float(eq), "legs": {}}
        for leg, vals in means.items():
            good = np.isfinite(vals)
            entry = {
                "n_ok": int(good.sum()),
                "mean_K": float(np.mean(vals[good])) if good.any() else None,
                "sd_K": (
                    float(np.std(vals[good], ddof=1)) if good.sum() > 1 else None
                ),
                "ratio_to_target": (
                    float(np.mean(vals[good]) / float(temperature_K))
                    if good.any() else None
                ),
                "n_outside_band": (
                    int(np.sum(np.abs(vals[good] / float(temperature_K) - 1.0)
                               > THERMOSTAT_BAND))
                    if good.any() else None
                ),
            }
            if ref is not None and leg != reference_leg:
                pair = np.isfinite(vals) & np.isfinite(ref)
                if pair.sum() > 1:
                    d = vals[pair] - ref[pair]
                    se = float(np.std(d, ddof=1)) / np.sqrt(d.size)
                    entry["paired_vs_reference_K"] = float(np.mean(d))
                    entry["paired_t"] = (
                        float(np.mean(d) / se) if se > 0 else None
                    )
                    entry["n_paired"] = int(d.size)
            row["legs"][leg] = entry
        out["rows"].append(row)

    # the headline: does the verdict survive adequate equilibration?
    def _at(eq, leg, key):
        for row in out["rows"]:
            if abs(row["equilibration_ps"] - eq) < 1e-9:
                return row["legs"].get(leg, {}).get(key)
        return None

    out["verdict"] = {
        leg: {
            "paired_vs_reference_K_at_published": _at(
                stability.PUBLISHED_EQUILIBRATION_PS, leg,
                "paired_vs_reference_K",
            ),
            "paired_t_at_published": _at(
                stability.PUBLISHED_EQUILIBRATION_PS, leg, "paired_t"
            ),
            "paired_vs_reference_K_at_default": _at(
                stability.DEFAULT_EQUILIBRATION_PS, leg,
                "paired_vs_reference_K",
            ),
            "paired_t_at_default": _at(
                stability.DEFAULT_EQUILIBRATION_PS, leg, "paired_t"
            ),
        }
        for leg in legs if leg != reference_leg
    }
    return out


# ==========================================================================
# one molecule, end to end
# ==========================================================================


def run_molecule(
    name: str,
    *,
    legs: Sequence[str] = LEGS,
    ladder_K: Sequence[float] = LADDER_K,
    ladder_ps: float = LADDER_PS,
    sustained_K: float = SUSTAINED_K,
    sustained_ps: float = SUSTAINED_PS,
    check_grid: bool = True,
    n_replicas: int = 0,
    equilibration_ps: Optional[float] = None,
    sweep_replicas: int = 0,
) -> Dict[str, Any]:
    from benchmarks.md_populations import forcefield, stability

    t0 = time.time()
    legs = list(legs)
    sysinfo = forcefield.md_system(name)
    gt = forcefield.md_grid(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ffs = forcefield.build_force_fields(
            name, legs=legs, check_grid=check_grid
        )

    usable = gt.mask()
    if not np.any(usable):
        raise RuntimeError(f"{name}: no usable grid node to start from")
    node = int(np.flatnonzero(usable)[0])
    pos = np.asarray(gt.geometries["geom_mm"][node], dtype=float)

    out: Dict[str, Any] = {
        "molecule": name,
        "d": int(gt.d),
        "n_atoms": len(sysinfo.numbers),
        "grid": {
            "root": (
                "benchmarks/ground_truth/unseen"
                if name in forcefield.unseen_names()
                and name not in forcefield._development_names()
                else "benchmarks/ground_truth"
            ),
            "n_points": int(gt.n_points),
            "n_usable": int(np.sum(usable)),
            "step_deg": float(gt.step_deg),
            "dihedrals": [list(map(int, q)) for q in sysinfo.dihedrals],
            "labels": [str(x) for x in sysinfo.labels],
        },
        "start": {
            "what": "stored relaxed MM geometry of the first usable grid node",
            "node_row": node,
            "target_deg": [float(x) for x in gt.arrays["target"][node]],
            "achieved_mm_deg": [float(x) for x in gt.arrays["angles_mm"][node]],
            # How far above the relaxed surface's own floor this node sits.
            # It is the same start for every leg, so it cannot bias the
            # comparison -- but it sets how much potential energy every leg
            # has to shed, which is what a 1 K ladder row is really reading.
            "e_ref_above_min_kcal": float(
                np.asarray(gt.e_ref, float)[node]
                - np.nanmin(np.asarray(gt.e_ref, float)[usable])
            ),
            "e_mm_above_min_kcal": float(
                np.asarray(gt.e_mm, float)[node]
                - np.nanmin(np.asarray(gt.e_mm, float)[usable])
            ),
        },
        "reference_noise_floor": NOISE_FLOORS.get(name, {}),
        "gaff2_baseline_rmse": float(gt.gaff2_baseline_rmse()),
        "force_fields": {k: v.as_dict() for k, v in ffs.items()},
        "alias_audit": {
            leg: alias_audit(ffs[leg].frcmod, gt.step_deg)
            for leg in legs
            if leg != "gaff2"
        },
        # the n=6 content whatever the step, so that a 30 deg export and an
        # alias-free one can be compared term by term (item 9c)
        "n6_content": {
            leg: amplitude_content(ffs[leg].frcmod, (6,))
            for leg in legs
            if leg != "gaff2"
        },
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["node_forces"] = node_forces(legs, ffs, sysinfo.numbers, pos)
        out["minimization"] = stability.minimization_probe(
            legs, ffs, sysinfo.numbers, pos, stability.bonds_of(sysinfo)
        )
        eq = (
            stability.DEFAULT_EQUILIBRATION_PS
            if equilibration_ps is None else float(equilibration_ps)
        )
        out["equilibration_ps"] = float(eq)
        out["ladder"] = stability.temperature_ladder(
            legs, ffs, sysinfo, pos,
            temperatures=tuple(float(t) for t in ladder_K),
            production_ps=float(ladder_ps),
            equilibration_ps=eq,
        )
        survivors = [
            leg for leg in legs
            if all(r["ok"] for r in out["ladder"]["legs"][leg]["ladder"])
        ]
        out["sustained"] = {
            "what": (
                f"{sustained_ps:g} ps of the same Langevin protocol at "
                f"{sustained_K:g} K, dt = 1 fs, for the legs that survived the "
                "whole ladder"
            ),
            "temperature_K": float(sustained_K),
            "production_ps": float(sustained_ps),
            "legs_run": survivors,
            "legs_skipped": [leg for leg in legs if leg not in survivors],
            "results": {
                leg: stability.sustained_replica(
                    leg, ffs, sysinfo, pos,
                    temperature_K=float(sustained_K),
                    production_ps=float(sustained_ps),
                    equilibration_ps=eq,
                )
                for leg in survivors
            },
        }
        # off by default, so every other molecule's output is unchanged
        if n_replicas:
            out["sustained_spread"] = sustained_spread(
                survivors, ffs, sysinfo, pos,
                temperature_K=float(sustained_K),
                production_ps=float(sustained_ps),
                n_replicas=int(n_replicas),
                equilibration_ps=eq,
            )
        if sweep_replicas:
            out["equilibration_sweep"] = equilibration_sweep(
                legs, ffs, sysinfo, pos,
                temperature_K=float(sustained_K),
                production_ps=float(sustained_ps),
                n_replicas=int(sweep_replicas),
            )
    # Only worth the extra tleap call when there is aliased content to remove.
    # The fit is recomputed rather than read back out of the frcmod so the
    # probe starts from the same FitResult the export did.
    probe_leg = "fitted_ridge" if "fitted_ridge" in legs else None
    aliased_here = (
        probe_leg is not None
        and out["alias_audit"].get(probe_leg, {}).get("n_terms", 0) > 0
    )
    if aliased_here:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, _, rid_res, _ = forcefield.ridged_fit(name)
            out["dealias_probe"] = dealias_probe(
                name, sysinfo, rid_res.parameter_sets, gt.step_deg, pos,
                os.path.join(forcefield.WORK_ROOT, name),
                gt=gt, ladder_ps=float(ladder_ps),
            )
    else:
        out["dealias_probe"] = {
            "applicable": False,
            "reason": (
                "no aliased periodicity of this grid step appears in the "
                "exported basis, so there is nothing to snap"
            ),
        }

    out["verdict"] = _verdict(out, legs)
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


#: how far a leg's sustained mean kinetic temperature may sit from the GAFF2
#: leg's before the run is called thermally unfaithful.  Referenced to GAFF2
#: rather than to the target because the start geometry is a grid node, not a
#: minimum of the *unzeroed* surface, so every leg inherits whatever potential
#: energy that node carries -- GAFF2 included.
THERMOSTAT_BAND = 0.15


def _verdict(res: Dict[str, Any], legs: Sequence[str]) -> Dict[str, Any]:
    """Per leg: did it integrate at all, and did it hold the right temperature?

    Two separate questions, deliberately.  "Integrable" is the cheap one, and
    the one item 9 answered with a 6000 K abort; a force field can pass it and
    still be unusable, which is exactly what the unregularised d = 3 export
    turns out to do.  So the thermostat reading sits next to it rather than
    folded into one boolean.
    """
    out: Dict[str, Any] = {}
    gaff = res["sustained"]["results"].get("gaff2") or {}
    gaff_mean = gaff.get("mean_temperature_K")
    target = float(res["sustained"].get("temperature_K") or SUSTAINED_K)
    for leg in legs:
        rows = res["ladder"]["legs"][leg]["ladder"]
        sust = res["sustained"]["results"].get(leg)
        fit = (res["force_fields"][leg].get("diagnostics") or {}).get("fit") or {}
        ratio = (
            None
            if not (sust and gaff_mean)
            else float(sust["mean_temperature_K"]) / float(gaff_mean)
        )
        out[leg] = {
            "fit_rmse": res["force_fields"][leg].get("fit_rmse"),
            "cancellation_ratio": fit.get("cancellation_ratio"),
            "max_abs_pk": fit.get("max_abs_pk_per_instance"),
            "ridge_used": fit.get("ridge_used"),
            "max_abs_force_at_node_kcal_per_A": (
                res["node_forces"]["legs"][leg]["max_abs_force_kcal_per_A"]
            ),
            "bond_strain": res["minimization"]["legs"][leg]["max_bond_ratio"],
            "intact": res["minimization"]["legs"][leg]["intact"],
            "ladder_all_ok": all(r["ok"] for r in rows),
            "ladder_max_temperature_K": {
                f"{r['temperature_K']:.0f}": r["max_temperature_K"] for r in rows
            },
            "sustained_mean_K": None if sust is None else sust["mean_temperature_K"],
            "sustained_max_K": None if sust is None else sust["max_temperature_K"],
            "sustained_mean_over_gaff2": ratio,
            # The same reading against the thermostat's own target.  Both are
            # reported because they can in principle disagree: the GAFF2 leg
            # is the empirical "what a sane force field does from this start
            # geometry" and the target is what the integrator was asked for.
            # On every molecule measured so far they agree (the GAFF2 leg sits
            # within 6% of its target), so the 15%-of-target criterion and the
            # 15%-of-GAFF2 one give the same verdict.
            "sustained_mean_over_target": (
                None if sust is None
                else float(sust["mean_temperature_K"]) / target
            ),
            "thermostat_faithful_vs_target": (
                None if sust is None else bool(
                    abs(float(sust["mean_temperature_K"]) / target - 1.0)
                    <= THERMOSTAT_BAND
                )
            ),
            "sustained_target_K": target,
            "integrable": bool(
                all(r["ok"] for r in rows)
                and res["minimization"]["legs"][leg]["intact"]
                and (sust is not None and sust["ok"])
            ),
            "thermostat_faithful": (
                None if ratio is None else bool(abs(ratio - 1.0) <= THERMOSTAT_BAND)
            ),
            "thermostat_band": THERMOSTAT_BAND,
        }
    return out


# ==========================================================================
# reporting
# ==========================================================================


def _print(res: Dict[str, Any]) -> None:
    name = res["molecule"]
    print(f"\n=== {name} (d={res['d']}, {res['n_atoms']} atoms, "
          f"{res['grid']['n_usable']}/{res['grid']['n_points']} usable nodes) ===")
    print(f"GAFF2 baseline RMSE {res['gaff2_baseline_rmse']:.4f} kcal/mol; "
          f"reference noise floor "
          f"{res['reference_noise_floor'].get('reference_noise_kcal', float('nan')):.4f}")
    print(f"\n  {'leg':14s} {'RMSE':>7s} {'cancel':>8s} {'maxPK':>9s} "
          f"{'ridge':>8s} {'maxF@node':>10s} {'strain':>8s}  ladder")
    for leg, v in res["verdict"].items():
        nf = res["node_forces"]["legs"][leg]["max_abs_force_kcal_per_A"]
        ladder = " ".join(
            f"{k}K:{'ok' if res['ladder']['legs'][leg]['ladder'][i]['ok'] else 'FAIL'}"
            f"({v['ladder_max_temperature_K'][k]:.3g})"
            for i, k in enumerate(v["ladder_max_temperature_K"])
        )
        print(
            f"  {leg:14s} {v['fit_rmse'] or float('nan'):7.4f} "
            f"{(v['cancellation_ratio'] or float('nan')):8.3g} "
            f"{(v['max_abs_pk'] or float('nan')):9.4g} "
            f"{(v['ridge_used'] or 0.0):8.1g} {nf:10.4g} "
            f"{v['bond_strain']:8.4f}  {ladder}"
        )
    print(f"\n  sustained {res['sustained']['what']}")
    for leg, s in res["sustained"]["results"].items():
        print(f"    {leg:14s} ok={s['ok']} frames={s['n_frames']} "
              f"mean {s['mean_temperature_K']:.1f} K  max {s['max_temperature_K']:.1f} K")
        for lab, t in s["torsions"].items():
            print(f"        {lab:10s} std {t['std_deg']:6.1f} deg  "
                  f"core-to-core transitions {t['core_to_core']}")
    for leg in res["sustained"]["legs_skipped"]:
        print(f"    {leg:14s} NOT RUN (failed the ladder)")
    print("")
    for leg, aud in res["alias_audit"].items():
        print(f"  alias (n in {aud['aliased_periodicities']}) in {leg}: "
              f"{aud['n_terms']} terms, unconstrained "
              f"{aud['total_unconstrained_amplitude_kcal']:.3f} kcal/mol, "
              f"node torque {aud['node_torque_kcal_per_rad']:.2f} kcal/mol/rad")
    probe = res.get("dealias_probe") or {}
    if probe.get("applicable"):
        print(f"\n  de-alias diagnostic ({probe['n_terms_snapped']} terms "
              f"snapped, unconstrained amplitude "
              f"{probe['alias_audit']['total_unconstrained_amplitude_kcal']:.4f} "
              f"kcal/mol after):")
        print(f"    maxF@node "
              f"{probe['node_forces']['max_abs_force_kcal_per_A']:.4g} "
              f"kcal/mol/A (was "
              f"{res['node_forces']['legs']['fitted_ridge']['max_abs_force_kcal_per_A']:.4g})")
        print(f"    full-grid RMSE {probe['grid_rmse_before']:.6f} -> "
              f"{probe['grid_rmse_after']:.6f} kcal/mol")
        for r in probe["ladder"]:
            print(f"    {r['temperature_K']:.0f} K: ok={r['ok']} "
                  f"mean {r['mean_temperature_K']:.4g} max "
                  f"{r['max_temperature_K']:.4g}")
    spread = res.get("sustained_spread") or {}
    if spread:
        print(f"\n  {spread['what']}:")
        for leg, s in spread["legs"].items():
            sd = s["std_of_means_K"] or 0.0
            print(
                f"    {leg:14s} mean of means {s['mean_of_means_K']:.1f} K "
                f"(sd {sd:.1f}, "
                f"range {s['min_mean_K']:.1f}-{s['max_mean_K']:.1f}), worst max "
                f"{s['worst_max_temperature_K']:.1f} K, "
                f"ratio {s['mean_of_means_over_target']:.3f}, every replica "
                f"faithful={s['every_replica_faithful_vs_target']}"
            )
    for leg, aud in (res.get("n6_content") or {}).items():
        print(f"  n=6 content in {leg}: {aud['n_terms']} term(s), sum PK "
              f"{aud['sum_abs_pk']:.3f}, max PK {aud['max_abs_pk']:.3f}, "
              f"sum PK|sin(PHASE)| {aud['sum_sin_amplitude']:.4f} kcal/mol")
    print("\n  thermostat fidelity (sustained mean / GAFF2 sustained mean, "
          "and / target):")
    for leg, v in res["verdict"].items():
        r = v["sustained_mean_over_gaff2"]
        t = v.get("sustained_mean_over_target")
        print(f"    {leg:14s} integrable={v['integrable']}  "
              f"ratio={'n/a' if r is None else format(r, '.3f')}  "
              f"faithful={v['thermostat_faithful']}  "
              f"vs target={'n/a' if t is None else format(t, '.3f')}  "
              f"faithful_vs_target={v.get('thermostat_faithful_vs_target')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="ccssco")
    ap.add_argument("--legs", default=",".join(LEGS))
    ap.add_argument("--ladder", default=",".join(f"{t:g}" for t in LADDER_K))
    ap.add_argument("--ladder-ps", type=float, default=LADDER_PS)
    ap.add_argument("--sustained-K", type=float, default=SUSTAINED_K)
    ap.add_argument("--sustained-ps", type=float, default=SUSTAINED_PS)
    ap.add_argument("--no-grid-check", dest="check_grid", action="store_false",
                    default=True)
    ap.add_argument(
        "--replicas", type=int, default=0,
        help="also run this many independent sustained replicas per leg and "
             "report the spread of the means (0 = off, the published protocol)",
    )
    ap.add_argument(
        "--equilibration-ps", type=float, default=None,
        help="Langevin equilibration before production. Default is "
             "stability.DEFAULT_EQUILIBRATION_PS = 5.0; pass 0.5 to reproduce "
             "a published item 9 number (audit finding 18)",
    )
    ap.add_argument(
        "--sweep-replicas", type=int, default=0,
        help="also sweep the equilibration length with this many replicas per "
             "leg and report the paired difference at each (0 = off)",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    res = run_molecule(
        args.molecule,
        legs=[s for s in args.legs.split(",") if s],
        ladder_K=[float(s) for s in args.ladder.split(",") if s],
        ladder_ps=args.ladder_ps,
        sustained_K=args.sustained_K,
        sustained_ps=args.sustained_ps,
        check_grid=args.check_grid,
        n_replicas=args.replicas,
        equilibration_ps=args.equilibration_ps,
        sweep_replicas=args.sweep_replicas,
    )
    out = args.out or os.path.join(
        DATA_DIR, f"item9b_md_{args.molecule}.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=str)
    _print(res)
    print(f"\nwrote {out}  ({res['elapsed_s']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
