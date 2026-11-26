#!/usr/bin/env python
"""Repair a relaxed-scan branch defect by reflection, exactly and for free.

    python benchmarks/ground_truth/mirror_repair.py --molecule acetanilide24
    python benchmarks/ground_truth/mirror_repair.py --molecule acetanilide24 --apply

The problem, measured
--------------------

The item 7 and item 9c grids of acetanilide break the mirror symmetry of an
achiral molecule: 0.4805 kcal/mol RMS at a 30 deg step and **1.0049 at 24
deg**, from 2 of 144 and 5 of 225 nodes, worst excess 9.756 kcal/mol.  A
relaxed scan can only ever *over*estimate the minimum at a node, so for a
discordant mirror pair the **higher** member is the defective one, and
``n_starts = 4`` simply never generated the lower branch there.

Nothing in the shipped diagnostics can find it.  ``gen_branch_gap`` is the gap
between the start that won a node and the best other start, and it is
informative at the **good** member of a discordant pair and identically
**zero** at the bad one -- measured on all five nodes of the 24 deg grid.
Acting on ``branch_gap`` would flag the node that is already right.

The repair, and why it is exact
-------------------------------

For a molecule with no stereocentre, reflecting every coordinate through a
plane maps a conformer onto a conformer of the *same* molecule, and:

* every dihedral changes sign, so a geometry relaxed at ``+phi`` becomes a
  geometry at ``-phi`` -- exactly, to the precision of the stored
  coordinates, with no optimization and no reference call;
* ANI-2x's atomic environment vectors are built from interatomic distances
  and angles, both reflection-invariant, so the **energy is unchanged**;
* the reflected geometry is a stationary point of the constrained
  optimization at the mirrored target, because the original was one at its
  own target.

So the lower branch found at one member of a discordant pair is transferable
to the other **by arithmetic**.  Measured on the five defective nodes of
``acetanilide24`` (reflection through the xy plane, then ANI-2x single
points):

===== ================= ========== ============ =============== ========
row   target (deg)      E (stored) E (mirror)   E (reflected)   gain
===== ================= ========== ============ =============== ========
55    -108, 60             16.6147      15.6011         15.6011   1.0136
64    -84, -84             17.3117      13.1853         13.1853   4.1264
88    -60, 132             17.7799       8.0240          8.0240   9.7559
193   108, 132             16.3277      15.7274         15.7274   0.6003
217   156, -12              1.8085       1.7229          1.7229   0.0856
===== ================= ========== ============ =============== ========

(The single points agree with the stored mirror energies to a constant
0.0705 kcal/mol -- the same at every node, so it is a global offset of this
script's unit constant against the grid's and cancels in every relative
energy.  The reflected dihedrals land on the target to 1e-3 deg.)

The honest caveat, which ``--apply`` writes into the grid's metadata
-------------------------------------------------------------------

**A repaired grid is mirror-symmetric by construction, so the mirror test is
no longer an independent check on it.**  The guard is the cheapest detector
the project has of a bad relaxed scan and it needs no reference
recomputation; spending it as a corrector means the *pre-repair* violation is
the only honest statement of the grid's reference quality, and it must stay
quotable.  So ``--apply`` refuses to overwrite a grid in place: it writes a
new NPZ beside it, records ``mirror_repair`` in the metadata with the
pre-repair numbers and the repaired rows, and leaves the original where it
is.

This script **does not** decide whether a repaired grid should be used.  It
makes the repair, its cost and its caveat measurable so that the decision can
be.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: eV -> kcal/mol, the constant ``benchmarks/md_populations/engine.py`` uses
EV_TO_KCAL = 23.060541945329334

__all__ = ["reflect", "discordant_pairs", "repair", "main"]


def reflect(positions, axis: int = 2) -> np.ndarray:
    """Mirror image of a geometry: negate one Cartesian component.

    Any improper operation will do; negating ``z`` is the cheapest.  Atom
    order is untouched, so the bond list, the atom types and every instance
    quartet still refer to the same atoms -- only the handedness changes, and
    for a molecule with no stereocentre that is not a different compound.
    """
    out = np.asarray(positions, dtype=float).copy()
    out[:, int(axis)] *= -1.0
    return out


def _mirror_target(target) -> np.ndarray:
    return np.array(
        [((-float(x) + 180.0) % 360.0) - 180.0 for x in np.asarray(target, float)]
    )


def discordant_pairs(gt, tol: float = 0.05) -> List[Dict[str, Any]]:
    """Every mirror pair whose two members disagree by more than ``tol``.

    The higher member is the defective one (a relaxed scan over-estimates),
    and is the row :func:`repair` would replace.
    """
    target = np.asarray(gt.arrays["target"], dtype=float)
    e = np.asarray(gt.e_ref, dtype=float)
    mask = np.asarray(gt.mask(), dtype=bool)
    row_of = {tuple(np.round(t, 3)): i for i, t in enumerate(target)}
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for i, t in enumerate(target):
        j = row_of.get(tuple(np.round(_mirror_target(t), 3)))
        if j is None or j == i or not (mask[i] and mask[j]):
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        if abs(float(e[i]) - float(e[j])) <= tol:
            continue
        bad, good = (i, j) if e[i] > e[j] else (j, i)
        out.append(
            {
                "bad_row": int(bad),
                "good_row": int(good),
                "bad_target": [float(x) for x in target[bad]],
                "good_target": [float(x) for x in target[good]],
                "excess_kcal": float(e[bad] - e[good]),
            }
        )
    out.sort(key=lambda r: -r["excess_kcal"])
    return out


def repair(
    name: str,
    root: str,
    *,
    tol: float = 0.05,
    verify: bool = True,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure -- and optionally write -- the reflection repair of one grid.

    With ``verify`` the reflected geometry is handed to ANI-2x for a single
    point, so the claim "the energy is reflection-invariant" is checked rather
    than asserted.  With ``out_path`` the repaired table is written to a
    **new** file, never over the input.
    """
    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.topology import measure_dihedrals

    gt = load_ground_truth(name, root=root, with_geometries=True)
    pairs = discordant_pairs(gt, tol=tol)
    target = np.asarray(gt.arrays["target"], dtype=float)
    e_ref = np.asarray(gt.e_ref, dtype=float)
    geom = np.asarray(gt.geometries["geom_ref"], dtype=float)
    quartets = [tuple(int(i) for i in q) for q in gt.meta["dihedrals"]]
    numbers = [int(z) for z in gt.meta["numbers"]]

    calc = None
    if verify and pairs:
        try:
            from parametrizani2.reference import make_calculator

            calc, _unit = make_calculator("ani2x", device="cpu")
        except Exception as exc:  # noqa: BLE001
            calc = None
            verify_error = f"{type(exc).__name__}: {exc}"
        else:
            verify_error = ""
    else:
        verify_error = "" if pairs else "no discordant pair to verify"

    def single_point(pos) -> float:
        from ase import Atoms

        at = Atoms(numbers=numbers, positions=np.asarray(pos, dtype=float))
        at.calc = calc
        return float(at.get_potential_energy()) * EV_TO_KCAL

    rows: List[Dict[str, Any]] = []
    offsets: List[float] = []
    for p in pairs:
        bad, good = p["bad_row"], p["good_row"]
        reflected = reflect(geom[good])
        angles = [float(a) for a in measure_dihedrals(reflected, quartets)]
        worst_angle = max(
            abs(((a - t + 180.0) % 360.0) - 180.0)
            for a, t in zip(angles, target[bad])
        )
        row = dict(p)
        row["reflected_angles_deg"] = angles
        row["worst_angle_error_deg"] = float(worst_angle)
        if calc is not None:
            sp = single_point(reflected)
            row["reflected_single_point_kcal"] = sp
            row["offset_vs_stored_mirror_kcal"] = float(sp - e_ref[good])
            offsets.append(float(sp - e_ref[good]))
        rows.append(row)

    out: Dict[str, Any] = {
        "molecule": name,
        "root": os.path.relpath(root, REPO),
        "tol_kcal": float(tol),
        "n_pairs_discordant": len(pairs),
        "pre_repair_mirror_rms_kcal": float(
            np.sqrt(
                np.mean(
                    np.square(
                        [
                            e_ref[i] - e_ref[
                                {tuple(np.round(t, 3)): k
                                 for k, t in enumerate(target)}[
                                    tuple(np.round(_mirror_target(t), 3))
                                ]
                            ]
                            for i, t in enumerate(target)
                        ]
                    )
                )
            )
        ),
        "total_excess_removed_kcal": float(sum(r["excess_kcal"] for r in rows)),
        "worst_excess_removed_kcal": float(
            max((r["excess_kcal"] for r in rows), default=0.0)
        ),
        "worst_angle_error_deg": float(
            max((r["worst_angle_error_deg"] for r in rows), default=0.0)
        ),
        "verified_with_ani": calc is not None,
        "verify_error": verify_error,
        "repairs": rows,
        "caveat": (
            "a repaired grid is mirror-symmetric BY CONSTRUCTION, so the "
            "mirror-symmetry guard is no longer an independent check on it. "
            "The pre-repair violation is the only honest statement of this "
            "grid's reference quality and must stay quotable."
        ),
    }
    if offsets:
        out["single_point_offset_kcal"] = {
            "mean": float(np.mean(offsets)),
            "spread": float(np.max(offsets) - np.min(offsets)),
            "note": "a constant offset of this script's unit constant against "
                    "the grid's generator; it cancels in every relative "
                    "energy, and a spread of ~0 is the evidence that the "
                    "reflected energy really is the mirror energy",
        }

    if out_path and rows:
        with np.load(
            os.path.join(root, f"{name}_grid.npz"), allow_pickle=True
        ) as z:
            arrays = {k: z[k] for k in z.files}
        e = np.asarray(arrays["e_ref"], dtype=float).copy()
        for r in rows:
            e[r["bad_row"]] = e_ref[r["good_row"]]
        arrays["e_ref"] = e
        meta = json.loads(str(arrays["meta_json"].item()))
        meta["mirror_repair"] = {
            k: out[k]
            for k in (
                "tol_kcal", "n_pairs_discordant", "pre_repair_mirror_rms_kcal",
                "total_excess_removed_kcal", "worst_excess_removed_kcal",
                "worst_angle_error_deg", "verified_with_ani", "repairs",
                "caveat",
            )
        }
        meta["mirror_repair"]["source"] = (
            "benchmarks/ground_truth/mirror_repair.py --apply: e_ref of the "
            "higher member of every discordant mirror pair replaced by its "
            "mirror partner's, which is exact for an achiral molecule. The "
            "GEOMETRY arrays are left as they were, so geom_ref at a repaired "
            "row no longer corresponds to its e_ref -- use reflect(geom_ref "
            "of the good row) instead."
        )
        arrays["meta_json"] = np.array(json.dumps(meta), dtype=object)
        np.savez_compressed(out_path, **arrays)
        out["written"] = os.path.relpath(out_path, REPO)
    return out


def fit_effect(name: str, root: str, *, tol: float = 0.05) -> Dict[str, Any]:
    """What the repair buys the **fit**, measured without writing a grid.

    The repair is applied to ``e_ref`` in memory only, so this answers "would
    adopting it be worth it?" without adopting it.  Three numbers per grid,
    all with the ridge off (``gtfit`` floor settings): the default-GAFF2
    baseline, the consistent ``shared`` floor and the ``nominal`` floor.

    Measured (item 9c):

    ==================  =====  =============  ==========  ==============
    grid                pairs  GAFF2          shared      nominal
    ==================  =====  =============  ==========  ==============
    acetanilide 30 deg      2  1.9104->1.8524 0.7806->**0.8688**  1.6264->1.6011
    acetanilide24 24/4      5  2.7501->2.6166 0.8484->**0.5716**  1.7688->1.5713
    acetanilide24s8 24/8    2  2.6294->2.6164 0.5807->**0.5593**  1.5821->1.5710
    ==================  =====  =============  ==========  ==============

    Two readings, and the second is the uncomfortable one:

    * **the repair is a cheap substitute for doubling the starts.** Repairing
      the 4-start grid lands its ``shared`` floor on 0.5716 and its GAFF2
      baseline on 2.6166, i.e. essentially where the 8-start grid sits
      (0.5807 and 2.6294) -- for a reflection instead of 545 s of ANI;
    * **the 30 deg floor gets WORSE when its reference is corrected**, 0.7806
      -> 0.8688.  The two defective nodes sat where an additive basis wanted
      them, so the published 0.7806 was flattered by reference error.  Same
      direction as the node-dropping sensitivity (0.8235) and larger.
    """
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.unseen.export_grid import unseen_system
    from benchmarks.validation import gtfit

    sysinfo = unseen_system(name)
    out: Dict[str, Any] = {"molecule": name, "tol_kcal": float(tol)}
    n_pairs = 0
    for tag in ("before", "after"):
        typed = load_ground_truth(
            name, root=root, with_geometries=True, zeroing="type"
        )
        index = load_ground_truth(name, root=root, with_geometries=True)
        if tag == "after":
            pairs = discordant_pairs(typed, tol=tol)
            n_pairs = len(pairs)
            for grid in (typed, index):
                e = np.asarray(grid.arrays["e_ref"], dtype=float)
                for p in pairs:
                    e[p["bad_row"]] = e[p["good_row"]]
                grid.arrays["e_ref"] = e
        _res_s, rmse_s = gtfit.consistent_full_grid_fit(typed, sysinfo)
        _res_n, rmse_n = gtfit.full_grid_fit(index, "nominal", "mm")
        out[tag] = {
            "gaff2_baseline_rmse": float(index.gaff2_baseline_rmse()),
            "shared_consistent_rmse": float(rmse_s),
            "nominal_rmse": float(rmse_n),
        }
    out["n_pairs_repaired"] = int(n_pairs)
    out["delta"] = {
        k: float(out["after"][k] - out["before"][k]) for k in out["before"]
    }
    out["note"] = (
        "applied to e_ref in memory only -- nothing was written. A negative "
        "delta is an improvement. The shared floor RISING is a real outcome "
        "and means the uncorrected floor was flattered by its own reference "
        "error."
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from benchmarks.unseen.molecules import UNSEEN_DIR

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="acetanilide24")
    ap.add_argument("--root", default=UNSEEN_DIR)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--no-verify", dest="verify", action="store_false",
                    default=True)
    ap.add_argument(
        "--apply", action="store_true",
        help="write the repaired table to <name>_grid_mirrorrepaired.npz "
             "(never over the input)",
    )
    ap.add_argument(
        "--fit-effect", action="store_true",
        help="also measure what the repair would buy the fit, in memory, "
             "without writing anything",
    )
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "mirror_repair.json"),
    )
    args = ap.parse_args(argv)

    out_path = (
        os.path.join(args.root, f"{args.molecule}_grid_mirrorrepaired.npz")
        if args.apply else None
    )
    res = repair(
        args.molecule, args.root, tol=args.tol, verify=args.verify,
        out_path=out_path,
    )
    print(f"{res['molecule']}: {res['n_pairs_discordant']} discordant mirror "
          f"pair(s) above {res['tol_kcal']} kcal/mol")
    print(f"  pre-repair mirror RMS      {res['pre_repair_mirror_rms_kcal']:.4f} "
          "kcal/mol")
    print(f"  total excess removable     {res['total_excess_removed_kcal']:.4f} "
          f"(worst node {res['worst_excess_removed_kcal']:.4f})")
    print(f"  worst reflected-angle error {res['worst_angle_error_deg']:.2e} deg")
    if res.get("single_point_offset_kcal"):
        o = res["single_point_offset_kcal"]
        print(f"  ANI single point on the reflection: offset "
              f"{o['mean']:+.4f} kcal/mol, spread {o['spread']:.2e} "
              "(a constant offset is the proof)")
    for r in res["repairs"]:
        print(f"    row {r['bad_row']:4d} {r['bad_target']} <- mirror row "
              f"{r['good_row']:4d}: -{r['excess_kcal']:.4f} kcal/mol")
    if args.fit_effect:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fx = fit_effect(args.molecule, args.root, tol=args.tol)
        res["fit_effect"] = fx
        print(f"  what the repair would buy the fit ({fx['n_pairs_repaired']} "
              "pair(s), in memory, nothing written):")
        for key in ("gaff2_baseline_rmse", "shared_consistent_rmse",
                    "nominal_rmse"):
            print(f"    {key:24s} {fx['before'][key]:.4f} -> "
                  f"{fx['after'][key]:.4f}  ({fx['delta'][key]:+.4f})")
    print(f"  CAVEAT: {res['caveat']}")
    if res.get("written"):
        print(f"  wrote {res['written']}")
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        existing: Dict[str, Any] = {}
        if os.path.exists(args.json):
            try:
                with open(args.json) as fh:
                    existing = json.load(fh)
            except (OSError, json.JSONDecodeError):
                existing = {}
        grids = dict(existing.get("grids", {}))
        grids[args.molecule] = res
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by": "benchmarks/ground_truth/mirror_repair.py",
                 "grids": grids}, fh, indent=2, default=str,
            )
        print(f"  wrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
