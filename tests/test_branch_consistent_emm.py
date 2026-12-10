"""The MM side of every grid is branch-consistent, and stays that way.

A relaxed scan's ``E_MM`` at a node is the **lowest** restrained MM minimum at
the node's target angles.  The grids as committed before 2026-12-09 were not:
each node's MM side was minimised from one start, chosen for its *reference*
energy, so wherever a coordinate nothing drives has two basins the MM side
could sit in the higher one while a grid neighbour's own ``geom_mm`` leads to
the lower.  ``benchmarks/ground_truth/branch_consistent_emm.py`` re-minimised
every node from its own ``geom_mm``, its ``geom_ref`` and every grid
neighbour's ``geom_mm`` until a sweep changed nothing, and replaced the nodes
that improved.  Measured (``reports/data/branch_consistent_emm.json``):

=================  ==========  =======  ===================================
grid               improved    sweeps   E_MM gain median / p95 / max
=================  ==========  =======  ===================================
butane             0 / 36      1        --
butanol            254 / 576   4        0.150 / 0.577 / 1.001
ccssco             1398 / 5832 3        3.214 / 4.798 / 4.997
acetanilide        2 / 144     2        0.298 (a mirror pair)
acetanilide24      2 / 225     2        0.230 (a mirror pair)
acetanilide24s8    2 / 225     2        0.229 / 0.172 (a mirror pair)
glycol             0 / 1728    1        --
=================  ==========  =======  ===================================

("sweeps" counts the last, empty one.)  These tests pin that result and the
invariants it restores:

* the committed grids are a **fixed point**: the same search on them improves
  nothing (``branch_consistent_emm_verify.json``);
* ``E_MM`` is **mirror-symmetric** on every achiral grid.  The shipped guard
  in ``test_ground_truth_quality.py`` checks ``E_ref`` only, which is how
  ccssco shipped with an ``E_MM`` mirror violation of 0.543 kcal/mol RMS
  (max 4.79; audit C section 2.2).  It is 0.0021 now, and the guard is shown
  to reject the superseded MM side;
* the superseded MM side is kept, diffable, and differs from the committed one
  exactly at the nodes the grid's own ``meta`` says were replaced.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

GT_DIR = os.path.join(REPO, "benchmarks", "ground_truth")
SUPERSEDED = os.path.join(GT_DIR, "superseded", "pre_branch_fix")
DATA = os.path.join(REPO, "reports", "data", "branch_consistent_emm.json")
VERIFY = os.path.join(REPO, "reports", "data", "branch_consistent_emm_verify.json")
FLOORS = os.path.join(REPO, "reports", "data", "branch_consistent_floors.json")

#: grid -> (nodes improved, sweeps including the final empty one)
MEASURED = {
    "butane": (0, 1),
    "butanol": (254, 4),
    "ccssco": (1398, 3),
    "acetanilide": (2, 2),
    "acetanilide24": (2, 2),
    "acetanilide24s8": (2, 2),
    "glycol": (0, 1),
}
UNSEEN = {"acetanilide", "acetanilide24", "acetanilide24s8", "glycol"}

#: ``E_MM`` mirror RMS limit, kcal/mol.  Measured after the fix: at most
#: 0.0021 (ccssco); before it, ccssco was 0.543.  This is far tighter than the
#: ``E_ref`` guard's 0.15 because ``E_MM`` has no reference-side noise in it:
#: a restrained GAFF2 minimum reflected is the same minimum.
EMM_MIRROR_RMS_LIMIT = 0.01

pytestmark = pytest.mark.skipif(
    not os.path.isdir(GT_DIR),
    reason="benchmarks/ground_truth is not in this checkout",
)


def _json(path):
    if not os.path.exists(path):
        pytest.skip(f"{os.path.relpath(path, REPO)} is not in this checkout")
    with open(path) as fh:
        return json.load(fh)["grids"]


def _load(name, **kw):
    from benchmarks.ground_truth.loader import load_ground_truth

    root = os.path.join(GT_DIR, "unseen") if name in UNSEEN else GT_DIR
    return load_ground_truth(name, root=root, **kw)


def _emm_mirror_rms(gt, values):
    from benchmarks.ground_truth.surface_checks import (
        as_cube,
        grid_index,
        mirror_symmetry,
    )

    arrays = dict(gt.arrays)
    arrays["e_mm"] = np.asarray(values, dtype=float)
    from dataclasses import replace

    g = replace(gt, arrays=arrays)
    return mirror_symmetry(as_cube(g, "e_mm", grid_index(g)))["rms"]


# --------------------------------------------------------------------------
# the measurement, pinned
# --------------------------------------------------------------------------


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(MEASURED))
def test_the_measured_defect_is_pinned(name):
    g = _json(DATA)[name]
    n_improved, n_sweeps = MEASURED[name]
    assert g["n_improved"] == n_improved
    assert g["n_sweeps"] == n_sweeps
    assert g["platform"] == "CPU"
    assert g["improve_tol_kcal"] == pytest.approx(1e-3)
    if n_improved:
        # every update lowered the restrained objective by more than the
        # tolerance, which is the selection rule
        gain = np.asarray(g["per_node"]["old_objective"]) - np.asarray(
            g["per_node"]["new_objective"])
        assert gain.min() > 1e-3


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(MEASURED))
def test_the_committed_grids_are_a_fixed_point(name):
    """The same search on the regenerated grids finds nothing to improve."""
    g = _json(VERIFY)[name]
    assert g["n_improved"] == 0
    assert g["n_sweeps"] == 1
    assert g["sweep1"]["n_candidates_failed"] == 0


@pytest.mark.record_pin
def test_the_improvement_does_not_hang_on_the_tolerance():
    """Nodes improvable in sweep 1 at 1e-3 and at 3e-3 kcal/mol: flat."""
    g = _json(DATA)
    for name, (lo, hi) in {"butanol": (161, 161), "ccssco": (1367, 1359)}.items():
        sens = g[name]["sweep1"]["n_nodes_stored_minus_best_objective_above_tol"]
        assert sens["0.001"] == lo and sens["0.003"] == hi, name


# --------------------------------------------------------------------------
# the invariant it restores
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(MEASURED))
def test_e_mm_respects_the_mirror_symmetry(name):
    """``E_MM(-phi) == E_MM(phi)`` on an achiral molecule, both zeroings."""
    pytest.importorskip("rdkit", reason="the stereocentre guard needs RDKit")
    from parametrizani2.conformers import potential_stereocenters

    gt = _load(name)
    if potential_stereocenters(gt.molecule_context().mol):
        pytest.skip(f"{name} has a stereocentre")
    assert _emm_mirror_rms(gt, gt.arrays["e_mm"]) <= EMM_MIRROR_RMS_LIMIT
    typed = _load(name, zeroing="type")
    assert _emm_mirror_rms(typed, typed.arrays["e_mm"]) <= EMM_MIRROR_RMS_LIMIT


def test_the_e_mm_mirror_guard_rejects_the_superseded_ccssco():
    """The guard has power: it fails the MM side that shipped before the fix."""
    from benchmarks.ground_truth.branch_consistent_emm import load_superseded

    if not os.path.exists(os.path.join(SUPERSEDED, "ccssco_mm_side.npz")):
        pytest.skip("the superseded ccssco MM side is not in this checkout")
    gt = _load("ccssco")
    old = load_superseded("ccssco")
    rms = _emm_mirror_rms(gt, old["e_mm"])
    assert rms > 50 * EMM_MIRROR_RMS_LIMIT
    assert rms == pytest.approx(0.543, abs=0.001)


# --------------------------------------------------------------------------
# provenance: the superseded MM side is kept and the diff is exactly the fix
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n, (k, _s) in MEASURED.items() if k])
def test_the_superseded_mm_side_differs_exactly_at_the_replaced_nodes(name):
    from benchmarks.ground_truth.branch_consistent_emm import load_superseded

    if not os.path.exists(os.path.join(SUPERSEDED, f"{name}_mm_side.npz")):
        pytest.skip(f"the superseded {name} MM side is not in this checkout")
    gt = _load(name, with_geometries=True)
    old = load_superseded(name)
    rec = gt.meta["branch_consistent_emm"]
    replaced = set(int(i) for i in rec["improved_point_ids"])
    assert len(replaced) == MEASURED[name][0] == rec["n_improved"]
    pid = np.asarray(gt.arrays["point_id"])
    assert np.array_equal(pid, np.asarray(old["point_id"]))
    differs = ~np.all(
        np.asarray(gt.geometries["geom_mm"]).reshape(len(pid), -1)
        == np.asarray(old["geom_mm"]).reshape(len(pid), -1),
        axis=1,
    )
    assert set(int(p) for p in pid[differs]) == replaced
    e_differs = np.asarray(gt.arrays["e_mm"]) != np.asarray(old["e_mm"])
    assert set(int(p) for p in pid[e_differs]) == replaced
    # and every replaced node went down in the objective the minimiser minimises
    obj_new = np.asarray(gt.arrays["e_mm"]) + np.asarray(gt.arrays["e_mm_restraint"])
    obj_old = np.asarray(old["e_mm"]) + np.asarray(old["e_mm_restraint"])
    assert np.all(obj_old[differs] - obj_new[differs] > 1e-3)


@pytest.mark.parametrize("name", sorted(UNSEEN))
def test_the_unseen_identity_sidecars_follow_the_regenerated_grid(name):
    gt = _load(name)
    typed = _load(name, zeroing="type")
    for key in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
        assert np.array_equal(gt.arrays[key], typed.arrays[key]), (name, key)


# --------------------------------------------------------------------------
# what it did to the floors, with the platform switch separated out
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_platform_switch_alone_moves_no_floor():
    """Re-single-pointing the sidecar on CPU instead of OpenCL: < 1e-6."""
    g = _json(FLOORS)
    for name, rec in g.items():
        for key, d in (rec.get("deltas") or {}).items():
            assert abs(d["platform_switch"]) < 1e-6, (name, key, d)


#: ``shared`` basis minimum (DESIGN 3.2a): superseded -> branch-consistent
SHARED_FLOORS = {
    "butane": (0.0038684826653928557, 0.003868676880),
    "butanol": (0.20243576096284266, 0.187713),
    "ccssco": (1.498558, 1.025823),
    "acetanilide": (0.659075, 0.656421),
    "acetanilide24": (0.797906, 0.834473),
    "acetanilide24s8": (0.535452, 0.590517),
}


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(SHARED_FLOORS))
def test_the_shared_floor_moved_as_measured(name):
    """Tighter on butanol and ccssco; **looser** on the two 24-deg acetanilides.

    The acetanilide nodes that moved are a mirror pair where the acetyl methyl
    rotated ~60 deg into a lower MM basin; the reference side at those nodes
    still sits in the methyl basin the old MM side was in, so ``delta`` there
    now mixes two branches.  That is the reference side's defect showing
    through, not a reason to keep the higher ``E_MM``.
    """
    d = _json(FLOORS)[name]["deltas"]["shared_floor"]
    old, new = SHARED_FLOORS[name]
    assert d["superseded"] == pytest.approx(old, abs=2e-6)
    assert d["after_branch_fix"] == pytest.approx(new, abs=2e-6)


@pytest.mark.record_pin
def test_gaff2_baselines_did_not_move():
    for name, rec in _json(FLOORS).items():
        for key, d in (rec.get("deltas") or {}).items():
            if key == "gaff2_baseline":
                assert d["total"] == 0.0, name
