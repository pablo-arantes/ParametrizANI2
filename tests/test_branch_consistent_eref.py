"""The reference side and the GAFF2 baseline are branch-consistent too.

This is the fourth floor change, applied on 2026-12-09 by owner decision.
``branch_consistent_emm.py`` had made every grid's ``E_MM`` the lowest
restrained MM minimum at its node. ``reference_branch_check.py`` (Part C)
then found the same defect on the reference side. On acetanilide the
committed ``E_ref`` at 91 of 144 nodes was not the lowest constrained ANI-2x
minimum, by up to 5.49 kcal/mol.

``benchmarks/ground_truth/branch_consistent_eref.py --side ref`` fixed it.
Every node was re-optimised from its own ``geom_ref``, its ``geom_mm`` and
every grid neighbour's ``geom_ref``, until a sweep changed nothing, and the
nodes that improved by more than 0.01 kcal/mol were replaced. The 0.01 is
the measured convergence spread: butane has no non-driven rotamer, and at
1e-3 a quarter of its nodes "improve" by 0.001–0.008. Because ``geom_ref``
seeds the MM side, the MM sweep was then re-run to its fixed point, and the
type-level sidecars were rebuilt after it. Last, ``--side gaff2`` recomputed
``E_GAFF2`` with the same multi-start policy as ``E_MM``.

Measured in ``reports/data/branch_consistent_eref.json``,
``branch_consistent_emm_after_eref.json`` and
``branch_consistent_gaff2.json``. The table is in
``reports/changes/branch_consistent_eref.md``.

These tests pin:

* the measurement, and that the 0.01 tolerance sits above the restart noise
  and below the branch content;
* the invariant it restores. ``E_ref`` passes the mirror guard on **every**
  grid, the unseen ones included, and the guard rejects the superseded
  reference sides;
* provenance. Every superseded side is kept, and it differs from the
  committed one exactly at the nodes the grid's ``meta`` names. Both earlier
  states, rebuilt from the archives, are byte-identical to the grid files in
  git at ``b38e5f2`` and ``2992cff``.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

GT_DIR = os.path.join(REPO, "benchmarks", "ground_truth")
SUPERSEDED = os.path.join(GT_DIR, "superseded", "pre_eref_fix")
DATA = os.path.join(REPO, "reports", "data")
EREF = os.path.join(DATA, "branch_consistent_eref.json")
EMM2 = os.path.join(DATA, "branch_consistent_emm_after_eref.json")
VERIFY = os.path.join(DATA, "branch_consistent_emm_verify.json")
GAFF2 = os.path.join(DATA, "branch_consistent_gaff2.json")
FLOORS = os.path.join(DATA, "branch_consistent_eref_floors.json")

UNSEEN = {"acetanilide", "acetanilide24", "acetanilide24s8", "glycol"}
ALL = ("butane", "butanol", "ccssco", "acetanilide", "acetanilide24",
       "acetanilide24s8", "glycol")

#: grid -> (nodes whose E_ref was replaced, sweeps incl. the final empty one,
#: largest improvement in kcal/mol)
REF_MEASURED = {
    "butane": (0, 1, 0.0),
    "butanol": (1, 2, 0.128),
    "ccssco": (860, 5, 4.056),
    "acetanilide": (42, 2, 5.49),
    "acetanilide24": (71, 3, 9.755),
    "acetanilide24s8": (69, 3, 4.128),
    "glycol": (0, 1, 0.0),
}

#: grid -> candidate optimisations that failed in sweep 1, by reason. Only
#: ccssco had any: 16 of its 46,656 starts failed the constraint shake (the
#: start could not be brought onto the node's dihedral targets). No later
#: sweep had a failure, and every node kept at least one good candidate.
FAILED_CANDIDATES = {"ccssco": {"ref_constraint_shake_failed": 16}}

#: grid -> bound on |restart from own geometry - stored E_ref|, kcal/mol.
#: ccssco has an outlier at 9.4e-5 (the restart came out *lower*); on the
#: other six grids every node agrees to < 2e-7.
RESTART_MAX = {name: 1e-6 for name in ALL} | {"ccssco": 1e-4}

#: grid -> (nodes whose MM side the re-run replaced, sweeps)
MM_MEASURED = {name: (0, 1) for name in ALL}

#: grid -> (GAFF2 baseline before, after) -- the full change (new E_ref and
#: new E_GAFF2), from ``branch_consistent_eref_floors.json``
GAFF2_BASELINE = {
    "butane": (0.0693, 0.0697),
    "butanol": (0.7615, 0.7126),
    "ccssco": (2.6769, 2.2917),
    "acetanilide": (1.9104, 1.5534),
    "acetanilide24": (2.7501, 1.6612),
    "acetanilide24s8": (2.6294, 1.6611),
    "glycol": (1.1635, 1.1635),
}

#: grid -> (E_GAFF2 nodes that moved by more than 1e-3, sweeps incl. the final
#: empty one, largest drop in kcal/mol), from ``branch_consistent_gaff2.json``
GAFF2_MEASURED = {
    "butane": (0, 2, 0.0),
    "butanol": (244, 2, 1.004),
    "ccssco": (1406, 2, 4.990),
    "acetanilide": (2, 2, 0.091),
    "acetanilide24": (26, 2, 6.477),
    "acetanilide24s8": (26, 2, 6.477),
    "glycol": (0, 2, 0.0),
}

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


def _mirror(gt, key="e_ref"):
    from benchmarks.ground_truth.surface_checks import as_cube, grid_index, mirror_symmetry

    return mirror_symmetry(as_cube(gt, key, grid_index(gt)))


def _limit(ms):
    from tests.test_ground_truth_quality import (
        MIRROR_RMS_LIMIT_FRACTION,
        MIRROR_RMS_LIMIT_KCAL,
    )

    return max(MIRROR_RMS_LIMIT_KCAL, MIRROR_RMS_LIMIT_FRACTION * ms["energy_range"])


# --------------------------------------------------------------------------
# the measurement, pinned
# --------------------------------------------------------------------------


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL)
def test_the_reference_defect_is_pinned(name):
    g = _json(EREF)[name]
    n_moved, n_sweeps, max_gain = REF_MEASURED[name]
    assert g["n_moved"] == n_moved
    assert g["n_lower"] == n_moved and g["n_higher"] == 0
    assert g["n_sweeps"] == n_sweeps
    assert g["improve_tol_kcal"] == pytest.approx(0.01)
    failed = FAILED_CANDIDATES.get(name, {})
    assert g["sweep1"]["n_failed_candidates"] == sum(failed.values())
    assert g["sweep1"]["failure_reasons"] == failed
    assert [s["n_failed"] for s in g["sweeps"][1:]] == [0] * (n_sweeps - 1)
    assert g["n_without_any_ok_candidate"] == 0
    # the last sweep changed nothing: the committed grid is a fixed point
    assert g["sweeps"][-1]["n_updated"] == 0
    if n_moved:
        assert g["improvement"]["min"] > 0.01
        assert g["improvement"]["max"] == pytest.approx(max_gain, abs=1e-3)


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL)
def test_a_restart_from_the_committed_geometry_reproduces_the_committed_e_ref(name):
    """The control: the node's own ``geom_ref`` gives back its own ``E_ref``.

    It agrees to < 1e-6 kcal/mol on every node of six grids. On ccssco the
    largest gap is 9.4e-5 (the restart came out lower). The 95th percentile
    is < 1e-7 on every grid. Either way the control sits two orders of
    magnitude below the 0.01 tolerance. So a candidate that comes out lower
    than that from another start is a different minimum, not the same
    optimisation run again.
    """
    noise = _json(EREF)[name]["sweep1"]["restart_noise_abs"]
    assert noise["n"] > 0
    assert noise["max"] < RESTART_MAX[name]
    assert noise["p95"] < 1e-7


@pytest.mark.record_pin
def test_the_tolerance_is_above_the_convergence_spread_and_below_the_branches():
    """Why 0.01 and not the MM side's 1e-3.

    Butane has no non-driven rotamer, so it has no branch for a start to
    change. Yet at 1e-3 kcal/mol, 23 of its 36 nodes "improve" in sweep 1,
    all by less than 0.01. That is ANI-2x converged to ``fmax`` = 0.01 eV/A,
    stopping at slightly different points of one basin. At 0.01 none of them
    move. On acetanilide, the count at 0.01 and at 0.03 differ by 12 nodes
    out of 144; the floor is in §2 of the report.
    """
    g = _json(EREF)
    butane = g["butane"]["sweep1"]["n_nodes_stored_minus_best_above"]
    assert butane["0.001"] == 23 and butane["0.01"] == 0
    assert g["butane"]["nondriven_rotamers"] == []
    acet = g["acetanilide"]["sweep1"]["n_nodes_stored_minus_best_above"]
    assert acet["0.01"] == g["acetanilide"]["n_moved"] == 42
    assert acet["0.03"] == 30


# --------------------------------------------------------------------------
# the invariant it restores, and the guard's power
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL)
def test_e_ref_passes_the_mirror_guard_on_every_grid(name):
    """``test_ground_truth_quality``'s guard, extended to the unseen grids.

    Before this change three of the seven grids failed it. Those were the
    three acetanilides, at 0.4805 / 1.0049 / 0.4006 kcal/mol RMS.
    """
    pytest.importorskip("rdkit", reason="the stereocentre guard needs RDKit")
    from parametrizani2.conformers import potential_stereocenters

    gt = _load(name)
    if potential_stereocenters(gt.molecule_context().mol):
        pytest.skip(f"{name} has a stereocentre")
    ms = _mirror(gt)
    assert ms["rms"] <= _limit(ms), (name, ms)


@pytest.mark.parametrize("name,rms", [("acetanilide", 0.4805),
                                      ("acetanilide24", 1.0049),
                                      ("acetanilide24s8", 0.4006)])
def test_the_mirror_guard_rejects_the_superseded_reference_sides(name, rms):
    from benchmarks.ground_truth.branch_consistent_eref import load_superseded_state

    if not os.path.exists(os.path.join(SUPERSEDED, f"{name}_ref_side.npz")):
        pytest.skip(f"the superseded {name} reference side is not in this checkout")
    old = load_superseded_state(name, "pre_eref_fix")
    ms = _mirror(old)
    assert ms["rms"] == pytest.approx(rms, abs=5e-4)
    assert ms["rms"] > _limit(ms)


@pytest.mark.record_pin
def test_the_largest_reference_error_was_invisible_to_the_mirror_guard():
    """**The guard has a blind spot, and the worst defect sat in it.**

    acetanilide's two largest corrections, 5.49 kcal/mol at (120, 120) and
    (-120, -120), are a mirror pair, and both members were wrong by the same
    amount. A test that compares ``E(phi)`` with ``E(-phi)`` cannot see an
    error that is itself mirror-symmetric. That is the same reason
    ``md_extension.NOISE_FLOORS`` will not resolve below 0.05 kcal/mol on a
    clean mirror test.
    """
    g = _json(EREF)["acetanilide"]["per_node"]
    by_target = {tuple(t): c for t, c in zip(g["targets"], g["change"])}
    a, b = by_target[(120.0, 120.0)], by_target[(-120.0, -120.0)]
    assert a == pytest.approx(5.490, abs=2e-3)
    assert b == pytest.approx(a, abs=2e-3)


def _mirror_split(name):
    """Corrected nodes: (invisible to the mirror test, visible, self-mirror).

    "Invisible" means the node's mirror image was corrected by the same amount
    (to within 0.01), so ``E(phi) - E(-phi)`` was right before the fix.
    """
    g = _json(EREF)[name]["per_node"]
    ch = {tuple(np.round(t, 3)): c for t, c in zip(g["targets"], g["change"])}
    sym = asym = own = 0
    for t, c in ch.items():
        m = tuple(np.round(((-np.asarray(t) + 180.0) % 360.0) - 180.0, 3))
        if m == t:
            own += 1
        elif abs(c - ch.get(m, 0.0)) < 0.01:
            sym += 1
        else:
            asym += 1
    return sym, asym, own


@pytest.mark.record_pin
@pytest.mark.parametrize("name,split", [("acetanilide", (38, 2, 2)),
                                        ("acetanilide24", (64, 6, 1)),
                                        ("acetanilide24s8", (66, 2, 1)),
                                        ("ccssco", (806, 52, 2))])
def test_the_mirror_test_saw_only_a_few_of_the_off_branch_nodes(name, split):
    """The "2 defective nodes" of item 7 were 2 of 42.

    The mirror test counts a node only where it disagrees with its mirror
    image. On the three acetanilide grids, almost every corrected node had a
    mirror partner that was wrong by the same amount. Some nodes are their
    own mirror, and the test cannot see those either.
    """
    assert _mirror_split(name) == split


@pytest.mark.record_pin
def test_eight_starts_did_not_reduce_the_off_branch_count():
    """**What the 8-start grid bought was mirror symmetry, not correctness.**

    Item 9c's follow-up reported that 8 starts "more than halve" the mirror
    violation (1.0049 -> 0.4006, 5 -> 2 defective nodes). That is true of the
    visible part. The number of nodes off the lowest branch barely moved: 71
    of 225 at 4 starts, 69 at 8.
    """
    g = _json(EREF)
    assert g["acetanilide24"]["n_moved"] == 71
    assert g["acetanilide24s8"]["n_moved"] == 69
    assert _mirror_split("acetanilide24")[1] == 6
    assert _mirror_split("acetanilide24s8")[1] == 2


def _centred_diff(a, b, key):
    x = np.asarray(a.arrays[key], float)
    y = np.asarray(b.arrays[key], float)
    return (x - x.mean()) - (y - y.mean())


def test_the_two_independent_24_deg_grids_now_agree():
    """**The independent check: two builds of one surface now coincide.**

    acetanilide24 (4 starts) and acetanilide24s8 (8 starts) are the same
    molecule on the same 225 targets. They were built by separate CLI runs.
    Their MM and GAFF2 sides always agreed (to 0.0024 and 0.0054). Their
    reference sides differed by 0.650 kcal/mol RMS, max 9.71. After the fix
    they agree to 0.0003 RMS, max 0.0032, which is the convergence spread.
    Nothing in the fix compared the two grids, so this agreement is evidence
    and not construction.
    """
    from benchmarks.ground_truth.branch_consistent_eref import load_superseded_state

    new4, new8 = _load("acetanilide24"), _load("acetanilide24s8")
    assert np.array_equal(new4.arrays["target"], new8.arrays["target"])
    d = _centred_diff(new4, new8, "e_ref")
    assert np.sqrt(np.mean(d ** 2)) < 1e-3
    assert np.abs(d).max() < 0.01
    for key in ("e_mm", "e_gaff2"):
        assert np.abs(_centred_diff(new4, new8, key)).max() < 0.01, key
    if not os.path.exists(os.path.join(SUPERSEDED, "acetanilide24_ref_side.npz")):
        pytest.skip("the superseded 24 deg reference sides are not in this checkout")
    old4 = load_superseded_state("acetanilide24", "pre_eref_fix")
    old8 = load_superseded_state("acetanilide24s8", "pre_eref_fix")
    d = _centred_diff(old4, old8, "e_ref")
    assert np.sqrt(np.mean(d ** 2)) == pytest.approx(0.650, abs=2e-3)
    assert np.abs(d).max() == pytest.approx(9.71, abs=0.01)


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n in ALL if REF_MEASURED[n][0]])
def test_the_superseded_reference_side_differs_exactly_at_the_replaced_nodes(name):
    from benchmarks.ground_truth.branch_consistent_eref import REF_KEYS, superseded_path

    path = superseded_path(name, "ref")
    if not os.path.exists(path):
        pytest.skip(f"the superseded {name} reference side is not in this checkout")
    gt = _load(name, with_geometries=True)
    with np.load(path, allow_pickle=True) as z:
        old = {k: z[k] for k in z.files}
    rec = gt.meta["branch_consistent_eref"]
    replaced = set(int(i) for i in rec["improved_point_ids"])
    assert len(replaced) == REF_MEASURED[name][0] == rec["n_improved"]
    pid = np.asarray(gt.arrays["point_id"])
    assert np.array_equal(pid, old["point_id"])
    for key in REF_KEYS + ("geom_ref",):
        new = gt.geometries[key] if key == "geom_ref" else gt.arrays[key]
        a = np.asarray(new).reshape(len(pid), -1)
        b = np.asarray(old[key]).reshape(len(pid), -1)
        same = np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=1)
        assert set(int(p) for p in pid[~same]) <= replaced, key
        if key in ("e_ref", "geom_ref"):
            assert set(int(p) for p in pid[~same]) == replaced, key
    # and every replaced node went down by more than the tolerance
    d = np.asarray(old["e_ref"], float) - np.asarray(gt.arrays["e_ref"], float)
    rows = np.isin(pid, sorted(replaced))
    assert np.all(d[rows] > 0.01)


@pytest.mark.parametrize("name", ALL)
def test_the_mm_rerun_moved_exactly_the_nodes_measured(name):
    """The MM re-run on the new ``geom_ref`` seeds, pinned per grid.

    It improved no node on any grid, so it wrote nothing. Where it improves
    nothing, it writes nothing. The grid's MM side (index
    level, with its geometry) is then byte-identical to the one committed at
    ``b38e5f2``, the third change's fixed point.
    """
    from benchmarks.ground_truth.branch_consistent_emm import grid_root
    from benchmarks.ground_truth.branch_consistent_eref import STATES

    g = _json(EMM2)[name]
    n_improved, n_sweeps = MM_MEASURED[name]
    assert g["n_improved"] == n_improved
    assert g["n_sweeps"] == n_sweeps
    if n_improved:
        return
    gt = _load(name, with_geometries=True)
    assert "branch_consistent_emm_pre_eref_fix" not in gt.meta
    root = grid_root(name)
    table = _git_npz(STATES["pre_eref_fix"], os.path.join(root, f"{name}_grid.npz"))
    for key in ("e_mm", "e_mm_restraint", "angles_mm", "mm_angle_error_deg", "ok"):
        assert np.array_equal(np.asarray(table[key]), np.asarray(gt.arrays[key]),
                              equal_nan=np.asarray(table[key]).dtype.kind == "f"), key
    geoms = _git_npz(STATES["pre_eref_fix"], os.path.join(root, f"{name}_geoms.npz"))
    assert np.array_equal(geoms["geom_mm"], gt.geometries["geom_mm"])


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL)
def test_the_mm_side_is_still_a_fixed_point(name):
    g = _json(VERIFY)[name]
    assert g["n_improved"] == 0
    assert g["n_sweeps"] == 1


def _git_npz(commit, path):
    try:
        blob = subprocess.run(
            ["git", "-C", REPO, "show", f"{commit}:{os.path.relpath(path, REPO)}"],
            check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {commit} is not available here")
    with np.load(io.BytesIO(blob), allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


@pytest.mark.parametrize("tag", ["pre_eref_fix", "pre_branch_fix"])
@pytest.mark.parametrize("name", ALL)
def test_the_earlier_states_rebuild_exactly_from_the_archives(name, tag):
    """``load_superseded_state`` is the grid as committed at that commit.

    It is checked array for array against git. The index-level table and the
    geometries are checked at both states. At ``pre_eref_fix`` the type-level
    sidecar is checked as well. At ``pre_branch_fix`` it is checked only where
    an MM archive exists: butane and glycol had none, and butane's sidecar
    also moved by the platform switch (~1e-7).
    """
    from benchmarks.ground_truth.branch_consistent_eref import (
        STATES,
        load_superseded_state,
    )
    from benchmarks.ground_truth.branch_consistent_emm import grid_root

    commit = STATES[tag]
    root = grid_root(name)
    gt = load_superseded_state(name, tag, with_geometries=True)
    table = _git_npz(commit, os.path.join(root, f"{name}_grid.npz"))
    for k, v in table.items():
        if k == "meta_json":
            continue
        assert np.array_equal(np.asarray(v), np.asarray(gt.arrays[k]),
                              equal_nan=np.asarray(v).dtype.kind == "f"), (name, tag, k)
    geoms = _git_npz(commit, os.path.join(root, f"{name}_geoms.npz"))
    for k in ("geom_ref", "geom_mm"):
        assert np.array_equal(geoms[k], gt.geometries[k]), (name, tag, k)
    has_mm = os.path.exists(os.path.join(GT_DIR, "superseded", tag, f"{name}_mm_side.npz"))
    if tag == "pre_eref_fix" or has_mm:
        typed = load_superseded_state(name, tag, zeroing="type")
        side = _git_npz(commit, os.path.join(root, f"{name}_emm_typelevel.npz"))
        for k in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
            assert np.array_equal(np.asarray(side[k]), np.asarray(typed.arrays[k]),
                                  equal_nan=True), (name, tag, k)


# --------------------------------------------------------------------------
# E_GAFF2: the same multi-start policy as E_MM
# --------------------------------------------------------------------------


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL)
def test_the_gaff2_column_is_reproduced_from_its_stored_geometry(name):
    """``geom_gaff2`` is new. A restart from it gives back ``E_GAFF2`` (control)."""
    g = _json(GAFF2)[name]
    assert g["n_without_any_ok_candidate"] == 0
    assert g["sweeps"][-1]["n_updated"] == 0
    with np.load(os.path.join(
            os.path.join(GT_DIR, "unseen") if name in UNSEEN else GT_DIR,
            f"{name}_geoms.npz"), allow_pickle=True) as z:
        assert "geom_gaff2" in z.files
        assert np.all(np.isfinite(z["geom_gaff2"]))


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL)
def test_the_gaff2_column_moved_as_measured(name):
    """Every move was downwards, and the column is now mirror-clean.

    ccssco's ``E_GAFF2`` had never been made branch-consistent: its mirror
    violation was 0.5456 kcal/mol, the same defect the third change removed
    from ``E_MM`` (0.5436). 1406 of its 5832 nodes moved, and the violation
    is now 0.0007.
    """
    g = _json(GAFF2)[name]
    n_moved, n_sweeps, max_gain = GAFF2_MEASURED[name]
    assert g["n_moved"] == g["n_lower"] == n_moved
    assert g["n_higher"] == 0
    assert g["n_sweeps"] == n_sweeps
    if n_moved:
        assert g["improvement"]["max"] == pytest.approx(max_gain, abs=1e-3)
    ms = g["mirror_symmetry"]
    assert ms["e_gaff2_after"]["rms"] < 0.002
    if name == "ccssco":
        assert ms["e_gaff2_before"]["rms"] == pytest.approx(0.5456, abs=5e-4)


@pytest.mark.parametrize("name", ALL)
def test_the_gaff2_baseline_moved_as_measured(name):
    d = _json(FLOORS)[name]["deltas"]["gaff2_baseline"]
    old, new = GAFF2_BASELINE[name]
    assert d["before"] == pytest.approx(old, abs=2e-4)
    assert d["after"] == pytest.approx(new, abs=2e-4)
    gt = _load(name)
    assert float(gt.gaff2_baseline_rmse()) == pytest.approx(new, abs=2e-4)
