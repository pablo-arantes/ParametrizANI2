"""The item 7 grids, under the same guards as the shipped ones.

``tests/test_ground_truth_quality.py`` parametrizes over
``loader.available()``, which scans only the top level of
``benchmarks/ground_truth/``.  The item 7 grids live in
``benchmarks/ground_truth/unseen/`` -- deliberately, because two of those
tests require every grid in the top level to also have a superseded
single-start twin, which a new grid cannot have.  So the guards are applied
here explicitly instead, and the measured values are pinned as numbers rather
than described in prose.

**The headline is a negative result and it is pinned as one.**  At 30 deg with
the shipped ``n_starts = 4``, the acetanilide grid breaks the mirror symmetry
of an achiral molecule by 0.48 kcal/mol RMS -- which would *fail*
``MIRROR_RMS_LIMIT_KCAL`` if it were a shipped grid -- and the whole violation
comes from 2 of its 144 nodes, which sit on the wrong branch of a coordinate
nothing drives.  These tests assert that characterisation (2 nodes, not
diffuse noise) and that the floor is nevertheless basis-limited rather than
reference-limited, because that is what makes the grid usable for item 8's
*paired* comparisons while unusable for an absolute claim below ~0.5 kcal/mol.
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

UNSEEN_DIR = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
#: The item 7 / item 9c measurements these tests pin. The record was last
#: written on 2026-11-26, so it describes the grids before the MM-side
#: branch fix (31d4abb) and the reference-side fix (the fourth floor
#: change). It is kept under this name since
#: ``unseen_grid_checks.json`` was regenerated on the current grids
#: (reports/changes/branch_consistent_eref.md).
CHECKS_JSON = os.path.join(
    REPO, "reports", "data", "unseen_grid_checks_pre_branch_fix.json"
)
CHECKS_JSON_NOW = os.path.join(REPO, "reports", "data", "unseen_grid_checks.json")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(UNSEEN_DIR),
    reason="the item 7 grids are not in this checkout",
)


def _grids():
    if not os.path.isdir(UNSEEN_DIR):
        return []
    from benchmarks.ground_truth.loader import available

    return available(UNSEEN_DIR)


def _load(name, **kw):
    from benchmarks.ground_truth.loader import load_ground_truth

    return load_ground_truth(name, root=UNSEEN_DIR, **kw)


def _checks(name):
    if not os.path.isfile(CHECKS_JSON):
        pytest.skip("benchmarks/unseen/check_grid.py has not been run here")
    with open(CHECKS_JSON) as fh:
        data = json.load(fh)
    if name not in data.get("grids", {}):
        pytest.skip(f"no recorded checks for {name}")
    return data["grids"][name]


# --------------------------------------------------------------------------
# the grids are what they claim to be
# --------------------------------------------------------------------------


def test_the_unseen_grids_are_not_picked_up_as_shipped_grids():
    """They must stay out of ``loader.available()``'s top-level scan.

    If this fails, `test_shipped_grid_is_multi_start_and_the_old_one_is_kept`
    starts demanding a `singlestart/` twin for a grid that never had one.
    """
    from benchmarks.ground_truth.loader import available

    top = available()
    for name in _grids():
        assert name not in top, (
            f"{name} is visible as a shipped grid; it belongs in unseen/"
        )


@pytest.mark.parametrize("name", _grids())
def test_grid_is_a_complete_torus(name):
    from benchmarks.ground_truth.surface_checks import grid_index

    idx = grid_index(_load(name))
    assert idx["complete"] is True
    assert idx["n_duplicated_nodes"] == 0
    assert idx["n_missing_nodes"] == 0
    assert idx["any_node_at_plus_180"] is False
    assert idx["rows_in_c_order"] is True


@pytest.mark.parametrize("name", _grids())
def test_every_node_is_usable(name):
    """The item 7 runs had no failed point; a regression would be news."""
    gt = _load(name)
    assert int(np.sum(gt.mask())) == gt.n_points


@pytest.mark.parametrize("name", _grids())
def test_grid_records_its_provenance(name):
    gt = _load(name)
    geom = gt.meta.get("geometry") or {}
    assert "multi-start" in str(geom.get("strategy"))
    assert int(geom["n_starts"]) >= 4
    assert "parametrizani2 fit" in str(gt.meta.get("built_by"))
    # the instance list is the one that matches what mm.py zeroed
    assert gt.meta["instance_level"] == "atom_type_bond"
    assert gt.meta["zeroing"] == "atom_index" or gt.meta["zeroing"] == "atom_types"


@pytest.mark.parametrize("name", _grids())
def test_instance_quartets_reproduce_the_stored_angles(name):
    """The DESIGN 5.2 keying check, measured on the stored geometries."""
    pytest.importorskip("rdkit")
    from parametrizani2.topology import measure_dihedrals

    gt = _load(name, with_geometries=True)
    q = [tuple(int(x) for x in row) for row in gt.instance_quartets()]
    stored = np.asarray(gt.arrays["angles_instances_mm"], dtype=float)
    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    usable = np.flatnonzero(gt.mask())
    rng = np.random.default_rng(20261124)
    for i in rng.choice(usable, size=min(12, usable.size), replace=False):
        measured = measure_dihedrals(geoms[i], q)
        for j, (m, s) in enumerate(zip(measured, stored[i])):
            if np.isfinite(m) and np.isfinite(s):
                err = abs((m - s + 180.0) % 360.0 - 180.0)
                assert err < 0.5, f"{name}: column {j} ({q[j]}) is mis-keyed"


@pytest.mark.parametrize("name", _grids())
def test_the_type_level_sidecar_is_an_identity_copy(name):
    """It exists only so ``zeroing="type"`` loads; it must change nothing.

    The shipped ``mm.py`` zeroes at the atom-type level already, so a *real*
    sidecar would be a recomputation of the same surface.  Asserting the
    identity keeps anyone from reading a difference into it later.
    """
    base = _load(name)
    typed = _load(name, zeroing="type")
    assert typed.meta["type_level_emm"]["identity_sidecar"] is True
    assert np.allclose(
        np.asarray(base.arrays["e_mm"], float),
        np.asarray(typed.arrays["e_mm"], float),
        equal_nan=True,
    )
    assert np.array_equal(base.instance_quartets(), typed.instance_quartets())


# --------------------------------------------------------------------------
# the mirror-symmetry guard: the honest negative result
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", _grids())
def test_the_molecules_are_achiral_so_the_guard_applies(name):
    pytest.importorskip("rdkit")
    from parametrizani2.conformers import potential_stereocenters

    gt = _load(name)
    assert potential_stereocenters(gt.molecule_context().mol) == set()


@pytest.mark.record_pin
def test_acetanilide_mirror_violation_is_two_bad_nodes_not_noise():
    """Pinned as measured: 0.48 kcal/mol RMS, all of it from 2 of 144 nodes.

    ``n_starts = 4`` is the shipped default and
    ``reports/conformer_benchmark.md`` validates it at d=2 -- on butanol, a
    10-atom molecule with one hydroxyl rotamer.  On a 19-atom drug-like
    fragment at a 30 deg step it leaves individual nodes on the wrong branch.
    The violation is 64x the rebuilt butanol grid's 0.0075 and 3.8x the ccssco
    grid's 0.1248, and it is **not** diffuse: 2 discordant mirror pairs out of
    70, worst excess 3.12 kcal/mol.
    """
    checks = _checks("acetanilide")
    ms = checks["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    mp = checks["mirror_pairs"]
    assert ms["rms"] == pytest.approx(0.4805, abs=0.01)
    assert ms["max_abs"] == pytest.approx(3.121, abs=0.02)
    # would fail the shipped guard, which is the point
    from tests.test_ground_truth_quality import (
        MIRROR_RMS_LIMIT_FRACTION,
        MIRROR_RMS_LIMIT_KCAL,
    )

    limit = max(
        MIRROR_RMS_LIMIT_KCAL, MIRROR_RMS_LIMIT_FRACTION * ms["energy_range"]
    )
    assert ms["rms"] > limit
    # and it is a handful of nodes, not a noisy surface
    assert mp["n_discordant_pairs"] <= 3
    assert mp["n_defective_nodes"] <= 3
    assert mp["n_pairs"] >= 70


@pytest.mark.record_pin
def test_acetanilide_floor_is_basis_limited_not_reference_limited():
    """Dropping the 2 defective nodes moves the floor by < 0.05 kcal/mol.

    This is what licenses item 8's use of the grid: a reference defect that
    does not move the floor cannot drive a *paired* comparison between two
    sampling modes or two tolerances on the same grid.  It still rules out any
    absolute claim at the 0.5 kcal/mol level.
    """
    mp = _checks("acetanilide")["mirror_pairs"]
    floors = _checks("acetanilide")["floors"]
    assert abs(
        mp["floor_without_defective_gaff"] - floors["gaff"]["shared_consistent"]["rmse"]
    ) < 0.06


# --------------------------------------------------------------------------
# the n=6 alias at a 30 deg step
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", _grids())
def test_each_grid_records_whether_its_own_step_aliases_the_basis(name):
    """Every grid carries the CLI's own alias verdict, and it is the truth.

    **Re-measured (pre-audit item 9c).**  This test was
    ``test_the_30_deg_grid_aliases_n6_and_says_so`` and asserted
    ``rep.clean is False`` for *every* grid in ``unseen/``, which was correct
    while every grid there was at 30 deg: ``6 * 30 = 180``, so ``sin(6 phi)``
    is zero at every node and the ``n = 6`` phase is unrecoverable.  Item 9c
    added ``acetanilide24``, the same molecule at the coarsest **alias-free**
    step, so the assertion is now keyed on the step rather than assumed.
    The 30 deg coverage is not weakened -- it is the ``is False`` branch
    below, which still runs for ``acetanilide`` and ``glycol``, still checks
    the message names ``n = 6``, and still checks the grid's stored
    ``alias_report``.  What is new is the other branch: an alias-free grid
    must say so, in its metadata, for the same reason.
    """
    from parametrizani2.sampling import alias_report, coarsest_alias_free_step
    from parametrizani2.types import FitSettings

    gt = _load(name)
    rep = alias_report(gt.step_deg, FitSettings().periodicities)
    assert coarsest_alias_free_step(FitSettings().periodicities) == 24.0
    if abs((6.0 * gt.step_deg) % 180.0) < 1e-9:
        assert rep.clean is False
        assert "n=6" in rep.message() or "sin(6" in rep.message()
        # the grid records the CLI's own alias report, so a reader cannot miss it
        assert gt.meta["alias_report"]["clean"] is False
    else:
        # at an alias-free step the basis is fully identifiable, and the grid
        # must record *that* rather than inherit a stale warning
        assert rep.clean is True, rep.message()
        assert gt.step_deg <= coarsest_alias_free_step(FitSettings().periodicities)
        assert gt.meta["alias_report"]["clean"] is True


@pytest.mark.record_pin
def test_the_alias_puts_unconstrained_amplitude_in_the_exported_model():
    """The alias bites the fit, not only the grid, and this measures by how much.

    At ``phi = k * 30`` the AMBER term ``PK (1 + cos(6 phi - PHASE))`` shows
    only ``cos(PHASE)``: ``cos(180 k - PHASE) = (-1)^k cos(PHASE)``.  At the
    mid-points ``phi = 15 + k * 30`` it shows only ``sin(PHASE)``.  So
    ``PK |sin(PHASE)|`` is an excursion of the **exported force field** that a
    30 deg grid can neither fit nor score.

    Measured on acetanilide: the least-squares solution does push every n=6
    phase to within 5 deg of the identifiable axis, but the ``shared``-mode
    n=6 amplitudes are large (PK up to 16.5 kcal/mol, summed over instances),
    so 5 deg of residual phase still leaves **0.4-0.8 kcal/mol per parameter
    set and ~2.5 kcal/mol in total** unconstrained -- three times the
    full-grid floor it is fitted against.  That is the concrete reason a 30 deg
    step is the wrong grid for the shipped basis, and why the alias-free
    control ``--periodicities 1,2,3,4`` is run alongside it in item 8.
    """
    ac = _checks("acetanilide")["alias_cost"]
    assert ac["n6_terms_kept"] >= 1
    # the phases are on the identifiable axis ...
    for term in ac["terms"]:
        assert min(
            abs(term["phase_deg"]), abs(term["phase_deg"] - 180.0),
            abs(term["phase_deg"] - 360.0),
        ) < 5.0
    # ... and yet the unconstrained amplitude is of the order of the floor
    assert ac["total_unconstrained_amplitude"] > 1.0
    assert ac["total_unconstrained_amplitude"] == pytest.approx(2.45, abs=0.3)


@pytest.mark.record_pin
def test_glycol_grid_is_clean_and_the_contrast_is_the_molecule():
    """The d=3 grid is clean; the d=2 one is not. Both have 0 rotamers.

    This pins the item 7 finding that neither ``d`` nor the non-driven rotamer
    count predicts branch risk -- which matters because the rotamer count is
    the input to DESIGN 4.1's ``recommended_n_starts`` scaling rule, so that
    rule would prescribe the fewest starts for exactly the molecule that
    needed more.
    """
    gly = _checks("glycol")
    ace = _checks("acetanilide")
    gms = gly["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    ams = ace["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    assert gly["surface_checks"]["d"] == 3
    assert ace["surface_checks"]["d"] == 2
    # the d=3 grid is clean: better than the shipped butanol d=2 grid (0.0075)
    assert gms["rms"] < 0.005
    assert gly["mirror_pairs"]["n_discordant_pairs"] == 0
    # the d=2 grid is not
    assert ams["rms"] > 10 * gms["rms"]
    # and neither molecule has a non-driven rotamer to blame it on
    assert gly["rotamers"]["nondriven_rotamer_quartets"] == []
    assert ace["rotamers"]["nondriven_rotamer_quartets"] == []
