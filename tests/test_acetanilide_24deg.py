"""Item 9c: acetanilide regenerated at the alias-free 24 deg step.

Three questions, pinned as numbers rather than described in prose:

1. **Did the step remove the alias?**  Unambiguously yes.  The 30 deg grid
   leaves ``PK |sin(PHASE)|`` = 2.4543 kcal/mol of amplitude that no node can
   see, carried by ``n = 6`` terms whose ``PK`` runs to 16.5 kcal/mol.  At 24
   deg no periodicity of the ``gaff`` basis is aliased at all, and the fitted
   ``n = 6`` amplitudes collapse from 52.1 kcal/mol summed to 1.8.  (Those
   numbers come from ``unseen_grid_checks.json``, which describes the pre-fix
   grids and was not regenerated.  **Re-measured 2026-12-09 (branch-consistency
   fix + 7/6 export decimals):** in the regenerated exports the 30 deg ridged
   frcmod leaves 0.287 kcal/mol unconstrained (was 2.397) and carries 3.14
   kcal/mol of summed ``n = 6`` ``PK`` (was 50.86), less than the 24 deg
   export's 7.27 (was 1.27), so the collapse is no longer visible in what the
   package ships.)

2. **Did the reference get better?**  No -- it got *worse*, and these tests
   say so.  The 24 deg grid breaks the mirror symmetry of an achiral molecule
   by 1.0049 kcal/mol RMS against 0.4805 at 30 deg, from 5 of 225 nodes
   against 2 of 144, with a worst excess of 9.756 against 3.121 kcal/mol.  So
   the experiment does **not** disentangle the alias from the branch error.
   What makes the inference survive is the direction: the reference degraded
   while the dynamics improved.

3. **Did the MD get better?**  Not any more.  Before the branch-consistency
   fix, on the published single-replica protocol at a 300 K target, the
   ridged export went from 354.1 K to 320.6 K (outside the 15% band to inside
   it) and the raw export from 352.0 K to 418.9 K (further outside).
   **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
   the 30 deg exports are now inside the band themselves (ridged 309.5 K, raw
   322.1 K); at 24 deg the ridged export reads 311.8 K and the raw one 397.0
   K, the only leg outside the band.  Over 48 paired replicas the 24 deg
   ridged export is now 11.6 K *hotter* than the 30 deg one (t = +3.65),
   where it was 12.2 K cooler (t = -3.37), so the 24 deg step no longer
   improves the shipped force field's dynamics; only 24 deg with 8 starts
   does (ratio 0.990 against 1.055 at 30 deg).
   **Re-measured 2026-12-10 (fourth floor change: the reference side made
   branch-consistent, reports/changes/branch_consistent_eref.md):** it does
   again.  On the single replica the 24 deg ridged export reads 300.6 K
   against 330.9 K at 30 deg (raw 365.4 against 311.9 K, the raw 24 deg leg
   still the only one outside the band); over 48 paired replicas it is 30.5
   K *cooler* than the 30 deg one (t = -8.76), with 1 of 48 replicas
   outside the band, level with GAFF2.  But the 30 deg export no longer
   carries aliased amplitude (0.0041 kcal/mol unconstrained, one ``n = 6``
   term of 1.01 kcal/mol), so the improvement can no longer be credited to
   removing the alias.

Everything that reads a measurement reads it from ``reports/data/`` and skips
when it is absent, as the rest of the benchmark tests do.  The arithmetic
tests need nothing at all.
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

DATA = os.path.join(REPO, "reports", "data")
#: The item 7 / item 9c measurements these tests pin. The record was last
#: written on 2026-11-26, so it describes the grids before the MM-side
#: branch fix (b3f46a5) and the reference-side fix (the fourth floor
#: change). It is kept under this name since
#: ``unseen_grid_checks.json`` was regenerated on the current grids
#: (reports/changes/branch_consistent_eref.md).
CHECKS_JSON = os.path.join(DATA, "unseen_grid_checks_pre_branch_fix.json")
CHECKS_JSON_NOW = os.path.join(DATA, "unseen_grid_checks.json")
MD24_JSON = os.path.join(DATA, "item9c_md_acetanilide24.json")
MD30_JSON = os.path.join(DATA, "item9c_md_acetanilide30_replicas.json")
TOPOLOGY = os.path.join(REPO, "benchmarks", "ground_truth", "topology")

#: the thermostat band item 9b judges on: 15% of the target
BAND = 0.15
TARGET_K = 300.0


def _checks(name):
    if not os.path.isfile(CHECKS_JSON):
        pytest.skip("benchmarks/unseen/check_grid.py has not been run here")
    with open(CHECKS_JSON) as fh:
        data = json.load(fh)
    if name not in data.get("grids", {}):
        pytest.skip(f"no recorded grid checks for {name}")
    return data["grids"][name]


def _md(path):
    if not os.path.isfile(path):
        pytest.skip(f"{os.path.relpath(path, REPO)} has not been measured here")
    with open(path) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# the two molecules are the same molecule
# --------------------------------------------------------------------------


def test_acetanilide24_differs_from_acetanilide_only_in_the_step():
    """The comparison is only worth making if nothing else moved.

    ``UnseenMolecule`` is frozen, so the 24 deg entry had to be a *new* one;
    this asserts it is a copy in every field but ``step_deg``, which is what
    makes the pair a controlled experiment rather than two molecules.
    """
    from benchmarks.unseen.molecules import MOLECULES

    a, b = MOLECULES["acetanilide"], MOLECULES["acetanilide24"]
    assert a.smiles == b.smiles
    assert a.dihedrals == b.dihedrals
    assert a.labels == b.labels
    assert a.d == b.d == 2
    assert (a.step_deg, b.step_deg) == (30.0, 24.0)
    assert (a.n_nodes, b.n_nodes) == (144, 225)


def test_the_two_grids_were_computed_on_the_same_gaff2_topology():
    """Same atom order, same AM1-BCC charges, same bonds, same frcmod.

    Measured when the 24 deg run finished: ``max |dq| = 0.0`` and the two
    ``parmchk2`` frcmods are byte-identical.  If this ever fails, the 30-vs-24
    deg comparison has a second variable in it and the MD legs are no longer
    the same force field with different torsions.
    """
    from parametrizani2.mm import read_prmtop_atom_types
    from parametrizani2.topology import read_mol2

    for name in ("acetanilide", "acetanilide24"):
        for ext in ("prmtop", "mol2", "frcmod"):
            path = os.path.join(TOPOLOGY, f"{name}.{ext}")
            if not os.path.isfile(path):
                pytest.skip(f"{name}.{ext} is not in this checkout")

    a = read_mol2(os.path.join(TOPOLOGY, "acetanilide.mol2"))
    b = read_mol2(os.path.join(TOPOLOGY, "acetanilide24.mol2"))
    assert list(a.atom_types) == list(b.atom_types)
    assert [tuple(x) for x in a.bonds] == [tuple(x) for x in b.bonds]
    assert np.allclose(np.asarray(a.charges, float), np.asarray(b.charges, float))
    assert [str(t) for t in read_prmtop_atom_types(
        os.path.join(TOPOLOGY, "acetanilide.prmtop"))] == [
        str(t) for t in read_prmtop_atom_types(
            os.path.join(TOPOLOGY, "acetanilide24.prmtop"))]
    with open(os.path.join(TOPOLOGY, "acetanilide.frcmod")) as fh:
        first = fh.read()
    with open(os.path.join(TOPOLOGY, "acetanilide24.frcmod")) as fh:
        second = fh.read()
    assert first == second


# --------------------------------------------------------------------------
# DESIGN 3.9 arithmetic: which steps alias the shipped basis
# --------------------------------------------------------------------------


def test_the_alias_free_steps_of_the_gaff_basis_are_what_design_39_says():
    """5, 10, 12, 15, 18, 20, 24 are clean; 30, 36, 40, 45, 60 are not.

    Pure arithmetic on the step, so it needs no data and no chemistry.  It
    pins the reason 24 deg was the step chosen: it is the **coarsest** clean
    one, i.e. the cheapest grid that identifies the whole basis.
    """
    from benchmarks.unseen.check_grid import (
        alias_free_subset,
        aliased_periodicities,
    )
    from parametrizani2.sampling import coarsest_alias_free_step
    from parametrizani2.types import FitSettings

    basis = tuple(sorted(FitSettings().periodicities))
    assert basis == (1, 2, 3, 4, 6)
    assert coarsest_alias_free_step(basis) == 24.0
    for step in (5.0, 10.0, 12.0, 15.0, 18.0, 20.0, 24.0):
        assert alias_free_subset(step) == basis, step
    for step in (30.0, 36.0, 40.0, 45.0, 60.0):
        assert alias_free_subset(step) != basis, step
    # and the 30 deg case is specifically the vanishing n=6 sine
    assert 6 in aliased_periodicities(30.0)
    assert 6 not in aliased_periodicities(24.0)
    assert aliased_periodicities(24.0) == (15,)


# --------------------------------------------------------------------------
# the grid's own quality, before any fitting
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_24_deg_grid_is_complete_and_has_no_failed_node():
    checks = _checks("acetanilide24")
    sc = checks["surface_checks"]
    assert sc["d"] == 2
    assert sc["step_deg"] == 24.0
    assert sc["n_points"] == 225
    assert sc["n_usable"] == 225
    assert sc["n_failed"] == 0
    assert sc["indexing"]["complete"] is True
    assert "multi-start" in str(sc["strategy"])


@pytest.mark.record_pin
def test_the_24_deg_grid_also_fails_the_mirror_guard_and_by_more():
    """**The confound, pinned as a number.**  1.0049 RMS against 0.4805.

    acetanilide is achiral, so ``E(-phi) = E(phi)`` must hold node for node
    and the guard of ``tests/test_ground_truth_quality.py`` applies.  The 30
    deg grid fails it at 0.4805 kcal/mol RMS (limit 0.178) from 2 of 144
    nodes.  Changing the step to 24 deg did **not** fix that and made it
    worse: 1.0049 RMS, max 9.756, 5 of 225 nodes, 5 discordant pairs of 112.

    So any improvement measured downstream of this grid cannot be attributed
    to the step alone -- the alias and the branch error are both different
    between the two grids.  The one thing the direction does rule out is the
    reverse explanation: a reference that got *worse* cannot be the reason
    the dynamics got better.
    """
    new = _checks("acetanilide24")
    old = _checks("acetanilide")
    nms = new["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    oms = old["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    from tests.test_ground_truth_quality import (
        MIRROR_RMS_LIMIT_FRACTION,
        MIRROR_RMS_LIMIT_KCAL,
    )

    limit = max(
        MIRROR_RMS_LIMIT_KCAL, MIRROR_RMS_LIMIT_FRACTION * nms["energy_range"]
    )
    assert nms["rms"] == pytest.approx(1.0049, abs=0.02)
    assert nms["max_abs"] == pytest.approx(9.756, abs=0.05)
    assert nms["rms"] > limit, "a 24 deg grid that passed the guard would be news"
    # worse than the 30 deg grid, not better
    assert nms["rms"] > oms["rms"]
    assert nms["max_abs"] > oms["max_abs"]
    # and still a handful of nodes rather than a noisy surface
    mp = new["mirror_pairs"]
    assert mp["n_defective_nodes"] == 5
    assert mp["n_pairs"] >= 112
    assert mp["n_discordant_pairs"] == 5


@pytest.mark.record_pin
def test_the_worst_defective_node_is_beyond_the_generators_own_branch_gap():
    """9.756 kcal/mol of mirror excess against a 4.126 largest branch gap.

    ``gen_branch_gap`` is the energy gap between the start that won a node and
    the best *other* start, so it is what ``n_starts = 4`` could see.  A
    mirror excess larger than any recorded gap means that at that node every
    one of the four starts missed the lower branch, and the generator had no
    signal that anything was wrong.  That is why the defect does not show up
    as a failed point.
    """
    checks = _checks("acetanilide24")
    gen = checks["generator"]
    if not gen.get("available"):
        pytest.skip("the fit store for acetanilide24 is not in this checkout")
    assert gen["branch_gap"]["max"] == pytest.approx(4.126, abs=0.02)
    assert checks["mirror_pairs"]["max_pair_diff"] > gen["branch_gap"]["max"]
    # the surface is otherwise clean: the median gap is numerical zero
    assert gen["branch_gap"]["median"] < 1e-6
    assert gen["branch_gap"]["frac_above_0.05"] < 0.02


@pytest.mark.record_pin
def test_neither_grid_has_a_non_driven_rotamer_to_blame():
    """Same molecule, so the rotamer count cannot explain the difference.

    The non-driven-rotamer coverage guard is *reported* rather than skipped
    silently on these grids: both molecules have no non-driven rotamer at all
    (the acetyl methyl is a symmetric terminal rotor and is correctly
    excluded), which is why DESIGN 4.1's ``recommended_n_starts(n_rotamers)``
    would prescribe the fewest starts for the molecule that needs most.
    """
    for name in ("acetanilide", "acetanilide24"):
        rot = _checks(name)["rotamers"]
        assert rot["nondriven_rotamer_quartets"] == []
        assert rot["potential_stereocenters"] == []


@pytest.mark.record_pin
def test_the_24_deg_floor_is_reference_limited_unlike_the_30_deg_one():
    """Dropping the defective nodes moves this floor by 0.31, not by 0.04.

    The companion of ``test_acetanilide_floor_is_basis_limited_not_reference_
    limited`` in ``tests/test_unseen_grids.py``, and the opposite result.  On
    the 30 deg grid dropping the 2 bad nodes moves the ridge-off ``shared``
    floor from 0.7806 to 0.8235 -- less than 0.06, which is what licenses that
    grid for absolute statements at the 0.5 kcal/mol level.  On the 24 deg
    grid dropping the 5 bad nodes moves it from 0.8484 to 0.5362, a 37%
    change, so this grid's floor is substantially set by its own reference
    error and no absolute claim below ~1 kcal/mol is supportable on it.

    Both numbers are the ``_unridged`` ones, i.e. measured with
    ``gtfit.FLOOR_SETTINGS_OVERRIDES`` (penalty off), which is the only
    setting comparable with ``floors()``.
    """
    new, old = _checks("acetanilide24"), _checks("acetanilide")
    n_floor = new["floors"]["gaff"]["shared_consistent"]["rmse"]
    o_floor = old["floors"]["gaff"]["shared_consistent"]["rmse"]
    assert n_floor == pytest.approx(0.8484, abs=0.01)
    assert o_floor == pytest.approx(0.7806, abs=0.01)
    n_drop = new["mirror_pairs"]["floor_without_defective_gaff_unridged"]
    o_drop = old["mirror_pairs"]["floor_without_defective_gaff_unridged"]
    assert n_drop == pytest.approx(0.5362, abs=0.02)
    assert o_drop == pytest.approx(0.8235, abs=0.02)
    assert abs(o_drop - o_floor) < 0.06
    assert abs(n_drop - n_floor) > 0.25


@pytest.mark.record_pin
def test_the_ridge_off_sensitivity_is_the_published_number():
    """Guard on the field this project's reports actually quote.

    **Convention decided while item 9c ran** (coordinator, ``8911955``): the
    un-suffixed ``floor_without_defective_*`` is the **ridge-off** one,
    because it is a floor sensitivity and is only meaningful against a floor
    measured the same way (``gtfit.FLOOR_SETTINGS_OVERRIDES``); ``_unridged``
    is an identical alias and the production-ridge variant is ``_ridged``.

    The observation that forced the decision is kept here because it is the
    reason the guard exists: the field had come to be *recomputed* with
    ``ridge_auto=True`` while every value stored in ``reports/data/`` predates
    that flag and is therefore ridge-off, so regenerating the JSON would have
    moved acetanilide's published 0.8235 / 0.9571 to 0.9430 / 1.0832 and
    broken ``test_acetanilide_floor_is_basis_limited_not_reference_limited``
    **with no change to the underlying data**.
    """
    mp = _checks("acetanilide")["mirror_pairs"]
    assert mp["floor_without_defective_gaff_unridged"] == pytest.approx(
        0.8235, abs=0.02
    )
    assert mp["floor_without_defective_alias_free_unridged"] == pytest.approx(
        0.9571, abs=0.02
    )
    # the published number IS the ridge-off one, and under the decided
    # convention the un-suffixed field is that same measurement
    assert mp["floor_without_defective_gaff"] == pytest.approx(
        mp["floor_without_defective_gaff_unridged"], abs=1e-9
    )
    # ... which must now hold for every grid, not just the patched entry
    for name in ("acetanilide24", "acetanilide24s8"):
        other = _checks(name)["mirror_pairs"]
        if "floor_without_defective_gaff_unridged" not in other:
            continue
        assert other["floor_without_defective_gaff"] == pytest.approx(
            other["floor_without_defective_gaff_unridged"], abs=1e-9
        ), name
        # and the production-ridge variant is kept, separately and labelled
        if "floor_without_defective_gaff_ridged" in other:
            assert (
                other["floor_without_defective_gaff_ridged"]
                > other["floor_without_defective_gaff"]
            ), name


# --------------------------------------------------------------------------
# the alias audit: what the step did to the fitted model
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_24_deg_grid_leaves_no_unconstrained_amplitude_at_all():
    """2.4543 kcal/mol at 30 deg, exactly 0 at 24 deg.

    Not "small": zero.  The periodicities a 24 deg step aliases are
    ``{15, 30, ...}`` and none of them is in the ``gaff`` basis, so there is
    no term whose ``sin`` column vanishes on the grid and nothing for the
    de-alias diagnostic of item 9b to snap.
    """
    new, old = _checks("acetanilide24"), _checks("acetanilide")
    assert old["alias_cost"]["total_unconstrained_amplitude"] == pytest.approx(
        2.4543, abs=0.05
    )
    assert new["alias_cost"]["total_unconstrained_amplitude"] == 0.0
    assert new["alias_cost"]["n_aliased_terms_kept"] == 0
    assert new["aliasing"]["gaff_basis"]["clean"] is True
    assert old["aliasing"]["gaff_basis"]["clean"] is False
    assert new["aliasing"]["alias_free_subset"]["is_the_whole_gaff_basis"] is True


@pytest.mark.record_pin
def test_the_28x_n6_inflation_at_30_deg_did_not_survive_the_branch_fix():
    """52.1 kcal/mol of summed ``n = 6`` ``PK`` at 30 deg, 1.83 at 24 deg.

    This was read as the mechanism, measured.  With ``sin(6 phi)``
    identically zero on a 30 deg grid, half of every ``n = 6`` term is
    invisible to least squares, and the solver is free to put 10-16 kcal/mol
    into each of four parameter sets because only the cosine half is ever
    scored.  Restore the sine column and it does not: the largest surviving
    ``n = 6`` amplitude is 1.04 kcal/mol.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the grid-check half still reads 52.1 against 1.83, because
    ``unseen_grid_checks.json`` was not regenerated and describes the pre-fix
    fits.  The shipped-frcmod half did not survive.  Once the 2
    branch-defective nodes of the 30 deg grid were replaced by their lowest
    restrained MM minimum, its ridged export carries 3.14 kcal/mol of summed
    ``n = 6`` ``PK`` (was 50.86) with a largest term of 2.69 (was 15.47),
    while the 24 deg ridged export carries 7.27 (was 1.27), largest 3.77 (was
    0.67).  The 30 deg export, still on an aliasing step, is now the
    *smaller* of the two, so on the branch-fixed grid the alias alone does
    not produce the inflation: the 28x needed the branch defect as well.
    Formerly ``test_the_alias_was_inflating_the_n6_amplitudes_by_a_factor_of_28``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side, reports/changes/branch_consistent_eref.md):** 42 of the
    30 deg grid's 144 ``e_ref`` nodes moved to a lower restrained minimum,
    and the 30 deg ridged export now carries a single ``n = 6`` term of 1.01
    kcal/mol (summed 3.14 -> 1.01, largest 2.69 -> 1.01), against the 24 deg
    export's 5.08 (was 7.27), largest 2.50 (was 3.77).  Still no inflation,
    and the 30 deg export is still the smaller of the two.
    """
    def n6(entry):
        # derived from `terms` rather than read from the aggregate field, so
        # that the acetanilide entry recorded before item 9c added that field
        # is read the same way as the new one
        pks = [
            float(t["pk"]) for t in entry["terms"]
            if int(t.get("periodicity", 6)) == 6
        ]
        return sum(pks), (max(pks) if pks else 0.0), len(pks)

    new = _checks("acetanilide24")["alias_cost"]
    old = _checks("acetanilide")["alias_cost"]
    o_sum, o_max, o_n = n6(old)
    n_sum, n_max, n_n = n6(new)
    assert (o_n, n_n) == (5, 3)
    assert o_sum == pytest.approx(52.11, abs=0.5)
    assert o_max == pytest.approx(16.531, abs=0.05)
    assert n_sum == pytest.approx(1.830, abs=0.05)
    assert n_max == pytest.approx(1.038, abs=0.02)
    assert o_sum / n_sum > 20.0
    # the frcmods the package ships, read back out of the file by
    # md_extension.amplitude_content, no longer show the collapse: after the
    # branch fix the 30 deg export has no inflated n = 6 term either
    a = _md(MD24_JSON)["n6_content"]["fitted_ridge"]
    b = _md(MD30_JSON)["n6_content"]["fitted_ridge"]
    # 2026-12-09: 3.136 (abs 0.5) and 7.275; 2026-12-10: 1.012 and 5.085
    assert b["sum_abs_pk"] == pytest.approx(1.012, abs=0.05)
    assert a["sum_abs_pk"] == pytest.approx(5.085, abs=0.05)
    assert b["n_terms"] == 1   # was 3
    # was: b max (15.47) > 10 > a max (0.67); now both are under 10 and the
    # 30 deg one is the smaller (1.01 against 2.50; 2026-12-09: 2.69 / 3.77)
    assert 10.0 > a["max_abs_pk"] > b["max_abs_pk"]


# --------------------------------------------------------------------------
# the MD check
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_24_deg_ridged_export_is_thermally_faithful():
    """**Was the headline.**  311.8 K at a 300 K target (was 320.6), where 30
    deg now gives 309.5 (was 354.1).

    Same protocol as item 9b so the numbers are comparable: L-BFGS probe, a
    1/100/300 K ladder at 0.5 ps, then a sustained 10 ps replica at 300 K with
    dt = 1 fs, judged on whether the production mean kinetic temperature is
    within 15% of the target.  ``fitted_ridge`` is the force field the package
    ships (``FitSettings.ridge_auto``).

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the 24 deg ridged export is still faithful (mean 320.6 -> 311.8 K, max
    659.9 -> 893.4 K), but the contrast with 30 deg did not survive: the 30
    deg ridged export of the same molecule, same protocol, moved from 354.1 K
    (ratio 1.18, outside the band, unfaithful) to 309.5 K (ratio 1.03, inside
    it, faithful).  On the single published replica both steps now pass, and
    the 30 deg one is the closer to the target by 2.3 K.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** both steps still pass on the single replica, and the
    ordering flipped back: the 24 deg ridged export reads 300.6 K (was 311.8;
    max 893.4 -> 519.2 K) and the 30 deg one 330.9 K (was 309.5; ratio
    1.103, still inside the band), so 24 deg is now the closer by 30.3 K.
    """
    md = _md(MD24_JSON)
    v = md["verdict"]["fitted_ridge"]
    assert v["integrable"] is True
    assert v["intact"] is True
    assert v["ladder_all_ok"] is True
    # 2026-12-09: 311.8 and 893.4
    assert v["sustained_mean_K"] == pytest.approx(300.6, abs=1.5)
    assert v["sustained_max_K"] == pytest.approx(519.2, abs=5.0)
    assert abs(v["sustained_mean_K"] / TARGET_K - 1.0) <= BAND
    assert v["thermostat_faithful_vs_target"] is True
    assert v["thermostat_faithful"] is True
    # the 30 deg leg of the same molecule, same protocol: no longer a
    # contrast, it is inside the band too (was 354.1 K, outside, unfaithful;
    # 2026-12-09: 309.5 K)
    old = _md(MD30_JSON)["verdict"]["fitted_ridge"]
    assert old["sustained_mean_K"] == pytest.approx(330.9, abs=1.5)
    assert abs(old["sustained_mean_K"] / TARGET_K - 1.0) <= BAND
    assert old["thermostat_faithful_vs_target"] is True
    # 2026-12-09 the 30 deg leg was the closer to the target; now 24 deg is
    assert abs(v["sustained_mean_K"] - TARGET_K) < abs(
        old["sustained_mean_K"] - TARGET_K
    )


@pytest.mark.record_pin
def test_the_unregularised_export_is_unfaithful_at_24_and_worse_than_at_30():
    """397.0 K at 24 deg against 322.1 K at 30 deg (were 418.9 and 352.0):
    the raw fit got worse.

    ``fitted`` is the unregularised ``shared`` fit, which is a *floor*
    measurement and not what the package ships.  Removing the alias does not
    rescue it -- its cancellation ratio rises from 10.8 to 16.0 (was 11.7 to
    18.4) and its largest exported amplitude from 49.6 to 90.3 kcal/mol (was
    68.1 to 143.4) -- so the alias was not the only thing wrong with it, and
    at 24 deg the ridge is still load-bearing (311.8 K ridged against 397.0
    K raw).

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    "unfaithful at both steps" did not survive.  The 30 deg raw export moved
    from 352.0 K (unfaithful) to 322.1 K (ratio 1.074, inside the band,
    faithful); only the 24 deg raw export is still outside it.  That it is
    worse at 24 deg than at 30 deg still holds.  Formerly
    ``test_the_unregularised_export_is_unfaithful_at_both_steps_and_worse_at_24``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** 365.4 K at 24 deg against 311.9 K at 30 deg (were
    397.0 and 322.1): still unfaithful at 24 deg only, and still worse there.
    The cancellation ratio still rises with the step, 12.48 -> 19.76 (was
    10.82 -> 15.96), but the largest exported amplitude no longer does: it
    is 76.1 kcal/mol at 24 deg against 82.5 at 30 deg (were 90.3 and 49.6).
    """
    new = _md(MD24_JSON)["verdict"]["fitted"]
    old = _md(MD30_JSON)["verdict"]["fitted"]
    # 2026-12-09: 397.0 and 322.1
    assert new["sustained_mean_K"] == pytest.approx(365.4, abs=2.0)
    assert old["sustained_mean_K"] == pytest.approx(311.9, abs=2.0)
    assert new["thermostat_faithful_vs_target"] is False
    # the 30 deg raw export is now faithful (was False at 352.0 K)
    assert old["thermostat_faithful_vs_target"] is True
    assert new["sustained_mean_K"] > old["sustained_mean_K"]
    # 2026-12-09: 15.96 and 10.82
    assert new["cancellation_ratio"] == pytest.approx(19.76, abs=0.2)
    assert old["cancellation_ratio"] == pytest.approx(12.48, abs=0.2)
    # was new > old (90.3 > 49.6); now 76.1 < 82.5
    assert new["max_abs_pk"] == pytest.approx(76.10, abs=0.3)
    assert old["max_abs_pk"] == pytest.approx(82.49, abs=0.3)
    assert new["max_abs_pk"] < old["max_abs_pk"]


@pytest.mark.record_pin
def test_the_gaff2_leg_is_identical_between_the_two_md_runs():
    """The control: same topology, same start node, same seed, same result.

    Both runs start from the stored relaxed MM geometry of their grid's first
    usable node, which is the ``(-180, -180)`` node in both, and the GAFF2 leg
    does not depend on the grid at all.  Its sustained mean therefore has to
    agree to the last digit, and if it does not, the two MD runs are not
    comparable for any other reason either.
    """
    new, old = _md(MD24_JSON), _md(MD30_JSON)
    for res in (new, old):
        assert res["start"]["target_deg"] == [-180.0, -180.0]
    a = new["sustained"]["results"]["gaff2"]
    b = old["sustained"]["results"]["gaff2"]
    assert a["mean_temperature_K"] == pytest.approx(b["mean_temperature_K"], abs=1e-6)
    assert a["max_temperature_K"] == pytest.approx(b["max_temperature_K"], abs=1e-6)
    assert a["mean_temperature_K"] == pytest.approx(305.14, abs=0.5)
    # and GAFF2 itself is faithful, so the criterion is not vacuous
    assert abs(a["mean_temperature_K"] / TARGET_K - 1.0) <= BAND


@pytest.mark.record_pin
def test_there_is_nothing_left_for_the_de_alias_diagnostic_to_do():
    """The item 9b probe is **not applicable** to the 24 deg export.

    It snapped every aliased term's phase onto the identifiable axis and made
    acetanilide's dynamics worse (366.5 K against 309.5 un-snapped; was 567.6
    against 354.1 before the 2026-12-09 branch-consistency fix), which is
    how the phase explanation was refuted.  At 24 deg there is no aliased term
    to snap, which is the same statement as "the amplitude, not the phase, was
    the problem" seen from the other side.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** the 30 deg half did not survive.  The 30 deg ridged
    export now has one aliased term, with 0.0041 kcal/mol of unconstrained
    amplitude (was three, 0.2869), so the probe snaps a phase of 0.23 deg
    and moves the grid RMSE by 9e-06.  Its 300 K ladder row reads 287.0 K
    against 330.9 K for the un-snapped sustained replica, i.e. *cooler*
    (was 366.5 against 309.5, hotter).  Neither number is about the snap:
    the probe's ladder runs with :func:`stability.ladder_settings`'
    default equilibration while the record's own ladder and sustained runs
    use 0.5 ps (the record's ``equilibration_ps``), so this comparison was
    never like-for-like; on the record's own 0.5 ps ladder the un-snapped
    leg reads 639.3 K at 300 K.  The refutation of the phase explanation
    therefore rests on the pre-fix records alone.
    """
    probe = _md(MD24_JSON)["dealias_probe"]
    assert probe["applicable"] is False
    assert "no aliased periodicity" in probe["reason"]
    for leg in ("fitted", "fitted_ridge"):
        aud = _md(MD24_JSON)["alias_audit"][leg]
        assert aud["n_terms"] == 0
        assert aud["total_unconstrained_amplitude_kcal"] == 0.0
        assert aud["node_torque_kcal_per_rad"] == 0.0
    # the 30 deg probe is still on record, but on one negligible term
    old = _md(MD30_JSON)
    assert old["dealias_probe"]["applicable"] is True
    assert old["dealias_probe"]["n_terms_snapped"] == 1          # was 3
    assert abs(
        old["dealias_probe"]["grid_rmse_after"]
        - old["dealias_probe"]["grid_rmse_before"]
    ) < 1e-4
    rows = {r["temperature_K"]: r for r in old["dealias_probe"]["ladder"]}
    # was ">": the snapped export ran hotter than the un-snapped one (366.5
    # against 309.5); it now runs cooler (287.0 against 330.9)
    assert rows[300.0]["mean_temperature_K"] == pytest.approx(287.0, abs=1.5)
    assert rows[300.0]["mean_temperature_K"] < (
        old["sustained"]["results"]["fitted_ridge"]["mean_temperature_K"]
    )
    # the probe's ladder is not the record's ladder protocol: the same leg,
    # un-snapped, on the record's own 0.5 ps ladder reads 639.3 K at 300 K
    own = {
        r["temperature_K"]: r
        for r in old["ladder"]["legs"]["fitted_ridge"]["ladder"]
    }
    assert own[300.0]["mean_temperature_K"] == pytest.approx(639.3, abs=2.0)
    assert old["ladder"]["equilibration_ps"] == 0.5


# --------------------------------------------------------------------------
# the same question asked of 48 replicas instead of one
# --------------------------------------------------------------------------


def _spread(path, leg):
    md = _md(path)
    spread = md.get("sustained_spread")
    if not spread:
        pytest.skip(f"{os.path.relpath(path, REPO)} has no replica spread; "
                    "rerun md_extension.py with --replicas N")
    return spread["legs"][leg], spread["n_replicas"]


def _means(path, leg):
    leg_d, _ = _spread(path, leg)
    return np.asarray(
        [r["mean_temperature_K"] for r in leg_d["replicas"]], dtype=float
    )


@pytest.mark.record_pin
def test_the_24_deg_ridged_export_holds_the_thermostat_over_48_replicas():
    """327.9 +- 16.6 K, ratio 1.093, and 5 replicas of 48 outside the band
    (was 309.9 +- 17.8 K, ratio 1.033, 1 of 48).

    One trajectory cannot distinguish a 10% difference of means from the
    spread of the thermostat itself, and the published item 9/9b sustained
    numbers are each **one** replica at index 0.  So the run is repeated over
    48 disjoint RNG streams (``seed + 1000 * r``) from the same start
    geometry.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the 48-replica mean still holds the band (ratio 1.033 -> 1.093), but the
    claim that the 24 deg ridged export "matches GAFF2's own band-exceedance
    rate exactly -- 1 of 48 against 1 of 48 -- while sitting 22 K above it on
    the mean" did not survive: it is now 5 of 48 against GAFF2's unchanged 1
    of 48, and 39.9 K above GAFF2 on the paired mean (was 21.9 K).

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** 295.3 +- 18.0 K, ratio 0.984 (was 327.9 +- 16.6,
    1.093), and 1 replica of 48 outside the band (was 5), level with
    GAFF2's unchanged 1 of 48 again, 7.3 K above GAFF2 on the paired mean
    (was 39.9).  The pre-branch-fix claim is back, with a smaller gap to
    GAFF2 than it had then.
    """
    means = _means(MD24_JSON, "fitted_ridge")
    gaff = _means(MD24_JSON, "gaff2")
    assert means.size == 48
    # 2026-12-09: 327.9 and 16.6
    assert float(means.mean()) == pytest.approx(295.3, abs=2.0)
    assert float(means.std(ddof=1)) == pytest.approx(18.0, abs=2.0)
    assert abs(float(means.mean()) / TARGET_K - 1.0) <= BAND
    outside = int(np.sum(np.abs(means / TARGET_K - 1.0) > BAND))
    gaff_outside = int(np.sum(np.abs(gaff / TARGET_K - 1.0) > BAND))
    assert outside == 1          # 2026-12-09: 5
    assert gaff_outside == 1
    # level with GAFF2's exceedance rate again (2026-12-09: 5/48 against 1/48)
    assert outside == gaff_outside, (
        f"{outside}/48 replicas outside the band against GAFF2's "
        f"{gaff_outside}/48"
    )
    assert float((means - gaff).mean()) == pytest.approx(7.3, abs=1.0)
    # GAFF2 is identical in both runs, so it is a shared control
    assert np.allclose(gaff, _means(MD30_JSON, "gaff2"))


@pytest.mark.record_pin
def test_the_paired_48_replica_24_deg_ridged_leg_is_30_kelvin_cooler():
    """ridge24 - ridge30 = -30.5 K, t = -8.76 on 48 paired replicas
    (2026-12-09: +11.6 K, t = +3.65; before that -12.2 K, t = -3.37).

    The pairing is legitimate and is what makes 12 K resolvable at all: for
    each ``r`` the two legs use the *same* RNG stream, the same start geometry
    and the same GAFF2 topology, and differ only in the grid the torsions were
    fitted on.  Unpaired, the two distributions (316.3 +- 19.1 at 30 deg and
    327.9 +- 16.6 at 24 deg; were 322.1 +- 20.3 and 309.9 +- 17.8) overlap
    heavily.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the sign flipped.  The 24 deg ridged export used to be 12.2 K cooler than
    the 30 deg one (t = -3.37); it is now 11.6 K hotter (t = +3.65), so the
    "measurably cooler at 24 deg" improvement did not survive -- on the
    branch-fixed grids the 24 deg step is a significant regression for the
    force field the package ships.  The raw export still runs hotter at 24
    deg, by 37.9 K (t = +10.86; was 40.3 K, t = +5.87), so it now moves the
    same way as the ridged one rather than the other way.  Formerly
    ``test_the_paired_48_replica_improvement_is_12_kelvin_and_significant``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** the sign flipped back.  The 24 deg ridged export is
    now 30.5 K *cooler* than the 30 deg one (t = -8.76; unpaired 295.3 +-
    18.0 against 325.8 +- 15.8), larger than the pre-branch-fix -12.2 K.
    The raw export still runs hotter at 24 deg, by 33.9 K (t = +8.39; was
    37.9 K, t = +10.86), so the two legs move in opposite directions again,
    as they did before the branch fix.  The 30 deg export no longer carries
    aliased amplitude (0.0041 kcal/mol), so this difference can no longer be
    read as the alias.  Formerly
    ``test_the_paired_48_replica_24_deg_ridged_leg_is_12_kelvin_hotter_not_cooler``.
    """
    d = _means(MD24_JSON, "fitted_ridge") - _means(MD30_JSON, "fitted_ridge")
    n = d.size
    assert n == 48
    se = float(d.std(ddof=1)) / np.sqrt(n)
    t = float(d.mean()) / se
    # 2026-12-09: +11.6 (abs 2.5) and t +3.65 (abs 0.6), asserted t > 2
    assert float(d.mean()) == pytest.approx(-30.5, abs=2.5)
    assert t == pytest.approx(-8.76, abs=0.6)
    assert t < -2.0, "the 24 deg ridged export is now measurably cooler"
    # the raw export moves the other way (2026-12-09: the same way)
    dr = _means(MD24_JSON, "fitted") - _means(MD30_JSON, "fitted")
    t_raw = float(dr.mean()) / (float(dr.std(ddof=1)) / np.sqrt(n))
    assert float(dr.mean()) == pytest.approx(33.9, abs=4.0)   # was 37.9
    assert t_raw > 2.0


@pytest.mark.record_pin
def test_the_single_replica_and_48_replica_verdicts_now_agree_at_30_deg():
    """**A caveat on the published number, measured rather than suspected** --
    withdrawn on the re-measured data.

    Before the branch-consistency fix, item 9b recorded the 30 deg ridged
    export at 354.1 K, i.e. 1.18 of target and *outside* the 15% band, from
    one 10 ps replica, while over 48 replicas that leg averaged 322.1 +- 20.3
    K, a ratio of 1.074, **inside** the band: replica 0 was a draw from the
    upper tail, 1.6 standard deviations out, so the single-trajectory
    pass/fail flip overstated the 30 deg defect.  The exceedance rate, which
    does not depend on the replica, was 8 of 48 at 30 deg against 1 of 48 at
    24 deg and 1 of 48 for GAFF2.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the caveat did not survive.  Replica 0 of the 30 deg ridged export now
    reads 309.5 K (ratio 1.032, inside the band) and the 48-replica mean is
    316.3 +- 19.1 K (ratio 1.055), so the single-replica and 48-replica
    verdicts agree; replica 0 now sits 0.36 SD *below* its leg's mean (was
    1.57 SD above).  The exceedance rate no longer favours 24 deg either: 4 of
    48 replicas of the 30 deg export sit outside the band (was 8) against 5 of
    48 at 24 deg (was 1) and GAFF2's unchanged 1 of 48.  Formerly
    ``test_the_single_replica_verdict_overstated_the_30_deg_defect``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** the verdicts still agree.  Replica 0 reads 330.9 K
    (ratio 1.103, was 309.5) against a 48-replica mean of 325.8 +- 15.8 K
    (ratio 1.086, was 316.3), so replica 0 sits 0.32 SD *above* its leg's
    mean (was 0.36 SD below) and is still not in the upper tail.  The
    exceedance rate favours 24 deg again, as before the branch fix: 2 of 48
    at 30 deg (was 4) against 1 of 48 at 24 deg (was 5).
    """
    md30 = _md(MD30_JSON)
    means = _means(MD30_JSON, "fitted_ridge")
    replica0 = md30["sustained"]["results"]["fitted_ridge"]["mean_temperature_K"]
    assert replica0 == pytest.approx(330.9, abs=1.5)    # 2026-12-09: 309.5
    # the published verdict is now inside the band too (was outside at 354.1)
    assert abs(replica0 / TARGET_K - 1.0) <= BAND
    assert abs(float(means.mean()) / TARGET_K - 1.0) <= BAND   # the replica mean
    assert float(means.mean()) == pytest.approx(325.8, abs=2.0)
    z = (replica0 - float(means.mean())) / float(means.std(ddof=1))
    # was z > 1.0 (1.57) before the branch fix, -1 < z < 0 (-0.36) on
    # 2026-12-09; now just above the mean, still not in the upper tail
    assert 0.0 < z < 1.0, "replica 0 now sits just above its own leg's mean"
    outside30 = int(np.sum(np.abs(means / TARGET_K - 1.0) > BAND))
    outside24 = int(
        np.sum(np.abs(_means(MD24_JSON, "fitted_ridge") / TARGET_K - 1.0) > BAND)
    )
    # was outside30 >= 5 (8) and outside24 < outside30 (1 < 8); 2026-12-09
    # 4 and 5 with outside24 > outside30
    assert outside30 == 2
    assert outside24 == 1
    assert outside24 < outside30


@pytest.mark.record_pin
def test_the_worst_instantaneous_excursion_is_lower_at_24_deg_than_at_30():
    """872 K at 30 deg, 566 K at 24 deg over 48 replicas; the raw 24 deg
    export goes to 1441 K (2026-12-09: 793 K, 987 K and 1523 K; before the
    branch fix 953 K, 660 K and 2142 K).

    The mean temperature says whether the thermostat holds; the worst
    instantaneous kinetic temperature over every replica says how violent the
    potential's roughness is when it does bite.  GAFF2's own worst is 568 K
    from the same start.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    "halved at 24 deg" did not survive.  The 30 deg ridged export's worst
    excursion fell 952.3 -> 793.0 K and the 24 deg one rose 659.9 -> 986.8 K,
    so 24 deg is now 24% *higher* rather than 31% lower.  The raw 24 deg
    export's worst fell 2142.1 -> 1523.4 K, 2.7x GAFF2's unchanged 567.9 K
    (was 3.8x), so "more than 3x GAFF2" did not survive either.  What still
    holds is the ordering GAFF2 < 30 deg ridged < 24 deg ridged < 24 deg raw.
    Formerly ``test_the_worst_instantaneous_excursion_is_halved_at_24_deg``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** the ordering flipped back.  The 30 deg ridged
    export's worst excursion rose 793.0 -> 871.8 K and the 24 deg one fell
    986.8 -> 565.9 K, 35% lower than at 30 deg (the pre-branch-fix figure
    was 31%), and now 2.0 K *below* GAFF2's unchanged 567.9 K.  The raw 24
    deg export's worst fell 1523.4 -> 1441.1 K, 2.5x GAFF2 (was 2.7x), so
    "more than 3x GAFF2" still does not hold.  Formerly
    ``test_the_worst_instantaneous_excursion_is_larger_at_24_deg_than_at_30``.
    """
    r24, _ = _spread(MD24_JSON, "fitted_ridge")
    r30, _ = _spread(MD30_JSON, "fitted_ridge")
    raw24, _ = _spread(MD24_JSON, "fitted")
    gaff, _ = _spread(MD24_JSON, "gaff2")
    # 2026-12-09: 793.0, 986.8 and 1523.4
    assert r30["worst_max_temperature_K"] == pytest.approx(871.8, abs=10.0)
    assert r24["worst_max_temperature_K"] == pytest.approx(565.9, abs=10.0)
    assert raw24["worst_max_temperature_K"] == pytest.approx(1441.1, abs=25.0)
    # r24 < 0.75 * r30 again (2026-12-09: r24 > r30)
    assert r24["worst_max_temperature_K"] < 0.75 * r30["worst_max_temperature_K"]
    assert gaff["worst_max_temperature_K"] == pytest.approx(567.9, abs=10.0)
    # was raw24 > 3 * gaff (3.8x); now 2.5x, so only the ordering is
    # asserted, and the 24 deg ridged leg is now level with GAFF2 (2026-12-09:
    # gaff < r30 < r24 < raw24)
    assert abs(
        r24["worst_max_temperature_K"] - gaff["worst_max_temperature_K"]
    ) < 10.0
    assert (
        max(gaff["worst_max_temperature_K"], r24["worst_max_temperature_K"])
        < r30["worst_max_temperature_K"]
        < raw24["worst_max_temperature_K"]
    )


@pytest.mark.record_pin
def test_the_30_deg_md_run_uses_the_branch_fixed_30_deg_fit():
    """The 30 deg legs of the replica run are the branch-fixed 30 deg fit.

    Originally this asserted that a rerun of item 9b's protocol on the
    committed 30 deg grid reproduced the published numbers (fit RMSE 0.7806 /
    0.7875, unconstrained amplitude 2.4543) and that the frcmods the package
    ships came back byte for byte, so the 30-vs-24 comparison did not rest on
    a number nobody had reproduced.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the published 30 deg numbers are deliberately no longer what this record
    holds, so "the published numbers are reproducible" did not survive.  The
    branch-consistency fix replaced 2 of the grid's 144 nodes, moving the fit
    RMSE 0.7806 -> 0.8498 (unregularised) and 0.7875 -> 0.8524 (ridged) and
    the unconstrained amplitude 2.4543 -> 0.2805 kcal/mol, and the frcmods
    were rewritten at 7/6 decimals, so they no longer come back byte for
    byte.  The regenerated item 9b record (``item9b_md_acetanilide.json``)
    carries the same 0.8498 / 0.8524, and the GAFF2 baseline, which does not
    depend on the fit, is unchanged at 1.9104.  Formerly
    ``test_the_published_30_deg_md_numbers_are_reproducible``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** the same holds for the reference-side fix, which
    moved 42 of the 144 ``e_ref`` nodes: fit RMSE 0.8498 -> 0.4215
    (unregularised) and 0.8524 -> 0.4354 (ridged), unconstrained amplitude
    0.2805 -> 0.0005 kcal/mol.  The GAFF2 baseline does depend on the
    reference side, and moved 1.9104 -> 1.5534 (``e_gaff2`` is now the
    lowest restrained minimum over the same starts as ``e_mm``).  The
    regenerated item 9b record carries the same numbers.
    """
    old = _md(MD30_JSON)
    # 2026-12-09: 0.8498, 0.8524, 1.9104 and 0.2805 (abs 0.01)
    assert old["force_fields"]["fitted"]["fit_rmse"] == pytest.approx(
        0.4215, abs=0.001
    )
    assert old["force_fields"]["fitted_ridge"]["fit_rmse"] == pytest.approx(
        0.4354, abs=0.001
    )
    assert old["gaff2_baseline_rmse"] == pytest.approx(1.5534, abs=0.001)
    assert old["alias_audit"]["fitted"][
        "total_unconstrained_amplitude_kcal"
    ] == pytest.approx(0.0005, abs=0.001)
    # and the item 9b record of the same molecule agrees
    b = _md(os.path.join(DATA, "item9b_md_acetanilide.json"))
    assert b["force_fields"]["fitted"]["fit_rmse"] == pytest.approx(
        old["force_fields"]["fitted"]["fit_rmse"], abs=1e-9
    )
    assert b["force_fields"]["fitted_ridge"]["fit_rmse"] == pytest.approx(
        old["force_fields"]["fitted_ridge"]["fit_rmse"], abs=1e-9
    )


# --------------------------------------------------------------------------
# the follow-up: can the branch defect be fixed?  (n_starts = 8)
# --------------------------------------------------------------------------

MD24S8_JSON = os.path.join(DATA, "item9c_md_acetanilide24s8.json")
REPAIR_JSON = os.path.join(DATA, "mirror_repair.json")


def _repair(name):
    if not os.path.isfile(REPAIR_JSON):
        pytest.skip("benchmarks/ground_truth/mirror_repair.py has not been run")
    with open(REPAIR_JSON) as fh:
        data = json.load(fh)
    if name not in data.get("grids", {}):
        pytest.skip(f"no recorded repair measurement for {name}")
    return data["grids"][name]


def test_more_starts_more_than_halves_the_mirror_violation():
    """1.0049 -> 0.4006 RMS, 5 -> 2 defective nodes, at `n_starts = 8`.

    Still a FAIL against the 0.178 limit, so this is an improvement and not a
    clean grid -- but it is now **better than the 30 deg grid** (0.4805) at a
    step that also carries no alias, which the 4-start 24 deg grid was not.
    """
    s8, s4 = _checks("acetanilide24s8"), _checks("acetanilide24")
    old = _checks("acetanilide")
    ms8 = s8["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    ms4 = s4["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    ms30 = old["surface_checks"]["surfaces"]["e_ref"]["mirror_symmetry"]
    assert s8["surface_checks"]["step_deg"] == 24.0
    assert s8["surface_checks"]["n_usable"] == 225
    assert s8["surface_checks"]["n_failed"] == 0
    assert int(s8["surface_checks"]["indexing"]["expected_nodes"]) == 225
    assert ms8["rms"] == pytest.approx(0.4006, abs=0.01)
    assert ms8["max_abs"] == pytest.approx(4.126, abs=0.02)
    assert ms8["rms"] < 0.5 * ms4["rms"]
    assert ms8["rms"] < ms30["rms"]          # better than the 30 deg grid too
    assert s8["mirror_pairs"]["n_defective_nodes"] == 2
    # and it still fails the shipped guard, which is why the repair below matters
    from tests.test_ground_truth_quality import (
        MIRROR_RMS_LIMIT_FRACTION,
        MIRROR_RMS_LIMIT_KCAL,
    )

    limit = max(
        MIRROR_RMS_LIMIT_KCAL, MIRROR_RMS_LIMIT_FRACTION * ms8["energy_range"]
    )
    assert ms8["rms"] > limit
    # the 8-start grid provenance is recorded in the grid itself
    from benchmarks.ground_truth.loader import load_ground_truth

    unseen = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
    if not os.path.isfile(os.path.join(unseen, "acetanilide24s8_grid.npz")):
        pytest.skip("the 8-start grid is not in this checkout")
    gt = load_ground_truth("acetanilide24s8", root=unseen)
    assert int(gt.meta["geometry"]["n_starts"]) == 8
    assert int(_checks("acetanilide24")["surface_checks"]["n_points"]) == 225


@pytest.mark.record_pin
def test_the_8_start_floor_is_basis_limited_again():
    """0.5807, and only 0.5325 without the 2 bad nodes: a 0.05 shift.

    This is the number that restores the grid's usefulness.  The 4-start 24
    deg grid's floor moved by 0.31 when its defective nodes were dropped, so
    it supported no absolute claim below ~1 kcal/mol; this one moves by 0.05,
    like the 30 deg grid's, while being 0.20 kcal/mol lower in absolute terms
    than the 30 deg floor (0.5807 against 0.7806).
    """
    s8 = _checks("acetanilide24s8")
    floor = s8["floors"]["gaff"]["shared_consistent"]["rmse"]
    drop = s8["mirror_pairs"]["floor_without_defective_gaff_unridged"]
    assert floor == pytest.approx(0.5807, abs=0.01)
    assert drop == pytest.approx(0.5325, abs=0.02)
    assert abs(floor - drop) < 0.06
    # the best floor measured on this molecule, and still an alias-free grid
    assert floor < _checks("acetanilide")["floors"]["gaff"]["shared_consistent"]["rmse"]
    assert floor < _checks("acetanilide24")["floors"]["gaff"]["shared_consistent"]["rmse"]
    assert s8["aliasing"]["gaff_basis"]["clean"] is True
    assert s8["alias_cost"]["total_unconstrained_amplitude"] == 0.0


@pytest.mark.record_pin
def test_both_legs_are_faithful_on_the_8_start_grid():
    """**The complete fix.**  Even the unregularised export holds 300 K now.

    Before the branch-consistency fix: on the 30 deg grid neither fitted leg
    was faithful; at 24 deg with 4 starts the ridged one was and the raw one
    was further out than before.  With 8 starts both are, over 48 replicas,
    and the ridged leg is the *coldest* of the three grids' ridged legs and
    was statistically indistinguishable from GAFF2.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    both legs are still faithful on this grid (single replica: raw 317.6 ->
    321.8 K, ridged 285.9 -> 291.6 K; 48-replica means: raw 310.1 -> 314.9 K,
    ridged 292.2 -> 296.9 K), and the ridged leg is still the coldest of the
    three grids' ridged legs (296.9 against 316.3 at 30 deg and 327.9 at
    24/4).  Three parts did not survive.  The 30 deg grid's fitted legs are
    now faithful too (ridged 309.5 K, raw 322.1 K), so 8 starts is no longer
    what makes the unregularised export hold 300 K.  One ridged replica of 48
    now leaves the band (was 0), level with GAFF2's 1 of 48 rather than
    better than it.  And the ridged leg is no longer statistically
    indistinguishable from GAFF2: paired +7.8 K, t = +2.08 (was +3.1 K,
    t = +0.89).

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** both legs are still faithful (single replica: raw
    321.8 -> 315.2 K, ridged 291.6 -> 307.1 K; 48-replica means: raw 314.9 ->
    322.3 K, ridged 296.9 -> 306.3 K), and 1 ridged replica of 48 still
    leaves the band, level with GAFF2.  Two more parts did not survive.  The
    8-start ridged leg is no longer the coldest of the three grids' ridged
    legs: the 4-start 24 deg one is (295.3 K, against 306.3 here and 325.8
    at 30 deg).  And it moved further from GAFF2: paired +17.1 K, t = +4.88
    (was +7.8 K, t = +2.08).
    """
    md = _md(MD24S8_JSON)
    for leg in ("fitted", "fitted_ridge"):
        v = md["verdict"][leg]
        assert v["integrable"] is True
        assert v["intact"] is True
        assert v["thermostat_faithful_vs_target"] is True, leg
    # 2026-12-09: 321.8 and 291.6
    assert md["verdict"]["fitted"]["sustained_mean_K"] == pytest.approx(
        315.2, abs=2.0
    )
    assert md["verdict"]["fitted_ridge"]["sustained_mean_K"] == pytest.approx(
        307.1, abs=2.0
    )
    ridged = _means(MD24S8_JSON, "fitted_ridge")
    raw = _means(MD24S8_JSON, "fitted")
    gaff = _means(MD24S8_JSON, "gaff2")
    assert ridged.size == 48
    # 2026-12-09: 296.9 and 314.9
    assert float(ridged.mean()) == pytest.approx(306.3, abs=2.0)
    assert float(raw.mean()) == pytest.approx(322.3, abs=2.5)
    # no longer the coldest ridged leg of the three grids (2026-12-09: it was)
    assert float(ridged.mean()) > float(_means(MD24_JSON, "fitted_ridge").mean())
    assert float(ridged.mean()) < float(_means(MD30_JSON, "fitted_ridge").mean())
    d = ridged - gaff
    t = float(d.mean()) / (float(d.std(ddof=1)) / np.sqrt(d.size))
    assert float(d.mean()) == pytest.approx(17.1, abs=2.0)   # was 7.8
    assert t == pytest.approx(4.88, abs=0.6)                 # was 2.08
    assert abs(float(ridged.mean()) / TARGET_K - 1.0) <= BAND
    assert abs(float(raw.mean()) / TARGET_K - 1.0) <= BAND
    # one replica of the ridged leg now leaves the band, level with GAFF2
    # rather than better than it (was 0 of 48)
    ridged_out = int(np.sum(np.abs(ridged / TARGET_K - 1.0) > BAND))
    gaff_out = int(np.sum(np.abs(gaff / TARGET_K - 1.0) > BAND))
    assert ridged_out == 1
    assert gaff_out >= 1
    assert ridged_out == gaff_out


@pytest.mark.record_pin
def test_the_cancellation_ratio_no_longer_halves_on_the_8_start_grid():
    """8.77 on the 8-start ridged export, against 9.57 at 30 deg and 8.97 at
    24/4 (were 4.06, 9.63 and 9.42).

    ``cancellation_warn`` is 10, and every acetanilide export before the
    8-start one sat just under it after regularisation -- i.e. the warning
    was being dodged, not cleared.  Before the branch-consistency fix the
    8-start ridged fit landed at 4.06 with ``max |PK| = 15.0`` against 48.5
    (30 deg) and 41.1 (24/4), and the force at the node the fit was scored at
    fell from ~16 kcal/mol/A to 3.4.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the 8-start drop did not survive.  The 8-start ridged export now sits at
    8.77, just under the threshold like the other two (9.57 at 30 deg, 8.97 at
    24/4): still the lowest of the three, but by 0.2 rather than by half, so
    the warning is dodged rather than cleared on this grid too.  Its largest
    ``|PK|`` rose 15.03 -> 42.49 kcal/mol and is now *above* the 30 deg
    export's 41.11 (was 48.46) rather than under 0.4x of it.  What survives is
    the node force: 3.415 -> 0.795 kcal/mol/A on the 8-start export against
    7.09 at 30 deg (was 15.15), still under 0.3x.  Formerly
    ``test_the_cancellation_ratio_finally_drops_below_the_warning_threshold``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** the 8-start export still does not halve the ratio
    (9.17, was 8.77), and it is no longer the lowest of the three: the
    4-start 24 deg export is, at 5.99 (was 8.97), well clear of the warning,
    with 30 deg at 9.90 (was 9.57).  The 8-start export's largest ``|PK|``
    rose 42.49 -> 50.11 but is under the 30 deg export's 54.75 again (was
    over 41.11).  The node-force half did not survive: 1.932 kcal/mol/A on
    the 8-start export (was 0.795) against 3.242 at 30 deg (was 7.09) is
    0.60x, not under 0.3x, and the lowest node force is now the 4-start 24
    deg export's 0.244.
    """
    s8 = _md(MD24S8_JSON)["verdict"]["fitted_ridge"]
    s4 = _md(MD24_JSON)["verdict"]["fitted_ridge"]
    s30 = _md(MD30_JSON)["verdict"]["fitted_ridge"]
    assert s8["cancellation_ratio"] == pytest.approx(9.17, abs=0.15)  # was 8.77
    # was s8 < 10.0 < s4 + 1.0 (4.06 well clear, 9.42 just under); 2026-12-09
    # s8 < s4 < s30 < 10; now the 4-start 24 deg export is the lowest
    assert (
        s4["cancellation_ratio"]
        < s8["cancellation_ratio"]
        < s30["cancellation_ratio"]
        < 10.0
    )
    assert s4["cancellation_ratio"] == pytest.approx(5.99, abs=0.15)   # was 8.97
    assert s30["cancellation_ratio"] == pytest.approx(9.90, abs=0.15)  # was 9.57
    assert s8["max_abs_pk"] == pytest.approx(50.11, abs=0.3)          # was 42.49
    # was s8 < 0.4 * s30, then s8 > s30 (2026-12-09); now s8 < s30 again
    assert s8["max_abs_pk"] < s30["max_abs_pk"]
    assert s8["max_abs_force_at_node_kcal_per_A"] == pytest.approx(1.932, abs=0.2)
    # was s8 < 0.3 * s30 (0.795 against 7.09); now 0.60x
    assert s8["max_abs_force_at_node_kcal_per_A"] == pytest.approx(
        0.60 * s30["max_abs_force_at_node_kcal_per_A"], abs=0.1
    )
    assert s4["max_abs_force_at_node_kcal_per_A"] == pytest.approx(0.244, abs=0.05)
    assert s4["max_abs_force_at_node_kcal_per_A"] < (
        s8["max_abs_force_at_node_kcal_per_A"]
    )


@pytest.mark.record_pin
def test_the_branch_defect_is_exactly_repairable_by_reflection():
    """A reflection transfers the lower branch for free, and is exact.

    For a molecule with no stereocentre, negating one Cartesian component
    maps a conformer onto a conformer of the same molecule: every dihedral
    changes sign, ANI-2x's AEVs are reflection-invariant so the energy is
    unchanged, and the reflected geometry is already a stationary point of the
    constrained optimization at the mirrored target.  Measured: the reflected
    dihedrals hit the defective node's target to 3.3e-06 deg and the ANI
    single point on the reflection equals the stored mirror energy to a
    **constant** 0.0705 kcal/mol with a spread of ~1e-06 across every node of
    every grid -- a constant offset is a unit-constant difference and cancels
    in relative energies, so the agreement is the proof.
    """
    for name, n_pairs, removable in (
        ("acetanilide", 2, 5.7439),
        ("acetanilide24", 5, 15.5818),
        ("acetanilide24s8", 2, 5.1400),
    ):
        rep = _repair(name)
        assert rep["n_pairs_discordant"] == n_pairs, name
        assert rep["total_excess_removed_kcal"] == pytest.approx(
            removable, abs=0.05
        ), name
        assert rep["worst_angle_error_deg"] < 1e-4, name
        if rep["verified_with_ani"]:
            off = rep["single_point_offset_kcal"]
            assert off["spread"] < 1e-4, name
        # the caveat must travel with the measurement
        assert "BY CONSTRUCTION" in rep["caveat"]


@pytest.mark.record_pin
def test_the_clean_grid_has_nothing_to_repair():
    """glycol passes the guard, so the repair correctly finds no work.

    A repair tool that "fixes" a clean grid would be rewriting good data, so
    this is the control.
    """
    rep = _repair("glycol")
    assert rep["n_pairs_discordant"] == 0
    assert rep["total_excess_removed_kcal"] == 0.0


@pytest.mark.record_pin
def test_the_recipe_needs_both_halves_only_for_the_raw_leg():
    """Step and starts, not either alone -- the summary of the whole item.

    48-replica mean over target, re-measured 2026-12-09 (pre-fix values in
    parentheses):

    * 30 deg, 4 starts: aliased; ridged 1.055 (1.074), raw 1.100 (1.108),
      4/48 (8/48) ridged replicas outside the band;
    * 24 deg, 4 starts: alias gone, but ridged 1.093 (1.033) and raw 1.227
      (1.242), the raw export outside the band; the grid's mirror violation
      doubled;
    * 24 deg, 8 starts: **both** legs closest to the target, ridged 0.990
      (0.974) and raw 1.050 (1.034); mirror violation below the 30 deg
      grid's, floor basis-limited again.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    two parts did not survive.  The ridged leg no longer improves
    monotonically along the recipe: the step alone (24/4) now moves it
    *away* from the target (deviation 5.5% -> 9.3%; was 7.4% -> 3.3%), as it
    already did the raw leg, and only step plus starts improves on 30 deg.
    And 24/8 is no longer the only configuration with both legs inside the
    band: the 30 deg legs are inside it too (1.055 and 1.100; the ridged one
    was described as unfaithful), so what the recipe buys is closeness to the
    target (deviations 1.0% and 5.0% against 5.5% and 10.0% at 30 deg) rather
    than faithfulness itself.  That the step alone is not enough, and both
    halves are needed to improve on 30 deg, still holds for both legs.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** ridged 1.086 / 0.984 / 1.021 and raw 1.107 / 1.220 /
    1.074 for 30/4, 24/4 and 24/8.  For the ridged leg -- the one the
    package ships -- the step alone is now enough: both 24 deg grids are
    within 2.1% of the target against 8.6% at 30 deg, and the 4-start one is
    the closer (4.7 K against 6.3 K), by less than either leg's standard
    error (2.6 K, 2.0 K), so 4 and 8 starts are not resolved apart.  For the
    raw leg both halves are still needed: the step alone makes it worse
    (10.7% -> 22.0%) and only step plus starts improves on 30 deg (7.4%).
    Formerly ``test_the_recipe_needs_both_halves``.
    """
    r30 = _means(MD30_JSON, "fitted_ridge").mean() / TARGET_K
    r24 = _means(MD24_JSON, "fitted_ridge").mean() / TARGET_K
    r88 = _means(MD24S8_JSON, "fitted_ridge").mean() / TARGET_K
    w30 = _means(MD30_JSON, "fitted").mean() / TARGET_K
    w24 = _means(MD24_JSON, "fitted").mean() / TARGET_K
    w88 = _means(MD24S8_JSON, "fitted").mean() / TARGET_K
    # the ridged leg: the step alone now brings it closer to the target
    # (2026-12-09: r88 < r30 < r24, the step alone moved it away; before the
    # branch fix monotonic, r88 < r24 < r30)
    assert abs(r24 - 1.0) < abs(r30 - 1.0)
    assert abs(r88 - 1.0) < abs(r30 - 1.0)
    # ... and 4 against 8 starts is inside the noise of either leg
    se24 = float(_means(MD24_JSON, "fitted_ridge").std(ddof=1)) / np.sqrt(48)
    se88 = float(_means(MD24S8_JSON, "fitted_ridge").std(ddof=1)) / np.sqrt(48)
    assert abs(abs(r24 - 1.0) - abs(r88 - 1.0)) * TARGET_K < min(se24, se88)
    # the raw leg gets WORSE at 24/4 and only recovers with more starts
    assert abs(w24 - 1.0) > abs(w30 - 1.0)
    assert abs(w88 - 1.0) < abs(w30 - 1.0)
    # the last configuration has both legs inside the band ...
    assert abs(r88 - 1.0) <= BAND and abs(w88 - 1.0) <= BAND
    assert abs(w24 - 1.0) > BAND
    # ... but is no longer the only one: the 30 deg legs are inside it too
    assert abs(r30 - 1.0) <= BAND and abs(w30 - 1.0) <= BAND


# --------------------------------------------------------------------------
# the reflection itself, as arithmetic, and what it buys
# --------------------------------------------------------------------------


def test_a_reflection_negates_every_dihedral_and_moves_no_atom_apart():
    """The property the whole repair rests on, checked on a real geometry.

    Negating one Cartesian component is an improper operation: it preserves
    every interatomic distance (so the molecule is intact and ANI's AEVs are
    unchanged) and negates every signed dihedral (so a geometry relaxed at
    ``+phi`` becomes one at ``-phi``).  Both halves are asserted here, on a
    stored grid geometry, so a future change to ``reflect`` cannot quietly
    break the premise.
    """
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.mirror_repair import reflect
    from parametrizani2.topology import measure_dihedrals

    unseen = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
    if not os.path.isfile(os.path.join(unseen, "acetanilide24_grid.npz")):
        pytest.skip("the 24 deg grid is not in this checkout")
    gt = load_ground_truth("acetanilide24", root=unseen, with_geometries=True)
    pos = np.asarray(gt.geometries["geom_ref"][0], dtype=float)
    quartets = [tuple(int(i) for i in q) for q in gt.meta["dihedrals"]]

    mirrored = reflect(pos)
    # every pairwise distance is preserved exactly
    def dists(p):
        d = p[:, None, :] - p[None, :, :]
        return np.sqrt(np.sum(d * d, axis=-1))

    assert np.allclose(dists(pos), dists(mirrored), atol=1e-12)
    # and every driven dihedral has flipped sign
    before = measure_dihedrals(pos, quartets)
    after = measure_dihedrals(mirrored, quartets)
    for b, a in zip(before, after):
        assert abs(((a + b + 180.0) % 360.0) - 180.0) < 1e-6, (b, a)
    # reflecting twice is the identity
    assert np.allclose(reflect(mirrored), pos, atol=1e-12)


def test_the_higher_member_of_a_discordant_pair_is_the_defective_one():
    """``discordant_pairs`` must always nominate the *higher* node for repair.

    A relaxed scan can only over-estimate the minimum at a node, so the
    higher member of a mirror pair is the one on the wrong branch.  Getting
    this backwards would replace good data with bad, so it is asserted rather
    than trusted.

    The five pairs are on the grid as it was before the fourth floor change
    (``reports/changes/branch_consistent_eref.md``), which this test now
    rebuilds from the archives. The branch-consistent reference side has no
    discordant pair at all, and that is asserted too.
    """
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.mirror_repair import discordant_pairs

    unseen = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
    if not os.path.isfile(os.path.join(unseen, "acetanilide24_grid.npz")):
        pytest.skip("the 24 deg grid is not in this checkout")
    now = load_ground_truth(
        "acetanilide24", root=unseen, with_geometries=True, zeroing="type"
    )
    assert discordant_pairs(now) == []
    archive = os.path.join(REPO, "benchmarks", "ground_truth", "superseded",
                           "pre_eref_fix", "acetanilide24_ref_side.npz")
    if not os.path.isfile(archive):
        pytest.skip("the superseded 24 deg reference side is not in this checkout")
    from benchmarks.ground_truth.branch_consistent_eref import load_superseded_state

    gt = load_superseded_state("acetanilide24", "pre_eref_fix", zeroing="type",
                               with_geometries=True)
    e = np.asarray(gt.arrays["e_ref"], dtype=float)
    pairs = discordant_pairs(gt)
    assert len(pairs) == 5
    for p in pairs:
        assert e[p["bad_row"]] > e[p["good_row"]]
        assert p["excess_kcal"] > 0.05
        # the two targets really are mirror images
        for a, b in zip(p["bad_target"], p["good_target"]):
            assert abs(((a + b + 180.0) % 360.0) - 180.0) < 1e-6
    # sorted worst-first, so a reader sees the important one
    assert pairs[0]["excess_kcal"] == pytest.approx(9.7559, abs=0.01)


@pytest.mark.record_pin
def test_the_repair_is_a_cheap_substitute_for_doubling_the_starts():
    """Repairing the 4-start grid lands it where the 8-start grid is.

    ``shared`` floor 0.8484 -> **0.5716** and GAFF2 baseline 2.7501 ->
    2.6166, against the 8-start grid's 0.5807 and 2.6294 -- i.e. a reflection
    recovers what 545 s of extra ANI optimizations bought.  That is the
    practical recommendation this item ends on, for any achiral molecule.
    """
    fx = _repair("acetanilide24").get("fit_effect")
    if not fx:
        pytest.skip("mirror_repair.py was not run with --fit-effect")
    s8 = _checks("acetanilide24s8")
    assert fx["n_pairs_repaired"] == 5
    assert fx["before"]["shared_consistent_rmse"] == pytest.approx(0.8484, abs=0.01)
    assert fx["after"]["shared_consistent_rmse"] == pytest.approx(0.5716, abs=0.02)
    assert fx["after"]["gaff2_baseline_rmse"] == pytest.approx(2.6166, abs=0.02)
    # within 0.05 kcal/mol of the 8-start grid, for free
    assert abs(
        fx["after"]["shared_consistent_rmse"]
        - s8["floors"]["gaff"]["shared_consistent"]["rmse"]
    ) < 0.05
    assert abs(
        fx["after"]["gaff2_baseline_rmse"] - s8["floors"]["gaff2_baseline_rmse"]
    ) < 0.05


@pytest.mark.record_pin
def test_correcting_the_30_deg_reference_makes_its_floor_worse():
    """**The uncomfortable one.**  0.7806 -> 0.8688 when the 2 bad nodes are fixed.

    The published 30 deg floor was *flattered* by its own reference error:
    the two defective nodes sat where an additive basis wanted them, so
    correcting them costs 0.09 kcal/mol.  Same direction as the node-dropping
    sensitivity (0.8235) and larger, since repairing uses the corrected value
    rather than discarding the node.  It does not invalidate anything -- it
    bounds what the 0.7806 means.
    """
    fx = _repair("acetanilide").get("fit_effect")
    if not fx:
        pytest.skip("mirror_repair.py was not run with --fit-effect")
    assert fx["before"]["shared_consistent_rmse"] == pytest.approx(0.7806, abs=0.01)
    assert fx["after"]["shared_consistent_rmse"] == pytest.approx(0.8688, abs=0.02)
    assert fx["delta"]["shared_consistent_rmse"] > 0.05
    # while GAFF2's own baseline and the nominal fit both improve, so the
    # surface did get more self-consistent -- it is the shared basis that
    # loses its lucky nodes
    assert fx["delta"]["gaff2_baseline_rmse"] < 0.0
    assert fx["delta"]["nominal_rmse"] < 0.0


@pytest.mark.record_pin
def test_the_repair_is_exactly_a_no_op_on_a_clean_grid():
    """glycol: 0 pairs, and all three floors unchanged to the last bit."""
    fx = _repair("glycol").get("fit_effect")
    if not fx:
        pytest.skip("mirror_repair.py was not run with --fit-effect")
    assert fx["n_pairs_repaired"] == 0
    for key, delta in fx["delta"].items():
        assert delta == 0.0, key


def test_the_alias_is_negligible_on_every_shipped_export():
    """Every other committed export is alias-free, and this proves it.

    The three development molecules were built at 10, 15 and 20 deg, all of
    which are in DESIGN 3.9's clean list for the ``gaff`` basis, so their
    exports carry **exactly zero** unconstrainable amplitude.  glycol is at
    30 deg and therefore does alias ``n = 6``, but its fit barely uses that
    term (0.0012 kcal/mol, node torque 0.007), so the step costs it nothing
    measurable.  acetanilide at 30 deg is the only molecule where an aliasing
    step met large ``n = 6`` amplitudes -- which is why it was the only one
    whose MD failed.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    acetanilide's 30 deg exports now leave at most 0.2869 kcal/mol
    unconstrainable (was 2.4543), still the only non-negligible amount (glycol
    0.0012, every alias-free molecule exactly 0), so the alias is still
    confined to acetanilide.  The closing inference did not survive: its
    shipped ``n = 6`` content is now 3.1 kcal/mol summed rather than ~51, so
    the aliasing step no longer meets *large* ``n = 6`` amplitudes, and its 30
    deg MD no longer fails (ridged 309.5 K, raw 322.1 K on the published
    single-replica protocol, both inside the band).

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** "confined to acetanilide" did not survive either.
    acetanilide's 30 deg exports now leave at most 0.0041 kcal/mol
    unconstrainable (was 0.2869; one ``n = 6`` term, was three), the same
    order as glycol's 0.0014 (was 0.0012), so the aliasing step is
    negligible on both 30 deg molecules and exactly zero everywhere else.
    Formerly ``test_the_alias_is_confined_to_acetanilide``.
    """
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.md_populations.md_extension import alias_audit

    exported = os.path.join(REPO, "benchmarks", "md_populations", "exported")
    if not os.path.isdir(exported):
        pytest.skip("the exported frcmods are not in this checkout")
    unseen = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
    steps = {}
    for name in ("butane", "butanol", "ccssco"):
        try:
            steps[name] = float(load_ground_truth(name).step_deg)
        except Exception:  # noqa: BLE001
            continue
    for name in ("acetanilide", "acetanilide24", "acetanilide24s8", "glycol"):
        path = os.path.join(unseen, f"{name}_grid.npz")
        if os.path.isfile(path):
            steps[name] = float(load_ground_truth(name, root=unseen).step_deg)
    # the development molecules were built at alias-free steps
    for name, step in steps.items():
        if name in ("butane", "butanol", "ccssco"):
            assert abs((6.0 * step) % 180.0) > 1e-9, (name, step)

    worst = {}
    for fname in sorted(os.listdir(exported)):
        if not fname.endswith(".frcmod"):
            continue
        stem = fname[: -len(".frcmod")]
        for leg in ("_fitted_ridge", "_fitted_nominal", "_fitted"):
            if stem.endswith(leg):
                mol = stem[: -len(leg)]
                break
        else:
            continue
        if mol not in steps:
            continue
        aud = alias_audit(os.path.join(exported, fname), steps[mol])
        worst[mol] = max(
            worst.get(mol, 0.0), aud["total_unconstrained_amplitude_kcal"]
        )
    assert worst, "no exported frcmod matched a known grid"
    for mol, amp in worst.items():
        if mol == "acetanilide":
            # was 2.4543 before the branch-consistency fix, 0.2869 (abs 0.05)
            # on 2026-12-09
            assert amp == pytest.approx(0.0041, abs=0.002)
            assert amp < 0.01          # negligible, like glycol's
        elif mol == "glycol":
            assert amp < 0.01          # aliasing step, negligible amplitude
        else:
            assert amp == 0.0, (mol, amp)   # alias-free step: exactly zero


# --------------------------------------------------------------------------
# what the independent audit found, pinned so it cannot regress unnoticed
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_md_exports_do_not_zero_the_benzene_ring():
    """Audit finding 11, confirmed **not** to affect the MD legs of this item.

    The auditor found that a ``shared`` export writes frcmod records for
    quartets ``mm`` never zeroed, and that on guaiacol this flattens a benzene
    ring (0.1801 kcal/mol export error, ring puckered to 57 deg).  acetanilide
    has a benzene ring too, so the question is live here.

    The MD legs are clean, and this test says why rather than hoping: they are
    exported by ``forcefield._export``, which passes the **consistent
    type-level instance list** and ``zero_scope="central_bond"``, so only
    torsions on a driven central type bond are touched.  The ring quartets
    (``ca-ca-ca-ca``, ``ca-ca-ca-ha``, ``ha-ca-ca-ha``) are not on one and
    must therefore appear nowhere in the exported frcmods -- not as a fitted
    record and not as an explicit zero.

    The **CLI's own** export of the same molecule is a different story and is
    pinned by the companion test below.
    """
    exported = os.path.join(REPO, "benchmarks", "md_populations", "exported")
    if not os.path.isdir(exported):
        pytest.skip("the exported frcmods are not in this checkout")
    ring = ("ca-ca-ca-ca", "ca-ca-ca-ha", "ha-ca-ca-ha", "ha-ca-ca-ns")
    checked = 0
    for fname in sorted(os.listdir(exported)):
        if not (fname.startswith("acetanilide") and fname.endswith(".frcmod")):
            continue
        checked += 1
        with open(os.path.join(exported, fname)) as fh:
            text = fh.read()
        dihe = text.split("DIHE", 1)[1].split("IMPROPER", 1)[0]
        for key in ring:
            spaced = key.replace("-", " -").replace("ca -", "ca-")
            assert key not in dihe.replace(" ", ""), (fname, key)
            del spaced
    assert checked >= 4, "no acetanilide export was examined"


@pytest.mark.record_pin
@pytest.mark.needs_ambertools
def test_the_cli_export_does_zero_the_benzene_ring():
    """Audit finding 11, **reproduced on acetanilide** through the documented path.

    The auditor found it on guaiacol, a molecule the project had never seen.
    It reproduces on acetanilide -- which *is* one of the project's committed
    grid molecules -- through the headline ``fit`` command: the run's
    ``updated.frcmod`` carries explicit ``0.0000`` records for
    ``ca-ca-ca-ca``, ``ca-ca-ca-ha``, ``ha-ca-ca-ha`` and ``ha-ca-ca-ns``,
    i.e. a **flat benzene ring**, because the CLI builds the MM engine with
    the whole ``TorsionInventory`` while ``mm.py`` zeroes only the driven
    central type bonds.

    Skipped unless the (gitignored) ``fit`` run tree is present, since that is
    what the file lives in; the point of the test is that a rerun of the
    documented workflow must not silently start or stop doing this.
    """
    run = os.path.join(REPO, "work", "item7", "acetanilide24s8", "updated.frcmod")
    if not os.path.isfile(run):
        pytest.skip(
            "no fit run tree here; rerun the fit command in "
            "reports/changes/item9c_acetanilide_24deg.md section 1"
        )
    with open(run) as fh:
        dihe = fh.read().split("DIHE", 1)[1].split("IMPROPER", 1)[0]
    zeroed = set()
    for line in dihe.splitlines():
        if "PANI2 zeroed" not in line:
            continue
        zeroed.add(line[:11].replace(" ", ""))
    for key in ("ca-ca-ca-ca", "ca-ca-ca-ha", "ha-ca-ca-ha"):
        assert key in zeroed, (
            f"{key} is no longer zeroed by the CLI export -- if this was "
            "fixed, update the audit finding 11 record in "
            "reports/changes/item9c_acetanilide_24deg.md"
        )
