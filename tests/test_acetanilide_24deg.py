"""Item 9c: acetanilide regenerated at the alias-free 24 deg step.

Three questions, pinned as numbers rather than described in prose:

1. **Did the step remove the alias?**  Unambiguously yes.  The 30 deg grid
   leaves ``PK |sin(PHASE)|`` = 2.4543 kcal/mol of amplitude that no node can
   see, carried by ``n = 6`` terms whose ``PK`` runs to 16.5 kcal/mol.  At 24
   deg no periodicity of the ``gaff`` basis is aliased at all, and the fitted
   ``n = 6`` amplitudes collapse from 52.1 kcal/mol summed to 1.8.

2. **Did the reference get better?**  No -- it got *worse*, and these tests
   say so.  The 24 deg grid breaks the mirror symmetry of an achiral molecule
   by 1.0049 kcal/mol RMS against 0.4805 at 30 deg, from 5 of 225 nodes
   against 2 of 144, with a worst excess of 9.756 against 3.121 kcal/mol.  So
   the experiment does **not** disentangle the alias from the branch error.
   What makes the inference survive is the direction: the reference degraded
   while the dynamics improved.

3. **Did the MD get better?**  Yes for the force field the package ships (the
   ridge-regularised one) and no for the unregularised one.  On the published
   single-replica protocol the ridged export goes from 354.1 K to 320.6 K at
   a 300 K target, i.e. from outside the 15% band to inside it; the raw
   export goes from 352.0 K to 418.9 K, i.e. further outside.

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
CHECKS_JSON = os.path.join(DATA, "unseen_grid_checks.json")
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


def test_the_ridge_off_sensitivity_is_the_published_number():
    """Guard on the field this project's reports actually quote.

    **Convention decided while item 9c ran** (coordinator, ``d516b83``): the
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


def test_the_alias_was_inflating_the_n6_amplitudes_by_a_factor_of_28():
    """52.1 kcal/mol of summed ``n = 6`` ``PK`` at 30 deg, 1.83 at 24 deg.

    This is the mechanism, measured.  With ``sin(6 phi)`` identically zero on
    a 30 deg grid, half of every ``n = 6`` term is invisible to least squares,
    and the solver is free to put 10-16 kcal/mol into each of four parameter
    sets because only the cosine half is ever scored.  Restore the sine
    column and it does not: the largest surviving ``n = 6`` amplitude is
    1.04 kcal/mol.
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
    # and the same collapse in the frcmod the package would ship, read back
    # out of the file by md_extension.amplitude_content
    a = _md(MD24_JSON)["n6_content"]["fitted_ridge"]
    b = _md(MD30_JSON)["n6_content"]["fitted_ridge"]
    assert b["sum_abs_pk"] == pytest.approx(50.861, abs=0.5)
    assert a["sum_abs_pk"] == pytest.approx(1.270, abs=0.05)
    assert b["max_abs_pk"] > 10.0 > a["max_abs_pk"]


# --------------------------------------------------------------------------
# the MD check
# --------------------------------------------------------------------------


def test_the_24_deg_ridged_export_is_thermally_faithful():
    """**The headline.**  320.6 K at a 300 K target, where 30 deg gave 354.1.

    Same protocol as item 9b so the numbers are comparable: L-BFGS probe, a
    1/100/300 K ladder at 0.5 ps, then a sustained 10 ps replica at 300 K with
    dt = 1 fs, judged on whether the production mean kinetic temperature is
    within 15% of the target.  ``fitted_ridge`` is the force field the package
    ships (``FitSettings.ridge_auto``).
    """
    md = _md(MD24_JSON)
    v = md["verdict"]["fitted_ridge"]
    assert v["integrable"] is True
    assert v["intact"] is True
    assert v["ladder_all_ok"] is True
    assert v["sustained_mean_K"] == pytest.approx(320.6, abs=1.5)
    assert v["sustained_max_K"] == pytest.approx(659.9, abs=5.0)
    assert abs(v["sustained_mean_K"] / TARGET_K - 1.0) <= BAND
    assert v["thermostat_faithful_vs_target"] is True
    assert v["thermostat_faithful"] is True
    # the 30 deg leg of the same molecule, same protocol, for contrast
    old = _md(MD30_JSON)["verdict"]["fitted_ridge"]
    assert old["sustained_mean_K"] == pytest.approx(354.1, abs=1.5)
    assert abs(old["sustained_mean_K"] / TARGET_K - 1.0) > BAND
    assert old["thermostat_faithful_vs_target"] is False


def test_the_unregularised_export_is_unfaithful_at_both_steps_and_worse_at_24():
    """418.9 K at 24 deg against 352.0 K at 30 deg: the raw fit got worse.

    ``fitted`` is the unregularised ``shared`` fit, which is a *floor*
    measurement and not what the package ships.  Removing the alias does not
    rescue it -- its cancellation ratio rises from 11.7 to 18.4 and its
    largest exported amplitude from 68.1 to 143.4 kcal/mol -- so the alias was
    not the only thing wrong with it, and the ridge is still load-bearing.
    """
    new = _md(MD24_JSON)["verdict"]["fitted"]
    old = _md(MD30_JSON)["verdict"]["fitted"]
    assert new["sustained_mean_K"] == pytest.approx(418.9, abs=2.0)
    assert old["sustained_mean_K"] == pytest.approx(352.0, abs=2.0)
    assert new["thermostat_faithful_vs_target"] is False
    assert old["thermostat_faithful_vs_target"] is False
    assert new["sustained_mean_K"] > old["sustained_mean_K"]
    assert new["cancellation_ratio"] == pytest.approx(18.39, abs=0.2)
    assert old["cancellation_ratio"] == pytest.approx(11.68, abs=0.2)
    assert new["max_abs_pk"] > old["max_abs_pk"]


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


def test_there_is_nothing_left_for_the_de_alias_diagnostic_to_do():
    """The item 9b probe is **not applicable** to the 24 deg export.

    It snapped every aliased term's phase onto the identifiable axis and made
    acetanilide's dynamics worse (567.6 K against 354.1 un-snapped), which is
    how the phase explanation was refuted.  At 24 deg there is no aliased term
    to snap, which is the same statement as "the amplitude, not the phase, was
    the problem" seen from the other side.
    """
    probe = _md(MD24_JSON)["dealias_probe"]
    assert probe["applicable"] is False
    assert "no aliased periodicity" in probe["reason"]
    for leg in ("fitted", "fitted_ridge"):
        aud = _md(MD24_JSON)["alias_audit"][leg]
        assert aud["n_terms"] == 0
        assert aud["total_unconstrained_amplitude_kcal"] == 0.0
        assert aud["node_torque_kcal_per_rad"] == 0.0
    # the 30 deg probe is still on record and still worse than not doing it
    old = _md(MD30_JSON)
    assert old["dealias_probe"]["applicable"] is True
    rows = {r["temperature_K"]: r for r in old["dealias_probe"]["ladder"]}
    assert rows[300.0]["mean_temperature_K"] > (
        old["sustained"]["results"]["fitted_ridge"]["mean_temperature_K"]
    )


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


def test_the_24_deg_ridged_export_holds_the_thermostat_over_48_replicas():
    """309.9 +- 17.8 K, ratio 1.033, and 1 replica of 48 outside the band.

    One trajectory cannot distinguish a 10% difference of means from the
    spread of the thermostat itself, and the published item 9/9b sustained
    numbers are each **one** replica at index 0.  So the run is repeated over
    48 disjoint RNG streams (``seed + 1000 * r``) from the same start
    geometry.  The 24 deg ridged export then matches GAFF2's own
    band-exceedance rate exactly -- 1 of 48 against 1 of 48 -- while sitting
    22 K above it on the mean.
    """
    means = _means(MD24_JSON, "fitted_ridge")
    gaff = _means(MD24_JSON, "gaff2")
    assert means.size == 48
    assert float(means.mean()) == pytest.approx(309.9, abs=2.0)
    assert float(means.std(ddof=1)) == pytest.approx(17.8, abs=2.0)
    assert abs(float(means.mean()) / TARGET_K - 1.0) <= BAND
    outside = int(np.sum(np.abs(means / TARGET_K - 1.0) > BAND))
    gaff_outside = int(np.sum(np.abs(gaff / TARGET_K - 1.0) > BAND))
    assert outside <= 2
    assert outside <= gaff_outside + 1, (
        f"{outside}/48 replicas outside the band against GAFF2's "
        f"{gaff_outside}/48"
    )
    # GAFF2 is identical in both runs, so it is a shared control
    assert np.allclose(gaff, _means(MD30_JSON, "gaff2"))


def test_the_paired_48_replica_improvement_is_12_kelvin_and_significant():
    """ridge24 - ridge30 = -12.2 K, t = -3.37 on 48 paired replicas.

    The pairing is legitimate and is what makes 12 K resolvable at all: for
    each ``r`` the two legs use the *same* RNG stream, the same start geometry
    and the same GAFF2 topology, and differ only in the grid the torsions were
    fitted on.  Unpaired, the two distributions (322.1 +- 20.3 and
    309.9 +- 17.8) overlap heavily.
    """
    d = _means(MD24_JSON, "fitted_ridge") - _means(MD30_JSON, "fitted_ridge")
    n = d.size
    assert n == 48
    se = float(d.std(ddof=1)) / np.sqrt(n)
    t = float(d.mean()) / se
    assert float(d.mean()) == pytest.approx(-12.2, abs=2.5)
    assert t == pytest.approx(-3.37, abs=0.6)
    assert t < -2.0, "the 24 deg ridged export must be measurably cooler"
    # the raw export moves the other way, and by more
    dr = _means(MD24_JSON, "fitted") - _means(MD30_JSON, "fitted")
    t_raw = float(dr.mean()) / (float(dr.std(ddof=1)) / np.sqrt(n))
    assert float(dr.mean()) == pytest.approx(40.3, abs=4.0)
    assert t_raw > 2.0


def test_the_single_replica_verdict_overstated_the_30_deg_defect():
    """**A caveat on the published number, measured rather than suspected.**

    Item 9b records the 30 deg ridged export at 354.1 K, i.e. 1.18 of target
    and *outside* the 15% band, from one 10 ps replica.  Over 48 replicas that
    leg averages 322.1 +- 20.3 K, a ratio of 1.074, which is **inside** the
    band: replica 0 was a draw from the upper tail, 1.6 standard deviations
    out.  The improvement at 24 deg is real and significant (previous test),
    but the binary pass/fail flip on a single trajectory overstates its size.

    What does *not* depend on the replica is the exceedance rate: 8 of 48
    replicas of the 30 deg export sit outside the band against 1 of 48 at 24
    deg and 1 of 48 for GAFF2.
    """
    md30 = _md(MD30_JSON)
    means = _means(MD30_JSON, "fitted_ridge")
    replica0 = md30["sustained"]["results"]["fitted_ridge"]["mean_temperature_K"]
    assert replica0 == pytest.approx(354.1, abs=1.5)
    assert abs(replica0 / TARGET_K - 1.0) > BAND          # the published verdict
    assert abs(float(means.mean()) / TARGET_K - 1.0) <= BAND   # the replica mean
    z = (replica0 - float(means.mean())) / float(means.std(ddof=1))
    assert z > 1.0, "replica 0 is in the upper tail of its own leg"
    outside30 = int(np.sum(np.abs(means / TARGET_K - 1.0) > BAND))
    outside24 = int(
        np.sum(np.abs(_means(MD24_JSON, "fitted_ridge") / TARGET_K - 1.0) > BAND)
    )
    assert outside30 >= 5
    assert outside24 < outside30


def test_the_worst_instantaneous_excursion_is_halved_at_24_deg():
    """953 K -> 660 K over 48 replicas; the raw export goes to 2142 K.

    The mean temperature says whether the thermostat holds; the worst
    instantaneous kinetic temperature over every replica says how violent the
    potential's roughness is when it does bite.  GAFF2's own worst is 568 K
    from the same start, so 660 K is in the same régime and 2142 K is not.
    """
    r24, _ = _spread(MD24_JSON, "fitted_ridge")
    r30, _ = _spread(MD30_JSON, "fitted_ridge")
    raw24, _ = _spread(MD24_JSON, "fitted")
    gaff, _ = _spread(MD24_JSON, "gaff2")
    assert r30["worst_max_temperature_K"] == pytest.approx(952.3, abs=10.0)
    assert r24["worst_max_temperature_K"] == pytest.approx(659.9, abs=10.0)
    assert raw24["worst_max_temperature_K"] == pytest.approx(2142.1, abs=25.0)
    assert r24["worst_max_temperature_K"] < 0.75 * r30["worst_max_temperature_K"]
    assert gaff["worst_max_temperature_K"] == pytest.approx(567.9, abs=10.0)
    assert raw24["worst_max_temperature_K"] > 3 * gaff["worst_max_temperature_K"]


def test_the_published_30_deg_md_numbers_are_reproducible():
    """A rerun of item 9b's protocol on the committed 30 deg grid reproduces it.

    Not a tautology: the 30 deg legs were re-measured here, in this
    environment, months of commits later, and the frcmods the package ships
    came back byte for byte.  Without this the 30-vs-24 comparison would rest
    on a number nobody had reproduced.
    """
    old = _md(MD30_JSON)
    assert old["force_fields"]["fitted"]["fit_rmse"] == pytest.approx(
        0.7806, abs=0.001
    )
    assert old["force_fields"]["fitted_ridge"]["fit_rmse"] == pytest.approx(
        0.7875, abs=0.001
    )
    assert old["gaff2_baseline_rmse"] == pytest.approx(1.9104, abs=0.001)
    assert old["alias_audit"]["fitted"][
        "total_unconstrained_amplitude_kcal"
    ] == pytest.approx(2.4543, abs=0.01)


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


def test_both_legs_are_faithful_on_the_8_start_grid():
    """**The complete fix.**  Even the unregularised export holds 300 K now.

    On the 30 deg grid neither fitted leg was faithful; at 24 deg with 4
    starts the ridged one was and the raw one was further out than before.
    With 8 starts both are, over 48 replicas, and the ridged leg is the
    *coldest* of the three and statistically indistinguishable from GAFF2.
    """
    md = _md(MD24S8_JSON)
    for leg in ("fitted", "fitted_ridge"):
        v = md["verdict"][leg]
        assert v["integrable"] is True
        assert v["intact"] is True
        assert v["thermostat_faithful_vs_target"] is True, leg
    assert md["verdict"]["fitted"]["sustained_mean_K"] == pytest.approx(
        317.6, abs=2.0
    )
    assert md["verdict"]["fitted_ridge"]["sustained_mean_K"] == pytest.approx(
        285.9, abs=2.0
    )
    ridged = _means(MD24S8_JSON, "fitted_ridge")
    raw = _means(MD24S8_JSON, "fitted")
    gaff = _means(MD24S8_JSON, "gaff2")
    assert ridged.size == 48
    assert float(ridged.mean()) == pytest.approx(292.2, abs=2.0)
    assert float(raw.mean()) == pytest.approx(310.1, abs=2.5)
    assert abs(float(ridged.mean()) / TARGET_K - 1.0) <= BAND
    assert abs(float(raw.mean()) / TARGET_K - 1.0) <= BAND
    # no replica of the ridged leg leaves the band -- better than GAFF2 itself
    assert int(np.sum(np.abs(ridged / TARGET_K - 1.0) > BAND)) == 0
    assert int(np.sum(np.abs(gaff / TARGET_K - 1.0) > BAND)) >= 1


def test_the_cancellation_ratio_finally_drops_below_the_warning_threshold():
    """4.06 on the ridged export, against 9.63 at 30 deg and 9.42 at 24/4.

    ``cancellation_warn`` is 10, and every previous acetanilide export sat
    just under it after regularisation -- i.e. the warning was being dodged,
    not cleared.  On the 8-start grid the ridged fit lands at 4.06 with
    ``max |PK| = 15.0`` against 48.5 and 41.1, and the force at the node the
    fit was scored at falls from ~16 kcal/mol/A to 3.4, which is GAFF2's
    regime rather than 100x it.
    """
    s8 = _md(MD24S8_JSON)["verdict"]["fitted_ridge"]
    s4 = _md(MD24_JSON)["verdict"]["fitted_ridge"]
    s30 = _md(MD30_JSON)["verdict"]["fitted_ridge"]
    assert s8["cancellation_ratio"] == pytest.approx(4.06, abs=0.15)
    assert s8["cancellation_ratio"] < 10.0 < s4["cancellation_ratio"] + 1.0
    assert s4["cancellation_ratio"] == pytest.approx(9.42, abs=0.15)
    assert s30["cancellation_ratio"] == pytest.approx(9.63, abs=0.15)
    assert s8["max_abs_pk"] == pytest.approx(15.03, abs=0.3)
    assert s8["max_abs_pk"] < 0.4 * s30["max_abs_pk"]
    assert s8["max_abs_force_at_node_kcal_per_A"] == pytest.approx(3.415, abs=0.2)
    assert s8["max_abs_force_at_node_kcal_per_A"] < 0.3 * (
        s30["max_abs_force_at_node_kcal_per_A"]
    )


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


def test_the_clean_grid_has_nothing_to_repair():
    """glycol passes the guard, so the repair correctly finds no work.

    A repair tool that "fixes" a clean grid would be rewriting good data, so
    this is the control.
    """
    rep = _repair("glycol")
    assert rep["n_pairs_discordant"] == 0
    assert rep["total_excess_removed_kcal"] == 0.0


def test_the_recipe_needs_both_halves():
    """Step and starts, not either alone -- the summary of the whole item.

    * 30 deg, 4 starts: aliased, ridged export **unfaithful** (1.074 of
      target over 48 replicas, 8/48 replicas outside the band);
    * 24 deg, 4 starts: alias gone, ridged export faithful (1.033) but the
      **raw** export worse than before (1.242) and the grid's mirror
      violation doubled;
    * 24 deg, 8 starts: **both** legs faithful (1.034 and 0.974), mirror
      violation below the 30 deg grid's, floor basis-limited again.
    """
    r30 = _means(MD30_JSON, "fitted_ridge").mean() / TARGET_K
    r24 = _means(MD24_JSON, "fitted_ridge").mean() / TARGET_K
    r88 = _means(MD24S8_JSON, "fitted_ridge").mean() / TARGET_K
    w30 = _means(MD30_JSON, "fitted").mean() / TARGET_K
    w24 = _means(MD24_JSON, "fitted").mean() / TARGET_K
    w88 = _means(MD24S8_JSON, "fitted").mean() / TARGET_K
    # the ridged leg improves monotonically toward the target
    assert abs(r88 - 1.0) < abs(r24 - 1.0) < abs(r30 - 1.0)
    # the raw leg gets WORSE at 24/4 and only recovers with more starts
    assert abs(w24 - 1.0) > abs(w30 - 1.0)
    assert abs(w88 - 1.0) < abs(w30 - 1.0)
    # only the last configuration has both legs inside the band
    assert abs(r88 - 1.0) <= BAND and abs(w88 - 1.0) <= BAND
    assert abs(w24 - 1.0) > BAND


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
    """
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.mirror_repair import discordant_pairs

    unseen = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
    if not os.path.isfile(os.path.join(unseen, "acetanilide24_grid.npz")):
        pytest.skip("the 24 deg grid is not in this checkout")
    gt = load_ground_truth(
        "acetanilide24", root=unseen, with_geometries=True, zeroing="type"
    )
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


def test_the_repair_is_exactly_a_no_op_on_a_clean_grid():
    """glycol: 0 pairs, and all three floors unchanged to the last bit."""
    fx = _repair("glycol").get("fit_effect")
    if not fx:
        pytest.skip("mirror_repair.py was not run with --fit-effect")
    assert fx["n_pairs_repaired"] == 0
    for key, delta in fx["delta"].items():
        assert delta == 0.0, key


def test_the_alias_is_confined_to_acetanilide():
    """Every other committed export is alias-free, and this proves it.

    The three development molecules were built at 10, 15 and 20 deg, all of
    which are in DESIGN 3.9's clean list for the ``gaff`` basis, so their
    exports carry **exactly zero** unconstrainable amplitude.  glycol is at
    30 deg and therefore does alias ``n = 6``, but its fit barely uses that
    term (0.0012 kcal/mol, node torque 0.007), so the step costs it nothing
    measurable.  acetanilide at 30 deg is the only molecule where an aliasing
    step met large ``n = 6`` amplitudes -- which is why it was the only one
    whose MD failed.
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
            assert amp == pytest.approx(2.4543, abs=0.05)
        elif mol == "glycol":
            assert amp < 0.01          # aliasing step, negligible amplitude
        else:
            assert amp == 0.0, (mol, amp)   # alias-free step: exactly zero


# --------------------------------------------------------------------------
# what the independent audit found, pinned so it cannot regress unnoticed
# --------------------------------------------------------------------------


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
