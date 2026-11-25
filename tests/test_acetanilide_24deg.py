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

    The un-suffixed ``floor_without_defective_*`` is measured with a bare
    ``FitSettings()``, i.e. with ``ridge_auto=True``, the production default;
    ``floors()['shared_consistent']`` is measured with the penalty **off**.
    They are not comparable, and the acetanilide numbers published in
    ``reports/changes/item7_unseen_molecules.md`` (0.8235 / 0.9571) are the
    ridge-off ones.  Recomputing the un-suffixed field today gives 0.9430 /
    1.0832, so without this distinction a regeneration of that JSON would
    silently change a published number -- and would break
    ``test_acetanilide_floor_is_basis_limited_not_reference_limited``.
    """
    mp = _checks("acetanilide")["mirror_pairs"]
    assert mp["floor_without_defective_gaff_unridged"] == pytest.approx(
        0.8235, abs=0.02
    )
    assert mp["floor_without_defective_alias_free_unridged"] == pytest.approx(
        0.9571, abs=0.02
    )
    # the published number IS the ridge-off one
    assert mp["floor_without_defective_gaff"] == pytest.approx(
        mp["floor_without_defective_gaff_unridged"], abs=1e-9
    )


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
