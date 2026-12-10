"""The published floor is now a bound, and the row-order lottery is gone.

Audit finding 1, the half about the floor itself.  Until 2026-12-06
``gtfit.FLOOR_SETTINGS_OVERRIDES`` left ``term_search`` at its production
default, so the published floor was *the greedy term search at whichever row
order the grid happened to be stored in*.  ``fitting._fold_indices`` partitions
the CV folds by row **position**, so the fold split -- and therefore the model
the search selects -- moved with that order, and on all five grids some
reordering of the same points got below the published value.  A number a
reordering gets below is not a floor.

The definition is now the **minimum of the basis**: ordinary least squares with
every periodicity present, no penalty, on every usable node.  Two things follow,
and this module measures both rather than asserting them.

**It is a bound.**  Every term set the greedy search could select is a subset of
the full basis, so its OLS residual cannot be below the full basis's.  So the
greedy value is above the floor on every molecule and in every design mode --
and so is the greedy value at *every* permuted row order, favourable draws
included.

**It does not depend on the row order.**  An OLS solution is invariant under a
permutation of its rows, and ``term_search="none"`` leaves no search to
perturb, so the only movement left is solver noise.  Measured live here on
butane and acetanilide (10 permutations each, fixed seed) and over all five
grids and all three published design modes from
``reports/data/floor_definition.json``.  The ``shared`` mode, which is where
every headline floor comes from, 10 permutations at seed 20261206:

=============== ========= ========= ================= ===============
grid            floor     was       basis-min spread  greedy spread
=============== ========= ========= ================= ===============
butane          0.0039    0.0154    1.6e-12           0.0020
1-butanol       0.2024    0.2182    2.4e-13           0.0157
ccssco          1.4986    1.5006    1.8e-15           0.0103
acetanilide     0.6591    0.7806    8.5e-14           **0.4039**
glycol          0.5991    0.6545    3.5e-13           0.0144
=============== ========= ========= ================= ===============

The butane, 1-butanol and ccssco rows moved on 2026-12-08 when the type-level
``E_MM`` sidecar became a single point at ``geom_mm`` (audit A-P1,
``reports/changes/ap1_sidecar.md``); the "was" column is still the greedy value
at the stored row order, re-measured on the corrected surface, so both columns
are like-for-like.  Under the previous sidecar the same five rows read
0.0042/0.0092, 0.2085/0.2158, 1.4986/1.5006, and the two unseen grids are
unchanged because their sidecars are identity copies.

Ten orders of magnitude, and on acetanilide thirteen.  Over those same 150
permuted fits (5 grids x 3 modes x 10 orders) **no row order put the greedy
value below the bound**, where the old definition was beaten by some row order
on all five grids.

**Conditioning is handled by the sibling tests below, not by ignoring it.**
The full basis is collinear (``cond`` 1.9e4 on acetanilide, 4.3e6 on butane),
so the coefficient *vector* is unstable.  A floor is a residual, not a
parameter set: the residual is invariant across every ``rcond`` that keeps the
solve at full rank, and only moves once ``rcond`` climbs above ``1/cond`` and
the solver starts truncating real directions -- which is truncated-SVD
regularization, a different and higher bound, not instability.  See DESIGN
3.2a.

Measurements: ``benchmarks/validation/floor_definition.py`` ->
``reports/data/floor_definition.json``.  The superseded quantity is still
measured by ``benchmarks/validation/floor_lottery.py``, whose tests
(``test_floor_is_not_a_floor.py``, ``test_floor_lottery_result.py``) pin the
defect this change removes.
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

MEASURED = os.path.join(REPO, "reports", "data", "floor_definition.json")
ALL_FIVE = ("acetanilide", "butane", "butanol", "ccssco", "glycol")
MODES = ("shared", "nominal", "nominal_typelevel")

#: how far the basis minimum may move under a row permutation.  Generous by
#: three orders of magnitude against the ~1e-12 measured, because this is a
#: statement about LAPACK noise and not a tuned threshold -- a real lottery
#: moves the number by 1e-2, so nothing in between needs resolving.
INVARIANT_TOL = 1.0e-9


def _measured(name=None, mode=None):
    if not os.path.isfile(MEASURED):
        pytest.skip(
            "reports/data/floor_definition.json has not been measured; run "
            "benchmarks/validation/floor_definition.py --molecule all"
        )
    with open(MEASURED) as fh:
        payload = json.load(fh)
    if name is None:
        return payload
    rec = payload["molecules"].get(name)
    if not rec or rec.get("skipped"):
        pytest.skip(f"no floor measurement for {name}")
    return rec if mode is None else rec[mode]


# ==========================================================================
# 1. the definition itself
# ==========================================================================


def test_the_floor_overrides_force_the_full_basis_and_no_penalty():
    """The three settings that make the number a bound, pinned as settings.

    ``term_search="none"`` is what makes it a minimum rather than a draw; the
    two ridge fields are what make it a minimum of the residual rather than of
    a penalised objective.
    """
    from benchmarks.validation import gtfit

    assert gtfit.FLOOR_SETTINGS_OVERRIDES["term_search"] == "none", (
        "without term_search='none' the floor is one draw of a row-order "
        "lottery again (audit finding 1)"
    )
    assert gtfit.FLOOR_SETTINGS_OVERRIDES["ridge_auto"] is False
    assert gtfit.FLOOR_SETTINGS_OVERRIDES["ridge"] == 0.0


def test_production_defaults_are_untouched_by_the_floor_definition():
    """The floor is a benchmark quantity. Production must not inherit it.

    An unregularized full-basis ``shared`` fit is not integrable (DESIGN
    3.8a/3.8b), so if these three defaults ever followed
    ``FLOOR_SETTINGS_OVERRIDES`` the package would start exporting force
    fields that destroy the molecule.
    """
    from parametrizani2.types import FitSettings

    s = FitSettings()
    assert s.term_search == "greedy"
    assert s.ridge_auto is True


def test_an_explicitly_passed_settings_object_still_wins():
    """``_floor_settings`` must keep respecting the caller.

    Several measurements (the ``ridged`` column of ``floor_lottery.py``, the
    ridge tests in ``test_cancellation_check.py``) exist only because a caller
    can ask this harness for a non-floor configuration.
    """
    from benchmarks.validation.gtfit import _floor_settings
    from parametrizani2.types import FitSettings

    mine = FitSettings(term_search="greedy", ridge_auto=True)
    got, rest = _floor_settings(mine, {})
    assert got is mine, "an explicit settings object must pass through untouched"
    assert rest == {}

    defaulted, _rest = _floor_settings(None, {})
    assert defaulted.term_search == "none"
    assert defaulted.ridge_auto is False
    assert defaulted.ridge == 0.0

    # and an explicit override still beats the floor default
    overridden, _rest = _floor_settings(None, {"term_search": "greedy"})
    assert overridden.term_search == "greedy"
    assert overridden.ridge_auto is False


# ==========================================================================
# 2. the lottery is gone -- measured live, not read from a file
# ==========================================================================


def _live_case(name):
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth

    if name in ("acetanilide", "glycol"):
        from benchmarks.unseen.export_grid import unseen_system
        from benchmarks.unseen.molecules import UNSEEN_DIR

        path = os.path.join(UNSEEN_DIR, f"{name}_grid.npz")
        if not os.path.isfile(path):
            pytest.skip(f"{name} grid not in this checkout")
        gt = load_ground_truth(
            name, root=UNSEEN_DIR, zeroing="type", with_geometries=True
        )
        return gt, unseen_system(name)

    from benchmarks.validation.systems import cached_only

    grids = os.path.join(REPO, "benchmarks", "ground_truth")
    for suffix in ("_grid.npz", "_emm_typelevel.npz", "_geoms.npz"):
        if not os.path.isfile(os.path.join(grids, f"{name}{suffix}")):
            pytest.skip(f"{name}{suffix} not in this checkout")
    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip(f"no cached {name} topology")
    return load_ground_truth(
        name, zeroing="type", with_geometries=True
    ), sysinfo


@pytest.mark.parametrize("name", ["butane", "acetanilide"])
def test_the_basis_minimum_does_not_move_with_the_row_order(name):
    """**The point of the change**, measured on two molecules, live.

    10 permutations of the stored row order with a fixed seed.  The basis
    minimum must be the same number every time.

    acetanilide is included because it is where the lottery was worst: its
    greedy spread over 50 orders was 0.4379 kcal/mol, more than half the
    published floor it was quoted as.

    **The control changed on 2026-12-10 (audit items 5 and 13,
    ``reports/changes/row_order_invariance.md``).**  As written, the test
    proved the permutations reached the fitter by requiring the *greedy*
    value to move with the row order -- i.e. by asserting the defect.  The CV
    folds are now keyed on the points (``fitting._fold_order``), so the greedy
    value no longer moves (butane spread 3.5e-18, acetanilide 0), and that
    assertion would now be asserting a bug back.  It is replaced by three that
    are each stronger than it:

    * every permuted grid really is in a different order (checked on its
      ``e_ref`` column), so the permutation reaches the fitter;
    * the greedy value is now **invariant** too, to the same tolerance as the
      basis minimum;
    * the contrast the old control supplied survives as a **seed** contrast:
      five ``random_state`` values move the greedy value by more than
      ``20 * INVARIANT_TOL`` (butane 0.0153-0.0168, acetanilide 0.84-0.96), so
      the search is still sensitive to its folds and the invariance above is
      not vacuous.

    Old -> new: ``greedy spread over row orders > 2e-8`` -> ``< 1e-9``, plus
    the two checks above.  The bound is still asserted at every order and at
    every seed.
    """
    from benchmarks.validation import gtfit

    gt, sysinfo = _live_case(name)
    rng = np.random.default_rng(20261206)
    stored_e_ref = np.asarray(gt.e_ref, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _res, floor = gtfit.consistent_full_grid_fit(gt, sysinfo)
        _res, greedy_stored = gtfit.consistent_full_grid_fit(
            gt, sysinfo, term_search="greedy")
        basis, greedy = [], []
        for _ in range(10):
            shuffled = gtfit.permute_grid(gt, rng.permutation(int(gt.n_points)))
            assert not np.array_equal(
                np.asarray(shuffled.e_ref, dtype=float), stored_e_ref
            ), f"{name}: a 'permutation' left the rows in the stored order"
            basis.append(
                float(gtfit.consistent_full_grid_fit(shuffled, sysinfo)[1])
            )
            greedy.append(float(gtfit.consistent_full_grid_fit(
                shuffled, sysinfo, term_search="greedy"
            )[1]))
        by_seed = [
            float(gtfit.consistent_full_grid_fit(
                gt, sysinfo, term_search="greedy", random_state=seed)[1])
            for seed in range(5)
        ]

    moved = float(np.max(np.abs(np.asarray(basis) - float(floor))))
    assert moved < INVARIANT_TOL, (
        f"{name}: the floor moved by {moved:.3g} kcal/mol under a row "
        "permutation, so it is a draw again and not a bound"
    )
    greedy_moved = float(np.max(np.abs(np.asarray(greedy) - greedy_stored)))
    assert greedy_moved < INVARIANT_TOL, (
        f"{name}: the greedy fit moved by {greedy_moved:.3g} kcal/mol under a "
        "row permutation; the CV folds depend on row positions again "
        "(audit items 5 and 13)"
    )
    seed_spread = float(np.max(by_seed) - np.min(by_seed))
    assert seed_spread > 20.0 * INVARIANT_TOL, (
        f"{name}: the greedy fit did not move with random_state either (spread "
        f"{seed_spread:.3g}), so the folds are not reaching the search and the "
        "row-order invariance above is untested"
    )
    # and the bound holds at every one of those orders and seeds
    assert min(greedy + by_seed) >= float(floor) - INVARIANT_TOL, (
        f"{name}: a greedy fit came in "
        f"{float(floor) - min(greedy + by_seed):.4g} below the basis minimum, "
        "which is impossible for a bound"
    )


@pytest.mark.parametrize("name", ["butane", "acetanilide"])
def test_the_floor_is_unchanged_across_the_rcond_sweep_at_full_rank(name):
    """Conditioning, addressed rather than waved away.

    The full basis is ill-conditioned, so the coefficients are unstable.  The
    *residual* is not: it is identical across every ``rcond`` below
    ``1/cond``, where the solver keeps all directions.  Above that it rises,
    because the solver is truncating a real direction -- regularization, not
    noise -- so those values are excluded here and reported separately.
    """
    from benchmarks.validation import gtfit

    gt, sysinfo = _live_case(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, floor = gtfit.consistent_full_grid_fit(gt, sysinfo)
        assert res.condition_number > 1e3, (
            f"{name}: the full basis is no longer ill-conditioned, so this "
            "test no longer measures what it was written for"
        )
        values = []
        for rcond in (1e-14, 1e-12, 1e-10, 1e-8):
            r, v = gtfit.consistent_full_grid_fit(gt, sysinfo, rcond=rcond)
            if r.rank_deficient:
                continue           # truncating: a different, higher bound
            values.append(float(v))

    assert len(values) >= 2, f"{name}: too few full-rank rcond values to compare"
    assert max(values) - min(values) < INVARIANT_TOL, (
        f"{name}: the floor moves by {max(values) - min(values):.3g} across "
        "rcond values that all keep the solve at full rank, so the residual "
        "itself is unstable and should not be published"
    )
    assert abs(float(floor) - values[0]) < INVARIANT_TOL


# ==========================================================================
# 3. all five grids, all three published design modes
# ==========================================================================


@pytest.mark.record_pin
def test_all_five_grids_were_measured_in_every_published_design_mode():
    data = _measured()["molecules"]
    assert int(_measured().get("permutations", 0)) >= 10
    for name in ALL_FIVE:
        assert name in data and not data[name].get("skipped"), name
        for mode in MODES:
            assert mode in data[name], f"{name}/{mode}"


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL_FIVE)
@pytest.mark.parametrize("mode", MODES)
def test_the_harness_default_is_the_basis_minimum(name, mode):
    """``gtfit``'s default and an explicit ``term_search="none"`` agree.

    Measured as part of the sweep, so that the published floor is checked to
    *be* the bound instead of the two being assumed equal.
    """
    rec = _measured(name, mode)
    assert rec["default_is_the_basis_minimum"] is True, f"{name}/{mode}"
    assert rec["floor"]["rmse"] == pytest.approx(
        rec["basis_minimum"]["rmse"], abs=1e-10
    )


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL_FIVE)
@pytest.mark.parametrize("mode", MODES)
def test_the_floor_is_invariant_under_row_permutation(name, mode):
    """Unconditional: 15 grid/mode cells, 10 permutations each."""
    rec = _measured(name, mode)
    row = rec["row_order"]
    assert row["basis_minimum"]["n"] >= 10, f"{name}/{mode}"
    assert row["basis_minimum"]["spread"] < INVARIANT_TOL, (
        f"{name}/{mode}: the basis minimum moved by "
        f"{row['basis_minimum']['spread']:.3g} over 10 row orders"
    )
    assert row["basis_minimum"][
        "max_abs_deviation_from_stored_order"
    ] < INVARIANT_TOL, f"{name}/{mode}"


@pytest.mark.record_pin
def test_the_greedy_value_moves_wherever_the_search_had_a_choice():
    """The other half of the contrast, scoped to where a choice exists.

    In three of the fifteen cells the greedy search already keeps the whole
    basis -- butane in both ``nominal`` modes takes 11 of 11 columns -- so
    there is no model-selection decision for the fold split to perturb and its
    value is invariant too, at 1e-16.  That is a measurement, not an exception:
    the lottery is a property of *discarding* terms.  Wherever the search did
    discard something, permuting the rows moves the number, which is what
    makes the invariance above a result rather than an artefact of
    permutations that never reach the fitter.

    **Converted 2026-12-10** (audit items 5 and 13, keyed CV folds, and the
    fourth floor change).  Under the shipped keyed folds the greedy value no
    longer moves with the row order in *any* cell (``row_order.greedy``,
    asserted below), so the contrast is now measured two ways, each labelled:

    * ``row_order.greedy_positional_folds``: the same 10 orders under the
      positional folds the package used until 2026-12-10, i.e. the
      superseded lottery, measured on purpose;
    * ``greedy_by_seed``: the stored order over ``random_state`` 0-4, the CV
      variance the keyed folds leave.

    **Neither one moves every cell, and that is pinned rather than hidden.**
    Of the 14 cells where the search discarded a term at seed 0, the
    positional lottery leaves acetanilide's two ``nominal`` cells flat on the
    current grid (spread 4.4e-16 over 10 orders; it was 0.0093 on the
    2026-12-09 grid), and the seed leaves butane's ``nominal_typelevel``
    flat (2.6e-16 over 5 seeds; its positional spread is 3.3e-4).  No cell is
    flat under both, so the folds do reach the model selection everywhere
    the search had a choice.  Old -> new: "every choosing cell moves under
    row permutation" -> "every choosing cell moves under the positional
    lottery or the seed, and the cells that move under only one are exactly
    these three".  One cell now keeps the whole basis at seed 0 (butane
    ``nominal``), where three did.
    """
    data = _measured()["molecules"]
    chose, took_everything = [], []
    for name in ALL_FIVE:
        for mode in MODES:
            rec = data[name][mode]
            cell = (name, mode)
            # the shipped folds: no row order moves the greedy value anywhere
            assert rec["row_order"]["greedy"]["spread"] < INVARIANT_TOL, cell
            if rec["greedy_above_basis_minimum"] > 1e-6:
                chose.append((
                    cell,
                    rec["row_order"]["greedy_positional_folds"]["spread"],
                    rec["greedy_by_seed"]["spread"],
                ))
            else:
                took_everything.append((cell, rec))

    assert len(chose) >= 10, (
        "too few cells where the greedy search discarded a term; the contrast "
        f"is untested (only {len(chose)} of 15)"
    )
    moves = 20.0 * INVARIANT_TOL
    flat_positional = {c for c, pos, _ in chose if pos <= moves}
    flat_seed = {c for c, _, seed in chose if seed <= moves}
    assert not (flat_positional & flat_seed), (
        f"the greedy value moved neither with the row order (positional folds) "
        f"nor with the seed in {sorted(flat_positional & flat_seed)}, although "
        "the search discarded terms there, so the folds are not reaching the "
        "model selection"
    )
    assert flat_positional == {("acetanilide", "nominal"),
                               ("acetanilide", "nominal_typelevel")}, (
        sorted(flat_positional))
    assert flat_seed == {("butane", "nominal_typelevel")}, sorted(flat_seed)
    assert [c for c, _ in took_everything] == [("butane", "nominal")]
    for cell, rec in took_everything:
        assert rec["greedy_stored_order"]["n_columns"] == (
            rec["floor"]["n_columns"]
        ), (
            f"{cell}: the greedy value equals the bound but on a different "
            "number of columns, which should be impossible"
        )
        assert rec["row_order"]["greedy"]["spread"] < INVARIANT_TOL, (
            f"{cell}: the greedy search kept the whole basis, so its value "
            "must be as invariant as the bound"
        )


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL_FIVE)
@pytest.mark.parametrize("mode", MODES)
def test_no_row_order_gets_below_the_bound(name, mode):
    """What "floor" has to mean, stated as the test it has to pass.

    This is the assertion the old definition failed on all five grids: there,
    ``permuted.min < published`` without exception.
    """
    rec = _measured(name, mode)
    assert rec["greedy_above_basis_minimum"] >= 0.0, f"{name}/{mode}"
    assert rec["row_order"]["greedy_orders_below_the_bound"] == 0, (
        f"{name}/{mode}: "
        f"{rec['row_order']['greedy_orders_below_the_bound']} of "
        f"{rec['row_order']['greedy']['n']} row orders beat the bound, which "
        "is impossible unless the bound is not one"
    )
    assert rec["row_order"]["greedy"]["min"] >= (
        rec["floor"]["rmse"] - INVARIANT_TOL
    ), f"{name}/{mode}"


@pytest.mark.record_pin
@pytest.mark.parametrize("name", ALL_FIVE)
@pytest.mark.parametrize("mode", MODES)
def test_the_residual_is_stable_even_where_the_coefficients_are_not(name, mode):
    """The conditioning argument, per molecule, as a measurement.

    An ill-conditioned basis makes the coefficient vector unstable.  It does
    not make the minimised residual unstable, and this is where that is
    checked instead of argued: across every ``rcond`` that keeps the solve at
    full rank, the floor does not move.
    """
    rec = _measured(name, mode)
    spread = rec["rcond"]["spread_full_rank"]
    if spread is None:
        pytest.skip(f"{name}/{mode}: no full-rank rcond value was recorded")
    assert rec["rcond"]["full_rank"]["n"] >= 2, f"{name}/{mode}"
    assert spread < INVARIANT_TOL, (
        f"{name}/{mode}: the floor moves by {spread:.3g} across full-rank "
        "rcond values, so its residual is unstable; do not publish it"
    )


@pytest.mark.record_pin
def test_every_molecule_that_is_published_is_flagged_or_clean():
    """Nothing is published silently with a caveat sitting in the JSON.

    ``flags`` is the script's own list of reasons not to trust a number.  The
    only flags this project accepts are the saturation notes, and butane's is
    disclosed in DESIGN 3.2a and in the SUMMARY table: 31 columns on 36 nodes
    makes its ``shared`` bound nearly an interpolation, so the *bound* is
    weak.  A stability or rank flag would mean the number should not be in the
    reports at all, and must fail here rather than be read past.
    """
    data = _measured()["molecules"]
    unexpected = {}
    for name in ALL_FIVE:
        bad = [f for f in data[name].get("flags", [])
               if "close to interpolation" not in f]
        if bad:
            unexpected[name] = bad
    assert not unexpected, (
        "a published floor carries a flag that is not the disclosed "
        f"saturation caveat: {unexpected}"
    )


@pytest.mark.record_pin
def test_the_change_lowered_every_floor_and_nothing_was_softened():
    """The direction of the correction, pinned.

    A tighter bound means every "gap to its floor" GREW.  If a floor ever
    comes out above the greedy value it replaced, either the bound argument is
    wrong or the measurement is.
    """
    data = _measured()["molecules"]
    for name in ALL_FIVE:
        for mode in MODES:
            rec = data[name][mode]
            assert rec["floor"]["rmse"] <= (
                rec["greedy_stored_order"]["rmse"] + 1e-12
            ), f"{name}/{mode}: the new floor is ABOVE the one it replaced"
            assert (
                rec["floor"]["n_columns"]
                >= rec["greedy_stored_order"]["n_columns"]
            ), f"{name}/{mode}: the full basis has fewer columns than a subset"
