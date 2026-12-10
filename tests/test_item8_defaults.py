"""The two defaults of pre-audit item 8, and the evidence behind them.

Three kinds of check:

**the shipped defaults are what the report says they are** -- so a later
silent change to a dataclass is caught by the suite rather than by an auditor;

**the reference floors reproduce** -- the fully consistent `shared`
configuration of pre-audit item 5 is the yardstick every number in item 8 is
measured against, and `gtfit.consistent_full_grid_fit` must still give butane
**0.0042** (checked live, it is instant) and the butanol/ccssco values recorded
in the study JSON. *(The live floors were 0.0092 / 0.2158 / 1.5006 until
2026-12-06, when the definition became the basis minimum -- DESIGN 3.2a. The
stored `item8_defaults.json` sweep predates that and has not been regenerated,
so it is checked against `RECORDED_FLOORS`, the definition it was measured
with. The two dicts are asserted to stand in the right relation, so a
regeneration cannot silently compare one to the other.)*

**the measured comparisons say what the fragment claims** -- read from
`reports/data/item8_defaults.json`, so the assertions cannot drift from the
published tables.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

STUDY = os.path.join(REPO, "reports", "data", "item8_defaults.json")
ROW_ORDER = os.path.join(REPO, "reports", "data", "item8_defaults_row_order.json")

#: the fully consistent `shared` floors, CHANGES_PRE_AUDIT.md -- the basis
#: minimum since 2026-12-06 (was `{0.0092, 0.2158, 1.5006}`)
REFERENCE_FLOORS = {"butane": 0.0042, "butanol": 0.2085, "ccssco": 1.4986}

#: the floors `reports/data/item8_defaults.json` was measured against: the
#: greedy term search at the stored row order, i.e. the superseded definition
RECORDED_FLOORS = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006}


def _study():
    if not os.path.isfile(STUDY):
        pytest.skip("benchmarks/validation/defaults_study.py has not been run here")
    with open(STUDY) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------
# the shipped defaults
# --------------------------------------------------------------------------


def test_the_shipped_defaults_are_the_documented_ones():
    """Both defaults live in the dataclass that owns them, so --help follows.

    Item 8's outcome is written here as executable fact:

    * `sobol` **became** the default -- better or equal in all 42 measured
      cells over five molecules, never resolvedly worse at any N;
    * `cv_tol` **stayed** at 1e-4 -- 0.01 does not hold on the unseen
      molecules: it costs up to +0.36 kcal/mol on the achievable floor
      (acetanilide 0.7806 -> 1.1367) and is worse on *held-out* nodes in 26 of
      28 cells, so the terms it discards generalise rather than overfit.

    If either default is changed, this test must change in the same commit and
    `reports/changes/item8_defaults.md` must say why.
    """
    from parametrizani2.sampling import SamplingSettings
    from parametrizani2.types import FitSettings

    assert SamplingSettings().mode == "sobol"
    assert FitSettings().cv_tol == 1.0e-4


def test_the_cli_help_cannot_drift_from_the_dataclasses():
    """The CLI reads its defaults from the dataclasses, not from literals."""
    from parametrizani2 import cli
    from parametrizani2.sampling import SamplingSettings
    from parametrizani2.types import FitSettings

    args = cli.build_parser().parse_args(
        ["fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3"]
    )
    assert args.mode == SamplingSettings().mode
    assert args.cv_tol == FitSettings().cv_tol


def test_grid_random_is_still_available_and_documented():
    """Whatever the default, the mode that reproduces Hopkins must remain."""
    from parametrizani2.sampling import SamplingSettings

    for mode in ("grid-random", "sobol", "continuous-random"):
        SamplingSettings(mode=mode)  # must not raise


# --------------------------------------------------------------------------
# the yardstick
# --------------------------------------------------------------------------


def test_the_butane_reference_floor_reproduces_live():
    """Instant, and it validates the whole scoring configuration.

    **Pinned value updated 0.0092 -> 0.0042 (2026-12-06)**: the floor is the
    basis minimum now, 31 columns of the full basis instead of the 19 the
    greedy search kept.  Nothing about butane moved.
    """
    pytest.importorskip("rdkit")
    gt_dir = os.path.join(REPO, "benchmarks", "ground_truth")
    if not os.path.isfile(os.path.join(gt_dir, "butane_emm_typelevel.npz")):
        pytest.skip("the type-level sidecar is not in this checkout")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation import gtfit
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only("butane")
    if sysinfo is None:
        pytest.skip("no cached butane topology")
    gt = load_ground_truth("butane", with_geometries=True, zeroing="type")
    _, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo)
    assert rmse == pytest.approx(REFERENCE_FLOORS["butane"], abs=5e-4)


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(RECORDED_FLOORS))
def test_the_study_reproduced_every_published_floor(name):
    """At the definition the study was run with, which is the greedy one.

    `reference_floor_reproduced` is the study's own check that its scoring
    configuration matched the published floor *at the time it ran*, so it is
    read against `RECORDED_FLOORS`.  The relation between the two definitions
    is asserted as well: the superseded greedy value must sit above the basis
    minimum that replaced it, which is the whole point of the replacement.
    """
    studies = _study()["studies"]
    if name not in studies:
        pytest.skip(f"{name} is not in the recorded study")
    res = studies[name]
    assert res["reference_floor_reproduced"] is True
    assert res["floors"]["shared"]["rmse"] == pytest.approx(
        RECORDED_FLOORS[name], abs=5e-4
    )
    assert RECORDED_FLOORS[name] > REFERENCE_FLOORS[name], name
    # and the floor is the consistent configuration, not the index-level one
    assert res["zeroing"] == "atom_types"


# --------------------------------------------------------------------------
# the measured comparisons
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_every_molecule_was_run_in_both_design_modes_and_both_modes():
    for name, res in _study()["studies"].items():
        keys = set(res["curves"])
        for dm in ("nominal", "shared"):
            for mode in ("grid-random", "sobol"):
                assert any(k.startswith(f"{dm}|{mode}|") for k in keys), (
                    f"{name}: no curve for {dm}|{mode}"
                )
        assert res["seeds"] >= 10, f"{name}: only {res['seeds']} seeds"


def test_the_premise_for_making_sobol_the_default_holds():
    """Every cell mean favours sobol, and no adverse N point is resolved.

    This is the evidence the default change rests on, asserted from the
    recorded study rather than described: 42 cells, 391 matched (N, cell)
    comparisons, 10 seeds each. An adverse point counts as *resolved* only if
    it exceeds twice the standard error of the difference and, at d=3, the
    0.12 kcal/mol reference noise floor.
    """
    from benchmarks.validation.defaults_study import decision_table

    table = decision_table(_study()["studies"])
    v = table["verdict"]
    assert v["n_cells"] >= 42
    assert v["n_cells_adverse"] == 0, (
        "a cell mean now favours grid-random; the premise of the item 8 "
        "default change has failed and the default must be revisited"
    )
    assert v["n_resolved_adverse_points"] == 0


@pytest.mark.record_pin
def test_sobol_pays_for_the_same_coverage_in_discarded_candidates():
    """Both modes drain the grid; sobol just rejects many more candidates.

    Worth pinning because the opposite was plausible: a Sobol' sequence
    snapped to a finite grid *could* have stalled near saturation. It does
    not -- it reaches every node -- but it generates 0.8-3.8 duplicate
    candidates per node to do it. Candidate generation is free; what matters
    is that no reference calculation is repeated, which the without-
    replacement bookkeeping guarantees.
    """
    for name, res in _study()["studies"].items():
        sat = res.get("saturation") or {}
        if "sobol" not in sat or "grid-random" not in sat:
            continue
        for mode in ("grid-random", "sobol"):
            assert sat[mode]["fraction_of_grid_reached"] == pytest.approx(
                1.0, abs=1e-9
            ), f"{name}/{mode} did not drain the grid"
        assert sat["sobol"]["sobol_duplicates"] > 0, (
            f"{name}: a Sobol' sequence snapped to a finite grid must collide"
        )
        assert sat["grid-random"]["sobol_duplicates"] == 0


@pytest.mark.record_pin
def test_the_row_order_sensitivity_is_recorded():
    """The same points, reordered, select a different model (item 7, #15)."""
    if not os.path.isfile(ROW_ORDER):
        pytest.skip("the row-order sensitivity has not been run here")
    with open(ROW_ORDER) as fh:
        data = json.load(fh)
    assert data["molecules"], "no molecules recorded"
    for name, res in data["molecules"].items():
        assert res["shuffles"] >= 10
        for tol, v in res["by_cv_tol"].items():
            assert v["rmse_spread"] >= 0.0
            # the spread is real somewhere, or the finding would not exist
    assert any(
        v["rmse_spread"] > 1e-6
        for res in data["molecules"].values()
        for v in res["by_cv_tol"].values()
    ), "no molecule showed any row-order sensitivity at all"
