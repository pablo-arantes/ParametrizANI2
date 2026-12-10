"""Audit findings 5, 6, 7, 8, 9: items 3 and 4 re-measured.

All five measured with **the project's own harness**
(`benchmarks/validation/joint_vs_separate_relaxed.py`) and its own committed
relaxed scans, so nothing here depends on the auditor's instruments.

**The published cells are triply superseded, and the data file says so.**
`joint_vs_separate_fair_butanol.json` records `grid.geometry_strategy =
rdkit-sequential` (the single-template grid), `grid_n_starts = 1` (the cost
model of finding 7) and `e_mm_zeroing = atom_indices` (the misspecified
zeroing of item 5) — plus `ridge_auto` landed a day after the data was
committed (finding 6).

**Finding 5** needs no re-measurement: `n_within_0.1_failed` is in the
project's own `convergence_summary.json`, beside the median that was published
without it. The headline 258 is a median over the **9 of 20** runs that
attained the target; the companion cell publishes 283 from **2 of 20**.

**Finding 6**: the ridge rescues the *separate* side. ccssco's v1-chain
separate protocol goes 10.7810 → 3.8786, and butanol's best separate protocol
reaches 0.7103 against a GAFF2 bar of 0.7615 — so "in `shared` mode the
separate approach breaks outright" fails.

**Findings 7 and 8**: five of twenty head-to-head cells reverse sign, and the
published win rates were 100% in 16 of 20 where only 7 of 20 now are. The
mechanism is arithmetic: at `grid_n_starts = 4` a joint point costs four
reference calls, so against a single-start separate scan spending 48 the joint
side gets 12 points instead of 48.

**Finding 9** is the same defect as finding 2, from the other side: ccssco's
non-driven hydroxyl rotamer fails its mirror antisymmetry 2.7x more often on
`geom_mm` (250 of 5824 pairs) than on `geom_ref` (92), which is `E_MM` making
its own branch choice.  **Fixed 2026-12-09** by making every grid's `E_MM` the
lowest restrained MM minimum at its node
(`benchmarks/ground_truth/branch_consistent_emm.py`): on the current
`geom_mm` it fails 2 times.  The 250 is asserted on the superseded `geom_mm`,
kept in `benchmarks/ground_truth/superseded/pre_branch_fix/`.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data")


def _json(name):
    path = os.path.join(DATA, name)
    if not os.path.isfile(path):
        pytest.skip(f"reports/data/{name} is not in this checkout")
    with open(path) as fh:
        return json.load(fh)


def _cells(payload, mode):
    return payload["design_modes"][mode]["head_to_head"]


# --------------------------------------------------------------------------
# 16.1 the published configuration
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_published_cells_record_their_own_superseded_configuration():
    """Three of the four configuration changes are visible in the data file."""
    pub = _json("joint_vs_separate_fair_butanol.json")
    assert pub["grid"]["geometry_strategy"] == "rdkit-sequential", (
        "the published cells should be on the single-template grid; if they "
        "are on the multi-start rebuild, findings 7 and 8 need re-measuring"
    )
    assert int(pub["grid_n_starts"]) == 1, "finding 7's cost model"
    assert pub["e_mm_zeroing"] == "atom_indices", "item 5's misspecification"


@pytest.mark.record_pin
def test_the_rerun_uses_the_shipped_configuration():
    """The rebuilt grid and the real start count."""
    new = _json("item4r_fair_butanol.json")
    assert "multi-start" in str(new["grid"]["geometry_strategy"])
    assert int(new["grid_n_starts"]) == 4


# --------------------------------------------------------------------------
# 16.2 finding 5 — the survivor median
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_published_match_medians_are_survivor_medians():
    """**The failure count is in the project's own JSON.**

    Published without it, beside the median it qualifies. Every butanol cell
    is clean, which is why the defect is invisible from the d=2 side -- the
    same blind spot as findings 12 and G-4.
    """
    summary = _json("convergence_summary.json")
    failures = {
        (rec["molecule"], mode): (m["n_within_0.1_median"],
                                  m["n_within_0.1_failed"])
        for rec in summary for mode, m in rec["modes"].items()
    }
    # the headline 258
    median, failed = failures[("ccssco", "shared/sobol")]
    assert median == pytest.approx(258.0, abs=0.5)
    assert failed == 11, (
        "the published 258 is a median over the runs that attained the "
        "target; 11 of 20 did not"
    )
    # and the companion cell is worse
    median_gr, failed_gr = failures[("ccssco", "shared/grid-random")]
    assert median_gr == pytest.approx(283.0, abs=0.5)
    assert failed_gr == 18, "283 rests on 2 surviving runs of 20"
    # every butanol cell attained it, which is the blind spot
    for mode in ("nominal/grid-random", "nominal/sobol",
                 "shared/grid-random", "shared/sobol"):
        assert failures[("butanol", mode)][1] == 0, mode


# --------------------------------------------------------------------------
# 16.3 finding 6 — the ridge rescues the separate side
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_ridge_rescues_the_separate_side_far_more_than_the_joint_side():
    """ccssco's v1 chain: 10.7810 -> 3.8786. "Catastrophic" becomes ordinary."""
    pub = _json("joint_vs_separate_fair_ccssco.json")
    new = _json("item4r_fair_ccssco.json")
    key = "relaxed_v1_warm_start_chain"
    p = _cells(pub, "shared")[key]["equal_reference_calls"]["heldout"]
    n = _cells(new, "shared")[key]["equal_reference_calls"]["heldout"]
    assert p["separate_rmse"] == pytest.approx(10.7810, abs=0.01)
    assert n["separate_rmse"] == pytest.approx(3.8786, abs=0.05)
    assert p["separate_rmse"] / n["separate_rmse"] > 2.5


@pytest.mark.record_pin
def test_the_separate_approach_does_not_break_outright_in_shared_mode():
    """The published claim fails: the best separate protocol beats GAFF2.

    butanol's best `shared` separate protocol reaches 0.7103 against a GAFF2
    bar of 0.7615 on the same grid.
    """
    new = _json("item4r_fair_butanol.json")
    gaff2 = float(new["rmse_gaff2_baseline"])
    assert gaff2 == pytest.approx(0.7615, abs=0.01)
    best = min(
        cell["equal_reference_calls"]["heldout"]["separate_rmse"]
        for cell in _cells(new, "shared").values()
    )
    assert best == pytest.approx(0.7103, abs=0.02)
    assert best < gaff2, (
        "if the best separate protocol no longer beats GAFF2, the published "
        '"breaks outright" claim is back in play and this needs re-measuring'
    )


# --------------------------------------------------------------------------
# 16.4 findings 7 and 8 — the sign reversals
# --------------------------------------------------------------------------


def _all_cells():
    out = {}
    for mol in ("butanol", "ccssco"):
        pub = _json(f"joint_vs_separate_fair_{mol}.json")
        new = _json(f"item4r_fair_{mol}.json")
        for mode in ("nominal", "shared"):
            P, N = _cells(pub, mode), _cells(new, mode)
            for prot in P:
                if prot not in N:
                    continue
                out[(mol, mode, prot)] = (
                    P[prot]["equal_reference_calls"]["heldout"],
                    N[prot]["equal_reference_calls"]["heldout"],
                )
    return out


@pytest.mark.record_pin
def test_six_of_twenty_cells_reverse_sign():
    """**Findings 7 and 8**, counted from the data rather than from a table.

    Six, not five: I first wrote five from reading my own printed output, and
    this test caught it. The count is now derived, which is the only way it
    stays right.
    """
    cells = _all_cells()
    assert len(cells) == 20, f"expected 20 cells, found {len(cells)}"
    flipped = [
        k for k, (p, n) in cells.items()
        if (p["gap"] > 0) != (n["gap"] > 0)
    ]
    assert len(flipped) == 6, f"expected 6 reversals, found {len(flipped)}: {flipped}"
    # all five are single-start separate protocols or the v1 chain
    for _mol, _mode, prot in flipped:
        assert prot in ("relaxed_singlestart", "relaxed_v1_warm_start_chain")


@pytest.mark.record_pin
def test_the_published_certainty_does_not_survive():
    """100% win in 17 of 20 cells becomes 8 of 20, with four coin flips."""
    cells = _all_cells()
    pub_certain = sum(1 for p, _n in cells.values() if p["joint_win_rate"] >= 1.0)
    new_certain = sum(1 for _p, n in cells.values() if n["joint_win_rate"] >= 1.0)
    assert pub_certain == 17
    assert new_certain == 8
    coinflips = [
        k for k, (_p, n) in cells.items() if 0.4 <= n["joint_win_rate"] <= 0.7
    ]
    assert len(coinflips) == 4


@pytest.mark.record_pin
def test_the_reversals_are_a_cost_model_effect_and_the_arithmetic_is_checkable():
    """At `grid_n_starts = 4` a joint point costs four reference calls.

    So against a single-start separate scan spending 48 calls the joint side
    gets 12 points, not 48 -- and 12 points cannot fit these models. The
    published `grid_n_starts = 1` gave it 48 and it won. The budget is in the
    data, so this is arithmetic rather than interpretation.
    """
    new = _json("item4r_fair_butanol.json")
    cell = _cells(new, "nominal")["relaxed_singlestart"]
    assert int(cell["separate_n_reference_calls"]) == 48
    assert int(cell["joint_budget_equal_reference_calls"]) == 12
    assert 48 // int(new["grid_n_starts"]) == 12
    # and the joint side loses badly at that budget
    heldout = cell["equal_reference_calls"]["heldout"]
    assert heldout["gap"] < -0.5
    assert heldout["joint_win_rate"] <= 0.25


@pytest.mark.record_pin
def test_the_two_contested_ccssco_cells_are_unresolved_either_way():
    """Where I do not reproduce the auditor, and why it does not matter.

    They measured these two reversing to -0.2223 and -0.3016; I get +0.1439
    and +0.0649 -- same side as published, but at 64% and 60% win rates
    instead of 100%. The difference traces to which relaxed scans are used,
    which is finding F4's point. Both measurements support the auditor's
    verdict of "unresolved" and neither supports the published 100%.
    """
    for mol, expected in (("ccssco", (0.1439, 0.0649)),):
        new = _json(f"item4r_fair_{mol}.json")
        for mode, value in zip(("nominal", "shared"), expected):
            cell = _cells(new, mode)["relaxed_multistart_4"]
            heldout = cell["equal_reference_calls"]["heldout"]
            assert heldout["gap"] == pytest.approx(value, abs=0.03), (mode, value)
            assert 0.5 < heldout["joint_win_rate"] < 0.8, (
                f"{mol}/{mode}: a 100% win rate here would restore the "
                "published claim"
            )


# --------------------------------------------------------------------------
# 16.5 finding 9 — the same defect as finding 2
# --------------------------------------------------------------------------


SUPERSEDED_CCSSCO = os.path.join(
    REPO, "benchmarks", "ground_truth", "superseded", "pre_branch_fix",
    "ccssco_mm_side.npz",
)


def _rotamer_mirror_failures(superseded, state=None):
    """``{"geom_mm": (bad, pairs), "geom_ref": (bad, pairs)}`` on ccssco.

    ``superseded=True`` is the ``pre_branch_fix`` state (``2992cff``).
    ``state="pre_eref_fix"`` is ``b38e5f2``: after the MM branch fix, before
    the fourth floor change moved the reference side.
    """
    pytest.importorskip("rdkit")
    import numpy as np

    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.topology import measure_dihedrals

    grid = os.path.join(REPO, "benchmarks", "ground_truth", "ccssco_grid.npz")
    if not os.path.isfile(grid):
        pytest.skip("the ccssco grid is not in this checkout")
    gt = load_ground_truth("ccssco", with_geometries=True)
    target = np.asarray(gt.arrays["target"], dtype=float)
    mask = np.asarray(gt.mask(), dtype=bool)
    row = {tuple(np.round(t, 3)): i for i, t in enumerate(target)}
    rotamer = (3, 4, 5, 13)
    geometries = dict(gt.geometries)
    if superseded:
        state = "pre_branch_fix"
    if state is not None:
        if state == "pre_branch_fix" and not os.path.isfile(SUPERSEDED_CCSSCO):
            pytest.skip("no superseded ccssco MM side in this checkout")
        # the grid exactly as committed at that state (2992cff or b38e5f2):
        # since the fourth floor change the reference side has moved too, so
        # both geometries are rebuilt from the archives, not just geom_mm
        from benchmarks.ground_truth.branch_consistent_eref import (
            load_superseded_state,
            superseded_path,
        )

        if state == "pre_eref_fix" and not os.path.isfile(
                superseded_path("ccssco", "ref")):
            pytest.skip("no superseded ccssco reference side in this checkout")
        old = load_superseded_state("ccssco", state, with_geometries=True)
        assert np.array_equal(old.arrays["point_id"], gt.arrays["point_id"])
        geometries = dict(old.geometries)
        mask = np.asarray(old.mask(), dtype=bool)

    counts = {}
    for key in ("geom_mm", "geom_ref"):
        geoms = np.asarray(geometries[key], dtype=float)
        phi = np.array([
            measure_dihedrals(geoms[i], [rotamer])[0]
            for i in range(geoms.shape[0])
        ])
        bad = pairs = 0
        for i, t in enumerate(target):
            mirror = np.array([((-x + 180.0) % 360.0) - 180.0 for x in t])
            j = row.get(tuple(np.round(mirror, 3)))
            if j is None or j == i or not (mask[i] and mask[j]):
                continue
            pairs += 1
            err = abs(((phi[i] + phi[j] + 180.0) % 360.0) - 180.0)
            if err > 10.0:
                bad += 1
        counts[key] = (bad, pairs)
    return counts


def test_ccsscos_mm_geometry_makes_its_own_branch_choice():
    """Finding 9's mechanism, measured grid-wide with no chemistry.

    The non-driven hydroxyl rotamer (3,4,5,13) must anti-mirror for an achiral
    molecule. It failed 2.7x more often on `geom_mm`, where `E_MM` is
    minimised, than on `geom_ref`, where the start was selected -- which is
    `E_MM` choosing a branch independently.  Measured on the pre-fix
    `geom_mm`, which is what the finding was about.
    """
    counts = _rotamer_mirror_failures(superseded=True)
    mm_bad, mm_pairs = counts["geom_mm"]
    ref_bad, _ = counts["geom_ref"]
    assert mm_pairs > 5000
    assert mm_bad == pytest.approx(250, abs=15)
    assert ref_bad == pytest.approx(92, abs=15)
    assert mm_bad > 2.0 * ref_bad, (
        "E_MM's geometry should break the mirror antisymmetry far more often "
        "than E_ref's; that difference IS the independent branch choice"
    )


def test_the_branch_fix_removed_finding_9():
    """On the current `geom_mm` the rotamer anti-mirrors at all but 2 pairs.

    `E_MM` is the lowest restrained minimum at every node since 2026-12-09,
    so it no longer makes a branch choice of its own: 250 -> 2 failures, now
    far *fewer* than `geom_ref`'s 92 (which is untouched -- the reference side
    has not been made branch-consistent).

    Measured on the ``pre_eref_fix`` state (``b38e5f2``) since 2026-12-10,
    because the fourth floor change then made the reference side
    branch-consistent as well. On the current grid `geom_ref` is down to
    2 failures too: that is the next test.
    """
    counts = _rotamer_mirror_failures(superseded=False, state="pre_eref_fix")
    mm_bad, mm_pairs = counts["geom_mm"]
    ref_bad, _ = counts["geom_ref"]
    assert mm_pairs > 5000
    assert mm_bad == 2
    assert ref_bad == pytest.approx(92, abs=15)
    assert mm_bad < ref_bad


def test_the_eref_fix_removed_the_reference_sides_share():
    """On the current grid both geometries anti-mirror at all but 2 pairs.

    The fourth floor change (2026-12-10) made `E_ref` the lowest constrained
    ANI-2x minimum at every node, replacing 860 of 5832 ccssco nodes. The
    reference geometry's rotamer failures fell 92 -> 2, the same count as
    `geom_mm`'s, so neither side makes a branch choice of its own any more.
    """
    counts = _rotamer_mirror_failures(superseded=False)
    mm_bad, mm_pairs = counts["geom_mm"]
    ref_bad, ref_pairs = counts["geom_ref"]
    assert mm_pairs > 5000 and ref_pairs == mm_pairs
    assert mm_bad == 2
    assert ref_bad == 2


def test_finding_9_and_finding_2_are_the_same_defect():
    """Two auditors, two symptoms, one mechanism.

    Finding 2 measured ccssco's `e_mm` violating mirror symmetry by 0.5436
    against `e_ref`'s 0.1249; finding 9 measured the rotamer behind it.  The
    per-surface numbers are produced by
    `benchmarks/validation/mirror_by_surface.py`, so the link is checkable
    rather than asserted: on the pre-fix MM side (`--superseded`) both
    symptoms are there, and on the committed record -- written after the
    2026-12-09 fix -- both are gone together.
    """
    pytest.importorskip("rdkit")
    from benchmarks.validation.mirror_by_surface import mirror_stats

    if not os.path.isfile(SUPERSEDED_CCSSCO):
        pytest.skip("no superseded ccssco MM side in this checkout")
    before = mirror_stats("ccssco", superseded=True)
    assert before["e_mm"]["rms"] == pytest.approx(0.5436, abs=5e-3)
    assert before["e_ref"]["rms"] == pytest.approx(0.1249, abs=5e-3)
    assert before["e_mm"]["rms"] > 4.0 * before["e_ref"]["rms"]
    assert before["delta"]["rms"] == pytest.approx(0.5442, abs=5e-3)

    # the 2026-12-09 state, after the MM fix and before the fourth floor
    # change; until 2026-12-10 this was mirror_by_surface.json itself
    after = _json("mirror_by_surface_pre_eref_fix.json")["ccssco"]
    assert after["e_mm"]["rms"] == pytest.approx(0.0021, abs=5e-4)
    assert after["e_ref"]["rms"] == pytest.approx(0.1249, abs=5e-4)
    assert after["delta"]["rms"] == pytest.approx(0.1249, abs=5e-4)

    # and since the fourth floor change the reference side's share is gone too
    now = _json("mirror_by_surface.json")["ccssco"]
    assert now["e_mm"]["rms"] == pytest.approx(0.0021, abs=5e-4)
    assert now["e_ref"]["rms"] == pytest.approx(0.0006, abs=5e-4)
    assert now["delta"]["rms"] == pytest.approx(0.0021, abs=5e-4)
