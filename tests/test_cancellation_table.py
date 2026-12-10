"""Audit M 3.1: DESIGN 3.8a's cancellation table disagrees with the data.

The audit reports "six wrong cells". I re-measured all of it and the count is
**ten**, by a rule deliberately generous to the document -- and the audit
checked four of the table's five numeric columns, leaving `cond` out.

Each row is measured three ways that have to agree:

1. re-running the published recipe (`forcefield.reference_fit` for `shared`,
   `nominal_fit` for `nominal`) and reading `FitResult`;
2. parsing the **exported frcmod on disk** and recomputing `sum|PK|/IDIVF`
   and `max|PK|/IDIVF` the way `fitting._cancellation_diagnostics` defines
   them (over the canonical series since 2026-12-09; for these frcmods the
   canonical and as-written sums are equal, asserted below);
3. the committed `md_populations_*_forces.json`, which records `sum_abs_pk`,
   `energy_range_over_grid` and `cancellation_ratio` per variant.

All three agree on all six rows, so the replacement values below are a
property of the shipped force fields rather than of one re-run. These tests
read (2) and (3) from disk and the recorded table from
`reports/data/cancellation_table.json`; the refit (1) is
`benchmarks/validation/cancellation_table.py`, run on demand, because six
full-grid fits are too slow for the suite.

**Why the count differs from the audit's.** My rule: a printed cell is wrong
only if it is neither the correctly **rounded** nor the correctly
**truncated** rendering of the measured value, judged at the precision that
cell itself prints. That forgives DESIGN's mixed conventions -- it prints
`0.5` for 0.5511 (truncated) but `991` for 990.98 (rounded) -- so the count
is a **lower bound**. Under it, butane `nominal`'s ratio `0.5` and butanol
`shared`'s ratio `1043` both pass, and ten cells still fail.

The pattern is not random: **the `nominal` rows and the `correction_range`
column** are where the table drifted. Both ccssco rows are correct in all
five columns, and the two `shared` rows are correct except their ranges.

DESIGN.md is owned by the coordinator, so these tests do not edit it. They
pin the measured truth, and guard the direction that matters: no cell that is
currently right may drift, and no *new* cell may start disagreeing.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TABLE_JSON = os.path.join(REPO, "reports", "data", "cancellation_table.json")

#: measured, agreed by all three sources.  (cond, sum|PK|/IDIVF, max|PK|,
#: correction range, cancellation ratio)
#: Full precision on purpose: these are compared against the exported frcmod
#: at the frcmod's own quantum, so a 6-significant-figure pin would itself
#: become the limiting precision and fail on the large rows.
#:
#: Re-measured 2026-12-09 (``reports/changes/branch_consistent_emm.md``).
#: butanol and ccssco moved with the branch-consistency fix to their MM side;
#: butane moved at the 1e-5 level only, through the type-level sidecar's
#: platform switch (OpenCL single -> CPU; its ``shared`` max|PK| went
#: 17.511491 -> 17.511287).  Old -> new (cond, sum, max, range, ratio):
#:
#: * butane nominal   1.0133389 / 1.6889816 / 1.4853188 / 3.1472714 / 0.5366495
#:                 -> 1.0133389 / 1.6889813 / 1.4853188 / 3.1472699 / 0.5366497
#: * butane shared    1165.1348 / 26.291851 / 17.511491 / 3.1566840 / 8.3289464
#:                 -> 1165.1348 / 26.291552 / 17.511287 / 3.1566823 / 8.3288560
#: * butanol nominal  1.0333886 / 4.2831843 / 1.5255564 / 6.6245561 / 0.6465617
#:                 -> 1.0344603 / 4.2260972 / 1.4472289 / 6.4821580 / 0.6519584
#: * butanol shared   32516.567 / 3864.7947 / 951.30283 / 6.9176997 / 558.68206
#:                 -> 38829.620 / 3921.1171 / 985.63797 / 6.6411721 / 590.42547
#: * ccssco nominal   1.0592641 / 11.237844 / 2.5842364 / 15.037832 / 0.7473048
#:                 -> 1.0618825 / 9.7559728 / 2.5399675 / 13.661831 / 0.7141044
#: * ccssco shared    175.94828 / 291.73352 / 75.470213 / 15.991627 / 18.242892
#:                 -> 185.49569 / 199.78930 / 44.672450 / 14.536499 / 13.743977
#:
#: Re-measured 2026-12-10 (``reports/changes/branch_consistent_eref.md``).
#: Two things moved the rows this time, and they are separable.  The audit's
#: keyed CV folds (f9c0b86) changed which terms the greedy search keeps on
#: butane's and 1-butanol's ``shared`` fits; run under
#: ``row_order_invariance.fold_scheme("positional")`` on the current grids,
#: butane ``shared`` reproduces its 2026-12-09 row to every printed digit
#: (cond 1165.1348, max 17.511287) and butanol ``shared`` gives cond
#: 38829.620 / sum 3925.42 / max 986.87, i.e. the 3921 -> 3770 move is the
#: folds and the rest is 1-butanol's one re-minimised ``e_ref`` node.  The
#: ccssco rows (same basis, cond unchanged) moved with the reference-side
#: fix (860 of 5832 nodes).  Old -> new (cond, sum, max, range, ratio):
#:
#: * butane nominal   unchanged (to 1e-10)
#: * butane shared    1165.1348 / 26.291552 / 17.511287 / 3.1566823 / 8.3288560
#:                 -> 145.36185 / 1.5358838 / 1.2972189 / 3.1458245 / 0.48822933
#: * butanol nominal  1.0344603 / 4.2260972 / 1.4472289 / 6.4821580 / 0.6519584
#:                 -> 1.0344603 / 4.2252823 / 1.4467669 / 6.4807374 / 0.65197554
#: * butanol shared   38829.620 / 3921.1171 / 985.63797 / 6.6411721 / 590.42547
#:                 -> 38776.497 / 3770.1431 / 946.90394 / 6.6154367 / 569.90086
#: * ccssco nominal   1.0618825 / 9.7559728 / 2.5399675 / 13.661831 / 0.7141044
#:                 -> 1.0633370 / 9.6979366 / 2.5118057 / 13.507300 / 0.71797743
#: * ccssco shared    185.49569 / 199.78930 / 44.672450 / 14.536499 / 13.743977
#:                 -> 185.49569 / 195.28389 / 44.078884 / 14.381329 / 13.578987
MEASURED = {
    ("butane", "nominal"): (1.0133389176140062, 1.6889813365974273,
                            1.4853187744572003, 3.1472699013829697,
                            0.5366496644775388),
    ("butane", "shared"): (145.3618461001018, 1.5358837598682094,
                           1.2972188578571462, 3.1458244597597513,
                           0.4882293273241018),
    ("butanol", "nominal"): (1.0344602911929095, 4.225282268633434,
                             1.4467669082938575, 6.4807374017254915,
                             0.6519755402384388),
    ("butanol", "shared"): (38776.49673013797, 3770.1430537530728,
                            946.9039449301335, 6.615436683612643,
                            569.9008597712441),
    ("ccssco", "nominal"): (1.0633369966562063, 9.697936555087217,
                            2.511805704119015, 13.507299973047338,
                            0.717977432531936),
    ("ccssco", "shared"): (185.49568934750948, 195.28388597155956,
                           44.0788840724417, 14.381329082068987,
                           13.578987370162091),
}

#: the cells of DESIGN 3.8a that disagree: (printed, should print).
#: 26 since 2026-12-09.  The branch-consistency fix moved butanol and ccssco:
#: two butanol `nominal` cells (`cond` 1.034, ratio 0.7) became right again,
#: and seven ccssco cells -- all of `nominal` but its ratio, and `shared`'s
#: cond, range and ratio -- became wrong; butanol's and ccssco's other
#: replacements changed value (e.g. butanol `shared` ratio "559" -> "590",
#: ccssco `shared` sum "291.73" -> "199.79").
#: Still 26 on 2026-12-10, the same 26 cells; eleven replacements changed
#: value: butane `shared` cond "1.17e+03" -> "1.45e+02", sum "26.29" ->
#: "1.54", max "17.51" -> "1.30", range "3.16" -> "3.15", ratio "8" -> "0"
#: (keyed folds); butanol `shared` sum "3921.12" -> "3770.14", max "985.64"
#: -> "946.90", range "6.64" -> "6.62", ratio "590" -> "570"; ccssco
#: `nominal` cond "1.062" -> "1.063", sum "9.76" -> "9.70", max "2.54" ->
#: "2.51", range "13.66" -> "13.51"; ccssco `shared` sum "199.79" ->
#: "195.28", max "44.67" -> "44.08", range "14.54" -> "14.38", ratio "13.7"
#: -> "13.6".
KNOWN_WRONG = {
    ("butane", "nominal", "cond"): ("1.015", "1.013"),
    ("butane", "nominal", "sum_abs_pk"): ("1.70", "1.69"),
    ("butane", "nominal", "max_abs_pk"): ("1.50", "1.49"),
    ("butane", "nominal", "correction_range"): ("3.13", "3.15"),
    ("butane", "shared", "cond"): ("9.17e5", "1.45e+02"),
    ("butane", "shared", "sum_abs_pk"): ("3114.86", "1.54"),
    ("butane", "shared", "max_abs_pk"): ("1103.66", "1.30"),
    ("butane", "shared", "correction_range"): ("3.66", "3.15"),
    ("butane", "shared", "cancellation_ratio"): ("991", "0"),
    ("butanol", "nominal", "sum_abs_pk"): ("4.45", "4.23"),
    ("butanol", "nominal", "max_abs_pk"): ("1.51", "1.45"),
    ("butanol", "nominal", "correction_range"): ("6.80", "6.48"),
    ("butanol", "shared", "cond"): ("5.29e4", "3.88e+04"),
    ("butanol", "shared", "sum_abs_pk"): ("7123.86", "3770.14"),
    ("butanol", "shared", "max_abs_pk"): ("1632.96", "946.90"),
    ("butanol", "shared", "correction_range"): ("7.10", "6.62"),
    ("butanol", "shared", "cancellation_ratio"): ("1043", "570"),
    ("ccssco", "nominal", "cond"): ("1.059", "1.063"),
    ("ccssco", "nominal", "sum_abs_pk"): ("11.24", "9.70"),
    ("ccssco", "nominal", "max_abs_pk"): ("2.58", "2.51"),
    ("ccssco", "nominal", "correction_range"): ("15.04", "13.51"),
    ("ccssco", "shared", "cond"): ("1.76e2", "1.85e+02"),
    ("ccssco", "shared", "sum_abs_pk"): ("291.74", "195.28"),
    ("ccssco", "shared", "max_abs_pk"): ("75.46", "44.08"),
    ("ccssco", "shared", "correction_range"): ("15.99", "14.38"),
    ("ccssco", "shared", "cancellation_ratio"): ("18.2", "13.6"),
}


def _table():
    if not os.path.exists(TABLE_JSON):
        pytest.skip(
            "reports/data/cancellation_table.json not built; run "
            "python -m benchmarks.validation.cancellation_table"
        )
    with open(TABLE_JSON) as fh:
        return json.load(fh)


def _row(table, molecule, mode):
    for r in table["rows"]:
        if r["molecule"] == molecule and r["mode"] == mode:
            return r
    raise AssertionError(f"no row for {molecule}/{mode}")


# --------------------------------------------------------------------------
# the measurement, and its three independent witnesses
# --------------------------------------------------------------------------


def test_the_recorded_table_matches_the_pinned_measurement():
    """The six rows, five columns, as re-measured from the published recipes."""
    from benchmarks.validation.cancellation_table import COLUMNS

    table = _table()
    assert tuple(table["columns"]) == COLUMNS
    for (molecule, mode), expect in MEASURED.items():
        row = _row(table, molecule, mode)
        got = (row["cond"],) + tuple(row["fit"][c] for c in COLUMNS[1:])
        for c, g, e in zip(COLUMNS, got, expect):
            assert g == pytest.approx(e, rel=2e-5), (molecule, mode, c)


@pytest.mark.parametrize(
    "molecule,mode", sorted(MEASURED, key=lambda k: (k[0], k[1]))
)
def test_the_exported_frcmod_reproduces_the_amplitude_cells(molecule, mode):
    """Witness 2: the force field on disk, parsed and summed independently.

    This is what makes the table a statement about the shipped frcmod rather
    than about one re-run of the fit.
    """
    from benchmarks.validation.cancellation_table import (
        FRCMOD,
        exported_dir,
        pk_from_frcmod,
    )

    path = os.path.join(exported_dir(), FRCMOD[(molecule, mode)])
    assert os.path.exists(path), path
    got = pk_from_frcmod(path)
    _cond, sum_pk, max_pk, _rng, _ratio = MEASURED[(molecule, mode)]
    assert got["n_terms"] > 0

    # The frcmod stores PK to a fixed number of decimals, so the agreement is
    # bounded by the file format and not by the fit: each term can be off by
    # half a quantum, and the sum of n of them by n of those.  Using a
    # relative tolerance here instead reads as agreement on the large rows
    # and a failure on ccssco/nominal, whose small terms sum to only ~10 --
    # the error is in the tolerance, not in the export.  The quantum was
    # 0.5e-4 (4 decimals) until 2026-12-09 and is 0.5e-7 since the shipping
    # writer went to 7 PK decimals; it is read from the writer, so the bound
    # tightened by 1000x rather than staying where it was.
    from parametrizani2.topology import DEFAULT_PK_DECIMALS

    assert DEFAULT_PK_DECIMALS == 7
    quantum = 0.5 * 10.0 ** (-DEFAULT_PK_DECIMALS)
    assert got["max_abs_pk"] == pytest.approx(max_pk, abs=quantum)
    assert got["sum_abs_pk"] == pytest.approx(
        sum_pk, abs=got["n_terms"] * quantum
    )


@pytest.mark.parametrize(
    "molecule,mode", sorted(MEASURED, key=lambda k: (k[0], k[1]))
)
def test_the_committed_md_json_reproduces_three_of_the_columns(molecule, mode):
    """Witness 3: `md_populations_*_forces.json`, by explicit path.

    The path has to be explicit.  A recursive search for the first key named
    `energy_range_over_grid` finds the *per-atom-type* sub-record -- for
    butane that is 35.0108, one type's own contribution -- and would report
    it as the table's correction range.  The total is under `__total__`.
    """
    from benchmarks.validation.cancellation_table import published_for

    records = published_for(molecule, mode)
    assert records, f"no committed record for {molecule}/{mode}"
    _cond, sum_pk, _max_pk, rng, ratio = MEASURED[(molecule, mode)]
    expect = {
        "sum_abs_pk": sum_pk,
        "correction_range": rng,
        "cancellation_ratio": ratio,
    }
    seen = set()
    for rec in records:
        for col, val in rec["values"].items():
            assert val == pytest.approx(expect[col], rel=2e-5), (
                molecule, mode, col, rec["source"]
            )
            seen.add(col)
    assert "correction_range" in seen


@pytest.mark.record_pin
def test_butanes_per_type_range_is_not_the_total():
    """The trap the explicit path avoids, pinned so nobody re-walks into it.

    35.0104 is `c3-c3-c3-c3`'s own contribution to butane's `shared`
    correction; the total range is 3.1567.  The two differ by a factor of
    11, so quoting the wrong one is still not a small error.  *(35.0108
    until 2026-12-09; the type-level sidecar's platform switch moved it by
    4e-4.)*  *(Before the
    A-P1 sidecar fix of 2026-12-08 butane's amplitudes were ~60x larger and
    the factor was 700; the trap is the same shape, an order of magnitude
    shallower.)*

    **Re-measured 2026-12-10:** the trap is now shallow.  Under the audit's
    keyed CV folds (f9c0b86) the greedy search keeps a different ``shared``
    basis for butane, with no cancellation in it (ratio 8.33 -> 0.49), and
    ``c3-c3-c3-c3``'s own range is 2.6698 against a total of 3.1458 (were
    35.0104 and 3.1567): 0.85x of the total, not 11x.  Quoting it would
    still be wrong, by 15%.  Under ``fold_scheme("positional")`` the
    2026-12-09 row comes back exactly (``MEASURED`` comment).
    """
    path = os.path.join(
        REPO, "reports", "data", "md_populations_butane_forces.json"
    )
    with open(path) as fh:
        blob = json.load(fh)
    fitted = blob["cancellation"]["fitted"]
    per_type = fitted["c3-c3-c3-c3"]["energy_range_over_grid"]
    total = fitted["__total__"]["energy_range_over_grid"]
    # 2026-12-09: 35.0103881376 and 3.1567, per_type / total > 10
    assert per_type == pytest.approx(2.6698346357, abs=5e-4)
    assert total == pytest.approx(3.1458, abs=5e-4)
    assert per_type / total == pytest.approx(0.849, abs=0.005)
    assert abs(per_type - total) > 0.4


# --------------------------------------------------------------------------
# what DESIGN 3.8a says, and the two directions that are guarded
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_twentysix_cells_of_the_original_design_3_8a_disagree_with_the_data():
    """The count, and the exact replacement for each cell.

    `DESIGN_TABLE` is the table **as first written**, kept as the historical
    record the audit filed against; `DESIGN.md` 3.8a itself has since been
    corrected twice.  The audit said six wrong cells; ten was the count with
    `cond` included (which the audit did not check) and a rule that forgives
    both rounding and truncation.

    **It is 21 since 2026-12-08** (A-P1, `reports/changes/ap1_sidecar.md`).
    The count grew because the *data* moved -- the type-level `E_MM` sidecar
    became a single point at `geom_mm` -- not because anyone edited the
    original table.  Nearly all eleven new cells are butane's and 1-butanol's
    `shared` rows, whose amplitudes fell by factors of 60 and 1.7.

    **It is 26 since 2026-12-09** (branch-consistency fix,
    `reports/changes/branch_consistent_emm.md`; this test was
    `test_twentyone_cells_...`).  Again the data moved, not the table: two
    butanol `nominal` cells came back into agreement, and seven ccssco cells
    went out of it, because ccssco's MM side changed on 1398 of 5832 nodes.

    **Still 26 on 2026-12-10**, the same cells (fourth floor change,
    `reports/changes/branch_consistent_eref.md`): the keyed CV folds and the
    reference-side fix changed eleven *replacement* values, listed above
    `KNOWN_WRONG`, but no cell crossed between right and wrong.
    """
    table = _table()
    assert table["n_design_cells_wrong"] == len(KNOWN_WRONG) == 26

    found = {}
    for row in table["rows"]:
        for col, wrong, says, should in zip(
            table["columns"], row["design_wrong"],
            row["design_says"], row["design_should_say"],
        ):
            if wrong:
                found[(row["molecule"], row["mode"], col)] = (says, should)
    assert found == KNOWN_WRONG


def test_every_cell_the_original_table_still_gets_right_agrees():
    """The live guard: no correct cell may drift.

    Four of the thirty cells of the original table still match the data and
    this is what keeps them that way.  It was twenty until 2026-12-08, when
    the A-P1 sidecar fix moved butane's and 1-butanol's `shared` amplitudes
    (`reports/changes/ap1_sidecar.md`), and nine until 2026-12-09, when the
    branch-consistency fix moved butanol and ccssco
    (`reports/changes/branch_consistent_emm.md`); each drop is the data
    moving, not a regression, and the cells that moved are enumerated in
    `KNOWN_WRONG`.
    """
    from benchmarks.validation.cancellation_table import (
        DESIGN_TABLE,
        printable_as,
    )

    table = _table()
    n_right = 0
    for row in table["rows"]:
        key = (row["molecule"], row["mode"])
        got = (row["cond"],) + tuple(
            row["fit"][c] for c in table["columns"][1:]
        )
        for col, measured, printed in zip(table["columns"], got,
                                          DESIGN_TABLE[key]):
            if (key[0], key[1], col) in KNOWN_WRONG:
                continue
            assert printable_as(measured, printed), (
                f"DESIGN 3.8a {key} {col} printed {printed} but the data now "
                f"says {measured:.6g}; a cell that used to be right has "
                "drifted"
            )
            n_right += 1
    assert n_right == 30 - len(KNOWN_WRONG) == 4


@pytest.mark.record_pin
def test_no_new_cell_starts_disagreeing():
    """Forward-compatible: subset, not equality.

    Equality against `KNOWN_WRONG` would fail the moment the coordinator
    fixes DESIGN, which is a landmine rather than a guard.  A subset check
    passes now, passes after any subset of the ten is corrected, and fails
    if a cell outside the ten starts to disagree.
    """
    table = _table()
    disagreeing = {
        (row["molecule"], row["mode"], col)
        for row in table["rows"]
        for col, wrong in zip(table["columns"], row["design_wrong"])
        if wrong
    }
    assert disagreeing <= set(KNOWN_WRONG), (
        f"new disagreeing cells: {sorted(disagreeing - set(KNOWN_WRONG))}"
    )


def test_the_thresholds_the_table_is_said_to_set_still_follow_from_it():
    """DESIGN calls both thresholds "set from that table", so check that.

    `cancellation_warn = 10` has to sit above the healthiest fits and below
    the mildest `shared` case; `cond_warn = 1e3` likewise.  The corrected
    numbers must not invalidate the thresholds -- and they do not, which is
    why this is a documentation fix and not a recalibration.
    """
    from parametrizani2.types import FitSettings

    s = FitSettings()
    assert s.cancellation_warn == 10.0
    assert s.cancellation_severe == 100.0
    assert s.cond_warn == 1.0e3

    nominal = [v for k, v in MEASURED.items() if k[1] == "nominal"]
    shared = [v for k, v in MEASURED.items() if k[1] == "shared"]
    # healthiest fits stay well under the warning
    assert max(r[4] for r in nominal) < s.cancellation_warn
    # 0.7473048 until 2026-12-09 (ccssco nominal; branch-consistency fix),
    # 0.7141044 until 2026-12-10 (reference-side fix)
    assert max(r[4] for r in nominal) == pytest.approx(0.71797743, rel=1e-6)
    # Since A-P1 (2026-12-08) butane's `shared` fit sits at 8.33, BELOW
    # cancellation_warn -- it is no longer a near-degenerate case at all, and
    # its automatic ridge no longer fires.  So "every shared fit is caught" is
    # no longer true and is not asserted; what is asserted is that the
    # threshold still catches the two fits that are genuinely unsafe.
    # butane 8.3289464 until 2026-12-09 (platform switch only), 8.3288560
    # until 2026-12-10, when the keyed CV folds gave butane a `shared` basis
    # with no cancellation in it at all.
    assert min(r[4] for r in shared) == pytest.approx(0.48822933, rel=1e-6)
    # The threshold no longer separates the two *populations*: was
    # min(shared) > max(nominal) (8.33 > 0.71); butane's `shared` fit is now
    # healthier than ccssco's `nominal` one.
    assert min(r[4] for r in shared) < max(r[4] for r in nominal)
    # [18.2428923, 558.6820606] until 2026-12-09 (branch-consistency fix:
    # ccssco's ratio fell, 1-butanol's rose); [13.7439766, 590.4254663]
    # until 2026-12-10 (keyed folds on butanol, reference-side fix on ccssco)
    assert sorted(r[4] for r in shared)[-2:] == pytest.approx(
        [13.5789874, 569.9008598], rel=1e-6
    )
    assert sorted(r[4] for r in shared)[-2] > s.cancellation_warn
    # the worst is still "assume not integrable"
    assert max(r[4] for r in shared) > s.cancellation_severe

    # cond does NOT separate the two modes, and that is the point.
    # ccssco's `shared` fit sits at cond 185.5 (175.9 until 2026-12-09),
    # comfortably *under* cond_warn = 1e3, while its cancellation ratio of
    # 13.6 (18.2; 13.7 until 2026-12-10) is caught.  So
    # the ill-conditioning threshold misses one of the three `shared` fits
    # that the amplitude threshold catches -- which is exactly why DESIGN
    # calls the cancellation ratio "the better-targeted diagnostic".  I had
    # assumed the two thresholds agreed; they do not.
    assert max(r[0] for r in nominal) < s.cond_warn
    assert min(r[0] for r in shared) < s.cond_warn, (
        "if every shared fit now trips cond_warn, the cancellation ratio is "
        "no longer the only diagnostic that catches ccssco"
    )
    assert MEASURED[("ccssco", "shared")][0] == pytest.approx(185.4956893, rel=1e-6)
    assert MEASURED[("ccssco", "shared")][4] > s.cancellation_warn


# --------------------------------------------------------------------------
# the comparison rule itself, so the count above is not an artefact of it
# --------------------------------------------------------------------------


def test_the_comparison_rule_is_not_vacuous():
    """`printable_as` must accept real renderings and reject wrong numbers."""
    from benchmarks.validation.cancellation_table import printable_as

    # correctly rounded, and correctly truncated, both accepted
    assert printable_as(1.74207, "1.74")
    assert printable_as(0.55111, "0.5")      # truncation
    assert printable_as(0.55111, "0.6")      # rounding
    assert printable_as(990.981, "991")      # rounding at 0 decimals
    assert printable_as(1042.73, "1043")
    # scientific notation judged on the mantissa's significant digits
    assert printable_as(916927.0, "9.17e5")
    assert printable_as(52906.4, "5.29e4")
    assert printable_as(175.948, "1.76e2")
    # and the cells that are actually wrong are rejected
    assert not printable_as(3.14321, "3.66")
    assert not printable_as(6.83194, "7.10")
    assert not printable_as(1.44859, "1.50")
    assert not printable_as(1.01847, "1.015")
    assert not printable_as(916927.0, "9.20e5")


def test_the_rule_judges_each_cell_at_its_own_precision():
    """A fixed column precision would convict a correct cell.

    DESIGN's ratio column prints `991`, `1043`, `18.2`, `0.5` and `0.7`.
    Judged at one decimal throughout, `1043` would be "wrong" about
    1042.7285 -- which is how I first counted eleven.
    """
    from benchmarks.validation.cancellation_table import printable_as

    assert printable_as(1042.73, "1043")
    assert not printable_as(1042.73, "1042.7285")  # over-precise is not what
    assert printable_as(18.2429, "18.2")           # DESIGN claims
    assert printable_as(0.747305, "0.7")
