"""Audit M 3.1: DESIGN 3.8a's cancellation table disagrees with the data.

The audit reports "six wrong cells". I re-measured all of it and the count is
**ten**, by a rule deliberately generous to the document -- and the audit
checked four of the table's five numeric columns, leaving `cond` out.

Each row is measured three ways that have to agree:

1. re-running the published recipe (`forcefield.reference_fit` for `shared`,
   `nominal_fit` for `nominal`) and reading `FitResult`;
2. parsing the **exported frcmod on disk** and recomputing `sum|PK|/IDIVF`
   and `max|PK|/IDIVF` the way `fitting._cancellation_probe` defines them;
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
#: at the frcmod's own 1e-4 quantum, so a 6-significant-figure pin would
#: itself become the limiting precision and fail on the large rows.
MEASURED = {
    ("butane", "nominal"): (1.0184707528, 1.7420675587, 1.4485922328,
                            3.1610174716, 0.5511097532),
    ("butane", "shared"): (916926.608195523, 3114.8610607086,
                           1103.663846107, 3.1432084569, 990.9813820712),
    ("butanol", "nominal"): (1.0344997215, 4.2647396213, 1.5437208897,
                             6.5649637697, 0.6496211968),
    ("butanol", "shared"): (52906.3716384287, 7123.8554373569,
                            1632.9585992746, 6.8319372236, 1042.7284684004),
    ("ccssco", "nominal"): (1.0592630083, 11.2379502931, 2.5842267099,
                            15.0379619226, 0.7473054095),
    ("ccssco", "shared"): (175.9482813279, 291.7358770741, 75.4633236241,
                           15.9917668165, 18.2428796281),
}

#: the ten cells of DESIGN 3.8a that disagree: (printed, should print)
KNOWN_WRONG = {
    ("butane", "nominal", "cond"): ("1.015", "1.018"),
    ("butane", "nominal", "sum_abs_pk"): ("1.70", "1.74"),
    ("butane", "nominal", "max_abs_pk"): ("1.50", "1.45"),
    ("butane", "nominal", "correction_range"): ("3.13", "3.16"),
    ("butane", "shared", "correction_range"): ("3.66", "3.14"),
    ("butanol", "nominal", "sum_abs_pk"): ("4.45", "4.26"),
    ("butanol", "nominal", "max_abs_pk"): ("1.51", "1.54"),
    ("butanol", "nominal", "correction_range"): ("6.80", "6.56"),
    ("butanol", "nominal", "cancellation_ratio"): ("0.7", "0.6"),
    ("butanol", "shared", "correction_range"): ("7.10", "6.83"),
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

    # The frcmod stores PK to four decimals, so the agreement is bounded by
    # the file format and not by the fit: each term can be off by 5e-5, and
    # the sum of n of them by n * 5e-5.  Using a relative tolerance here
    # instead reads as agreement on the large rows and a failure on
    # ccssco/nominal, whose 13 small terms sum to only 11.24 -- the error is
    # in the tolerance, not in the export.
    quantum = 0.5e-4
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
    butane that is 2204.3770, one type's own contribution -- and would report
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


def test_butanes_per_type_range_is_not_the_total():
    """The trap the explicit path avoids, pinned so nobody re-walks into it.

    2204.3770 is `c3-c3-c3-c3`'s own contribution to butane's `shared`
    correction; the total range is 3.1432.  The two differ by a factor of
    700, so quoting the wrong one is not a small error.
    """
    path = os.path.join(
        REPO, "reports", "data", "md_populations_butane_forces.json"
    )
    with open(path) as fh:
        blob = json.load(fh)
    fitted = blob["cancellation"]["fitted"]
    per_type = fitted["c3-c3-c3-c3"]["energy_range_over_grid"]
    total = fitted["__total__"]["energy_range_over_grid"]
    assert per_type == pytest.approx(2204.3770, abs=5e-4)
    assert total == pytest.approx(3.1432, abs=5e-4)
    assert per_type / total > 500


# --------------------------------------------------------------------------
# what DESIGN 3.8a says, and the two directions that are guarded
# --------------------------------------------------------------------------


def test_ten_cells_of_design_3_8a_disagree_with_the_data():
    """The count, and the exact replacement for each cell.

    The audit says six.  Ten is with `cond` included (which the audit did not
    check) and with a rule that forgives both rounding and truncation, so it
    is a lower bound either way.
    """
    table = _table()
    assert table["n_design_cells_wrong"] == len(KNOWN_WRONG) == 10

    found = {}
    for row in table["rows"]:
        for col, wrong, says, should in zip(
            table["columns"], row["design_wrong"],
            row["design_says"], row["design_should_say"],
        ):
            if wrong:
                found[(row["molecule"], row["mode"], col)] = (says, should)
    assert found == KNOWN_WRONG


def test_every_cell_design_gets_right_still_agrees():
    """The live guard: no correct cell may drift.

    Both ccssco rows are right in all five columns, and the two `shared`
    rows are right in four of five.  Twenty of the thirty cells are correct
    and this is what keeps them that way.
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
    assert n_right == 30 - len(KNOWN_WRONG) == 20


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
    assert max(r[4] for r in nominal) == pytest.approx(0.7473054, rel=1e-6)
    # the mildest shared case is still caught
    assert min(r[4] for r in shared) > s.cancellation_warn
    assert min(r[4] for r in shared) == pytest.approx(18.2428796, rel=1e-6)
    # and the two worst are still "assume not integrable"
    assert sorted(r[4] for r in shared)[-2:] == pytest.approx(
        [990.9813821, 1042.7284684], rel=1e-6
    )

    # cond does NOT separate the two modes, and that is the point.
    # ccssco's `shared` fit sits at cond 175.9, comfortably *under*
    # cond_warn = 1e3, while its cancellation ratio of 18.2 is caught.  So
    # the ill-conditioning threshold misses one of the three `shared` fits
    # that the amplitude threshold catches -- which is exactly why DESIGN
    # calls the cancellation ratio "the better-targeted diagnostic".  I had
    # assumed the two thresholds agreed; they do not.
    assert max(r[0] for r in nominal) < s.cond_warn
    assert min(r[0] for r in shared) < s.cond_warn, (
        "if every shared fit now trips cond_warn, the cancellation ratio is "
        "no longer the only diagnostic that catches ccssco"
    )
    assert MEASURED[("ccssco", "shared")][0] == pytest.approx(175.9482813, rel=1e-6)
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
