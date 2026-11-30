"""Audit A P2: the export is faithful to 1.3e-03, not 6e-05.

`reports/SUMMARY.md:340` and `reports/validation.md:574,621,646,911` say the
frcmod export is faithful to **6e-05 kcal/mol, 800x inside the 0.05 target**.
Re-measured here, **no shipped configuration reaches it**: the reference
config is 1.27e-03 and the worst is 1.31e-03, i.e. ~39x inside the target
rather than 833x.

Measured by `benchmarks/validation/export_faithfulness.py`, which isolates
exactly the quantity the claim is about -- the fitted series evaluated over
the grid, minus the same series read back from the written frcmod, with the
constant part removed because the export cannot represent the fit's `c0` and
is not meant to. That needs no `tleap`, and it reproduces audit A's
prmtop-based numbers (1.27e-03 / 1.31e-03 / 3.17e-04 against its 1.27e-03 /
1.32e-03 / 3.1e-04), which confirms its attribution of the error to text
precision.

Two things the re-measurement adds.

**1. For what actually ships, the audit's mechanism is the wrong one.** The
audit attributes the error to phase rounding on a huge amplitude ("a 1e-4-deg
phase rounding on a 1633 kcal/mol amplitude is already ~3e-3"). That holds
for the *raw* fits -- butanol raw splits 1.09e-03 phase against 3.17e-04 PK.
But every **ridged** fit, which is what `ridge_auto` ships, is dominated by
**PK** rounding by two orders of magnitude: butanol+ridge is 6.85e-04 PK
against 5.27e-06 phase. So widening `PHASE` would not help the shipped path;
widening `PK` would.

**2. The error barely depends on the amplitude.** butanol+ridge has
`max|PK| = 4.14` and a *larger* PK-rounding error (6.85e-04) than butanol raw
at `max|PK| = 1632.96` (3.17e-04), because rounding is absolute: each term
contributes up to half a quantum regardless of size, and in the raw fit the
large terms' roundings partly cancel. Every measured error sits within a
factor of ~3 of `n_terms x 5e-5`. So 6e-05 was never a property of the export
*path* -- at a 1e-4 quantum it needs about one term, which is why the audit
calls it "a property of one sparse small-amplitude fit".

**The claim is achievable, and the project already has the writer for it.**
`fitting.frcmod_dihe_lines` writes 7 PK decimals, with a docstring saying it
uses "more digits than a hand-made frcmod so that a text round trip costs
~1e-7 kcal/mol rather than ~1e-5". The path that writes the shipped exports,
`topology.format_dihe_line`, defaults to `DEFAULT_PK_DECIMALS = 4`. At 7
decimals the reference config measures **8.08e-06** -- better than the
published 6e-05.

`reports/SUMMARY.md` and `reports/validation.md` are coordinator-owned, so
this file does not edit them; it pins the measurement and the recommendation.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data", "export_faithfulness.json")

#: the claim in SUMMARY and validation.md
PUBLISHED_CLAIM = 6e-05
TARGET = 0.05

#: measured non-constant export error, by configuration
MEASURED = {
    "butanol raw (reference config)": 1.2693e-03,
    "butanol + auto ridge (ships)": 6.8668e-04,
    "butanol nominal": 1.3661e-04,
    "butane raw": 1.3087e-03,
    "butane + auto ridge": 3.2546e-04,
    "ccssco raw": 3.1665e-04,
    "ccssco + auto ridge": 3.4234e-04,
}


def _data():
    if not os.path.exists(DATA):
        pytest.skip(
            "reports/data/export_faithfulness.json not built; run "
            "python -m benchmarks.validation.export_faithfulness"
        )
    with open(DATA) as fh:
        return json.load(fh)


def _row(blob, label):
    for r in blob["rows"]:
        if r.get("label") == label:
            return r
    raise AssertionError(f"no row {label!r}")


# --------------------------------------------------------------------------
# the number
# --------------------------------------------------------------------------


def test_no_shipped_configuration_is_faithful_to_6e_05():
    """The headline: 6e-05 describes nothing that ships.

    The closest any configuration gets is 1.37e-04 (butanol `nominal`, which
    is not the shipped mode), and that is still more than twice the claim.
    """
    blob = _data()
    assert blob["published_claim"] == PUBLISHED_CLAIM
    errors = {
        r["label"]: r["nonconstant_error"]
        for r in blob["rows"] if "error" not in r
    }
    assert errors
    assert min(errors.values()) > PUBLISHED_CLAIM, (
        "some configuration now meets 6e-05; if the export path changed, "
        f"the published claim may be recoverable: {errors}"
    )
    assert min(errors.values()) == pytest.approx(1.3661e-04, rel=1e-3)


def test_the_measured_errors_are_pinned():
    blob = _data()
    for label, expect in MEASURED.items():
        assert _row(blob, label)["nonconstant_error"] == pytest.approx(
            expect, rel=1e-3
        ), label


def test_the_margin_is_about_39x_not_800x():
    """What the documents should say instead."""
    blob = _data()
    ref = _row(blob, "butanol raw (reference config)")["nonconstant_error"]
    assert ref == pytest.approx(1.2693e-03, rel=1e-3)
    assert TARGET / ref == pytest.approx(39.4, rel=0.02)
    assert TARGET / PUBLISHED_CLAIM == pytest.approx(833.3, rel=0.01)
    # still inside the target, which is why the conclusion stands
    assert ref < TARGET / 10


def test_it_reproduces_the_audits_independent_measurement():
    """My text-only method against audit A's prmtop comparison.

    Different instruments: the audit built a prmtop with `tleap` and
    evaluated it in OpenMM; this evaluates the written parameters directly.
    Agreement to ~1% is what justifies the audit's conclusion that the whole
    error is text precision rather than anything in the tleap path.
    """
    blob = _data()
    audit = {
        "butanol raw (reference config)": 1.27e-03,
        "butane raw": 1.32e-03,
        "ccssco raw": 3.1e-04,
        "butanol + auto ridge (ships)": 7.1e-04,
    }
    for label, theirs in audit.items():
        mine = _row(blob, label)["nonconstant_error"]
        assert mine == pytest.approx(theirs, rel=0.04), (label, mine, theirs)


# --------------------------------------------------------------------------
# the mechanism, which differs from the audit's for the shipped config
# --------------------------------------------------------------------------


@pytest.mark.parametrize("label", [
    "butanol + auto ridge (ships)",
    "butane + auto ridge",
    "ccssco + auto ridge",
])
def test_pk_rounding_dominates_every_ridged_fit(label):
    """For what ships, amplitude rounding dominates, not phase.

    The audit diagnosed phase rounding from the raw fits.  Widening `PHASE`
    alone would leave the shipped path essentially where it is.
    """
    a = _row(_data(), label)["attribution"]
    assert a["pk_only"] > 20 * a["phase_only"], (label, a)
    assert a["both"] == pytest.approx(a["pk_only"], rel=0.05)


@pytest.mark.parametrize("label", ["butanol raw (reference config)", "butane raw"])
def test_phase_rounding_dominates_the_raw_fits(label):
    """Where the audit's mechanism does hold: huge unregularised amplitudes."""
    a = _row(_data(), label)["attribution"]
    assert a["phase_only"] > 3 * a["pk_only"], (label, a)


def test_the_error_tracks_the_term_count_not_the_amplitude():
    """Rounding is absolute, so 400x smaller amplitudes do not help.

    butanol+ridge has `max|PK| = 4.14` and a larger PK-rounding error than
    butanol raw at `max|PK| = 1632.96`.  This is why 6e-05 cannot be a
    property of the export path: at a 1e-4 quantum it needs ~1 term.
    """
    blob = _data()
    raw = _row(blob, "butanol raw (reference config)")
    ridged = _row(blob, "butanol + auto ridge (ships)")
    assert raw["max_abs_pk"] > 300 * ridged["max_abs_pk"]
    assert ridged["attribution"]["pk_only"] > raw["attribution"]["pk_only"]

    # every configuration sits within ~3x of n_terms * half a quantum
    for r in blob["rows"]:
        if "error" in r:
            continue
        budget = r["n_terms"] * 0.5e-4
        assert r["nonconstant_error"] <= 3.0 * budget, r["label"]
        assert r["nonconstant_error"] >= budget / 10.0, r["label"]


# --------------------------------------------------------------------------
# the fix the project already half-built
# --------------------------------------------------------------------------


def test_the_two_writers_disagree_about_precision():
    """`fitting` writes 7 PK decimals; the shipping path writes 4."""
    import inspect

    from parametrizani2 import fitting, topology

    assert topology.DEFAULT_PK_DECIMALS == 4
    assert topology.DEFAULT_PHASE_DECIMALS == 4
    src = inspect.getsource(fitting.frcmod_dihe_lines)
    assert "13.7f" in src and "13.6f" in src, (
        "fitting.frcmod_dihe_lines no longer writes 7 PK and 6 PHASE "
        "decimals; the comparison in this module's docstring needs "
        "re-measuring"
    )
    assert "phase_in_range(t.phase, 6)" in src
    # and it says why, which is the point: the project already knows
    assert "1e-7" in inspect.getdoc(fitting.frcmod_dihe_lines)


def test_seven_decimals_would_beat_the_published_claim():
    """The size of the available fix, measured rather than assumed."""
    blob = _data()
    ref = _row(blob, "butanol raw (reference config)")
    sweep = ref["decimal_sweep"]
    assert sweep["4"] == pytest.approx(1.2693e-03, rel=1e-3)
    assert sweep["7"] == pytest.approx(8.08e-06, rel=0.02)
    assert sweep["7"] < PUBLISHED_CLAIM
    # monotone, and worth ~160x on the reference config
    assert sweep["4"] / sweep["7"] > 100
    for a, b in zip(("4", "5", "6", "7"), ("5", "6", "7", "8")):
        assert sweep[b] <= sweep[a]


def test_every_configuration_improves_at_seven_decimals():
    blob = _data()
    for r in blob["rows"]:
        if "error" in r:
            continue
        s = r["decimal_sweep"]
        assert s["7"] < s["4"] / 10.0, r["label"]
        assert s["7"] < PUBLISHED_CLAIM, r["label"]


def test_a_wider_pk_field_still_round_trips(tmp_path):
    """Writing more decimals is format-safe, so the fix is a one-liner.

    `_right_field` widens its column rather than truncating -- its docstring
    anticipates exactly this case ("IDIVF=4 next to PK=10.000000 at 6
    decimals in 9 columns") because everything after the 11-character type
    field is free-format.  This writes a real frcmod at 7 decimals and reads
    it back, so the recommendation rests on a round trip rather than on
    reading the formatter.
    """
    from parametrizani2.topology import (
        format_dihe_line,
        read_frcmod,
    )

    pk, phase = 1632.9585992746, 123.4567891
    line = format_dihe_line(
        ("c3", "c3", "c3", "oh"), 1, pk, phase, 3.0,
        pk_decimals=7, phase_decimals=6,
    )
    # the type field is intact and the numbers are still separated
    assert line.startswith("c3-c3-c3-oh")
    assert "  " in line[11:]
    assert "1632.9585993" in line or "1632.9585992" in line

    path = tmp_path / "wide.frcmod"
    path.write_text(
        "wide-PK test\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n" + line + "\n\n"
        "IMPROPER\n\nNONBON\n\n"
    )
    back = read_frcmod(str(path))
    assert len(back) == 1
    terms = next(iter(back.values())).terms
    assert len(terms) == 1
    assert terms[0].pk == pytest.approx(pk, abs=5e-8)
    assert terms[0].periodicity == 3
