"""Audit A P2: the export was faithful to 1.3e-03, not 6e-05 -- and since the
owner decision of 2026-12-09 it is faithful to 1.1e-05.

`reports/SUMMARY.md:340` and `reports/validation.md:574,621,646,911` say the
frcmod export is faithful to **6e-05 kcal/mol, 800x inside the 0.05 target**.
Re-measured at the 4 PK / 4 PHASE decimals the export then wrote, **no
shipped configuration reached it**: the reference config was 1.27e-03 and the
worst 1.31e-03, i.e. ~39x inside the target rather than 833x.

**Since 2026-12-09 the shipping writer uses 7 PK and 6 PHASE decimals**
(`topology.DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS`, owner-approved,
DESIGN 3.8h), and every committed frcmod was re-exported at that precision in
the same regeneration as the branch-consistency fix
(`reports/changes/branch_consistent_emm.md`).  So this module now pins three
records, kept apart so that each change can be read on its own row:

* **the pre-fix record** (`export_faithfulness_pre_branch_fix.json`): the
  2026-12-08 fits at 4/4, i.e. what the audit's finding was re-measured on;
* **the regenerated fits at 4/4** (`attribution_at_4_decimals`,
  `nonconstant_error_at_4_decimals`): the branch fix alone;
* **the regenerated fits at the shipped 7/6** (`nonconstant_error`, read back
  from the committed frcmod): the branch fix plus the decimals.

Measured by `benchmarks/validation/export_faithfulness.py`, which isolates
exactly the quantity the claim is about -- the fitted series evaluated over
the grid, minus the same series read back from the written frcmod, with the
constant part removed because the export cannot represent the fit's `c0` and
is not meant to. That needs no `tleap`, and it reproduced audit A's
prmtop-based numbers (1.27e-03 / 1.31e-03 / 3.17e-04 against its 1.27e-03 /
1.32e-03 / 3.1e-04), which confirmed its attribution of the error to text
precision.

What the re-measurement added, and what is left of it:

**1. For what ships, the audit's mechanism was the wrong one at 4 decimals.**
The audit attributed the error to phase rounding on a huge amplitude. That
held for the *raw* fits and failed for every **ridged** fit, which `ridge_auto`
ships: those were dominated by **PK** rounding.  On the regenerated fits it is
PK rounding on every configuration at 4 decimals, raw ones included.  At the
shipped 7/6 the picture flips for the one raw fit with a huge amplitude:
1-butanol raw (`max|PK|` 986) is **PHASE**-limited, 1.07e-05 against 2.9e-07,
because 6 PHASE decimals on that amplitude cost more than 7 PK decimals do.

**2. The error barely depends on the amplitude** -- at 4 decimals, where each
term contributes up to half a 1e-4 quantum regardless of size.  Every
configuration sits within a small factor of `n_terms x 5e-5` there.

**The fix was available, and it is now applied.**  At 7/6 every configuration
is inside the published 6e-05, the worst (1-butanol raw, the reference
configuration) at **1.08e-05**, 4650x inside the target.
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
#: the 2026-12-08 record, before the branch-consistency fix and the decimals
#: change; every frcmod it read was at 4 PK / 4 PHASE decimals
DATA_PRE_FIX = os.path.join(
    REPO, "reports", "data", "export_faithfulness_pre_branch_fix.json"
)

#: the claim in SUMMARY and validation.md
PUBLISHED_CLAIM = 6e-05
TARGET = 0.05

#: measured non-constant export error at the shipped 7 PK / 6 PHASE decimals,
#: read back from the committed frcmods (2026-12-09)
MEASURED = {
    "butanol raw (reference config)": 1.0752e-05,
    "butanol + auto ridge (ships)": 3.3142e-07,
    "butanol nominal": 1.3304e-07,
    "butane raw": 2.7098e-07,
    "butane + auto ridge": 2.7098e-07,
    "ccssco raw": 5.1184e-07,
    "ccssco + auto ridge": 3.9567e-07,
}

#: the same regenerated fits, written at 4 / 4: the branch fix on its own row
MEASURED_AT_4 = {
    "butanol raw (reference config)": 7.6169e-04,
    "butanol + auto ridge (ships)": 3.6556e-04,
    "butanol nominal": 1.4425e-04,
    "butane raw": 2.7087e-04,
    "butane + auto ridge": 2.7087e-04,
    "ccssco raw": 3.9521e-04,
    "ccssco + auto ridge": 2.3195e-04,
}

#: the 2026-12-08 record (this module's ``MEASURED`` until 2026-12-09)
MEASURED_PRE_FIX = {
    "butanol raw (reference config)": 9.9571e-04,
    "butanol + auto ridge (ships)": 3.2323e-04,
    "butanol nominal": 1.1381e-04,
    "butane raw": 2.5692e-04,
    "butane + auto ridge": 2.5692e-04,
    "ccssco raw": 3.2489e-04,
    "ccssco + auto ridge": 3.8788e-04,
}


def _load(path):
    if not os.path.exists(path):
        pytest.skip(
            f"{os.path.relpath(path, REPO)} not built; run "
            "python -m benchmarks.validation.export_faithfulness"
        )
    with open(path) as fh:
        return json.load(fh)


def _data():
    return _load(DATA)


def _pre():
    return _load(DATA_PRE_FIX)


def _row(blob, label):
    for r in blob["rows"]:
        if r.get("label") == label:
            return r
    raise AssertionError(f"no row {label!r}")


def _rows(blob):
    return [r for r in blob["rows"] if "error" not in r]


# --------------------------------------------------------------------------
# the number
# --------------------------------------------------------------------------


def test_no_configuration_was_faithful_to_6e_05_at_four_decimals():
    """The audit's headline, which still holds of the 4-decimal writer.

    On the record it was filed against, the closest any configuration got was
    1.14e-04 (butanol `nominal`, not the shipped mode), still nearly twice the
    claim *(1.37e-04 before the A-P1 sidecar fix of 2026-12-08)*.  On the
    regenerated fits at the same 4 decimals the closest is 1.44e-04: the
    branch fix did not change the conclusion; the decimals did.

    *This test was `test_no_shipped_configuration_is_faithful_to_6e_05` until
    2026-12-09; it is now stated of the 4-decimal writer, because the shipping
    writer no longer is one.*
    """
    pre = _pre()
    assert pre["published_claim"] == PUBLISHED_CLAIM
    errors = {r["label"]: r["nonconstant_error"] for r in _rows(pre)}
    assert errors
    assert min(errors.values()) > PUBLISHED_CLAIM
    assert min(errors.values()) == pytest.approx(1.1381e-04, rel=1e-3)
    assert all(r["pk_decimals"] == 4 for r in _rows(pre))

    blob = _data()
    at4 = {r["label"]: r["nonconstant_error_at_4_decimals"] for r in _rows(blob)}
    assert min(at4.values()) > PUBLISHED_CLAIM, (
        "some configuration meets 6e-05 even at 4 decimals; re-measure"
    )
    assert min(at4.values()) == pytest.approx(1.4425e-04, rel=1e-3)


def test_every_configuration_is_faithful_to_6e_05_at_the_shipped_decimals():
    """**The headline inverted** by the owner decision of 2026-12-09.

    Every committed frcmod is at 7 PK / 6 PHASE decimals, and every
    configuration, read back from it, is inside the published 6e-05.  The
    worst is the unregularised reference configuration, at 1.08e-05.
    """
    blob = _data()
    rows = _rows(blob)
    assert len(rows) == len(MEASURED)
    for r in rows:
        assert r["pk_decimals"] == 7, r["label"]
        assert r["phase_decimals"] == 6, r["label"]
        assert r["nonconstant_error"] < PUBLISHED_CLAIM, r["label"]
    worst = max(r["nonconstant_error"] for r in rows)
    assert worst == pytest.approx(1.0752e-05, rel=1e-3)
    assert blob["worst_nonconstant_error"] == pytest.approx(worst, rel=1e-12)


def test_the_measured_errors_are_pinned():
    blob = _data()
    for label, expect in MEASURED.items():
        assert _row(blob, label)["nonconstant_error"] == pytest.approx(
            expect, rel=1e-3
        ), label
    for label, expect in MEASURED_AT_4.items():
        assert _row(blob, label)["nonconstant_error_at_4_decimals"] == (
            pytest.approx(expect, rel=1e-3)
        ), label
    pre = _pre()
    for label, expect in MEASURED_PRE_FIX.items():
        assert _row(pre, label)["nonconstant_error"] == pytest.approx(
            expect, rel=1e-3
        ), label


def test_the_margin_was_about_50x_and_is_now_about_4650x():
    """What the documents should say instead.

    39.4x before the A-P1 sidecar fix of 2026-12-08, 50.2x after it (both at 4
    decimals), 65.6x on the branch-consistent fits at 4 decimals, and
    **4650x** at the shipped 7/6.  The published 800x was wrong when it was
    written; at the shipped precision the margin is now larger than it.

    *This test was `test_the_margin_is_about_50x_not_800x` until 2026-12-09.*
    """
    pre = _row(_pre(), "butanol raw (reference config)")["nonconstant_error"]
    assert pre == pytest.approx(9.9571e-04, rel=1e-3)
    assert TARGET / pre == pytest.approx(50.2, rel=0.02)

    blob = _data()
    ref = _row(blob, "butanol raw (reference config)")
    assert TARGET / ref["nonconstant_error_at_4_decimals"] == pytest.approx(
        65.6, rel=0.02
    )
    assert TARGET / ref["nonconstant_error"] == pytest.approx(4650, rel=0.02)
    assert blob["margin_for_reference_config"] == pytest.approx(4650, rel=0.02)
    assert TARGET / PUBLISHED_CLAIM == pytest.approx(833.3, rel=0.01)
    # inside the target at either precision, which is why the conclusion stood
    assert ref["nonconstant_error_at_4_decimals"] < TARGET / 10


def test_it_reproduces_the_audits_independent_measurement():
    """My text-only method against audit A's prmtop comparison.

    Different instruments: the audit built a prmtop with `tleap` and
    evaluated it in OpenMM; this evaluates the written parameters directly.
    Agreement to ~1% is what justified the audit's conclusion that the whole
    error is text precision rather than anything in the tleap path.

    The agreement was on the pre-A-P1 surface.  What survived A-P1 was ccssco
    agreeing with the audit to 5%; that is checked on the pre-fix record,
    because the branch-consistency fix moved ccssco's fit (`max|PK|`
    75.47 -> 44.67) and the regenerated ccssco raw at 4 decimals is 3.95e-04,
    a different force field from the one the audit measured.  The conclusion
    the agreement supported -- the error is text precision, so at 4 decimals
    it stays within a small multiple of ``n_terms`` x half a 1e-4 quantum --
    is asserted on both records.
    """
    pre = _pre()
    assert _row(pre, "ccssco raw")["nonconstant_error"] == pytest.approx(
        3.1e-04, rel=0.05
    )
    for r in _rows(pre):
        budget = r["n_terms"] * 0.5e-4
        assert budget / 10.0 <= r["nonconstant_error"] <= 3.0 * budget, r["label"]
    for r in _rows(_data()):
        budget = r["n_terms"] * 0.5e-4
        err = r["nonconstant_error_at_4_decimals"]
        assert budget / 10.0 <= err <= 3.0 * budget, r["label"]


# --------------------------------------------------------------------------
# the mechanism, which differs from the audit's for the shipped config
# --------------------------------------------------------------------------


@pytest.mark.parametrize("label", [
    "butanol + auto ridge (ships)",
    "ccssco + auto ridge",
])
def test_pk_rounding_dominates_every_ridged_fit(label):
    """At 4 decimals, amplitude rounding dominates every ridged fit, not phase.

    The audit diagnosed phase rounding from the raw fits.  Widening `PHASE`
    alone would have left the shipped path essentially where it was.

    **`butane + auto ridge` was dropped from this group on 2026-12-08**: since
    A-P1 its automatic ridge does not fire, so it *is* the raw fit and belongs
    with the raw group below, where it is asserted.  It is not skipped.

    **On the regenerated fits (2026-12-09) the dominance is smaller on
    ccssco**: PK leads phase by 10.3x, against 26.6x before; 1-butanol's is
    21.2x (was 39.3x).  So the bound is 20x on the pre-fix record and 10x on
    the regenerated fits, each pinned at its measured ratio.
    """
    pre = _row(_pre(), label)["attribution"]
    assert pre["pk_only"] > 20 * pre["phase_only"], (label, pre)
    assert pre["both"] == pytest.approx(pre["pk_only"], rel=0.05)

    a = _row(_data(), label)["attribution_at_4_decimals"]
    ratio = {"butanol + auto ridge (ships)": 21.15,
             "ccssco + auto ridge": 10.30}[label]
    assert a["pk_only"] / a["phase_only"] == pytest.approx(ratio, rel=0.02)
    assert a["pk_only"] > 10 * a["phase_only"], (label, a)
    assert a["both"] == pytest.approx(a["pk_only"], rel=0.05)


@pytest.mark.parametrize("label", [
    "butanol raw (reference config)",
    "butane raw",
    "butane + auto ridge",
])
def test_phase_rounding_attribution_of_the_raw_fits(label):
    """**The audit's mechanism did not survive A-P1 on either raw fit.**

    As filed, phase rounding dominated the raw fits by >3x, which was the
    audit's diagnosis and made sense of their huge unregularised amplitudes
    (1-butanol max|PK| 1632.96, butane 1103.66).  Single-pointing the
    type-level sidecar at ``geom_mm`` shrank those to 951.30 and **17.51**, and
    with them the phase sensitivity:

    * 1-butanol raw: phase 6.49e-04 against PK 3.74e-04 -- phase still led,
      but by **1.7x**, not 3x.
    * butane raw (= butane + auto ridge, which no longer ridges): phase
      1.32e-05 against PK 2.57e-04, so **PK rounding dominates by 20x** --
      the attribution is fully reversed, because butane's amplitudes are
      GAFF-sized.

    **On the branch-consistent fits (2026-12-09) phase no longer leads on
    1-butanol raw either, at 4 decimals**: PK 6.18e-04 against phase
    5.05e-04, PK ahead by 1.2x.  The audit's mechanism is now gone from every
    configuration at the precision it was diagnosed at.  At the shipped 7/6,
    though, 1-butanol raw is the one configuration that is **phase-limited**,
    by 36x (1.07e-05 against 2.9e-07): the PK field gained three decimals and
    the PHASE field two, on an amplitude of 986.

    What is asserted is the measured attribution per record and precision,
    and the invariant that still holds everywhere: the two mechanisms together
    account for the whole error.
    """
    pre = _row(_pre(), label)["attribution"]
    a4 = _row(_data(), label)["attribution_at_4_decimals"]
    a76 = _row(_data(), label)["attribution"]
    if label == "butanol raw (reference config)":
        assert pre["phase_only"] > 1.5 * pre["pk_only"], (label, pre)
        assert pre["phase_only"] < 3.0 * pre["pk_only"], (label, pre)
        assert a4["pk_only"] / a4["phase_only"] == pytest.approx(1.22, rel=0.02)
        assert a76["phase_only"] > 30 * a76["pk_only"], (label, a76)
        assert a76["both"] == pytest.approx(a76["phase_only"], rel=0.02)
    else:
        assert pre["pk_only"] > 10 * pre["phase_only"], (label, pre)
        assert a4["pk_only"] > 10 * a4["phase_only"], (label, a4)
        assert a76["pk_only"] > 3 * a76["phase_only"], (label, a76)
    for a in (pre, a4, a76):
        assert a["both"] > 0.0


def test_the_error_tracks_the_term_count_not_the_amplitude():
    """Rounding is absolute, so 100x smaller amplitudes do not help (at 4/4).

    On the regenerated fits butanol+ridge has `max|PK| = 9.77` and a
    PK-rounding error at 4 decimals more than half of butanol raw's, at
    `max|PK| = 985.64`.  This is why 6e-05 could not be a property of a
    1e-4-quantum export path: it needs ~1 term.
    *(The amplitude ratio was 400x before the A-P1 sidecar fix of 2026-12-08,
    169x after it, and is 101x on the branch-consistent fits.)*
    """
    for blob, attr, err in (
        (_pre(), "attribution", "nonconstant_error"),
        (_data(), "attribution_at_4_decimals", "nonconstant_error_at_4_decimals"),
    ):
        raw = _row(blob, "butanol raw (reference config)")
        ridged = _row(blob, "butanol + auto ridge (ships)")
        assert raw["max_abs_pk"] > 100 * ridged["max_abs_pk"]
        assert ridged[attr]["pk_only"] > 0.5 * raw[attr]["pk_only"]

        # every configuration sits within ~3x of n_terms * half a quantum
        for r in _rows(blob):
            budget = r["n_terms"] * 0.5e-4
            assert r[err] <= 3.0 * budget, r["label"]
            assert r[err] >= budget / 10.0, r["label"]


# --------------------------------------------------------------------------
# the fix the project had half-built, now applied
# --------------------------------------------------------------------------


def test_the_two_writers_agree_about_precision():
    """`fitting` writes 7 PK / 6 PHASE decimals, and so does the shipping path.

    *Until 2026-12-09 this was `test_the_two_writers_disagree_about_precision`
    and asserted `DEFAULT_PK_DECIMALS == 4`; the owner decision recorded in
    DESIGN 3.8h made the shipping writer agree with `fitting`.*
    """
    import inspect

    from parametrizani2 import fitting, topology

    assert topology.DEFAULT_PK_DECIMALS == 7
    assert topology.DEFAULT_PHASE_DECIMALS == 6
    src = inspect.getsource(fitting.frcmod_dihe_lines)
    assert "13.7f" in src and "13.6f" in src, (
        "fitting.frcmod_dihe_lines no longer writes 7 PK and 6 PHASE "
        "decimals; the two writers may disagree again"
    )
    assert "phase_in_range(t.phase, 6)" in src
    assert "1e-7" in inspect.getdoc(fitting.frcmod_dihe_lines)


def test_seven_decimals_beat_the_published_claim():
    """The size of the fix, measured rather than assumed.

    On the pre-fix record 7 decimals were worth ~690x on the reference config
    (9.96e-04 -> 1.44e-06).  On the regenerated fits they are worth **71x**
    (7.62e-04 -> 1.08e-05), not 690x: the sweep writes PHASE at one decimal
    fewer than PK, and the branch-consistent 1-butanol raw fit is
    phase-limited at 6 PHASE decimals.  It is still 5.6x inside the claim.
    The sweep's 7-decimal point is exactly what the committed frcmod gives,
    which ties the sweep to the shipped file.

    *This test was `test_seven_decimals_would_beat_the_published_claim`, with
    `sweep["4"] / sweep["7"] > 100`, until 2026-12-09.*
    """
    pre = _row(_pre(), "butanol raw (reference config)")["decimal_sweep"]
    assert pre["4"] == pytest.approx(9.9571e-04, rel=1e-3)
    assert pre["7"] == pytest.approx(1.4443e-06, rel=0.02)
    assert pre["4"] / pre["7"] > 100

    ref = _row(_data(), "butanol raw (reference config)")
    sweep = ref["decimal_sweep"]
    assert sweep["4"] == pytest.approx(7.6169e-04, rel=1e-3)
    assert sweep["7"] == pytest.approx(1.0752e-05, rel=1e-3)
    assert sweep["7"] == pytest.approx(ref["nonconstant_error"], rel=1e-9)
    assert sweep["4"] == pytest.approx(
        ref["nonconstant_error_at_4_decimals"], rel=1e-9
    )
    assert sweep["7"] < PUBLISHED_CLAIM
    assert sweep["4"] / sweep["7"] == pytest.approx(70.8, rel=0.02)
    for a, b in zip(("4", "5", "6", "7"), ("5", "6", "7", "8")):
        assert sweep[b] <= sweep[a]


def test_every_configuration_improves_at_seven_decimals():
    for blob in (_pre(), _data()):
        for r in _rows(blob):
            s = r["decimal_sweep"]
            assert s["7"] < s["4"] / 10.0, r["label"]
            assert s["7"] < PUBLISHED_CLAIM, r["label"]
    # and on the current record the 7-decimal point IS the committed file
    for r in _rows(_data()):
        assert r["decimal_sweep"]["7"] == pytest.approx(
            r["nonconstant_error"], rel=1e-9
        ), r["label"]


def test_a_wider_pk_field_still_round_trips(tmp_path):
    """Writing more decimals is format-safe, so the fix was a one-liner.

    `_right_field` widens its column rather than truncating -- its docstring
    anticipates exactly this case ("IDIVF=4 next to PK=10.000000 at 6
    decimals in 9 columns") because everything after the 11-character type
    field is free-format.  This writes a real frcmod at 7 decimals and reads
    it back, and since 2026-12-09 it also does so at the writer's defaults,
    which are now that precision.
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
    assert line == format_dihe_line(("c3", "c3", "c3", "oh"), 1, pk, phase, 3.0)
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
