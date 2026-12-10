"""Audit finding 13: `docs/` never mentioned the ridge, the diagnostic, or MD.

The auditor's reproduction was a five-word grep:

    for w in ridge cancellation gradient dynamics integrable; do
        grep -rl "$w" docs/
    done

It found nothing but `cond_warn`.  The project's central result — that the
**default** design mode can export a force field which reproduces the
reference energies to 0.2158 kcal/mol and destroys the molecule inside 20 fs
of dynamics, at 300 K *and* at 1 K — was documented nowhere a user would read,
while being on by default.  `docs/limitations.md`, whose stated purpose is
"read this before you trust a number", did not mention it.

These tests are the inverse of that grep, plus checks that every number the
new section quotes is recomputed from the artefact it describes rather than
retyped — so a regenerated export or a changed ridge ladder fails here instead
of silently contradicting the page.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DOCS = os.path.join(REPO, "docs")
LIMITATIONS = os.path.join(DOCS, "limitations.md")
EXPORTED = os.path.join(REPO, "benchmarks", "md_populations", "exported")
DATA = os.path.join(REPO, "reports", "data")


def _doc(path=LIMITATIONS):
    if not os.path.isfile(path):
        pytest.skip(f"{os.path.relpath(path, REPO)} is not in this checkout")
    with open(path) as fh:
        return fh.read()


def test_the_five_words_the_audit_grepped_for_are_now_in_the_docs():
    """The literal inverse of the auditor's reproduction command."""
    words = ("ridge", "cancellation", "gradient", "dynamics", "integrable")
    found = {w: [] for w in words}
    for name in sorted(os.listdir(DOCS)):
        if not name.endswith(".md"):
            continue
        with open(os.path.join(DOCS, name)) as fh:
            text = fh.read()
        for w in words:
            if w in text:
                found[w].append(name)
    missing = [w for w, files in found.items() if not files]
    assert not missing, f"docs/ never mentions {missing} (audit finding 13)"


def test_the_substance_is_on_the_limitations_page_not_just_the_words():
    """Naming the knobs is the minimum; the page must name them where it matters."""
    text = _doc()
    for token in (
        "cancellation_ratio",
        "cancellation_warn",
        "cancellation_severe",
        "ridge_auto",
        "ridge_used",
    ):
        assert token in text, f"{token} is not documented"
    # the headline consequence, in numbers
    assert "3.9e12" in text or "3.9e+12" in text
    assert "20 fs" in text
    assert "1 K" in text


def test_the_documented_cancellation_table_matches_the_committed_frcmods():
    """Recomputed from the exports it describes, not retyped from a report."""
    pytest.importorskip("rdkit")
    from parametrizani2.topology import read_frcmod

    if not os.path.isdir(EXPORTED):
        pytest.skip("the exported frcmods are not in this checkout")
    text = _doc()
    expected = {
        # re-measured 2026-12-08 (A-P1 sidecar fix, see
        # reports/changes/ap1_sidecar.md); previously 7123.86/1632.96,
        # 3114.86/1103.66, 291.74/75.46 and 4.26/1.54.
        # Re-measured again 2026-12-09 (branch-consistency fix + 7/6 export
        # decimals, reports/changes/branch_consistent_emm.md): butanol
        # 3864.79/951.30 -> 3921.12/985.64, ccssco 291.73/75.47 ->
        # 199.79/44.67, butanol nominal 4.28/1.53 -> 4.23/1.45; butane is
        # unchanged at 2 decimals.  The page has to be updated to match
        # (docs/ is not this change's to edit; the proposed text is in the
        # fragment, section 9).
        # Re-measured 2026-12-10 (keyed CV folds + branch-consistent
        # reference side, reports/changes/branch_consistent_eref.md; the page
        # is updated): butanol 3921.12/985.64 -> 3770.14/946.90, butane
        # 26.29/17.51 -> 1.54/1.30 (keyed folds alone), ccssco 199.79/44.67
        # -> 195.28/44.08; butanol nominal unchanged at 2 decimals.
        "butanol_fitted": (3770.14, 946.90),
        "butane_fitted": (1.54, 1.30),
        "ccssco_fitted": (195.28, 44.08),
        "butanol_fitted_nominal": (4.23, 1.45),
    }
    checked = 0
    for stem, (sum_pk, max_pk) in expected.items():
        path = os.path.join(EXPORTED, f"{stem}.frcmod")
        if not os.path.isfile(path):
            continue
        pks = [
            abs(float(t.pk)) / max(1, int(t.idivf))
            for ps in read_frcmod(path).values()
            for t in ps.terms
        ]
        # the page prints 2 decimals, so 0.005 is the right tolerance
        assert sum(pks) == pytest.approx(sum_pk, abs=0.006), stem
        assert max(pks) == pytest.approx(max_pk, abs=0.006), stem
        assert f"{sum_pk:.2f}" in text, f"{stem}'s sum is not on the page"
        checked += 1
    assert checked >= 3, "too few exports available to check the table"


def test_the_documented_ridge_costs_match_the_committed_runs():
    """Finding 12: "almost no accuracy" holds only at the smallest penalty.

    1.01x at `ridge = 1e-5`, 1.20x at 1e-4 and **2.09x** at 1e-3, on one
    molecule at three grids — which is the same effect the auditor measured as
    2.5x on guaiacol and 2.9x on 2-fluoroethanol, on a third and fourth
    molecule.  Recomputed here from the committed MD JSONs.

    **Re-measured 2026-12-09** (branch-consistency fix,
    ``reports/changes/branch_consistent_emm.md``): **1.00x** at 1e-5 and
    **1.11x** at 1e-4 on both 24 deg grids.  The 8-start 24 deg grid's
    automatic ridge now stops at 1e-4 instead of 1e-3, so **no acetanilide
    grid shows the 2.09x any more**; the large costs on record are the
    auditor's guaiacol and 2-fluoroethanol runs only.  Rows old -> new:
    30 deg (0.7806, 0.7875, 1e-5) -> (0.8498, 0.8524, 1e-5); 24 deg / 4
    starts (0.8484, 1.0183, 1e-4) -> (0.9035, 1.0009, 1e-4); 24 deg / 8
    starts (0.5807, 1.2155, 1e-3) -> (0.6696, 0.7412, 1e-4).  The page has to
    be updated to match.

    **Re-measured 2026-12-10** (fourth floor change: branch-consistent
    reference side, ``reports/changes/branch_consistent_eref.md``; the page
    is updated).  The cost **rose**: 1.00x -> **1.03x** at 1e-5 and 1.11x ->
    **1.42x** and **1.56x** at 1e-4.  Rows old -> new: 30 deg (0.8498,
    0.8524, 1e-5) -> (0.4215, 0.4354, 1e-5); 24 deg / 4 starts (0.9035,
    1.0009, 1e-4) -> (0.4523, 0.6404, 1e-4); 24 deg / 8 starts (0.6696,
    0.7412, 1e-4) -> (0.4243, 0.6605, 1e-4).  The page also gives the
    shipped column's range over ``random_state`` 0-4.
    """
    text = _doc()
    rows = {
        "item9c_md_acetanilide30_replicas": (0.4215, 0.4354, 1e-5),
        "item9c_md_acetanilide24": (0.4523, 0.6404, 1e-4),
        "item9c_md_acetanilide24s8": (0.4243, 0.6605, 1e-4),
    }
    checked = 0
    for stem, (raw, ridged, lam) in rows.items():
        path = os.path.join(DATA, f"{stem}.json")
        if not os.path.isfile(path):
            continue
        with open(path) as fh:
            ff = json.load(fh)["force_fields"]
        assert ff["fitted"]["fit_rmse"] == pytest.approx(raw, abs=2e-3), stem
        assert ff["fitted_ridge"]["fit_rmse"] == pytest.approx(ridged, abs=2e-3), stem
        assert ff["fitted_ridge"]["diagnostics"]["fit"][
            "ridge_used"
        ] == pytest.approx(lam, rel=1e-6), stem
        assert f"{ridged:.4f}" in text, f"{stem}'s ridged RMSE is not documented"
        checked += 1
    assert checked >= 2
    # the cost rising with the penalty is the point of the table
    # (was "1.00x" and "1.11x" until 2026-12-10)
    assert "1.03x" in text and "1.42x" in text and "1.56x" in text
    assert "0.3413-0.5537" in text
    # and the failure mode, not just the cost
    assert "could not make this fit integrable" in text


def test_the_page_says_the_diagnostic_is_a_heuristic():
    """Audit M 3.2: the ratio is not a property of the force field.

    Splitting an exported line in two leaves the potential bit-identical while
    the ratio goes 4.83 -> 4835.  A page that presented it as "the physically
    meaningful diagnostic" without that caveat would be overselling it.
    """
    text = _doc()
    assert "4835" in text or "4,835" in text
    assert "heuristic" in text
    assert "bit-identical" in text


def test_the_page_tells_the_reader_what_to_do_about_it():
    """A limitation with no remedy is a complaint.

    The four cheap checks: the diagnostic, the force at the fitted geometry, a
    minimisation, and the equilibration length — the last because a 0.5 ps
    protocol invents a 30-40 K excess that is gone by 5 ps (audit finding 18).
    """
    text = _doc()
    assert "DEFAULT_EQUILIBRATION_PS" in text
    assert "PUBLISHED_EQUILIBRATION_PS" in text
    assert "0.5 ps" in text and "5 ps" in text
    assert "kcal/mol/A" in text
    # the named constants really exist, with the documented values
    from benchmarks.md_populations import stability

    assert stability.DEFAULT_EQUILIBRATION_PS == 5.0
    assert stability.PUBLISHED_EQUILIBRATION_PS == 0.5


def test_no_markdown_table_on_the_page_is_ragged():
    """A pipe inside backticks splits a cell, and it silently had.

    `sum|PK|/IDIVF` as a table header produced a 10-column header over
    6-column rows. Cheap to check, invisible to read.
    """
    for name in sorted(os.listdir(DOCS)):
        if not name.endswith(".md"):
            continue
        block = []
        with open(os.path.join(DOCS, name)) as fh:
            for i, line in enumerate(fh, 1):
                line = line.rstrip("\n")
                if line.startswith("|"):
                    block.append((i, line.count("|")))
                else:
                    if block and len({c for _, c in block}) > 1:
                        raise AssertionError(
                            f"docs/{name}: ragged table ending at line "
                            f"{block[-1][0]} (column counts "
                            f"{sorted({c for _, c in block})})"
                        )
                    block = []
        if block and len({c for _, c in block}) > 1:
            raise AssertionError(f"docs/{name}: ragged table at end of file")


def test_the_withdrawn_linearity_claim_is_not_stated_as_fact():
    """Audit finding 4: a withdrawn claim was still published as confirmed.

    `item3_linearity.md` section 7 prescribed four edits; only the `SUMMARY.md`
    one was applied, so `docs/sampling.md` still asserted the point count
    "grows **linearly** in `d`" and both pages still quoted `N = 22` as the
    crossing point.

    That number was **censored from below**: the study it came from fitted
    nothing until `N = 2*d*nmax = 20`, so it could not have reported a
    crossing any earlier than the value it reported — and the two numbers the
    linearity rested on, 20 at `d=2` and 30 at `d=3`, *are* `2*d*nmax`.
    Re-measured from `N = 4` the medians are 12 / 14.5 / 21, which is
    **sublinear**.

    Both pages may still mention `N = 22`, but only as history.
    """
    history = ("used to", "withdrawn", "censored", "old ")
    for name in ("sampling.md", "limitations.md"):
        path = os.path.join(DOCS, name)
        if not os.path.isfile(path):
            continue
        with open(path) as fh:
            for i, line in enumerate(fh, 1):
                if "N = 22" in line or "grows **linearly**" in line:
                    assert any(w in line for w in history), (
                        f"docs/{name}:{i} states a withdrawn claim as fact: "
                        f"{line.strip()!r}"
                    )


def test_the_measured_sublinear_scaling_is_documented():
    """The replacement numbers, and the reason the old ones were wrong.

    Prose is checked with whitespace collapsed: a phrase that happens to wrap
    across two lines is still present, and a test that says otherwise tests
    the line width rather than the content.
    """
    import re as _re

    text = _re.sub(r"\s+", " ", _doc(os.path.join(DOCS, "sampling.md")))
    assert "sublinear" in text
    assert "14.5" in text and "21" in text and "12" in text
    assert "1.75x" in text or "1.75" in text
    assert "censored" in text
    # and the guideline is described as a rule of thumb, not a crossing point
    assert "rule of thumb" in text
    assert "n_min_factor" in text or "n_min" in text


def test_the_dry_run_guideline_is_not_what_the_engine_uses():
    """The banner prints `2*d*nmax`; `n_min` is something else entirely.

    Audit H-5: the engine contradicts its own banner inside the same run --
    it prints `2*d*nmax = 20` as the "hard minimum" and then reports
    `n_min (first fit) : 42`. The docs now say so; this pins the arithmetic.
    """
    from parametrizani2.driver import ActiveLoopSettings

    settings = ActiveLoopSettings()
    nmax, d = int(settings.nmax), 2
    guideline = 2 * d * nmax
    assert guideline == 20
    # the real floor is a multiple of the free parameter count, not of nmax
    assert settings.n_min_factor == 2.0
    assert settings.n_min is None
    text = _doc(os.path.join(DOCS, "sampling.md"))
    assert "42" in text
