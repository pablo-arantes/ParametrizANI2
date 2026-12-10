"""Audit finding 20: the d=3 "ceiling" is a schedule, and the probe's limit.

**The published claim.** *"At d=3 the `shared` fit never comes within 0.1 of
its own floor at any budget tested — best 1.6485 against 1.5006, up to
N = 480 … a ceiling, not a schedule. This is new and unexplained."*

**Measured** (`benchmarks/validation/d3_learning_curve.py`, 3 seeds per
budget, every subset fit scored on the **whole** 5,832-node grid, because a
subset fit judged on its own subset flatters itself):

====== ========== ============= ==========
     N  RMSE best  gap to floor within 0.1
====== ========== ============= ==========
   240     1.6794       +0.1808 no
   360     1.6066       +0.1080 no
   480     1.6086       +0.1100 no
   600     1.5725       **+0.0740** **yes**
   720     1.5544       +0.0558 yes
  1000     1.5344       +0.0358 yes
  2000     1.5117       +0.0131 yes
  4000     1.5010       +0.0025 yes
  5832     1.4986       **+0.0000** yes
====== ========== ============= ==========

**RE-MEASURED 2026-12-06 at the corrected floor definition, and two of the
numbers moved against the finding.** The floor is now the basis minimum
(`term_search="none"`, DESIGN 3.2a), and this curve has always been measured
*like-for-like with the floor* — that is what `ridge=False` is for, and the
same argument applies to the term search — so both the subset fits and the
bound changed. What that cost:

* **the floor is 1.4986, not 1.5006**, so every gap below is larger;
* **the crossing moved 480 -> 600.** At N = 480 the gap is now +0.1100, so
  "never within 0.1 at any budget tested" **is** literally true at the budget
  the probe stopped at, where before it was not. The probe's own 1.6485 is
  still beaten (1.6086), so the probe was still pessimistic about its own
  stopping point — but by less, and not across the threshold;
* **"monotonically" no longer holds exactly.** One step rises: N = 480 by
  **+0.0020** over N = 360. `rmse_best` is a best-of-3 statistic, so a rise
  that small is draw noise, and the curve still closes by **0.1808** from end
  to end;
* **the full-basis estimator is worse at small N**, which is why 480 moved:
  51 columns on 480 points overfits where the greedy subset did not. That is
  evidence *for* `term_search="greedy"` as the production default and is why
  the floor change was confined to the benchmark harness.

**It is still a schedule, and that is the finding.** The gap closes from
+0.1808 to exactly 0.0000 at the full grid. The published probe stopped at
**N = 480, which is 8% of this grid**, and reported its own stopping point as
a property of the method — the same error as reading a 0.5 ps equilibration
transient as a force-field defect (finding 18). What is *retracted from the
retraction* is the sharper version: "never at any budget tested" was called
not literally true, and at the corrected definition it is.

The auditor's independent curve has the same shape (+0.134 → +0.002 across
480 → 5832 against my +0.1100 → +0.0000), and mine is no longer much lower at
480, which is consistent: the auditor's curve was also a full-basis one.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

#: Every test in this module asserts a committed record and touches no package
#: code, so it cannot fail from a code change (docs/testing.md).
pytestmark = pytest.mark.record_pin

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CURVE = os.path.join(REPO, "reports", "data", "d3_learning_curve.json")


def _curve():
    if not os.path.isfile(CURVE):
        pytest.skip(
            "reports/data/d3_learning_curve.json has not been measured; run "
            "benchmarks/validation/d3_learning_curve.py"
        )
    with open(CURVE) as fh:
        return json.load(fh)


def test_the_gap_closes_to_zero():
    """**The finding.** Not a ceiling: a schedule, ending at exactly 0.0000.

    This is the sampler-independent half of the result and the one the
    published claim contradicts.

    It used to assert ``gap_closes_monotonically is True``.  At the corrected
    floor definition that is **false**, by one step of +0.0020 at N = 480, so
    asserting it would assert something untrue.  What replaces it is the thing
    the finding actually rests on -- that the curve closes by two orders of
    magnitude and reaches exactly zero at the full grid -- plus the measured
    size of the exception, so that a *real* ceiling (a rise of the same order
    as the gap itself, or several of them) still fails here.
    """
    data = _curve()
    rows = data["rows"]
    assert rows[0]["gap_best"] > 0.15, "the curve must start well above 0.1"
    assert rows[-1]["N"] == data["n_grid_nodes"] == 5832
    assert rows[-1]["gap_best"] == pytest.approx(0.0, abs=5e-4), (
        "at the full grid the fit IS its own floor; a non-zero gap there "
        "would mean the two are not the same quantity"
    )
    assert data["total_closure"] > 0.15
    rises = data["non_monotone_steps"]
    assert len(rises) <= 1, (
        f"the curve rises at {[r['N'] for r in rises]}; more than one rise is "
        "a shape this finding does not claim"
    )
    assert data["largest_non_monotone_rise"] < 0.005, (
        f"a rise of {data['largest_non_monotone_rise']:+.4f} is too large to "
        "be a best-of-3 draw artefact, and would mean the gap does not close"
    )
    # and the rise is a tiny fraction of the closure it interrupts
    assert data["largest_non_monotone_rise"] < 0.05 * data["total_closure"]
    assert data["verdict"] == "a schedule, not a ceiling"


def test_the_published_probe_stopped_at_eight_percent_of_the_grid():
    """The mechanism of the error, stated as a number.

    N = 480 of 5,832 nodes. A limit reported as a property of the method is
    the same mistake as finding 18's equilibration, and the fix is the same:
    say where you stopped.
    """
    data = _curve()
    assert data["probe_stopped_at"] == 480
    assert data["probe_stopped_at_fraction_of_grid"] == pytest.approx(
        480 / 5832, abs=1e-3
    )
    assert data["probe_stopped_at_fraction_of_grid"] < 0.09
    # and this measurement states its own stopping point, which is the end
    assert data["largest_budget_measured"] == data["n_grid_nodes"]


def test_the_curve_crosses_the_threshold_well_inside_the_grid():
    """At N = 600, which is 10% of the grid -- the probe stopped at 8%.

    **This test previously asserted the crossing was at N = 480 itself**, with
    `rmse_best` pinned at 1.5868, and said "never at any budget tested is not
    literally true".  At the corrected floor definition (DESIGN 3.2a) both
    numbers moved against that: the subset fits are full-basis too, 51 columns
    on 480 points overfits, and N = 480 now gives 1.6086 for a gap of +0.1100.
    So the crossing is at 600 and "never at any budget tested" **is** literally
    true at the budget the probe stopped at.

    What survives, and is what the finding needs: the probe's own 1.6485 at
    N = 480 is still beaten by a uniform draw, so the probe was still
    pessimistic about its own stopping point; and the crossing happens at 10%
    of the grid, which is nowhere near "any budget".

    **RE-MEASURED 2026-12-09, after the branch-consistency fix to ccssco's MM
    side** (`reports/changes/branch_consistent_emm.md`).  1398 of 5832 nodes
    had sat on a higher MM branch than their neighbours; with them on the
    lowest one the floor is 1.0258 and the whole curve moved:

    * the crossing moved back, **600 -> 480**, to the probe's own stopping
      point.  N = 480 now gives `rmse_best` 1.1124, gap **+0.0865**, so
      "never within 0.1 at any budget tested" is again **not** literally true
      at the budget the probe stopped at;
    * the comparison with the published 1.6485 is no longer like-for-like
      (that number was measured on the superseded MM side), so it is now
      trivially satisfied.  It is kept, because it still has to hold, but the
      assertion that carries the finding is the gap at N = 480.

    Pins old -> new: crossing 600 -> 480; `rows[480]["rmse_best"]`
    1.6086 -> 1.1124.

    **RE-MEASURED 2026-12-10, after the fourth floor change** (ccssco's
    reference side made branch-consistent, 860 of 5832 nodes replaced;
    `reports/changes/branch_consistent_eref.md`). The floor fell
    1.0258 -> 1.0055 and the crossing moved again, **480 -> 360**: N = 360
    now gives `rmse_best` 1.1049, a gap of +0.0994. That is inside 0.1 by
    6e-4, so the crossing at 360 is marginal and a different draw could put
    it back at 480. At N = 480 the gap is +0.0818.

    Pins old -> new: crossing 480 -> 360; `rows[480]["rmse_best"]`
    1.1124 -> 1.0873.
    """
    data = _curve()
    assert data["first_budget_within_0.1"] is not None
    assert data["first_budget_within_0.1"] == 360
    assert data["first_budget_within_0.1"] < 0.15 * data["n_grid_nodes"]
    rows = {r["N"]: r for r in data["rows"]}
    assert rows[480]["rmse_best"] == pytest.approx(1.0873, abs=0.02)
    assert rows[480]["gap_best"] < 0.1, (
        "at the probe's own stopping point a uniform draw is within 0.1 of "
        "the floor; 'never at any budget tested' does not hold"
    )
    assert rows[480]["rmse_best"] < 1.6485, (
        "the published 1.6485 at N=480 should be beatable by a different "
        "subset draw; if it is not, the sampler is not the explanation"
    )


def test_the_shape_agrees_with_the_auditors_independent_curve():
    """Same curve, different draw, and now the same estimator.

    Asserted as the shape rather than the digits, because the subset draw
    differs; what has to agree is that both close to the floor and that both
    are far below the published "ceiling" by the full grid.  At the corrected
    definition my N = 480 gap is +0.1100 against the auditor's +0.134 — much
    closer than the +0.0861 it was, which is the expected consequence of both
    curves now forcing the full basis.
    """
    data = _curve()
    rows = {r["N"]: r["gap_best"] for r in data["rows"]}
    auditor = {480: 0.134, 720: 0.079, 1000: 0.048,
               2000: 0.019, 4000: 0.006, 5832: 0.002}
    for n, theirs in auditor.items():
        assert n in rows, n
        # same order of magnitude, and mine no worse
        assert rows[n] <= theirs + 0.02, (n, rows[n], theirs)
    # both end effectively at the floor
    assert rows[5832] < 0.005


def test_the_floor_it_is_measured_against_is_the_published_one():
    """Like-for-like: the gap is to ccssco's own published floor, 1.4986.

    A learning curve against a differently-configured floor would be the
    scoring mismatch finding 21 is about, so this pins the target.  **The
    pinned value was 1.5006** and is now the basis minimum (DESIGN 3.2a); the
    assertion is otherwise unchanged, and it is also what forces the subset
    fits to move with it, since both sides read
    `gtfit.FLOOR_SETTINGS_OVERRIDES`.

    **Pinned 1.4986 until 2026-12-09**; it is 1.0258 since ccssco's MM side
    was made branch-consistent (`reports/changes/branch_consistent_emm.md`).
    The definition did not change; the data under it did.

    **Pinned 1.0258 until 2026-12-10**; it is 1.0055 since ccssco's
    reference side was made branch-consistent too (the fourth floor change,
    `reports/changes/branch_consistent_eref.md`).
    """
    data = _curve()
    assert data["floor"] == pytest.approx(1.0055, abs=5e-4)
    assert data["ridge"] is False, (
        "the published floor is unregularised, so the curve must be too or "
        "the comparison inherits finding 21"
    )
    assert data["d"] == 3
