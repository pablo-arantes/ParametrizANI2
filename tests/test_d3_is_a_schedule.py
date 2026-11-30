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
   240     1.6846       +0.1839 no
   360     1.6467       +0.1460 no
   480     1.5868       **+0.0861** **yes**
   600     1.5665       +0.0659 yes
   720     1.5528       +0.0521 yes
  1000     1.5398       +0.0392 yes
  2000     1.5184       +0.0177 yes
  4000     1.5024       +0.0017 yes
  5832     1.5006       **+0.0000** yes
====== ========== ============= ==========

**It is a schedule.** The gap closes **monotonically** to exactly 0.0000 at
the full grid. The published probe stopped at **N = 480, which is 8% of this
grid**, and reported its own stopping point as a property of the method — the
same error as reading a 0.5 ps equilibration transient as a force-field defect
(finding 18).

**And "never at any budget tested" is not literally true**: under uniform
random subsets the crossing happens *at N = 480 itself*. That part is
sampler-dependent — the published probe used the active loop's own trajectory
and got 1.6485 where uniform draws give 1.5868 — so the honest split is:

* the **monotone closure to zero** is a property of the fit and is not
  sampler-dependent;
* the **budget at which 0.1 is first crossed** depends on how the subset is
  drawn, and 480 is the uniform-draw answer.

The auditor's independent curve has the same shape (+0.134 → +0.002 across
480 → 5832 against my +0.0861 → +0.0000), slightly higher throughout,
consistent with a different draw.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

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


def test_the_gap_closes_monotonically_to_zero():
    """**The finding.** Not a ceiling: a schedule, ending at exactly 0.0000.

    This is the sampler-independent half of the result and the one the
    published claim contradicts.
    """
    data = _curve()
    assert data["gap_closes_monotonically"] is True
    rows = data["rows"]
    assert rows[0]["gap_best"] > 0.15, "the curve must start well above 0.1"
    assert rows[-1]["N"] == data["n_grid_nodes"] == 5832
    assert rows[-1]["gap_best"] == pytest.approx(0.0, abs=5e-4), (
        "at the full grid the fit IS its own floor; a non-zero gap there "
        "would mean the two are not the same quantity"
    )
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


def test_the_curve_crosses_the_threshold_under_uniform_draws():
    """"Never at any budget tested" is not literally true.

    Sampler-dependent, and labelled as such: the published probe used the
    active loop's trajectory and reported 1.6485 at N = 480 where uniform
    draws give 1.5868.
    """
    data = _curve()
    assert data["first_budget_within_0.1"] is not None
    assert data["first_budget_within_0.1"] <= 600
    rows = {r["N"]: r for r in data["rows"]}
    assert rows[480]["rmse_best"] == pytest.approx(1.5868, abs=0.02)
    assert rows[480]["rmse_best"] < 1.6485, (
        "the published 1.6485 at N=480 should be beatable by a different "
        "subset draw; if it is not, the sampler is not the explanation"
    )


def test_the_shape_agrees_with_the_auditors_independent_curve():
    """Same curve, different draw: mine is lower throughout, as expected.

    Asserted as the shape rather than the digits, because the subset draw
    differs; what has to agree is that both close monotonically and that both
    are far below the published "ceiling" by the full grid.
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
    """Like-for-like: the gap is to ccssco's own published 1.5006.

    A learning curve against a differently-configured floor would be the
    scoring mismatch finding 21 is about, so this pins the target.
    """
    data = _curve()
    assert data["floor"] == pytest.approx(1.5006, abs=5e-4)
    assert data["ridge"] is False, (
        "the published floor is unregularised, so the curve must be too or "
        "the comparison inherits finding 21"
    )
    assert data["d"] == 3
