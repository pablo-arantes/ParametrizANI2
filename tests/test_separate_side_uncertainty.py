"""Audit E F4: the separate side had no error bar, and its error bar is the big one.

Every joint-vs-separate win rate in the project compares **20 joint draws
against one separate realization**. The joint side therefore carries an
uncertainty and the separate side does not — and the published gaps are read
against "a draw SD of 0.047 and a resampling jitter of 0.028", with a
bootstrap SE of 0.0088 for the joint median.

The committed relaxed scans record every ETKDG start, so the single-start
separate protocol can be rebuilt from **each** start and its spread measured
with no new chemistry (`benchmarks/validation/separate_side_spread.py`):

========= ======== ============================= ======= =======
molecule  mode     per-start RMSE (starts 0-3)    spread      sd
========= ======== ============================= ======= =======
butanol   nominal  0.592 / 0.452 / 0.745 / 0.592  0.2921  0.1193
butanol   shared   0.744 / 0.567 / 0.855 / 0.722  0.2881  0.1187
ccssco    nominal  **3.906** / 2.153 / 2.161 / 2.210  1.7532  0.8662
ccssco    shared   **4.797** / 2.210 / 2.223 / 2.233  2.5866  1.2875
========= ======== ============================= ======= =======

**2.5x to 27x the uncertainty that was quoted.** Read against it, the two
contested ccssco cells sit at **0.05 and 0.17 sd** — which is what makes
§16.4's "unresolved" a measurement rather than an assertion. The butanol
cells survive at 1.08 and 5.35 sd, so the verdict is not uniform.

**And a fixable problem the measurement exposed:** the harness's
`singlestart` variant selects by `rule="first"` — start 0 — and on ccssco
start 0 is the **worst of the four** by ~1.7 kcal/mol. Every published ccssco
`singlestart` comparison is therefore against the worst of four equally
legitimate starts, which flatters the joint side.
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

DATA = os.path.join(REPO, "reports", "data")
SPREAD = os.path.join(DATA, "separate_side_spread.json")

#: what the published comparison quoted as its uncertainty
QUOTED_DRAW_SD = 0.047
QUOTED_JITTER = 0.028
QUOTED_BOOTSTRAP_SE = 0.0088


def _spread():
    if not os.path.isfile(SPREAD):
        pytest.skip(
            "reports/data/separate_side_spread.json has not been measured; "
            "run benchmarks/validation/separate_side_spread.py"
        )
    with open(SPREAD) as fh:
        return json.load(fh)["molecules"]


def _gap(molecule, mode, protocol):
    path = os.path.join(DATA, f"item4r_fair_{molecule}.json")
    if not os.path.isfile(path):
        pytest.skip(f"item4r_fair_{molecule}.json has not been measured")
    with open(path) as fh:
        payload = json.load(fh)
    cell = payload["design_modes"][mode]["head_to_head"][protocol]
    return cell["equal_reference_calls"]["heldout"]["gap"]


def test_the_separate_side_has_four_equally_legitimate_realizations():
    """The error bar exists and is computable from committed data."""
    data = _spread()
    for molecule in ("butanol", "ccssco"):
        assert data[molecule]["n_starts_in_scans"] == 4, molecule
        for mode in ("nominal", "shared"):
            m = data[molecule]["design_modes"][mode]
            assert len(m["per_start_rmse"]) == 4
            assert m["sd"] > 0.0
            assert m["spread"] >= m["sd"]


def test_the_separate_sides_uncertainty_dominates_the_quoted_one():
    """2.5x on butanol, 18-27x on ccssco, against the quoted 0.047."""
    data = _spread()
    ratios = {}
    for molecule in ("butanol", "ccssco"):
        for mode in ("nominal", "shared"):
            sd = data[molecule]["design_modes"][mode]["sd"]
            ratios[(molecule, mode)] = sd / QUOTED_DRAW_SD
    assert ratios[("butanol", "nominal")] == pytest.approx(2.5, abs=0.4)
    assert ratios[("butanol", "shared")] == pytest.approx(2.5, abs=0.4)
    assert ratios[("ccssco", "nominal")] > 15.0
    assert ratios[("ccssco", "shared")] > 25.0
    # and it dwarfs the bootstrap SE of the joint median, which is what the
    # comparison was actually resolved against
    for sd_ratio in ratios.values():
        assert sd_ratio > 2.0
    worst = max(ratios.values())
    assert worst * QUOTED_DRAW_SD / QUOTED_BOOTSTRAP_SE > 100.0


def test_the_contested_ccssco_cells_are_inside_the_separate_sides_noise():
    """**What makes §16.4's "unresolved" a measurement.**

    0.05 and 0.17 of the separate side's own sd. No sign claim survives that,
    whichever way a particular set of scans happens to fall.
    """
    data = _spread()
    for mode, expected in (("nominal", 0.17), ("shared", 0.05)):
        sd = data["ccssco"]["design_modes"][mode]["sd"]
        gap = _gap("ccssco", mode, "relaxed_multistart_4")
        assert abs(gap) / sd == pytest.approx(expected, abs=0.08), mode
        assert abs(gap) / sd < 0.5, (
            f"ccssco/{mode}: the gap is {abs(gap)/sd:.2f} separate-side sd; "
            "anything under ~0.5 cannot support a sign claim"
        )


def test_the_butanol_cells_survive_the_same_test():
    """The verdict is not uniform, which is the point of measuring it.

    butanol's joint advantage is 1.08 sd (`nominal`) and 5.35 sd (`shared`),
    so it is real; ccssco's is not resolved. A blanket "joint wins" and a
    blanket "unresolved" would both be wrong.
    """
    data = _spread()
    for mode, expected in (("nominal", 1.08), ("shared", 5.35)):
        sd = data["butanol"]["design_modes"][mode]["sd"]
        gap = _gap("butanol", mode, "relaxed_multistart_4")
        assert abs(gap) / sd == pytest.approx(expected, abs=0.4), mode
    assert abs(_gap("butanol", "shared", "relaxed_multistart_4")) > 0.5


def test_the_singlestart_variant_uses_the_worst_ccssco_start():
    """`rule="first"` is start 0, and on ccssco start 0 is rank 4 of 4.

    So every published ccssco `singlestart` comparison is against the worst of
    four equally legitimate starts, by ~1.7 kcal/mol. That is an arbitrary
    choice presented as a protocol; the median or the best would both be
    defensible and either would change the cell.
    """
    data = _spread()
    for mode in ("nominal", "shared"):
        vals = data["ccssco"]["design_modes"][mode]["per_start_rmse"]
        assert vals[0] == max(vals), (
            f"ccssco/{mode}: start 0 should be the worst of the four; if it "
            "is no longer, the singlestart cells need re-reading"
        )
        others = sorted(vals[1:])
        assert vals[0] - others[-1] > 1.0, (
            "start 0 is worse than every other start by more than 1 kcal/mol"
        )
    # and it really is the number the published singlestart cell reports
    path = os.path.join(DATA, "item4r_fair_ccssco.json")
    with open(path) as fh:
        payload = json.load(fh)
    reported = payload["design_modes"]["nominal"]["head_to_head"][
        "relaxed_singlestart"
    ]["equal_reference_calls"]["heldout"]["separate_rmse"]
    assert reported == pytest.approx(
        data["ccssco"]["design_modes"]["nominal"]["per_start_rmse"][0],
        abs=0.01,
    )


def test_butanols_start_zero_is_also_not_the_best():
    """Rank 3 of 4 -- less extreme, but still an arbitrary pick.

    Worth pinning so the ccssco result does not look like a one-molecule
    accident: `rule="first"` is not a neutral choice on either molecule.
    """
    data = _spread()
    vals = data["butanol"]["design_modes"]["nominal"]["per_start_rmse"]
    assert vals[0] != min(vals), "start 0 is not the best start on butanol"
    assert sorted(vals).index(vals[0]) >= 2
