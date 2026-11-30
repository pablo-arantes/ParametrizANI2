"""The measured floor lottery: 50 row orders per molecule, all five grids.

Companion to `test_floor_is_not_a_floor.py`, which pins the *mechanism*; this
pins the *distribution*, from
`benchmarks/validation/floor_lottery.py --permutations 50`.

================ ========= ========= ======== ====== ========== ===========
molecule         published  perm med   spread     sd  pctile     ridged-pub
================ ========= ========= ======== ====== ========== ===========
acetanilide         0.7806    0.8368   0.4379 0.0963 12%            +0.0069
butane              0.0092    0.0186   0.0163 0.0047 14%            +0.0078
butanol             0.2158    0.2251   0.0443 0.0072 14%            +0.0519
ccssco              1.5006    1.4989   0.0103 0.0028 78%            +0.1879
glycol              0.6545    0.6533   0.0152 0.0054 76%            +0.0371
================ ========= ========= ======== ====== ========== ===========

Three results worth stating separately:

1. **On all five molecules some row order beats the published floor.** A
   number that a reordering gets *below* is not a floor in any sense.
2. **The published value is a 12th-14th percentile draw on butane, butanol
   and acetanilide** (lower is better, so a *favourable* one) and a
   76th-78th percentile draw on ccssco and glycol. The stored order was not
   chosen, so this is not cherry-picking — but it means the published floors
   flatter the method on three of the five and understate it on two.
3. **acetanilide's lottery median is 0.8368**, which is exactly the draw-order
   value this project already published in item 7 finding 15 alongside the
   C-order 0.7806. The disclosure and the lottery agree: the project's own
   numbers already contained the finding.

Finding 21 also holds on every molecule: the shipped (ridged) configuration is
above the unregularised published floor by +0.0069 to +0.1879 kcal/mol, and
ccssco's +0.1879 reproduces the auditor's figure exactly.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

LOTTERY = os.path.join(REPO, "reports", "data", "floor_lottery.json")
ALL_FIVE = ("acetanilide", "butane", "butanol", "ccssco", "glycol")


def _data():
    if not os.path.isfile(LOTTERY):
        pytest.skip(
            "reports/data/floor_lottery.json has not been measured; run "
            "benchmarks/validation/floor_lottery.py --molecule all"
        )
    with open(LOTTERY) as fh:
        payload = json.load(fh)
    if int(payload.get("permutations", 0)) < 50:
        pytest.skip("the recorded sweep used fewer than 50 permutations")
    return payload["molecules"]


def test_all_five_grids_were_measured():
    data = _data()
    for name in ALL_FIVE:
        assert name in data and not data[name].get("skipped"), name
        assert data[name]["permuted"]["n"] == 50, name


def test_every_grid_has_a_row_order_that_beats_its_published_floor():
    """**The sharpest form of finding 19.** On all five molecules.

    A floor that some row order gets below is not a floor.
    """
    data = _data()
    for name in ALL_FIVE:
        rec = data[name]
        assert rec["permuted"]["min"] < rec["published"], (
            f"{name}: no row order beat the published "
            f"{rec['published']:.4f}; if that is now true for every "
            "molecule, finding 19 has changed shape"
        )


def test_the_published_floors_are_favourable_draws_on_three_molecules():
    """And unfavourable on the other two, so the bias is not systematic."""
    data = _data()
    pct = {n: data[n]["permuted"]["published_percentile"] for n in ALL_FIVE}
    for name in ("butane", "butanol", "acetanilide"):
        assert pct[name] < 25.0, (
            f"{name}: the published floor sits at the {pct[name]:.0f}th "
            "percentile of its own row-order distribution"
        )
    for name in ("ccssco", "glycol"):
        assert pct[name] > 60.0, name


def test_the_acetanilide_draw_order_value_is_the_lotterys_median():
    """This project's own disclosure and the lottery agree.

    Item 7 finding 15 reported the same 144 points giving 0.8368 in draw order
    and 0.7806 in C order. The 50-permutation median is 0.8368, so the
    draw-order number was a typical draw and the published one a favourable
    draw -- the finding was already latent in the project's own numbers.
    """
    rec = _data()["acetanilide"]
    assert rec["permuted"]["median"] == pytest.approx(0.8368, abs=0.02)
    assert rec["published"] == pytest.approx(0.7806, abs=5e-4)


def test_the_spread_is_an_order_of_magnitude_larger_on_the_drug_like_molecule():
    """0.4379 on acetanilide against 0.0443 on butanol.

    The project disclosed the row-order effect but quoted its magnitude from
    butanol as 0.0152 and generalised. Two things are wrong with that: the
    drug-like case is ~10x wider than butanol, and 0.0152 is itself small for
    butanol -- a range over far fewer draws than the distribution needs.
    """
    data = _data()
    butanol = data["butanol"]["permuted"]
    acet = data["acetanilide"]["permuted"]
    assert acet["spread"] == pytest.approx(0.4379, abs=0.03)
    assert butanol["spread"] == pytest.approx(0.0443, abs=0.01)
    assert butanol["spread"] > 0.0152
    assert acet["spread"] / butanol["spread"] > 5.0
    # and the sd, which is the number a difference should be read against
    assert acet["sd"] > 0.05


def test_a_published_difference_smaller_than_the_spread_is_not_resolved():
    """What the lottery costs, stated as the test a claim has to pass.

    The "floor" gaps this project publishes on acetanilide are a few tenths of
    a kcal/mol; the row-order sd alone is 0.096 and the full spread 0.438. So
    any acetanilide difference below ~0.1 is inside its own instrument's
    noise, including the +0.1215 gap to the real basis minimum.
    """
    rec = _data()["acetanilide"]
    sd = rec["permuted"]["sd"]
    assert sd > 0.05
    # the greedy-vs-full-basis gap is the same order as the lottery sd
    assert rec["published_above_full_basis"] == pytest.approx(0.1215, abs=5e-3)
    assert rec["published_above_full_basis"] < 2.0 * rec["permuted"]["spread"]


def test_finding_21_holds_on_every_molecule():
    """The shipped configuration is above the published floor, always.

    +0.0069 to +0.1879 kcal/mol; ccssco's +0.1879 reproduces the auditor's
    figure exactly. Every "gap to the floor" in the reports is therefore a gap
    the shipped configuration cannot close at any N.
    """
    data = _data()
    gaps = {}
    for name in ALL_FIVE:
        rec = data[name]
        assert rec["ridge_used"] > 0.0, f"{name}: no ridge engaged"
        assert rec["ridged"] > rec["published"], name
        gaps[name] = rec["ridged_minus_published"]
    assert gaps["ccssco"] == pytest.approx(0.1879, abs=2e-3)
    assert min(gaps.values()) > 0.005
