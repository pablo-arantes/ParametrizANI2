"""The measured floor lottery: 50 row orders per molecule, all five grids.

Companion to `test_floor_is_not_a_floor.py`, which pins the *mechanism*; this
pins the *distribution*, from
`benchmarks/validation/floor_lottery.py --permutations 50`.

Re-measured 2026-12-08 on the corrected type-level `E_MM` sidecar (audit
A-P1, `reports/changes/ap1_sidecar.md`).  butane and butanol moved; the two
identity-sidecar grids and ccssco's distribution did not.

================ ========= ========= ======== ====== ========== ===========
molecule         published  perm med   spread     sd  pctile     ridged-pub
================ ========= ========= ======== ====== ========== ===========
acetanilide         0.7806    0.8368   0.4379 0.0963 12%            +0.0069
butane              0.0154    0.0154   0.0066 0.0010 40%             0.0000
butanol             0.2182    0.2157   0.0245 0.0054 76%            +0.0397
ccssco              1.5006    1.4989   0.0103 0.0028 90%            +0.1879
glycol              0.6545    0.6533   0.0152 0.0054 76%            +0.0371
================ ========= ========= ======== ====== ========== ===========

Before A-P1 the butane and butanol rows read `0.0092 0.0186 0.0163 0.0047 14%
+0.0078` and `0.2158 0.2251 0.0443 0.0072 14% +0.0519`.

Three results worth stating separately:

1. **On all five molecules some row order beats the published floor.** A
   number that a reordering gets *below* is not a floor in any sense.
   **Unchanged by A-P1** — still true on all five.
2. **The "favourable draw on three of five" result did NOT survive A-P1.**
   As filed, the published value was a 12th-14th percentile draw on butane,
   butanol and acetanilide (lower is better, so favourable) and a 76th-78th
   percentile draw on ccssco and glycol.  On the corrected surface only
   **acetanilide** is still a favourable draw (12%); butanol flips to
   **76%** and butane to **40%**, so the published floors flatter the method
   on **one** of the five rather than three.  The underlying point — the
   stored order is an arbitrary draw, not a chosen one — is untouched, and the
   direction of the bias was never the claim that mattered.
3. **acetanilide's lottery median is 0.8368**, which is exactly the draw-order
   value this project already published in item 7 finding 15 alongside the
   C-order 0.7806. The disclosure and the lottery agree: the project's own
   numbers already contained the finding.  **Unchanged** (identity sidecar.)

Finding 21 holds on **every molecule where a ridge engages**, which after A-P1
is four of the five: the shipped (ridged) configuration is above the
unregularised published floor by +0.0069 to +0.1879 kcal/mol, and ccssco's
+0.1879 reproduces the auditor's figure exactly.  On **butane the automatic
ridge no longer fires at all** (1e-7 -> 0), so the shipped and unregularised
configurations coincide and finding 21 is vacuous there rather than violated.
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


def test_the_published_floor_is_an_arbitrary_draw_not_a_favourable_one():
    """**The "favourable on three of five" result did not survive A-P1.**

    As filed, butane, butanol and acetanilide were all 12th-14th percentile
    (favourable) draws and ccssco and glycol 76th-78th.  On the corrected
    sidecar only acetanilide is still favourable; butanol moved to the 76th
    percentile and butane to the 40th.

    So what is pinned is what the measurement actually supports: the published
    value is scattered across the distribution with no systematic direction,
    which is the real content of finding 19b.  The per-molecule percentiles are
    pinned individually so that any further drift is visible rather than
    absorbed into a weaker claim.
    """
    data = _data()
    pct = {n: data[n]["permuted"]["published_percentile"] for n in ALL_FIVE}
    expected = {
        "acetanilide": 12.0,
        "butane": 40.0,
        "butanol": 76.0,
        "ccssco": 90.0,
        "glycol": 76.0,
    }
    for name, want in expected.items():
        assert pct[name] == pytest.approx(want, abs=4.0), (
            f"{name}: the published floor sits at the {pct[name]:.0f}th "
            f"percentile of its own row-order distribution, not the {want:.0f}th"
        )
    # the content that survives: it is a draw, not the minimum, and the
    # direction is not systematic -- both tails are occupied
    assert min(pct.values()) < 25.0
    assert max(pct.values()) > 60.0
    # and acetanilide, whose sidecar is an identity copy, is untouched by A-P1
    assert pct["acetanilide"] < 25.0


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
    """0.4379 on acetanilide against 0.0245 on butanol.

    The project disclosed the row-order effect but quoted its magnitude from
    butanol as 0.0152 and generalised. Two things are wrong with that: the
    drug-like case is ~18x wider than butanol, and 0.0152 is itself small for
    butanol -- a range over far fewer draws than the distribution needs.

    A-P1 narrowed butanol's spread from 0.0443 to **0.0245**, which makes this
    claim *stronger* (the ratio goes 9.9x -> 17.9x) while leaving acetanilide,
    an identity-sidecar grid, exactly where it was.
    """
    data = _data()
    butanol = data["butanol"]["permuted"]
    acet = data["acetanilide"]["permuted"]
    assert acet["spread"] == pytest.approx(0.4379, abs=0.03)
    assert butanol["spread"] == pytest.approx(0.0245, abs=0.01)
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


def test_finding_21_holds_wherever_a_ridge_engages():
    """The shipped configuration is above the published floor, always.

    +0.0069 to +0.1879 kcal/mol; ccssco's +0.1879 reproduces the auditor's
    figure exactly. Every "gap to the floor" in the reports is therefore a gap
    the shipped configuration cannot close at any N.

    **A-P1 made this vacuous on butane** rather than false: the automatic ridge
    no longer fires there (1e-7 -> 0), so the shipped and unregularised
    configurations are the same fit and the gap is exactly 0.  Butane is
    therefore asserted separately -- as an equality, which is a real
    constraint -- and the inequality is asserted on the four molecules where a
    ridge still engages.  If a ridge ever re-engages on butane this test fails
    and the A-P1 fragment's section 6 has to be re-measured.
    """
    data = _data()
    gaps = {}
    for name in ALL_FIVE:
        rec = data[name]
        if rec["ridge_used"] <= 0.0:
            assert name == "butane", (
                f"{name}: no ridge engages, which was only expected on butane"
            )
            assert rec["ridged"] == pytest.approx(rec["published"], abs=1e-12), (
                "with no ridge the shipped and unregularised fits must be the "
                "same number"
            )
            continue
        assert rec["ridged"] > rec["published"], name
        gaps[name] = rec["ridged_minus_published"]
    assert set(gaps) == {"acetanilide", "butanol", "ccssco", "glycol"}
    assert gaps["ccssco"] == pytest.approx(0.1879, abs=2e-3)
    assert min(gaps.values()) > 0.005
