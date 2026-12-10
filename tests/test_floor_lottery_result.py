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

**Re-measured again 2026-12-09, after the branch-consistency fix**
(`reports/changes/branch_consistent_emm.md`): every grid's `E_MM` is now the
lowest restrained minimum at its node, which replaced 254 butanol, 1398 ccssco
and 2 acetanilide nodes.  The table above is kept as the record of 2026-12-08;
it is in `reports/data/floor_lottery_pre_branch_fix.json`, and the tests
marked *pre-fix* check it there.  Now:

================ ========= ========= ======== ====== ========== ===========
molecule         published  perm med   spread     sd  pctile     ridged-pub
================ ========= ========= ======== ====== ========== ===========
acetanilide         0.8498    0.8873   0.4802 0.1204 16%            +0.0027
butane              0.0154    0.0154   0.0066 0.0010 48%             0.0000
butanol             0.2087    0.2088   0.0319 0.0080 36%            +0.0181
ccssco              1.0295    1.0298   0.0001 0.0000 0%             +0.0369
glycol              0.6545    0.6533   0.0152 0.0054 76%            +0.0371
================ ========= ========= ======== ====== ========== ===========

What that does to the three results below, plainly:

* result 1 **no longer holds on ccssco.**  Its lottery has collapsed: 50 row
  orders span 5.4e-5 (was 0.0103) and the stored order is below all of them,
  by 2.1e-4.  Some row order beats the published floor on **four** of five.
* result 2 moves again: butanol 76% -> 36%, ccssco 90% -> 0%,
  acetanilide 12% -> 16%.  Butane 40% -> 48% is **not** a measurement: only
  the sidecar's platform switch moved it (by 2e-7), and 8 of its 50
  permutations tie with the stored order to 1e-9, so its percentile is
  decided by round-off anywhere between 36% and 52%.
* result 3 cannot be re-checked.  The 0.8368 it rests on was a *draw-order*
  fit, and the draw-order store (`work/item7`) is not in this tree, so there
  is no draw-order value on the corrected grid to compare with the new median
  of 0.8873.  It is checked on the pre-fix record, where it was made.

**Re-measured 2026-12-10, twice over.** The CV folds are now keyed on the
points (`reports/changes/row_order_invariance.md`), so the shipped record,
`floor_lottery.json`, has spread 0 on every grid: the lottery is gone from
the code. And the reference side of every grid was made branch-consistent
(the fourth floor change, `reports/changes/branch_consistent_eref.md`). The
2026-12-09 table above is kept, byte-identical, as
`floor_lottery_pre_eref_fix.json`, and its pins are checked there. The
lottery itself is still measured, on purpose, under the positional folds on
the current grids (`floor_lottery_positional_folds.json`):

================ ========= ========= ======== ====== ========== ===========
molecule         published  perm med   spread     sd  pctile     ridged-pub
================ ========= ========= ======== ====== ========== ===========
acetanilide         0.3174    0.3345   0.4577 0.1004 16%            +0.1458
butane              0.0154    0.0154   0.0066 0.0010 48%             0.0000
butanol             0.2081    0.2081   0.0353 0.0078 42%            +0.0181
ccssco              1.0076    1.0076   0.0005 0.0003 28%            +0.0363
glycol              0.6545    0.6533   0.0152 0.0054 76%            +0.0371
================ ========= ========= ======== ====== ========== ===========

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

#: Every test in this module asserts a committed record and touches no package
#: code, so it cannot fail from a code change (docs/testing.md).
pytestmark = pytest.mark.record_pin

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

LOTTERY = os.path.join(REPO, "reports", "data", "floor_lottery.json")
ALL_FIVE = ("acetanilide", "butane", "butanol", "ccssco", "glycol")


#: The 2026-12-08 measurement, before the branch-consistency fix moved the
#: MM side of butanol, ccssco and acetanilide.  Kept so the results it
#: supported stay checkable on the data they were stated on.
LOTTERY_PRE_FIX = os.path.join(
    REPO, "reports", "data", "floor_lottery_pre_branch_fix.json"
)

#: The 2026-12-09 measurement (``floor_lottery.json`` until 2026-12-10,
#: byte-identical): after the branch-consistency fix, before the fourth floor
#: change moved the reference side, under the positional CV folds.
LOTTERY_PRE_EREF = os.path.join(
    REPO, "reports", "data", "floor_lottery_pre_eref_fix.json"
)

#: The lottery on the current grids, under the positional CV folds the
#: package used until 2026-12-10, run on purpose to measure it.
LOTTERY_POSITIONAL = os.path.join(
    REPO, "reports", "data", "floor_lottery_positional_folds.json"
)

_STATES = {"pre_eref_fix": LOTTERY_PRE_EREF, "positional": LOTTERY_POSITIONAL}


def _data(pre_fix=False, state=None):
    """The ``molecules`` block of one lottery record.

    ``pre_fix=True`` is 2026-12-08; ``state="pre_eref_fix"`` is 2026-12-09;
    ``state="positional"`` is the current grids under the positional folds;
    the default is the shipped record (current grids, keyed folds), whose
    spread is 0.
    """
    path = LOTTERY_PRE_FIX if pre_fix else _STATES.get(state, LOTTERY)
    if not os.path.isfile(path):
        pytest.skip(
            f"{os.path.relpath(path, REPO)} has not been measured; run "
            "benchmarks/validation/floor_lottery.py --molecule all"
        )
    with open(path) as fh:
        payload = json.load(fh)
    if int(payload.get("permutations", 0)) < 50:
        pytest.skip("the recorded sweep used fewer than 50 permutations")
    return payload["molecules"]


def test_all_five_grids_were_measured():
    for state in (None, "positional", "pre_eref_fix"):
        data = _data(state=state)
        for name in ALL_FIVE:
            assert name in data and not data[name].get("skipped"), (name, state)
            assert data[name]["permuted"]["n"] == 50, (name, state)
    for name in ALL_FIVE:
        assert _data()[name]["fold_scheme"] == "keyed", name
        assert _data(state="positional")[name]["fold_scheme"] == "positional", name


def test_the_shipped_folds_have_no_lottery():
    """**Finding 19b is fixed in the shipped code** (2026-12-10).

    The CV folds are keyed on the points (``fitting._fold_order``,
    ``reports/changes/row_order_invariance.md``).  50 row orders of every
    grid give the stored order's value to round-off, so no row order beats
    the greedy value and its percentile is 100 (every order ties).  The
    lottery is still measured, on purpose, under the positional folds: the
    tests below read that record.
    """
    data = _data()
    for name in ALL_FIVE:
        rec = data[name]
        assert rec["permuted"]["spread"] < 1e-9, name
        assert abs(rec["permuted"]["min"] - rec["published"]) < 1e-9, name
        assert rec["permuted"]["published_percentile"] == 100.0, name


def test_every_grid_has_a_row_order_that_beats_its_published_floor():
    """**The sharpest form of finding 19.** On all five molecules -- as filed.

    A floor that some row order gets below is not a floor.

    **Since 2026-12-09 it holds on four of five.**  On the branch-consistent
    ccssco surface the lottery has collapsed: the 50 row orders span 5.4e-5
    (was 0.0103) and the stored order gives 1.029505, below every one of them
    (lowest 1.029711).  So on ccssco the published greedy value *is* the
    best row order found.  The pre-fix record still shows all five, and is
    checked here so the filed finding stays verifiable.

    **On the current grids, under the positional folds** (2026-12-10), four
    of five again, and ccssco is a tie: 14 of its 50 orders give the stored
    order's value, and the lowest is below it by 1.3e-15, which is round-off.
    Its spread widened 5.4e-5 -> 5.2e-4.  The 2026-12-09 statement is
    checked on the record it was made on.
    """
    pre = _data(pre_fix=True)
    for name in ALL_FIVE:
        rec = pre[name]
        assert rec["permuted"]["min"] < rec["published"], (name, "pre-fix")

    now = _data(state="positional")
    for name in ALL_FIVE:
        rec = now[name]
        if name == "ccssco":
            assert abs(rec["permuted"]["min"] - rec["published"]) < 1e-12, (
                "ccssco: under the positional folds the best order ties with "
                "the stored one to round-off"
            )
            assert rec["permuted"]["spread"] == pytest.approx(5.2e-4, abs=1e-4)
            continue
        assert rec["permuted"]["min"] < rec["published"] - 1e-9, (name, "now")

    data = _data(state="pre_eref_fix")
    for name in ALL_FIVE:
        rec = data[name]
        if name == "ccssco":
            assert rec["permuted"]["min"] > rec["published"], (
                "ccssco: a row order now beats the published floor again; "
                "finding 19's sharpest form may hold on all five once more"
            )
            assert rec["permuted"]["spread"] < 1e-4
            continue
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

    **Re-pinned 2026-12-09** (branch-consistency fix): acetanilide 12 -> 16,
    butanol 76 -> 36, ccssco 90 -> 0, glycol 76 unchanged.  Butane 40 -> 48 is
    round-off, not a measurement: the fix did not touch butane, the sidecar's
    platform switch moved its values by 2e-7, and 8 of the 50 permutations
    tie with the stored order to 1e-9, so its percentile can land anywhere in
    36-52.  The 2026-12-08 percentiles are still checked on the pre-fix
    record.

    **Re-pinned 2026-12-10** on the current grids, under the positional
    folds (the lottery's own scheme; the shipped folds have none): the
    2026-12-09 percentiles above are checked on the record they were
    measured on, and now acetanilide 16 (unchanged), butane 48 (unchanged
    grid), butanol 36 -> 42, ccssco 0 -> 28 (a tie: 14 orders give the
    stored value to round-off), glycol 76 (unchanged grid).
    """
    pre = _data(pre_fix=True)
    pre_expected = {
        "acetanilide": 12.0,
        "butane": 40.0,
        "butanol": 76.0,
        "ccssco": 90.0,
        "glycol": 76.0,
    }
    for name, want in pre_expected.items():
        got = pre[name]["permuted"]["published_percentile"]
        assert got == pytest.approx(want, abs=4.0), (name, "pre-fix")

    for state, expected in (
        ("pre_eref_fix", {"acetanilide": 16.0, "butane": 48.0, "butanol": 36.0,
                          "ccssco": 0.0, "glycol": 76.0}),
        ("positional", {"acetanilide": 16.0, "butane": 48.0, "butanol": 42.0,
                        "ccssco": 28.0, "glycol": 76.0}),
    ):
        data = _data(state=state)
        pct = {n: data[n]["permuted"]["published_percentile"] for n in ALL_FIVE}
        for name, want in expected.items():
            assert pct[name] == pytest.approx(want, abs=4.0), (
                f"{name} ({state}): the published floor sits at the "
                f"{pct[name]:.0f}th percentile of its own row-order "
                f"distribution, not the {want:.0f}th"
            )
        # the content that survives: it is a draw, not the minimum, and the
        # direction is not systematic -- both tails are occupied
        assert min(pct.values()) < 25.0, state
        assert max(pct.values()) > 60.0, state
        # acetanilide, whose sidecar is an identity copy, was untouched by
        # A-P1; the branch fix moved it (2 nodes) and the fourth change (42
        # reference nodes), but it is still a favourable draw
        assert pct["acetanilide"] < 25.0, state


def test_the_acetanilide_draw_order_value_is_the_lotterys_median():
    """This project's own disclosure and the lottery agree.

    Item 7 finding 15 reported the same 144 points giving 0.8368 in draw order
    and 0.7806 in C order. The 50-permutation median is 0.8368, so the
    draw-order number was a typical draw and the published one a favourable
    draw -- the finding was already latent in the project's own numbers.

    **Checked on the pre-fix record only, since 2026-12-09.**  The
    branch-consistency fix replaced two acetanilide nodes, which moved the
    median to 0.8873 and the stored-order value to 0.8498.  The draw-order
    fit the 0.8368 came from needs the item 7 store's row order, which is not
    in this tree, so there is no corrected draw-order value to compare.  What
    is pinned on the current data is the measurement itself, and that the
    stored order is still the more favourable draw.
    """
    pre = _data(pre_fix=True)["acetanilide"]
    assert pre["permuted"]["median"] == pytest.approx(0.8368, abs=0.02)
    assert pre["published"] == pytest.approx(0.7806, abs=5e-4)

    # 2026-12-09, checked on its own record since 2026-12-10
    rec = _data(state="pre_eref_fix")["acetanilide"]
    assert rec["permuted"]["median"] == pytest.approx(0.8873, abs=0.02)
    assert rec["published"] == pytest.approx(0.8498, abs=5e-4)
    assert rec["published"] < rec["permuted"]["median"]

    # the current grid (42 reference nodes replaced), positional folds: the
    # whole distribution moved down by more than half, and the stored order
    # is still the more favourable draw
    rec = _data(state="positional")["acetanilide"]
    assert rec["permuted"]["median"] == pytest.approx(0.3345, abs=0.02)
    assert rec["published"] == pytest.approx(0.3174, abs=5e-4)
    assert rec["published"] < rec["permuted"]["median"]


def test_the_spread_is_an_order_of_magnitude_larger_on_the_drug_like_molecule():
    """0.4379 on acetanilide against 0.0245 on butanol.

    The project disclosed the row-order effect but quoted its magnitude from
    butanol as 0.0152 and generalised. Two things are wrong with that: the
    drug-like case is ~18x wider than butanol, and 0.0152 is itself small for
    butanol -- a range over far fewer draws than the distribution needs.

    A-P1 narrowed butanol's spread from 0.0443 to **0.0245**, which makes this
    claim *stronger* (the ratio goes 9.9x -> 17.9x) while leaving acetanilide,
    an identity-sidecar grid, exactly where it was.

    The branch-consistency fix (2026-12-09) widened both: acetanilide
    0.4379 -> **0.4802**, butanol 0.0245 -> **0.0319**; the ratio is 15.1x.
    Pins old -> new: 0.4379 -> 0.4802 and 0.0245 -> 0.0319.

    On the current grids, under the positional folds (2026-12-10):
    acetanilide 0.4802 -> **0.4577**, butanol 0.0319 -> **0.0353**; the
    ratio is 13.0x.  The 2026-12-09 pins are checked on their own record.
    """
    for state, (want_acet, want_butanol) in (("pre_eref_fix", (0.4802, 0.0319)),
                                             ("positional", (0.4577, 0.0353))):
        data = _data(state=state)
        butanol = data["butanol"]["permuted"]
        acet = data["acetanilide"]["permuted"]
        assert acet["spread"] == pytest.approx(want_acet, abs=0.03), state
        assert butanol["spread"] == pytest.approx(want_butanol, abs=0.01), state
        assert butanol["spread"] > 0.0152, state
        assert acet["spread"] / butanol["spread"] > 5.0, state
        # and the sd, which is the number a difference should be read against
        assert acet["sd"] > 0.05, state


def test_a_published_difference_smaller_than_the_spread_is_not_resolved():
    """What the lottery costs, stated as the test a claim has to pass.

    The "floor" gaps this project publishes on acetanilide are a few tenths of
    a kcal/mol; the row-order sd alone is 0.096 and the full spread 0.438. So
    any acetanilide difference below ~0.1 is inside its own instrument's
    noise, including the +0.1215 gap to the real basis minimum.

    Since the branch-consistency fix (2026-12-09) the sd is 0.120, the spread
    0.480 and the gap **+0.1933** (pinned at 0.1215 before).  The gap is now
    1.6 sd rather than 1.3, still inside the spread.

    **Since 2026-12-10 the shipped folds have no row-order lottery, but the
    noise has not gone: it is now the seed's.**  On the current grid, under
    the positional folds, the sd is 0.100, the spread 0.458 and the gap
    **+0.0257** (0.26 sd).  Under the shipped keyed folds the greedy value
    over ``random_state`` 0-4 spans **0.1161** (0.3054-0.4215,
    ``floor_definition.json``) and the production fit spans **0.2124**
    (0.3413-0.5537, ``branch_consistent_eref_floors.json``).  So an
    acetanilide difference below ~0.1 is still not resolved; what it has to
    beat is the seed, not the row order.  The 2026-12-09 pins are checked on
    their own record.
    """
    rec = _data(state="pre_eref_fix")["acetanilide"]
    sd = rec["permuted"]["sd"]
    assert sd > 0.05
    # the greedy-vs-full-basis gap is the same order as the lottery sd
    assert rec["published_above_full_basis"] == pytest.approx(0.1933, abs=5e-3)
    assert rec["published_above_full_basis"] < 2.0 * rec["permuted"]["spread"]

    rec = _data(state="positional")["acetanilide"]
    assert rec["permuted"]["sd"] > 0.05
    assert rec["published_above_full_basis"] == pytest.approx(0.0257, abs=5e-3)
    assert rec["published_above_full_basis"] < 2.0 * rec["permuted"]["spread"]

    data_dir = os.path.join(REPO, "reports", "data")
    with open(os.path.join(data_dir, "floor_definition.json")) as fh:
        by_seed = json.load(fh)["molecules"]["acetanilide"]["shared"]["greedy_by_seed"]
    assert by_seed["spread"] == pytest.approx(0.1161, abs=2e-3)
    assert by_seed["spread"] > 0.1
    eref = os.path.join(data_dir, "branch_consistent_eref_floors.json")
    if os.path.isfile(eref):
        with open(eref) as fh:
            prod = json.load(fh)["grids"]["acetanilide"]["shared_production_seed_spread"]
        assert prod["rmse_max"] - prod["rmse_min"] == pytest.approx(0.2124, abs=2e-3)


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

    **Since 2026-12-09 the gaps are much smaller** (branch-consistency fix):
    +0.0027 to +0.0371, against +0.0069 to +0.1879.  ccssco's gap fell
    0.1879 -> **0.0369** because the automatic ridge now stops a decade
    earlier (1e-3 -> 1e-4), and acetanilide's is **0.0027**, under the 0.005
    the test used to require.  The direction holds on all four; the sizes are
    pinned per molecule instead of a common lower bound.  The auditor's
    +0.1879 is checked on the pre-fix record.

    **On the shipped record since 2026-12-10** (current grids, keyed folds,
    ``random_state`` 0): acetanilide 0.0027 -> **0.0139**, butanol
    0.0181 -> 0.0173, ccssco 0.0369 -> 0.0363, glycol 0.0371 -> **0.0481**
    (its ridge is now 1e-5, was 1e-6).  The direction holds on all four; the
    2026-12-09 sizes are checked on their own record.
    """
    pre = _data(pre_fix=True)
    assert pre["ccssco"]["ridged_minus_published"] == pytest.approx(
        0.1879, abs=2e-3
    )

    for state, measured in (
        ("pre_eref_fix", {"acetanilide": 0.0027, "butanol": 0.0181,
                          "ccssco": 0.0369, "glycol": 0.0371}),
        (None, {"acetanilide": 0.0139, "butanol": 0.0173,
                "ccssco": 0.0363, "glycol": 0.0481}),
    ):
        data = _data(state=state)
        gaps = {}
        for name in ALL_FIVE:
            rec = data[name]
            if rec["ridge_used"] <= 0.0:
                assert name == "butane", (
                    f"{name}: no ridge engages, which was only expected on butane"
                )
                assert rec["ridged"] == pytest.approx(rec["published"], abs=1e-12), (
                    "with no ridge the shipped and unregularised fits must be "
                    "the same number"
                )
                continue
            assert rec["ridged"] > rec["published"], (name, state)
            gaps[name] = rec["ridged_minus_published"]
        assert set(gaps) == {"acetanilide", "butanol", "ccssco", "glycol"}, state
        for name, want in measured.items():
            assert gaps[name] == pytest.approx(want, abs=5e-4), (name, state)
        assert min(gaps.values()) > 0.0, state
