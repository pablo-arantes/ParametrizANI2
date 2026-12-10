"""Audit findings 19, 21 and 1: "the floor" is neither a minimum nor stable.

`gtfit.consistent_full_grid_fit` is documented as *"the best energy fit the
basis can achieve on every node"*, and every "gap to the floor" in this
project is measured against it.  Three separate findings say it is not that:

**19a — it is not the minimum of its own basis.**  The published value comes
from a greedy term search.  Forcing the full basis (`term_search="none"`) is
the real least-squares minimum, and the gap is not uniform:

=========== ================== ============ =========
molecule    published (greedy) full basis   above by
=========== ================== ============ =========
butane      0.0092             0.0042       +0.0050
butanol     0.2158             0.2085       +0.0074
ccssco      1.5006             1.4986       +0.0021
acetanilide 0.7806             **0.6591**   **+0.1215**
glycol      0.6545             **0.5991**   **+0.0553**
=========== ================== ============ =========

Reproduced here to every digit the auditor published.

**19b — it is a lottery.**  `fitting._fold_indices` permutes row *positions*
with a fixed `random_state`, so the fold partition — and therefore which model
the greedy search selects — depends on the order the rows happen to be in.
This project disclosed that (item 7 finding 15: the same 144 acetanilide
points gave 0.8368 in draw order and 0.7806 in C order) but quoted its
magnitude from butanol, where the spread is 0.0152.  On the drug-like molecule
it is ~25x larger.

**21 — the published floors are unregularised while the shipped fitter is
ridged**, so no published "gap to floor" describes the configuration that
ships.

**1 — and the scoring target is geometry-inconsistent, but only on three of
the five grids.**  The development molecules' type-level `E_MM` sidecars record
`started_from: geom_mm`, i.e. they were re-minimised and that geometry is not
stored, while the design matrix uses `geom_mm`.  The item 7 grids' sidecars are
**identity copies** — the shipped `mm.py` already zeroes at the type level, so
`e_mm` and `geom_mm` come from one minimisation.  So finding 1 is confined to
butane, butanol and ccssco, which is also the only place the auditor measured
it.

Measurements: `benchmarks/validation/floor_lottery.py` →
`reports/data/floor_lottery.json`.

**Since 2026-12-10 there are three records, and each test says which it
reads.** Two things changed that day:

* the CV folds are keyed on the points (`fitting._fold_order`,
  `reports/changes/row_order_invariance.md`), so under the shipped code no
  row order moves the greedy value, and `floor_lottery.json` (keyed) has
  `permuted.spread` 0 on every grid;
* the reference side of every grid was made branch-consistent (the fourth
  floor change, `reports/changes/branch_consistent_eref.md`).

So the row-order tests (19b) read `floor_lottery_positional_folds.json`:
the same sweep on the current grids under the positional folds the package
used until then, run on purpose to measure the superseded lottery. The
2026-12-09 record, measured on the previous grids under the positional folds,
is kept byte-for-byte as `floor_lottery_pre_eref_fix.json`, and every
2026-12-09 pin is still checked there. 19a and 21 are not about row order,
so they read the shipped (keyed) record.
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
#: the current grids, under the positional CV folds used until 2026-12-10
LOTTERY_POSITIONAL = os.path.join(
    REPO, "reports", "data", "floor_lottery_positional_folds.json")
#: the 2026-12-09 record (previous grids, positional folds), kept unchanged
LOTTERY_PRE_EREF = os.path.join(
    REPO, "reports", "data", "floor_lottery_pre_eref_fix.json")
UNSEEN = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")

#: The auditor's figures as reported, i.e. measured before A-P1 was fixed on
#: 2026-12-08.  Kept so the finding stays checkable against what was actually
#: filed; they are NOT the current measurement on butane/butanol/ccssco,
#: because single-pointing the type-level sidecar at ``geom_mm`` changed
#: ``E_MM`` on those three grids.
AUDITOR_FLOORS_PRE_AP1 = {
    "butane": (0.0092, 0.0042),
    "butanol": (0.2158, 0.2085),
    "ccssco": (1.5006, 1.4986),
    "acetanilide": (0.7806, 0.6591),
    "glycol": (0.6545, 0.5991),
}

#: ``(greedy at the stored row order, basis minimum)`` after A-P1 and before
#: the branch-consistency fix of 2026-12-09.  The identity-sidecar grids were
#: the auditor's values; the three development grids had moved with the
#: sidecar definition (``reports/changes/ap1_sidecar.md``).
AUDITOR_FLOORS_POST_AP1 = {
    "butane": (0.0154, 0.0039),
    "butanol": (0.2182, 0.2024),
    "ccssco": (1.5006, 1.4986),
    "acetanilide": (0.7806, 0.6591),
    "glycol": (0.6545, 0.5991),
}

#: ``(greedy at the stored row order, basis minimum)`` after every grid's
#: ``E_MM`` was made the lowest restrained minimum at its node
#: (``reports/changes/branch_consistent_emm.md``), under the positional CV
#: folds.  The fix replaced nodes on butanol (254), ccssco (1398) and
#: acetanilide (2), so those three moved; butane and glycol had no node to
#: replace and did not.  These were ``AUDITOR_FLOORS`` until 2026-12-10 and
#: are checked on ``floor_lottery_pre_eref_fix.json``.
AUDITOR_FLOORS_PRE_EREF = {
    "butane": (0.0154, 0.0039),
    "butanol": (0.2087, 0.1877),
    "ccssco": (1.0295, 1.0258),
    "acetanilide": (0.8498, 0.6564),
    "glycol": (0.6545, 0.5991),
}

#: ``(greedy, basis minimum)`` as measured now (``floor_lottery.json``): the
#: reference side made branch-consistent (the fourth floor change) and the
#: greedy search on the keyed CV folds at ``random_state`` 0.  The basis
#: minimum moved only where the fourth change replaced reference nodes
#: (butanol 1, ccssco 860, acetanilide 42).  The greedy value moved on every
#: grid, because the folds changed; on butane and glycol that is all that
#: moved it (0.0154 -> 0.0168, 0.6545 -> 0.6432).
AUDITOR_FLOORS = {
    "butane": (0.0168, 0.0039),
    "butanol": (0.2092, 0.1872),
    "ccssco": (1.0076, 1.0055),
    "acetanilide": (0.4215, 0.2917),
    "glycol": (0.6432, 0.5991),
}

#: The grids whose MM side the branch-consistency fix changed.
BRANCH_FIX_MOVED = ("butanol", "ccssco", "acetanilide")

#: The grids whose reference side the fourth floor change changed.
EREF_FIX_MOVED = ("butanol", "ccssco", "acetanilide")


def _lottery(name=None, path=LOTTERY):
    if not os.path.isfile(path):
        pytest.skip(
            f"{os.path.relpath(path, REPO)} has not been measured; run "
            "benchmarks/validation/floor_lottery.py"
        )
    with open(path) as fh:
        data = json.load(fh)
    if name is None:
        return data
    rec = data["molecules"].get(name)
    if not rec or rec.get("skipped"):
        pytest.skip(f"no lottery measurement for {name}")
    return rec


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(AUDITOR_FLOORS))
def test_the_published_floor_is_not_the_minimum_of_its_basis(name):
    """Finding 19a, per molecule.

    The *invariant* is the finding and it is unconditional: the greedy value at
    the stored row order sits strictly above the minimum of its own basis, on
    every grid.  The two magnitudes are pinned as well, at the values measured
    now (``AUDITOR_FLOORS``); the auditor's own pre-A-P1 pair is kept in
    ``AUDITOR_FLOORS_PRE_AP1`` and checked for the grids neither later fix
    touched, so the filed finding stays verifiable where it is still
    comparable.

    Pins old -> new on 2026-12-09 (branch-consistency fix): butanol
    (0.2182, 0.2024) -> (0.2087, 0.1877); ccssco (1.5006, 1.4986) ->
    (1.0295, 1.0258); acetanilide (0.7806, 0.6591) -> (0.8498, 0.6564).
    The invariant holds on all five; on acetanilide the greedy value went *up*
    while the basis minimum went down, so its gap grew 0.1215 -> 0.1933.

    Pins old -> new on 2026-12-10 (the fourth floor change, and the keyed CV
    folds): butane (0.0154, 0.0039) -> (0.0168, 0.0039); butanol
    (0.2087, 0.1877) -> (0.2092, 0.1872); ccssco (1.0295, 1.0258) ->
    (1.0076, 1.0055); acetanilide (0.8498, 0.6564) -> (0.4215, 0.2917);
    glycol (0.6545, 0.5991) -> (0.6432, 0.5991).  The 2026-12-09 pairs are
    still checked on the record they were measured on.  The invariant holds
    on all five.  The identity checks below used to compare the greedy value
    too; the keyed folds moved it on every grid, so on the current record
    they compare the basis minimum, which no fold scheme touches, and the
    greedy value is compared on the 2026-12-09 record, where it was made.
    """
    published, full = AUDITOR_FLOORS[name]
    rec = _lottery(name)
    assert rec["published"] == pytest.approx(published, abs=5e-4), name
    assert rec["full_basis"] == pytest.approx(full, abs=5e-4), name
    # the published value is always ABOVE the achievable minimum, never below
    assert rec["published_above_full_basis"] > 0.0, name
    assert rec["published"] > rec["full_basis"], name

    then_published, then_full = AUDITOR_FLOORS_PRE_EREF[name]
    then = _lottery(name, LOTTERY_PRE_EREF)
    assert then["published"] == pytest.approx(then_published, abs=5e-4), name
    assert then["full_basis"] == pytest.approx(then_full, abs=5e-4), name
    assert then["published"] > then["full_basis"], name
    if name not in BRANCH_FIX_MOVED:
        assert (then_published, then_full) == AUDITOR_FLOORS_POST_AP1[name], (
            f"the branch-consistency fix replaced no node on {name}, so its "
            "floors cannot have moved"
        )
    if name not in EREF_FIX_MOVED:
        assert full == then_full, (
            f"the fourth floor change replaced no reference node on {name}, "
            "and the basis minimum does not depend on the CV folds, so it "
            "cannot have moved"
        )
    if name not in ("butane", "butanol", "ccssco") + BRANCH_FIX_MOVED:
        pre = AUDITOR_FLOORS_PRE_AP1[name]
        assert (then_published, then_full) == pre, (
            f"{name} has an identity type-level sidecar and no node the "
            "branch fix replaced, so neither fix can have moved its floors; "
            "the auditor's filed pair must still hold"
        )


def _gaps(data):
    development = [
        data[n]["published_above_full_basis"]
        for n in ("butane", "butanol", "ccssco") if n in data
    ]
    unseen = [
        data[n]["published_above_full_basis"]
        for n in ("acetanilide", "glycol") if n in data
    ]
    if not development or not unseen:
        pytest.skip("need both families measured")
    return development, unseen


@pytest.mark.record_pin
def test_the_gap_is_worse_on_the_unseen_molecules_at_seed_0_but_not_at_every_seed():
    """The shape of 19a, re-measured after A-P1 -- and it got weaker, three times.

    As filed, the greedy-minus-basis gap was 0.002-0.007 on the three
    development molecules against 0.055 and 0.122 on the two the project had
    never seen: an order of magnitude, supporting "the quantity is least
    trustworthy exactly where it was used to make a new claim".

    Single-pointing the type-level sidecar at ``geom_mm`` (A-P1, 2026-12-08)
    **roughly doubled the development gaps** -- butane 0.0050 -> 0.0115,
    butanol 0.0074 -> 0.0158, ccssco 0.0021 unchanged -- while the two unseen
    grids have identity sidecars and did not move.  So the separation is now
    **3.5x, not 7.5x**, and the development gaps are no longer all below 0.01.
    The direction survives and the ranking survives; the "order of magnitude"
    phrasing does not, and this test records that rather than the claim it
    replaced.  See ``reports/changes/ap1_sidecar.md``.

    **It weakened again on 2026-12-09** (branch-consistency fix,
    ``reports/changes/branch_consistent_emm.md``; this test was
    ``..._but_only_by_3x``).  Butanol's gap rose 0.0158 -> **0.0210**, so the
    development gaps are no longer all below 0.02; ccssco's went
    0.0021 -> 0.0037; acetanilide's rose 0.1215 -> 0.1933 but glycol, the
    smaller unseen gap, did not move (0.0553).  The separation is
    **2.6x** (0.0553 / 0.0210), down from 3.5x.  The direction survives; "3x"
    does not.  Pins old -> new: ``max(development) < 0.02`` -> pinned at
    0.0210; separation bounds ``3x < . < 5x`` -> ``2.5x < . < 3x``.

    **And again on 2026-12-10** (this test was ``..._but_only_by_2p6x``).
    The 2.6x is still checked, on the 2026-12-09 record it was measured on.
    On the current grids, with the CV folds keyed on the points and the
    reference side branch-consistent, the gaps at ``random_state`` 0 are
    butane 0.0129, butanol **0.0220**, ccssco 0.0022 against acetanilide
    0.1297 and glycol **0.0441**: a separation of **2.0x**, and the smaller
    unseen gap is now below 0.05.  Worse, the direction is a property of the
    seed.  Over ``random_state`` 0-4 (``floor_definition.json``,
    ``greedy_by_seed``) the separation is 2.01, **0.76, 0.70**, 1.94, 2.68:
    at two seeds of five the unseen gap is the *smaller* one.  So "worse on
    the unseen molecules" holds at the shipped seed and is not a robust
    statement about the method.  Pins old -> new: ``max(development)``
    0.0210 -> 0.0220; ``min(unseen) > 0.05`` -> ``0.0441``; separation
    ``2.5x < . < 3x`` -> ``1.8x < . < 2.2x``, plus the seed range.
    """
    development, unseen = _gaps(_lottery(path=LOTTERY_PRE_EREF)["molecules"])
    assert max(development) == pytest.approx(0.0210, abs=5e-4)
    assert min(unseen) > 0.05
    # on 2026-12-09: a real separation, in the same direction -- but 2.6x,
    # which is NOT an order of magnitude and must not be described as one
    assert min(unseen) > 2.5 * max(development)
    assert min(unseen) < 3.0 * max(development), (
        "the separation is back above 3x; re-measure before describing it"
    )

    development, unseen = _gaps(_lottery()["molecules"])
    assert max(development) == pytest.approx(0.0220, abs=5e-4)
    assert min(unseen) == pytest.approx(0.0441, abs=5e-4)
    assert 1.8 * max(development) < min(unseen) < 2.2 * max(development)

    floors_path = os.path.join(REPO, "reports", "data", "floor_definition.json")
    if not os.path.isfile(floors_path):
        pytest.skip("reports/data/floor_definition.json is not in this checkout")
    with open(floors_path) as fh:
        mol = json.load(fh)["molecules"]
    ratios = []
    for s in range(5):
        def gap(n):
            rec = mol[n]["shared"]
            return rec["greedy_by_seed"]["values"][s] - rec["floor"]["rmse"]
        ratios.append(min(gap(n) for n in ("acetanilide", "glycol"))
                      / max(gap(n) for n in ("butane", "butanol", "ccssco")))
    assert ratios[0] == pytest.approx(2.01, abs=0.02)
    assert sum(r < 1.0 for r in ratios) == 2, (
        f"separation by seed {[round(r, 2) for r in ratios]}: the direction "
        "was measured to reverse at 2 of 5 seeds"
    )
    assert max(ratios) == pytest.approx(2.68, abs=0.02)


@pytest.mark.record_pin
def test_the_floor_moves_with_the_row_order():
    """Finding 19b: the same points in a different order give a different floor.

    The spread on acetanilide is a sizeable fraction of the floor itself, so
    any difference smaller than it -- and several published differences are --
    is not resolved against it.

    **Since 2026-12-10 this is measured under the positional folds on
    purpose** (``floor_lottery_positional_folds.json``): the shipped folds
    are keyed on the points and no row order moves the fit any more, which
    the last assertion checks on ``floor_lottery.json``.  On the current
    acetanilide grid the positional spread is 0.4577 (0.4802 on the
    2026-12-09 grid).
    """
    for path in (LOTTERY_POSITIONAL, LOTTERY_PRE_EREF):
        rec = _lottery("acetanilide", path)
        perm = rec.get("permuted")
        if not perm:
            pytest.skip("no permutation sweep recorded")
        assert perm["n"] >= 10
        assert perm["spread"] > 0.2, (
            "the acetanilide floor must be shown to move with the row order; "
            "the disclosed butanol spread of 0.0152 understates it by ~25x"
        )
        # the published value is a draw from this distribution, not its minimum
        assert perm["min"] <= rec["published"] <= perm["max"]
    # ... and under the shipped, keyed folds the lottery is gone
    shipped = _lottery("acetanilide")
    assert shipped["fold_scheme"] == "keyed"
    assert shipped["permuted"]["spread"] < 1e-9


@pytest.mark.record_pin
def test_butanols_disclosed_spread_is_the_small_case():
    """The project disclosed 0.0152 on butanol and generalised from it.

    This pins that butanol really is the benign case, so the error was the
    generalisation rather than the measurement.

    Measured under the positional folds (the lottery's own scheme) on the
    current grids and on the 2026-12-09 ones: 0.4577 / 0.0353 and
    0.4802 / 0.0319.
    """
    for path in (LOTTERY_POSITIONAL, LOTTERY_PRE_EREF):
        data = _lottery(path=path)["molecules"]
        if "butanol" not in data or not data["butanol"].get("permuted"):
            pytest.skip("butanol not measured")
        butanol = data["butanol"]["permuted"]["spread"]
        acet = data.get("acetanilide", {}).get("permuted", {}).get("spread")
        if acet is None:
            pytest.skip("acetanilide not measured")
        assert acet > 5.0 * butanol, (
            f"acetanilide spread {acet:.4f} against butanol's {butanol:.4f}"
        )


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(AUDITOR_FLOORS))
def test_the_shipped_configuration_does_not_reach_the_published_floor(name):
    """Finding 21: the floors are unregularised; the fitter that ships is not.

    So a "gap to the floor" compares the shipped force field against a number
    the shipped configuration cannot produce. Asserted as the sign of the
    difference, per molecule, rather than as a magnitude.
    """
    rec = _lottery(name)
    if rec.get("ridge_used", 0.0) <= 0.0:
        # Since A-P1 (2026-12-08) butane's automatic ridge no longer fires, so
        # the shipped and unregularised configurations ARE the same fit.  That
        # is asserted rather than skipped -- an equality is a real constraint,
        # and skipping here would quietly drop the molecule from the test.
        assert name == "butane", (
            f"{name}: no ridge engages, which was only expected on butane"
        )
        assert rec["ridged"] == pytest.approx(rec["published"], abs=1e-12), (
            "with no ridge the shipped fit must equal the unregularised one"
        )
        assert rec["ridged_minus_published"] == pytest.approx(0.0, abs=1e-12)
        return
    assert rec["ridged"] > rec["published"], (
        f"{name}: the ridged fit should be worse than the unregularised "
        "floor; if it is not, finding 21 has changed shape"
    )
    assert rec["ridged_minus_published"] > 0.0


def test_finding_1_is_fixed_on_every_grid_that_has_a_sidecar():
    """A-P1 is closed: no sidecar evaluates ``E_MM`` off ``geom_mm`` any more.

    As filed, finding 1 was confined to the three development grids, whose
    sidecars re-minimised to a geometry they did not ship while the design
    matrix measured its angles on ``geom_mm``; the item 7 sidecars are identity
    copies and so were consistent by construction.  Since 2026-12-08 the
    development sidecars are **single points at** ``geom_mm``
    (``type_level_emm.py --emm-at geom_mm``), so both families are now
    geometry-consistent, by two different routes.  This asserts the invariant
    that replaced the finding, which is strictly more than the old test checked:
    it pins the mechanism (``emm_at``) rather than merely the absence of an
    identity flag.
    """
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth

    for name in ("butane", "butanol", "ccssco"):
        gt = load_ground_truth(name, zeroing="type")
        meta = gt.meta.get("type_level_emm") or {}
        assert not meta.get("identity_sidecar"), (
            f"{name}'s sidecar is now an identity copy; it is supposed to be a "
            "real type-level single point, so this should be re-measured"
        )
        assert meta.get("emm_at") == "geom_mm", (
            f"{name}'s sidecar was not built with --emm-at geom_mm, so audit "
            "finding A-P1 is open again on it: E_MM and the design matrix's "
            "angles would describe different geometries"
        )
        assert "no minimisation is performed" in str(meta.get("started_from", ""))

    for name in ("acetanilide", "glycol"):
        path = os.path.join(UNSEEN, f"{name}_grid.npz")
        if not os.path.isfile(path):
            continue
        gt = load_ground_truth(name, root=UNSEEN, zeroing="type")
        meta = gt.meta.get("type_level_emm") or {}
        assert meta.get("identity_sidecar") is True, (
            f"{name}'s sidecar is no longer an identity copy, so its floor is "
            "now exposed to finding 1"
        )
