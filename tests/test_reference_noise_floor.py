"""Audit finding 2: the reference noise floor was quoted on the wrong surface.

The published floors are mean-centred RMSEs of `delta - correction`, where
**`delta = e_ref - e_mm`** is the quantity the fit minimises.  The noise floor
was quoted on `e_ref` alone.  On most molecules those agree; on ccssco they do
not, because `e_mm` is a *separate* restrained GAFF2 minimisation that makes
its own branch choice — `driver.PointComputer` hands it `positions`, not
`geom_ref`, and the multi-start winner was selected for lowest `e_ref`, not
lowest `e_mm`.

Measured here independently of the auditor, mirror-symmetry violation (RMS
kcal/mol) of each surface:

=============== ======= ======= =======
molecule        e_ref   e_mm    delta
=============== ======= ======= =======
butane          0.0000  0.0002  0.0002
butanol         0.0076  0.0013  0.0078
**ccssco**      0.1249  0.5436  **0.5442**
acetanilide     0.4873  0.0006  0.4872
acetanilide24   1.0071  0.0006  1.0071
acetanilide24s8 0.4015  0.0055  0.4016
**glycol**      0.0001  0.0002  **0.0002**
=============== ======= ======= =======

So the d=3 floor on the fitted quantity was **0.54, not 0.12** — 4.4x the
quoted figure, against a published d=3 floor of 1.5006.

**Two of this project's own `NOISE_FLOORS` entries were wrong, in opposite
directions**: ccssco's was 4.4x too small, and glycol's had ccssco's number
assigned to it by analogy when glycol is in fact the cleanest grid here — a
600x self-penalty. Both are corrected, and both are now measured on the
molecule they describe.

**Then the defect behind the 4.4x was fixed** (2026-12-09,
``benchmarks/ground_truth/branch_consistent_emm.py``): every grid's `e_mm` is
now the lowest restrained MM minimum at its node, ccssco's `e_mm` violation
fell 0.5436 -> 0.0021, and its `delta` floor is `e_ref`'s own 0.1249.  The
auditor's figures are therefore reproduced on the MM side they were measured
on, which is kept diffable in
``benchmarks/ground_truth/superseded/pre_branch_fix/``; the current grid is
pinned separately.

**Then the reference side was fixed as well** (the fourth floor change,
2026-12-10, ``benchmarks/ground_truth/branch_consistent_eref.py``): every
grid's `e_ref` is the lowest constrained ANI-2x minimum at its node. ccssco's
`delta` violation fell 0.1249 -> 0.0021 and the three acetanilides' fell from
0.49 / 1.01 / 0.40 to below 0.001, so every entry's floor is now the 0.05
minimum. The superseded values are pinned on the ``pre_eref_fix`` state.

The table above is the pre-fix one; the current one is in
``benchmarks/md_populations/md_extension.py`` and
``reports/data/mirror_by_surface.json`` (producer
``benchmarks/validation/mirror_by_surface.py``).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

MEASURED = os.path.join(REPO, "reports", "data", "mirror_by_surface.json")
UNSEEN = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
SUPERSEDED = os.path.join(
    REPO, "benchmarks", "ground_truth", "superseded", "pre_branch_fix"
)

#: the auditor's figures for ccssco, which this file reproduces independently
AUDITOR_CCSSCO = {"e_ref": 0.1248, "e_mm": 0.5432, "delta": 0.5439}


def _mirror_rms(name, surface, root=None, superseded=False, state=None):
    """Mirror-symmetry violation of one surface, measured here.

    ``state`` measures the grid as it was at an earlier state, rebuilt
    exactly from its archives (``branch_consistent_eref.load_superseded_state``):

    ``"pre_branch_fix"``
        Before the 2026-12-09 MM-side branch-consistency fix. That is the
        surface the auditor measured. ``superseded=True`` is the old spelling.
    ``"pre_eref_fix"``
        After that fix, before the reference side was made branch-consistent
        (the fourth floor change).

    Until the fourth change, ``superseded=True`` swapped back only the
    type-level ``e_mm``, because the reference side had not moved. It now
    swaps back the reference side as well, so the state is still exactly the
    one the auditor measured.
    """
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth

    if superseded:
        state = state or "pre_branch_fix"
    if state is None:
        kw = {"zeroing": "type"}
        if root:
            kw["root"] = root
        gt = load_ground_truth(name, **kw)
    else:
        from benchmarks.ground_truth.branch_consistent_eref import (
            load_superseded_state,
            superseded_path,
        )

        if state == "pre_branch_fix" and not os.path.isfile(
                os.path.join(SUPERSEDED, f"{name}_mm_side.npz")):
            pytest.skip(f"no superseded MM side for {name}")
        if state == "pre_eref_fix" and not os.path.isfile(
                superseded_path(name, "ref")):
            pytest.skip(f"no superseded reference side for {name}")
        gt = load_superseded_state(name, state, zeroing="type")
    target = np.asarray(gt.arrays["target"], dtype=float)
    mask = np.asarray(gt.mask(), dtype=bool)
    row = {tuple(np.round(t, 3)): i for i, t in enumerate(target)}
    values = {
        "e_ref": np.asarray(gt.e_ref, dtype=float),
        "e_mm": np.asarray(gt.e_mm, dtype=float),
    }
    values["delta"] = values["e_ref"] - values["e_mm"]
    vals = values[surface]
    diffs = []
    for i, t in enumerate(target):
        mirror = np.array([((-x + 180.0) % 360.0) - 180.0 for x in t])
        j = row.get(tuple(np.round(mirror, 3)))
        if j is None or j == i or not (mask[i] and mask[j]):
            continue
        diffs.append(vals[i] - vals[j])
    a = np.abs(np.asarray(diffs, dtype=float))
    return float(np.sqrt(np.mean(a ** 2)))


def test_the_d3_noise_floor_is_on_delta_not_on_e_ref():
    """**The blocking finding, reproduced independently.**

    0.1249 on `e_ref`, **0.5442** on the quantity actually fitted. Agrees
    with the auditor to four decimals, and the gap is `e_mm`'s own branch
    inconsistency, not noise in either.  Measured on the pre-fix MM side,
    which is what the auditor measured; the fix is the next test.
    """
    e_ref = _mirror_rms("ccssco", "e_ref", superseded=True)
    e_mm = _mirror_rms("ccssco", "e_mm", superseded=True)
    delta = _mirror_rms("ccssco", "delta", superseded=True)

    assert e_ref == pytest.approx(AUDITOR_CCSSCO["e_ref"], abs=5e-4)
    assert e_mm == pytest.approx(AUDITOR_CCSSCO["e_mm"], abs=5e-4)
    assert delta == pytest.approx(AUDITOR_CCSSCO["delta"], abs=5e-4)
    # the headline: the fitted quantity is 4x dirtier than e_ref alone
    assert delta > 4.0 * e_ref
    # and it is e_mm that carries it, not e_ref
    assert e_mm > 4.0 * e_ref
    assert delta == pytest.approx(e_mm, rel=0.05)


def test_the_branch_fix_removed_the_mm_sides_share_of_the_floor():
    """After 2026-12-09 ccssco's `e_mm` is mirror-clean and `delta` is `e_ref`.

    The gap the previous test pins was `e_mm` choosing its own branch; making
    `e_mm` the lowest restrained minimum at every node removes it, so the
    fitted quantity is now exactly as mirror-dirty as the reference, and no
    dirtier.  Measured: e_ref 0.1249, e_mm 0.0021, delta 0.1249.

    Measured on the ``pre_eref_fix`` state (``e66aab1``), the grid as that
    fix left it. The fourth floor change then moved the reference side; the
    next test pins the current grid.
    """
    e_ref = _mirror_rms("ccssco", "e_ref", state="pre_eref_fix")
    e_mm = _mirror_rms("ccssco", "e_mm", state="pre_eref_fix")
    delta = _mirror_rms("ccssco", "delta", state="pre_eref_fix")
    assert e_ref == pytest.approx(0.1249, abs=5e-4)
    assert e_mm == pytest.approx(0.0021, abs=5e-4)
    assert delta == pytest.approx(0.1249, abs=5e-4)
    assert e_mm < 0.02 * e_ref
    assert delta == pytest.approx(e_ref, abs=1e-3)


def test_the_eref_fix_removed_the_reference_sides_share_of_the_floor():
    """After the fourth floor change no surface of ccssco is mirror-dirty.

    Making `e_ref` the lowest constrained ANI-2x minimum at every node
    replaced 860 of 5832 reference nodes, and the `e_ref` violation fell
    0.1249 -> 0.0006. What is left in `delta` is `e_mm`'s 0.0021, which is
    restrained-minimisation noise. Measured: e_ref 0.0006, e_mm 0.0021,
    delta 0.0021.
    """
    e_ref = _mirror_rms("ccssco", "e_ref")
    e_mm = _mirror_rms("ccssco", "e_mm")
    delta = _mirror_rms("ccssco", "delta")
    assert e_ref == pytest.approx(0.0006, abs=2e-4)
    assert e_mm == pytest.approx(0.0021, abs=2e-4)
    assert delta == pytest.approx(0.0021, abs=2e-4)
    assert delta < 0.05


def test_the_noise_floor_entries_describe_the_fitted_quantity():
    """`NOISE_FLOORS` is now the `delta` column, measured per molecule."""
    from benchmarks.md_populations.md_extension import NOISE_FLOORS

    expected = {
        # 0.5442 before the 2026-12-09 branch-consistency fix, 0.1249 before
        # the fourth floor change (2026-12-10); the three acetanilides were
        # 0.4872 / 1.0071 / 0.4016 before it
        "ccssco": (0.0021, None),
        "glycol": (0.0002, UNSEEN),
        "acetanilide": (0.0008, UNSEEN),
        "acetanilide24": (0.0009, UNSEEN),
        "acetanilide24s8": (0.0009, UNSEEN),
    }
    for name, (value, root) in expected.items():
        assert name in NOISE_FLOORS, name
        quoted = float(NOISE_FLOORS[name]["reference_noise_kcal"])
        # quoted to 4 decimals against a freshly measured delta
        assert quoted == pytest.approx(value, abs=0.01), (
            f"{name}: NOISE_FLOORS quotes {quoted}, delta measures {value}"
        )
        measured = _mirror_rms(name, "delta", root=root)
        assert measured == pytest.approx(quoted, abs=0.01), (
            f"{name}: NOISE_FLOORS quotes {quoted} but delta is {measured}"
        )


@pytest.mark.parametrize("name,value", [("ccssco", 0.1249),
                                        ("acetanilide", 0.4872),
                                        ("acetanilide24", 1.0071),
                                        ("acetanilide24s8", 0.4015)])
def test_the_entries_before_the_fourth_floor_change_are_reproduced(name, value):
    """The `delta` values the entries quoted until 2026-12-10, still measured.

    They are measured on the ``pre_eref_fix`` state, rebuilt from the
    archives, so the numbers the entries replaced stay checkable.
    """
    measured = _mirror_rms(name, "delta", state="pre_eref_fix")
    assert measured == pytest.approx(value, abs=5e-4)


def test_the_two_entries_that_were_wrong_moved_in_opposite_directions():
    """ccssco was 4.4x too small; glycol carried ccssco's number by analogy.

    Worth its own test because the second error made the project *harder* on
    itself than the evidence required -- the auditor found six such cases, and
    this is a seventh.

    Since the 2026-12-09 branch-consistency fix ccssco's entry is 0.1249
    again, but for a different reason than before: it is now the measured
    ``delta`` violation, which equals ``e_ref``'s because ``e_mm`` is clean.
    The pin was ``ccssco > 0.5`` (the pre-fix ``delta``, 0.5442); it is now
    the post-fix value, and the entry must still say it is ``delta`` and
    still record what it was.

    The fourth floor change (2026-12-10) then fixed ccssco's reference side,
    and its entry fell 0.1249 -> 0.0021. The two d=3 grids are no longer
    orders of magnitude apart in the live entries, so the ratio is now
    checked where it held: on the ``pre_eref_fix`` state, measured, not
    quoted. The live entry must record both figures it replaced.
    """
    from benchmarks.md_populations.md_extension import NOISE_FLOORS

    ccssco = float(NOISE_FLOORS["ccssco"]["reference_noise_kcal"])
    glycol = float(NOISE_FLOORS["glycol"]["reference_noise_kcal"])
    assert ccssco == pytest.approx(0.0021, abs=5e-4), (
        "ccssco's floor is the delta violation after the fourth floor change"
    )
    assert "0.5442" in NOISE_FLOORS["ccssco"]["source"], (
        "the entry must keep the pre-fix figure it replaced"
    )
    assert "0.1249" in NOISE_FLOORS["ccssco"]["source"], (
        "the entry must keep the pre-fourth-change figure it replaced"
    )
    assert glycol < 0.01, "glycol must no longer inherit ccssco's 0.1248"
    ccssco_then = _mirror_rms("ccssco", "delta", state="pre_eref_fix")
    # the fourth change replaced none of glycol's nodes, so it has no
    # pre_eref_fix archive: its current grid is that state
    glycol_then = _mirror_rms("glycol", "delta", root=UNSEEN)
    assert ccssco_then / max(glycol_then, 1e-9) > 100, (
        "the two d=3 grids differed by orders of magnitude in reference "
        "quality; giving them one shared number was the error"
    )
    # and each source string says it was measured on that molecule
    assert "delta" in NOISE_FLOORS["ccssco"]["source"]
    assert "glycol itself" in NOISE_FLOORS["glycol"]["source"]


def test_a_clean_mirror_test_is_not_allowed_to_claim_zero_noise():
    """The detector's blind spot, enforced as a floor.

    The mirror test bounds one class of error -- an inconsistent branch choice
    between mirror-image targets -- and is blind to reference error that is
    itself mirror-symmetric. So `do_not_resolve_below_kcal` must never be set
    below 0.05 just because the mirror test came back clean, which is exactly
    the overclaim glycol's 0.0002 would invite.
    """
    from benchmarks.md_populations.md_extension import NOISE_FLOORS

    for name, entry in NOISE_FLOORS.items():
        floor = float(entry["do_not_resolve_below_kcal"])
        assert floor >= 0.05, (
            f"{name}: a {floor} kcal/mol resolution claim cannot rest on the "
            "mirror test alone"
        )
    assert "mirror-symmetric" in NOISE_FLOORS["glycol"]["source"]


@pytest.mark.record_pin
def test_the_per_surface_measurement_is_recorded():
    """The numbers live in `reports/data`, not only in a docstring."""
    if not os.path.isfile(MEASURED):
        pytest.skip("reports/data/mirror_by_surface.json has not been written")
    with open(MEASURED) as fh:
        data = json.load(fh)
    for name in ("butane", "butanol", "ccssco", "glycol", "acetanilide"):
        assert name in data, name
        for surface in ("e_ref", "e_mm", "delta"):
            assert "rms" in data[name][surface]
    # 0.5442 and 276 pairs above 0.05 before the 2026-12-09 branch fix;
    # 0.1249 and 90 before the fourth floor change (2026-12-10), checked on
    # the record of that state below
    assert data["ccssco"]["delta"]["rms"] == pytest.approx(0.0021, abs=5e-4)
    assert data["ccssco"]["delta"]["n_above"] == 0
    assert data["glycol"]["delta"]["rms"] == pytest.approx(0.0002, abs=5e-4)
    for name in ("acetanilide", "acetanilide24", "acetanilide24s8"):
        assert data[name]["delta"]["rms"] < 0.001, name
        assert data[name]["delta"]["n_above"] == 0, name

    before = os.path.join(os.path.dirname(MEASURED),
                          "mirror_by_surface_pre_eref_fix.json")
    if not os.path.isfile(before):
        pytest.skip("reports/data/mirror_by_surface_pre_eref_fix.json is not here")
    with open(before) as fh:
        then = json.load(fh)
    assert then["ccssco"]["delta"]["rms"] == pytest.approx(0.1249, abs=5e-4)
    assert then["ccssco"]["delta"]["n_above"] == 90
    assert then["glycol"]["delta"]["rms"] == pytest.approx(0.0002, abs=5e-4)


def test_the_per_surface_producer_reproduces_the_pre_fix_record():
    """``mirror_by_surface.py --superseded`` gives back the auditor's counts.

    The count the auditor used to argue the ccssco defect could not be pruned
    (>= 250 mirror pairs above 0.05) is a property of the pre-fix MM side, so
    it is asserted there, through the script that now writes the record.
    """
    pytest.importorskip("rdkit")
    from benchmarks.validation.mirror_by_surface import mirror_stats

    if not os.path.isfile(os.path.join(SUPERSEDED, "ccssco_mm_side.npz")):
        pytest.skip("no superseded ccssco MM side in this checkout")
    old = mirror_stats("ccssco", superseded=True)
    assert old["delta"]["rms"] == pytest.approx(0.5442, abs=5e-4)
    assert old["e_mm"]["rms"] == pytest.approx(0.5436, abs=5e-4)
    assert old["delta"]["n_above"] >= 250
