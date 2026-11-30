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

So the d=3 floor on the fitted quantity is **0.54, not 0.12** — 4.4x the
quoted figure, against a published d=3 floor of 1.5006.

**Two of this project's own `NOISE_FLOORS` entries were wrong, in opposite
directions**: ccssco's was 4.4x too small, and glycol's had ccssco's number
assigned to it by analogy when glycol is in fact the cleanest grid here — a
600x self-penalty. Both are corrected, and both are now measured on the
molecule they describe.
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

#: the auditor's figures for ccssco, which this file reproduces independently
AUDITOR_CCSSCO = {"e_ref": 0.1248, "e_mm": 0.5432, "delta": 0.5439}


def _mirror_rms(name, surface, root=None):
    """Mirror-symmetry violation of one surface, measured here."""
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth

    kw = {"zeroing": "type"}
    if root:
        kw["root"] = root
    gt = load_ground_truth(name, **kw)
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
    inconsistency, not noise in either.
    """
    e_ref = _mirror_rms("ccssco", "e_ref")
    e_mm = _mirror_rms("ccssco", "e_mm")
    delta = _mirror_rms("ccssco", "delta")

    assert e_ref == pytest.approx(AUDITOR_CCSSCO["e_ref"], abs=5e-4)
    assert e_mm == pytest.approx(AUDITOR_CCSSCO["e_mm"], abs=5e-4)
    assert delta == pytest.approx(AUDITOR_CCSSCO["delta"], abs=5e-4)
    # the headline: the fitted quantity is 4x dirtier than e_ref alone
    assert delta > 4.0 * e_ref
    # and it is e_mm that carries it, not e_ref
    assert e_mm > 4.0 * e_ref
    assert delta == pytest.approx(e_mm, rel=0.05)


def test_the_noise_floor_entries_describe_the_fitted_quantity():
    """`NOISE_FLOORS` is now the `delta` column, measured per molecule."""
    from benchmarks.md_populations.md_extension import NOISE_FLOORS

    expected = {
        "ccssco": (0.5442, None),
        "glycol": (0.0002, UNSEEN),
        "acetanilide": (0.4872, UNSEEN),
        "acetanilide24": (1.0071, UNSEEN),
        "acetanilide24s8": (0.4016, UNSEEN),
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


def test_the_two_entries_that_were_wrong_moved_in_opposite_directions():
    """ccssco was 4.4x too small; glycol carried ccssco's number by analogy.

    Worth its own test because the second error made the project *harder* on
    itself than the evidence required -- the auditor found six such cases, and
    this is a seventh.
    """
    from benchmarks.md_populations.md_extension import NOISE_FLOORS

    ccssco = float(NOISE_FLOORS["ccssco"]["reference_noise_kcal"])
    glycol = float(NOISE_FLOORS["glycol"]["reference_noise_kcal"])
    assert ccssco > 0.5, "ccssco's floor must no longer quote e_ref's 0.1248"
    assert glycol < 0.01, "glycol must no longer inherit ccssco's 0.1248"
    assert ccssco / max(glycol, 1e-9) > 100, (
        "the two d=3 grids differ by orders of magnitude in reference quality; "
        "giving them one shared number was the error"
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
    assert data["ccssco"]["delta"]["rms"] == pytest.approx(0.5442, abs=5e-4)
    assert data["glycol"]["delta"]["rms"] == pytest.approx(0.0002, abs=5e-4)
    # the count the auditor used to argue it cannot be pruned
    assert data["ccssco"]["delta"]["n_above"] >= 250
