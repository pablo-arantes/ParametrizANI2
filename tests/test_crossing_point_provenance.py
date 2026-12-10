"""Audit D 3: SUMMARY 2's provenance caveat misstates its own number.

`reports/SUMMARY.md:217-220` qualifies the crossing-point row with:

    *measured on the superseded grids and with **reduced term sets** so that
    fits can start below `2*d*nmax`*

Both halves of that are wrong, and the committed data says so.

**The numbers come from the full shipped term set.** SUMMARY quotes median
**12** (IQR 10-13, min 8) for d=1 and **14.5** (IQR 13-18, min 10) for d=2.
Those are the `gaff` cells -- periodicities {1,2,3,4,6}, the shipped basis --
in `reports/data/linearity_{butane,butanol}.json`. The IQR and min pin the
cell uniquely, so this is identification and not inference. No reduced term
set produced either headline number.

**What actually lets fits start below `2*d*nmax` is `n_min = 4`.** The study
set `n_min_used = 4` against a `published_n_min_2_d_nmax` of 10 / 20 / 30.
Production's default is `n_min = ceil(2.0 * n_free_params)` -- about
`4*d*nmax` -- and `2*d*nmax` is described in `driver.py:2267` as "the
parameter count itself", the hard minimum. So the study ran 5x below the hard
minimum by explicit override, and fitting at all is then possible only
because `term_search="greedy"` keeps a small subset of the basis. Nothing
about the *term set* was reduced; the *starting point count* was lowered.

**The caveat is also backwards about which direction reduction moves things.**
The reduced set `n123` = {1,2,3} is a different configuration that the
headline did not use, and where it differs it is mostly *lower*, not higher:
13.0 against 14.5 at d=2 and 20.5 against 21.0 at d=3. So reduced term sets
were neither used nor needed to get below `2*d*nmax`.

Suggested replacement, measured:

    *measured on the superseded grids, with `n_min = 4` -- five times below
    the `2*d*nmax` hard minimum -- so that fitting can begin before the
    parameter count is covered, which the greedy term search makes possible;
    it has not been redone on the rebuilt grids.*

`reports/SUMMARY.md` is coordinator-owned, so this file does not edit it.

Two neighbouring findings fall out of the same table and are pinned below:
D 4 (the quoted median is the best of four cells, and the shipped design mode
is worse) and D 5 (d=3 "not yet re-measured" is false -- it is 21.0).
"""

from __future__ import annotations

import json
import math
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: molecule -> (d, published 2*d*nmax)
MOLECULES = {"butane": (1, 10), "butanol": (2, 20), "ccssco": (3, 30)}


def _linearity(name: str):
    path = os.path.join(REPO, "reports", "data", f"linearity_{name}.json")
    if not os.path.exists(path):
        pytest.skip(f"reports/data/linearity_{name}.json not committed")
    with open(path) as fh:
        return json.load(fh)


def _cell(blob, config, mode, sampler):
    return blob["crossing"]["by_term_config"][config][mode][sampler][
        "n_beats_gaff2"
    ]


# --------------------------------------------------------------------------
# where 12 and 14.5 come from
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_d1_headline_is_the_full_gaff_term_set():
    """Median 12, IQR 10-13, min 8 identifies `gaff`/sobol uniquely."""
    cell = _cell(_linearity("butane"), "gaff", "nominal", "sobol")
    assert cell["median"] == 12.0
    assert cell["p25"] == 10.0
    assert cell["p75"] == pytest.approx(13.25)
    assert cell["min"] == 8
    assert cell["n_runs"] == 20
    assert cell["frac_never_crossed"] == 0.0
    # the reduced set gives a different number, so the cell is identified
    assert _cell(_linearity("butane"), "n123", "nominal", "sobol")["median"] == 13.0


@pytest.mark.record_pin
def test_the_d2_headline_is_the_full_gaff_term_set():
    """Median 14.5, IQR 13-18, min 10 identifies `gaff`/nominal/sobol."""
    cell = _cell(_linearity("butanol"), "gaff", "nominal", "sobol")
    assert cell["median"] == 14.5
    assert cell["p25"] == 13.0
    assert cell["p75"] == 18.0
    assert cell["min"] == 10
    assert cell["n_runs"] == 20
    assert cell["frac_never_crossed"] == 0.0


def test_the_gaff_config_is_the_shipped_basis():
    """"Reduced term sets" cannot describe the basis the headline used."""
    from parametrizani2.types import FitSettings

    assert FitSettings().periodicities == (1, 2, 3, 4, 6)
    for name in MOLECULES:
        blob = _linearity(name)
        configs = set(blob["crossing"]["by_term_config"])
        assert {"gaff", "n123", "n3fixed"} <= configs
        # nmax = 5 is the size of the shipped basis, and the published
        # 2*d*nmax is computed from it
        d, two_d_nmax = MOLECULES[name]
        rec = blob["crossing"]["by_term_config"]["gaff"]["nominal"]["sobol"]
        assert rec["nmax"] == 5 == len(FitSettings().periodicities)
        assert rec["published_n_min_2_d_nmax"] == two_d_nmax == 2 * d * 5


@pytest.mark.record_pin
def test_a_reduced_term_set_mostly_lowers_the_count_rather_than_enabling_it():
    """The caveat's mechanism is backwards as well as unused.

    `n123` = {1,2,3} is not what produced the headline, and where it differs
    it is mostly lower, so no reduction was needed to get below `2*d*nmax`.
    """
    d2_gaff = _cell(_linearity("butanol"), "gaff", "nominal", "sobol")["median"]
    d2_n123 = _cell(_linearity("butanol"), "n123", "nominal", "sobol")["median"]
    assert d2_gaff == 14.5 and d2_n123 == 13.0
    assert d2_n123 < d2_gaff

    d3_gaff = _cell(_linearity("ccssco"), "gaff", "nominal", "sobol")["median"]
    d3_n123 = _cell(_linearity("ccssco"), "n123", "nominal", "sobol")["median"]
    assert d3_gaff == 21.0 and d3_n123 == 20.5
    assert d3_n123 < d3_gaff


# --------------------------------------------------------------------------
# what actually enabled sub-2*d*nmax fitting
# --------------------------------------------------------------------------


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(MOLECULES))
def test_the_study_overrode_n_min_to_four(name):
    """`n_min = 4`, five to seven times below the hard minimum."""
    blob = _linearity(name)
    _d, two_d_nmax = MOLECULES[name]
    assert blob["crossing"]["n_min_used"] == 4
    assert blob["published_n_min_2_d_nmax"] == two_d_nmax
    assert 4 < two_d_nmax
    assert two_d_nmax / 4 >= 2.5


def test_production_would_have_required_far_more_points():
    """The default is `2 * n_free_params`, about `4*d*nmax`, not 4.

    So `n_min = 4` is the study's own override and the thing that let fits
    start below the parameter count.
    """
    from parametrizani2.driver import ActiveLoopSettings

    s = ActiveLoopSettings()
    assert s.n_min is None, "the default is derived, not a literal"
    assert s.n_min_factor == 2.0

    # with the shipped basis at d=2, n_free_params is 2*d*nmax = 20, so the
    # default n_min is about 40 -- ten times what the study used
    for n_free_params, expect in ((10, 20), (20, 40), (30, 60)):
        assert math.ceil(s.n_min_factor * n_free_params) == expect


def test_the_greedy_search_is_what_makes_four_points_fittable():
    """`n_free_params` is the full basis, but the kept subset is smaller.

    `driver.py` says `n_free_params` "is the **full** basis size, not the
    size of the subset the greedy search happens to keep". With 71 shared
    columns on 1-butanol and 4 points in hand, only the search makes the fit
    well posed at all.
    """
    import inspect

    from parametrizani2.driver import ProductionFitter
    from parametrizani2.types import FitSettings

    assert FitSettings().term_search == "greedy"
    doc = inspect.getdoc(ProductionFitter) or ""
    assert "greedy search happens to keep" in " ".join(doc.split())

    full = _linearity("butanol")["n_min_for_full_basis"]
    assert full["nominal"]["full_basis_columns"] == 21
    assert full["shared"]["full_basis_columns"] == 71
    # fitting the full basis under 5-fold CV would need 27 / 89 points
    assert full["nominal"]["n_min_at_n_folds_5"] == 27
    assert full["shared"]["n_min_at_n_folds_5"] == 89
    assert full["shared"]["published_n_min"] == 20
    # the study ran at 4, which is 22x below the shared full-basis figure
    assert full["shared"]["n_min_at_n_folds_5"] / 4 > 20


# --------------------------------------------------------------------------
# D 4 and D 5, which the same table settles
# --------------------------------------------------------------------------


def test_the_quoted_d2_median_is_the_best_of_four_cells():
    """Audit D 4: and `shared`, the shipped default, is worse.

    The table in SUMMARY 2 names no cell, so 14.5 reads as "the" number.
    """
    blob = _linearity("butanol")
    cells = {
        (mode, sampler): _cell(blob, "gaff", mode, sampler)["median"]
        for mode in ("nominal", "shared")
        for sampler in ("sobol", "grid-random")
    }
    assert cells == {
        ("nominal", "sobol"): 14.5,
        ("nominal", "grid-random"): 17.0,
        ("shared", "sobol"): 16.0,
        ("shared", "grid-random"): 18.0,
    }
    assert min(cells.values()) == 14.5
    # the shipped design mode is 1.5 points worse at the same sampler
    assert cells[("shared", "sobol")] == 16.0
    from parametrizani2.types import FitSettings

    assert FitSettings().design_mode == "shared"


@pytest.mark.record_pin
def test_the_d1_median_ties_rather_than_being_uniquely_best():
    """Not every row has the same problem: at d=1 three of four cells give 12."""
    blob = _linearity("butane")
    cells = [
        _cell(blob, "gaff", mode, sampler)["median"]
        for mode in ("nominal", "shared")
        for sampler in ("sobol", "grid-random")
    ]
    assert sorted(cells) == [12.0, 12.0, 12.0, 13.0]


@pytest.mark.record_pin
def test_d3_is_measured_so_not_yet_re_measured_is_false():
    """Audit D 5: 21.0, at the same status as 12 and 14.5.

    SUMMARY 2's d=3 cell says "not yet re-measured", which suppresses the
    only third point of the scaling statement the same section makes.
    """
    cell = _cell(_linearity("ccssco"), "gaff", "nominal", "sobol")
    assert cell["median"] == 21.0
    assert cell["p25"] == pytest.approx(18.5)
    assert cell["p75"] == pytest.approx(24.5)
    assert cell["min"] == 11
    assert cell["n_runs"] == 20
    assert cell["frac_never_crossed"] == 0.0
    # same config, same sampler, same run count as the two published cells
    for name in ("butane", "butanol"):
        assert _cell(_linearity(name), "gaff", "nominal", "sobol")[
            "n_runs"
        ] == cell["n_runs"]


@pytest.mark.record_pin
def test_the_three_measured_medians_in_one_place():
    """12 / 14.5 / 21.0 -- the scaling statement, with its third point."""
    medians = {
        name: _cell(_linearity(name), "gaff", "nominal", "sobol")["median"]
        for name in MOLECULES
    }
    assert medians == {"butane": 12.0, "butanol": 14.5, "ccssco": 21.0}
    # d=1 -> d=2 is 1.21x and d=2 -> d=3 is 1.45x, against 2x for linear
    assert medians["butanol"] / medians["butane"] == pytest.approx(1.208, abs=5e-4)
    assert medians["ccssco"] / medians["butanol"] == pytest.approx(1.448, abs=5e-4)
