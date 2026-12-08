"""``mm_mode`` is still ``"relaxed"``, and the butane measurement says why.

Audit finding A-P1 asks which of two definitions of ``E_MM`` is less wrong.
``benchmarks/validation/mm_mode_butane.py`` measured that on butane and
``reports/data/mm_mode_butane.json`` records the answer; the owner's decision
of 2026-11-23 (DESIGN 11.1) has **not** been revisited.  So production
behaviour is pinned here: a later change of default has to delete or edit a
test that says, in its own name, that it is pinning one.

The second half of the file guards the measurement record itself.  A fragment
under ``reports/changes/`` quotes numbers out of that JSON, and the JSON quotes
the published floor out of ``reports/data/floor_definition.json``.  If the
floor definition moves again, the ratios in the fragment become wrong silently,
so the cross-reference is asserted rather than trusted.  Both halves skip
cleanly when the measurement has not been run in this checkout.
"""

from __future__ import annotations

import json
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(REPO, "reports", "data", "mm_mode_butane.json")
FLOORS = os.path.join(REPO, "reports", "data", "floor_definition.json")


# --------------------------------------------------------------------------
# the default, pinned
# --------------------------------------------------------------------------


def test_mmsettings_default_mm_mode_is_relaxed():
    """DESIGN 11.1, decided 2026-11-23, and not revisited by the measurement."""
    from parametrizani2.mm import MMSettings

    assert MMSettings().mm_mode == "relaxed"


def test_cli_default_mm_mode_still_translates_to_relaxed():
    from parametrizani2 import cli
    from parametrizani2.mm import _CLI_MM_MODES

    args = cli.build_parser().parse_args(
        ["fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3"]
    )
    assert _CLI_MM_MODES[args.mm_mode] == "relaxed"


def test_both_modes_are_still_offered():
    """The measurement is only useful while both options remain available."""
    from parametrizani2.mm import MMSettings

    assert MMSettings(mm_mode="single_point_at_reference").mm_mode == (
        "single_point_at_reference"
    )
    with pytest.raises(ValueError, match="mm_mode"):
        MMSettings(mm_mode="relax")  # the CLI spelling, not the module's


def test_the_mm_stage_factory_default_is_relaxed():
    """The stage factory the CLI discovers defaults to the approved mode."""
    import inspect

    from parametrizani2.mm import _CLI_MM_MODES, make_mm_engine

    default = inspect.signature(make_mm_engine).parameters["mm_mode"].default
    assert _CLI_MM_MODES[default] == "relaxed"


# --------------------------------------------------------------------------
# the measurement record
# --------------------------------------------------------------------------

needs_record = pytest.mark.skipif(
    not os.path.exists(RECORD),
    reason="the butane mm_mode measurement has not been run in this checkout",
)


@pytest.fixture(scope="module")
def record():
    with open(RECORD) as fh:
        return json.load(fh)


@needs_record
def test_record_is_self_describing(record):
    assert record["generated_by"].endswith("mm_mode_butane.py")
    assert record["molecule"] == "butane"
    assert record["mm_mode_default_unchanged"] == "relaxed"
    assert record["n_usable_nodes"] == 36


@needs_record
def test_the_quoted_published_floor_is_the_one_floor_definition_publishes(record):
    """The ratios in the fragment are to the *current* floor, so check it."""
    if not os.path.exists(FLOORS):
        pytest.skip("reports/data/floor_definition.json is not in this checkout")
    with open(FLOORS) as fh:
        floors = json.load(fh)
    published = floors["molecules"]["butane"]["shared"]["basis_minimum"]["rmse"]
    assert record["published_floor_basis_minimum"] == pytest.approx(
        published, rel=0, abs=1e-15
    )


@needs_record
def test_the_harness_reproduces_the_grids_own_e_mm(record):
    """Nothing else in the record is worth reading if this is not ~zero."""
    repro = record["reproduction"][
        "index_single_point_at_geom_mm_minus_stored_index_e_mm"
    ]
    assert repro["abs_max"] < 1e-5


@needs_record
def test_the_measured_strain_is_above_the_mm_minimum_at_every_node(record):
    """A negative value would mean the grid's MM minimization missed a minimum."""
    strain = record["inconsistency_and_strain"]["mm_strain_above_the_minimum"]
    assert strain["n_nodes_below_the_minimum"] == 0
    assert strain["type_level"]["min"] > 0.0


@needs_record
def test_the_record_still_says_the_strain_is_the_larger_error(record):
    """The finding the recommendation rests on, as an assertion.

    If a future regeneration of the sidecar or the grids flips this, the
    recommendation to keep ``mm_mode="relaxed"`` has to be revisited, and this
    test is where that shows up.
    """
    inc = record["inconsistency_and_strain"]
    sidecar = inc["i_sidecar_reminimisation"]["stats"]
    strain = inc["ii_relaxed_vs_reference_geometry"]["stats"]
    # the strain is larger both uncentred (median) and centred (the part no
    # fitted constant can absorb)
    assert strain["median"] > sidecar["abs_max"]
    assert strain["centred_rms"] > sidecar["centred_rms"]


@needs_record
def test_the_floor_gets_looser_at_the_reference_geometry(record):
    shared = record["floors"]["shared"]
    published = shared["published_relaxed_typelevel_sidecar"]["basis_minimum"]
    at_ref = shared["single_point_at_reference"]["basis_minimum"]
    assert at_ref["rmse_scored_against_ani"] > published["rmse_scored_against_ani"]
    # ... while the conditioning gets better, which is the counterweight the
    # fragment reports rather than hides
    assert at_ref["cond"] < published["cond"]


@needs_record
def test_the_d1_v1_regression_is_still_exact(record):
    """butane is the ``d = 1`` molecule, so this is the grid most at risk."""
    v1 = record["v1_regression"]
    if v1.get("status") != "run":
        pytest.skip(v1.get("reason", "v1 reference data not available"))
    assert v1["passes"]
    assert v1["worst_delta_overall_now"] <= 1e-6
    assert v1["worst_delta_overall_now"] == v1["worst_delta_overall_frozen"]
    for name, row in v1["vs_frozen"].items():
        assert row["best_rmse_abs_change"] == 0.0, name
        assert row["max_abs_coeff_change"] == 0.0, name
        assert row["max_abs_per_run_rmse_change"] == 0.0, name
