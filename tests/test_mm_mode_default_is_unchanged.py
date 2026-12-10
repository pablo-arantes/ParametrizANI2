"""``mm_mode`` is still ``"relaxed"``, and the butane measurement says why.

Audit finding A-P1 asks which of two definitions of ``E_MM`` is less wrong.
``benchmarks/validation/mm_mode_butane.py`` measured that on butane and
``reports/data/mm_mode_butane.json`` records the answer; the owner's decision
of 2026-11-23 (DESIGN 11.1) has **not** been revisited.  So production
behaviour is pinned here: a later change of default has to delete or edit a
test that says, in its own name, that it is pinning one.

The second half of the file guards the measurement record itself.  A fragment
under ``reports/changes/`` quotes numbers out of that JSON, and the JSON quotes
the published floor it normalises its ratios against.  If that floor moves, the
ratios in the fragment become wrong silently, so the cross-reference is
asserted rather than trusted.  Both halves skip cleanly when the measurement
has not been run in this checkout.

**The floor those ratios are against is now a historical one** (A-P1, fixed
2026-12-08).  The two ``mm_mode`` records measure the type-level sidecar's
re-minimisation displacement as their quantity (i), and that displacement no
longer exists: ``type_level_emm.py`` now single-points at ``geom_mm``, so (i)
is identically zero and these records **cannot be regenerated** -- rerunning
the harness would measure a quantity the benchmark no longer has.  They are
therefore frozen pre-A-P1 measurements, and the cross-reference is pinned at
both ends: the record must still quote the floor that was published when it was
taken (:data:`PRE_AP1_SHARED_FLOORS`), and ``floor_definition.json`` must now
publish the post-fix floor (:data:`POST_AP1_SHARED_FLOORS`).  Pinning both is
strictly more than pinning one, and it makes the staleness explicit instead of
letting a reader assume the ratios are current.  See
``reports/changes/ap1_sidecar.md``.

The third part does the same for **butanol** (``reports/data/mm_mode_butanol.json``,
the same harness run with ``--molecule butanol``), which is where the decision
is actually made: butane's absolute numbers are too small to matter, and three
of its findings do not survive on a grid that has a non-driven rotamer.  Those
three reversals are pinned here too, with the direction they actually came out
in, so that a later regeneration cannot quietly restore the butane story.
"""

from __future__ import annotations

import json
import os

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORD = os.path.join(REPO, "reports", "data", "mm_mode_butane.json")
BUTANOL = os.path.join(REPO, "reports", "data", "mm_mode_butanol.json")
FLOORS = os.path.join(REPO, "reports", "data", "floor_definition.json")

#: The ``shared`` basis minimum as published when the two ``mm_mode`` records
#: were measured, i.e. with the type-level sidecar still re-minimising.  Every
#: "x the floor" ratio in ``reports/changes/ap1_mm_mode_{butane,butanol}.md``
#: is against these, so they are what the frozen records must still quote.
PRE_AP1_SHARED_FLOORS = {
    "butane": 0.0041950298910432135,
    "butanol": 0.20848411962364335,
}

#: The same floors after A-P1 was fixed (the sidecar is a single point at
#: ``geom_mm``), which is what ``floor_definition.json`` published until the
#: branch-consistency fix of 2026-12-09.  Now pinned against that fix's
#: ``superseded`` stage (``reports/data/branch_consistent_floors.json``), which
#: re-measures exactly this surface, so the history cannot drift either.
POST_AP1_SHARED_FLOORS = {
    "butane": 0.0038684826653928557,
    "butanol": 0.20243576096284266,
}

#: What ``floor_definition.json`` publishes since 2026-12-09: every grid's
#: ``E_MM`` is the lowest restrained minimum at its node
#: (``benchmarks/ground_truth/branch_consistent_emm.py``), and the type-level
#: sidecar is single-pointed on the CPU platform.  butane had no improvable
#: node, so it moved by the platform switch alone (+1.9e-7); 1-butanol moved
#: by the branch fix (-0.0147).
POST_BRANCH_SHARED_FLOORS = {
    "butane": 0.0038686764207223395,
    "butanol": 0.18771326252200443,
}

#: What ``floor_definition.json`` publishes since 2026-12-10: the reference
#: side is branch-consistent too (the fourth floor change,
#: ``benchmarks/ground_truth/branch_consistent_eref.py``). 1-butanol had one
#: reference node replaced (-0.00049); butane had none. Both values are also
#: ~1e-12 away from :data:`POST_BRANCH_SHARED_FLOORS` on the *unchanged*
#: surface (butane 8.6e-13, 1-butanol 1.5e-13): the same grid, refitted
#: after the ``audit`` merges of 2026-12-09/10, gives that much round-off.
POST_EREF_SHARED_FLOORS = {
    "butane": 0.003868676421583819,
    "butanol": 0.18722587729962684,
}

BRANCH_FLOORS = os.path.join(REPO, "reports", "data", "branch_consistent_floors.json")
EREF_FLOORS = os.path.join(REPO, "reports", "data", "branch_consistent_eref_floors.json")


def _assert_floor_history(name, published):
    """``floor_definition.json`` is post-eref-fix; the two fixes' records hold the rest.

    Until 2026-12-10 ``published`` was pinned to
    :data:`POST_BRANCH_SHARED_FLOORS`. That value is now pinned on the
    fourth change's ``before`` stage, which re-measures the same surface.
    """
    assert published == pytest.approx(
        POST_EREF_SHARED_FLOORS[name], rel=0, abs=1e-15
    )
    if os.path.exists(EREF_FLOORS):
        with open(EREF_FLOORS) as fh:
            stages = json.load(fh)["grids"][name]["stages"]
        # the same surface as POST_BRANCH, refitted after the audit merges:
        # measured 8.6e-13 (butane) and 1.5e-13 (1-butanol) apart
        assert stages["before"]["shared_floor"]["rmse"] == pytest.approx(
            POST_BRANCH_SHARED_FLOORS[name], rel=0, abs=1e-12
        )
        assert stages["after"]["shared_floor"]["rmse"] == pytest.approx(
            POST_EREF_SHARED_FLOORS[name], rel=0, abs=1e-15
        )
    if os.path.exists(BRANCH_FLOORS):
        with open(BRANCH_FLOORS) as fh:
            stages = json.load(fh)["grids"][name]["stages"]
        assert stages["superseded"]["shared_floor"]["rmse"] == pytest.approx(
            POST_AP1_SHARED_FLOORS[name], rel=0, abs=1e-15
        )
        assert stages["branch_fix"]["shared_floor"]["rmse"] == pytest.approx(
            POST_BRANCH_SHARED_FLOORS[name], rel=0, abs=1e-15
        )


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


@pytest.mark.record_pin
@needs_record
def test_record_is_self_describing(record):
    assert record["generated_by"].endswith("mm_mode_butane.py")
    assert record["molecule"] == "butane"
    assert record["mm_mode_default_unchanged"] == "relaxed"
    assert record["n_usable_nodes"] == 36


@pytest.mark.record_pin
@needs_record
def test_the_quoted_floor_is_the_pre_ap1_one_and_the_current_one_moved(record):
    """Both ends of a now-historical cross-reference, pinned.

    The record's ratios are against the floor published before A-P1 was fixed,
    and it cannot be regenerated (its quantity (i) no longer exists), so what
    is asserted is: the record still quotes the pre-fix floor, *and*
    ``floor_definition.json`` now publishes the post-fix one, *and* the fix
    made the floor tighter.  A silent drift at either end fails here.
    """
    assert record["published_floor_basis_minimum"] == pytest.approx(
        PRE_AP1_SHARED_FLOORS["butane"], rel=0, abs=1e-15
    )
    if not os.path.exists(FLOORS):
        pytest.skip("reports/data/floor_definition.json is not in this checkout")
    with open(FLOORS) as fh:
        floors = json.load(fh)
    published = floors["molecules"]["butane"]["shared"]["basis_minimum"]["rmse"]
    _assert_floor_history("butane", published)
    # butane had no improvable node: the 2026-12-09 change moved it by the
    # sidecar's platform switch only, and the fourth change replaced no node
    assert abs(published - POST_AP1_SHARED_FLOORS["butane"]) < 1e-6
    assert published < record["published_floor_basis_minimum"], (
        "single-pointing the sidecar at geom_mm is supposed to TIGHTEN the "
        "butane floor; it did not"
    )


@pytest.mark.record_pin
@needs_record
def test_the_harness_reproduces_the_grids_own_e_mm(record):
    """Nothing else in the record is worth reading if this is not ~zero."""
    repro = record["reproduction"][
        "index_single_point_at_geom_mm_minus_stored_index_e_mm"
    ]
    assert repro["abs_max"] < 1e-5


@pytest.mark.record_pin
@needs_record
def test_the_measured_strain_is_above_the_mm_minimum_at_every_node(record):
    """A negative value would mean the grid's MM minimization missed a minimum."""
    strain = record["inconsistency_and_strain"]["mm_strain_above_the_minimum"]
    assert strain["n_nodes_below_the_minimum"] == 0
    assert strain["type_level"]["min"] > 0.0


@pytest.mark.record_pin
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


@pytest.mark.record_pin
@needs_record
def test_the_floor_gets_looser_at_the_reference_geometry(record):
    shared = record["floors"]["shared"]
    published = shared["published_relaxed_typelevel_sidecar"]["basis_minimum"]
    at_ref = shared["single_point_at_reference"]["basis_minimum"]
    assert at_ref["rmse_scored_against_ani"] > published["rmse_scored_against_ani"]
    # ... while the conditioning gets better, which is the counterweight the
    # fragment reports rather than hides
    assert at_ref["cond"] < published["cond"]


@pytest.mark.record_pin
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


# --------------------------------------------------------------------------
# the butanol measurement record: the test butane could not be
# --------------------------------------------------------------------------

needs_butanol = pytest.mark.skipif(
    not os.path.exists(BUTANOL),
    reason="the butanol mm_mode measurement has not been run in this checkout",
)


@pytest.fixture(scope="module")
def butanol():
    with open(BUTANOL) as fh:
        return json.load(fh)


@pytest.mark.record_pin
@needs_butanol
def test_one_harness_measured_both_molecules(butanol):
    """Not a fork of the butane script -- the same file, parameterised.

    Six of this project's defects are traceable to two implementations of one
    quantity.  A butanol record produced by a *copy* of the butane harness
    would be a seventh, so the record is asserted to name the same generator.
    """
    assert butanol["generated_by"].endswith("mm_mode_butane.py")
    assert butanol["molecule"] == "butanol"
    assert butanol["mm_mode_default_unchanged"] == "relaxed"
    assert butanol["n_usable_nodes"] == 576


@needs_butanol
def test_the_butane_entry_point_of_that_harness_still_defaults_to_butane():
    """Parameterising it must not have moved the default molecule."""
    from benchmarks.validation import mm_mode_butane as harness

    assert harness.MOLECULE == "butane"
    assert sorted(harness.MOLECULES) == ["butane", "butanol"]
    assert harness.MOLECULES["butane"].published_floor == harness.PUBLISHED_FLOOR
    # the d = 1 v1 regression belongs to butane and is not claimed for butanol
    assert harness.MOLECULES["butane"].v1_regression is True
    assert harness.MOLECULES["butanol"].v1_regression is False


@pytest.mark.record_pin
@needs_butanol
def test_the_quoted_butanol_floor_is_the_pre_ap1_one_and_was_reproduced(butanol):
    """As for butane: the record is pre-A-P1 at one end, current at the other.

    The internal check still bites unchanged -- the harness reproduced the
    floor it quoted, which is what made its other rows comparable -- because
    both sides of it are frozen record values.
    """
    assert butanol["published_floor_basis_minimum"] == pytest.approx(
        PRE_AP1_SHARED_FLOORS["butanol"], rel=0, abs=1e-15
    )
    # the harness reproduced the floor it quoted, which is what makes the
    # other rows of the frozen record comparable at all
    measured = butanol["floors"]["shared"]["published_relaxed_typelevel_sidecar"][
        "basis_minimum"
    ]["rmse_scored_against_ani"]
    assert measured == pytest.approx(
        butanol["published_floor_basis_minimum"], rel=0, abs=1e-15
    )
    if not os.path.exists(FLOORS):
        pytest.skip("reports/data/floor_definition.json is not in this checkout")
    with open(FLOORS) as fh:
        floors = json.load(fh)
    published = floors["molecules"]["butanol"]["shared"]["basis_minimum"]["rmse"]
    _assert_floor_history("butanol", published)
    # and the branch-consistency fix tightened it again, and the fourth
    # change (one reference node) once more
    assert published < POST_AP1_SHARED_FLOORS["butanol"]
    assert published < POST_BRANCH_SHARED_FLOORS["butanol"]
    assert published < butanol["published_floor_basis_minimum"], (
        "single-pointing the sidecar at geom_mm is supposed to TIGHTEN the "
        "butanol floor; it did not"
    )


@pytest.mark.record_pin
@needs_butanol
def test_the_butanol_harness_reproduces_the_grids_own_e_mm(butanol):
    """``geom_mm`` IS the index-level restrained minimum, to float32 precision.

    The tolerance is looser than butane's because the quantity is a sum over
    a larger molecule's terms at coordinates stored as float32, not because
    anything here is less exact: the measured value is ~9e-6.
    """
    repro = butanol["reproduction"][
        "index_single_point_at_geom_mm_minus_stored_index_e_mm"
    ]
    assert repro["abs_max"] < 1e-4


@pytest.mark.record_pin
@needs_butanol
def test_the_butanol_strain_is_above_the_mm_minimum_at_every_node(butanol):
    strain = butanol["inconsistency_and_strain"]["mm_strain_above_the_minimum"]
    assert strain["n_nodes_below_the_minimum"] == 0
    assert strain["type_level"]["min"] > 0.0


@pytest.mark.record_pin
@needs_butanol
def test_butanol_confirms_that_the_strain_is_the_larger_error(butanol):
    """Butane's headline finding, re-measured where the numbers are big.

    On butanol the same comparison is not a ratio against a 0.004 floor but
    1.28 kcal/mol of strain against 0.126 of inconsistency, so if this ever
    flips the recommendation has to be revisited.
    """
    inc = butanol["inconsistency_and_strain"]
    sidecar = inc["i_sidecar_reminimisation"]["stats"]
    strain = inc["ii_relaxed_vs_reference_geometry"]["stats"]
    assert strain["median"] > sidecar["abs_max"]
    assert strain["centred_rms"] > sidecar["centred_rms"]
    # and the auditor's own butanol number is reproduced, not rescaled
    assert sidecar["sd"] == pytest.approx(butanol["auditor"]["sd"], abs=0.002)
    assert sidecar["max_abs_centred"] == pytest.approx(
        butanol["auditor"]["max_dev"], abs=0.002
    )


@pytest.mark.record_pin
@needs_butanol
def test_the_butanol_floor_gets_looser_at_the_reference_geometry(butanol):
    shared = butanol["floors"]["shared"]
    published = shared["published_relaxed_typelevel_sidecar"]["basis_minimum"]
    at_ref = shared["single_point_at_reference"]["basis_minimum"]
    assert at_ref["rmse_scored_against_ani"] > published["rmse_scored_against_ani"]
    assert at_ref["cond"] < published["cond"]
    # the part butane could not show: the gap is chemically meaningful here,
    # not 0.006 kcal/mol
    assert (
        at_ref["rmse_scored_against_ani"] - published["rmse_scored_against_ani"]
    ) > 0.1


@pytest.mark.record_pin
@needs_butanol
def test_butanol_overturns_butanes_87_percent_absorbable_strain(butanol):
    """The first reversal: at ``d = 2`` the series cannot swallow the strain.

    Butane's strain was 87% a smooth function of its one driven angle, which
    is why a 0.093 centred-RMS strain cost its floor only 0.0057.  Butanol
    has a non-driven rotamer that switches branch between adjacent nodes, and
    less than half of its strain is absorbable by the additive cosine series
    a force field can actually export.
    """
    proj = butanol["strain_absorbability"]["projections"]["target/additive"]
    assert proj["absorbed_fraction_of_rms"] < 0.6
    # the unabsorbable remainder is itself larger than the published floor
    assert proj["residual_rms"] > butanol["published_floor_basis_minimum"]


@pytest.mark.record_pin
@needs_butanol
def test_butanol_overturns_butanes_integrability_reversal(butanol):
    """The second reversal, and the one that could have changed the verdict.

    On butane ``single_point_at_reference`` exported a dramatically healthier
    field (cancellation 9.4x -> 0.3x, max|PK| 10.96 -> 0.56).  On butanol the
    production path's automatic ridge has already brought cancellation to
    5x -- that export runs at 300 K (``reports/data/item9b_md_butanol.json``,
    leg ``fitted_ridge``) -- and evaluating at the reference geometry buys
    little while making the largest exported amplitude *bigger*.  Pinned in
    the direction it actually came out.
    """
    shared = butanol["floors"]["shared"]
    published = shared["published_relaxed_typelevel_sidecar"]["production_fit"]
    at_ref = shared["single_point_at_reference"]["production_fit"]
    assert published["cancellation_ratio"] < 10.0
    assert at_ref["cancellation_ratio"] > 1.0
    assert at_ref["max_abs_pk"] > published["max_abs_pk"]


@pytest.mark.record_pin
@needs_butanol
def test_butanol_can_switch_branch_and_does(butanol):
    """The third thing butane structurally could not measure.

    Butane's grid records ``n_nondriven_rotamers: 0``, so its near-zero MM
    hysteresis and its smooth strain were structural, not evidence.  Butanol
    has one non-driven rotamer, the two sides sit on different branches of it
    at some nodes, and the strain is larger at exactly those nodes.
    """
    nb = butanol["nondriven_branches"]
    assert nb["n_nondriven_rotamers"] == 1
    assert nb["ref_vs_mm"]["n_nodes_on_different_branches"] > 0
    split = nb["strain_split_by_branch_mismatch"]
    assert split["different_branch"]["median"] > split["same_branch"]["median"]
    # and the branch moves between grid-adjacent nodes, which is what makes
    # the strain unabsorbable
    switches = nb["adjacent_node_branch_switches"]["per_side"]["mm"]
    assert sum(v["n_branch_switches"] for v in switches.values()) > 0


@pytest.mark.record_pin
@needs_butanol
def test_the_butanol_record_does_not_claim_the_d1_v1_regression(butanol):
    """The v1 claim is the ``d = 1`` grid's; butanol must not appear to carry it."""
    assert butanol["v1_regression"]["status"] == "skipped"
