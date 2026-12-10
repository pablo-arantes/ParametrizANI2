"""Pre-audit item 4: the separate 1-D fits, and what they were really made of.

These tests pin down, as assertions:

* ``joint_vs_separate.scan_indices`` **pins** every other torsion at a fixed
  angle -- the published "separate 1-D fits" are grid slices, not scans;
* every one of those training nodes is also in the evaluation set, so the
  published comparison scored the separate fit on a surface containing its
  own training lines (8% of the butanol grid);
* a relaxed 1-D scan is a different object: the unscanned torsions move by
  tens of degrees along it, and none of its points is a grid node, so its
  full-surface score is already a held-out score;
* the three multi-start selection rules do what they say, and the resulting
  points are accepted by ``fitting.build_fit_data`` in **both** design modes,
  including the ``shared``-mode instance-keying verification.

Everything that needs the ground-truth grids, the generated scan files, or a
chemistry backend skips cleanly without them.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MOLECULES = [("butanol", 2), ("ccssco", 3)]


def _grid(name: str):
    loader = pytest.importorskip(
        "benchmarks.ground_truth.loader", reason="loader unavailable"
    )
    try:
        return loader.load_ground_truth(name)
    except FileNotFoundError:
        pytest.skip(f"ground-truth grid {name!r} is not in this checkout")


def _scans(name: str, chain: bool = False):
    stem = f"relaxed_scans_v1chain_{name}" if chain else f"relaxed_scans_{name}"
    path = os.path.join(REPO, "reports", "data", f"{stem}.json")
    if not os.path.isfile(path):
        pytest.skip(
            f"{path} not generated; run "
            f"`python benchmarks/validation/relaxed_scans.py --molecule {name}"
            + (" --v1-chain`" if chain else "`")
        )
    with open(path) as fh:
        return json.load(fh)


def _unscanned(scans, dim):
    """``(n_angles, d-1)`` unscanned MM angles along one scan, in angle order."""
    rows = sorted(
        (r for r in scans["records"] if r["ok"] and r["dim"] == dim),
        key=lambda r: r["angle"],
    )
    return np.array(
        [[a for j, a in enumerate(r["angles_all_mm"]) if j != dim] for r in rows]
    )


# --------------------------------------------------------------------------
# the published "separate" fits are fixed slices
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,d", MOLECULES)
def test_published_separate_scan_pins_every_other_torsion(name, d):
    """``scan_indices`` keeps only nodes whose other angles equal the slice.

    This is the fixed-slice construction, asserted directly: along the
    returned "scan" the other ``d-1`` torsions do not move at all.  That is
    what makes the published separate fit a strawman -- v1 relaxes them.
    """
    from benchmarks.validation.joint_vs_separate import scan_indices
    from benchmarks.validation.relaxed_scans import minimum_slice

    gt = _grid(name)
    slice_at = minimum_slice(gt)
    target = np.asarray(gt.target, dtype=float)
    for dim in range(gt.d):
        rows = scan_indices(gt, dim, slice_at)
        assert rows.size > 1
        for k in range(gt.d):
            if k == dim:
                continue
            spread = np.ptp(target[rows, k])
            assert spread == 0.0, (
                f"{name} scan of dim {dim}: torsion {k} varies by {spread} deg"
            )
        # the scanned torsion covers the whole 1-D grid
        assert np.unique(target[rows, dim]).size == int(round(360 / gt.step_deg))


@pytest.mark.parametrize("name,d", MOLECULES)
def test_published_comparison_scored_on_its_own_training_nodes(name, d):
    """Every fixed-slice training node is also an evaluation node."""
    from benchmarks.validation.joint_vs_separate import scan_node_set
    from benchmarks.validation.relaxed_scans import minimum_slice

    gt = _grid(name)
    nodes = scan_node_set(gt, minimum_slice(gt))
    usable = set(int(i) for i in np.flatnonzero(gt.mask()))
    assert nodes.size > 0
    assert set(int(i) for i in nodes) <= usable
    frac = nodes.size / len(usable)
    assert frac > 0.0
    # butanol: 47 of 576 = 8.2%; ccssco: 52 of 5828 = 0.9%
    assert frac == pytest.approx({2: 0.082, 3: 0.0089}[d], rel=0.2)


# --------------------------------------------------------------------------
# a relaxed scan is a different object
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,d", MOLECULES)
def test_relaxed_scan_lets_the_other_torsions_move(name, d):
    """The defining property: the unscanned torsions are free, and they move.

    If this ever came out near zero the "relaxed" scans would be slices in
    disguise and the whole comparison would be void.
    """
    from parametrizani2.types import wrap_deg

    scans = _scans(name)
    origin = np.asarray(scans["slice_origin"], dtype=float)
    moved = []
    for dim in range(int(scans["d"])):
        rows = [r for r in scans["records"] if r["ok"] and r["dim"] == dim]
        assert rows, f"no ok records for dim {dim}"
        others = np.array(
            [[a for j, a in enumerate(r["angles_all_mm"]) if j != dim] for r in rows]
        )
        drift = np.abs(wrap_deg(others - np.delete(origin, dim)[None, :]))
        moved.append(float(np.max(drift)))
    assert max(moved) > 5.0, moved


@pytest.mark.parametrize("name,d", MOLECULES)
def test_relaxed_scan_holds_the_scanned_torsion(name, d):
    """The scanned torsion *is* held, to the grid's own 1 deg tolerance."""
    from parametrizani2.types import wrap_deg

    scans = _scans(name)
    worst = 0.0
    for r in scans["records"]:
        if not r["ok"]:
            continue
        got = float(r["angles_all_ref"][int(r["dim"])])
        worst = max(worst, abs(float(wrap_deg(got - float(r["angle"])))))
    assert worst <= 1.0 + 1e-6, worst


@pytest.mark.parametrize("name,d", MOLECULES)
def test_relaxed_training_points_are_not_grid_nodes(name, d):
    """So the relaxed fit's full-surface score is already held out."""
    from benchmarks.validation.joint_vs_separate_relaxed import training_overlap
    from benchmarks.validation.relaxed_scans import minimum_slice

    gt = _grid(name)
    scans = _scans(name)
    ov = training_overlap(gt, scans, minimum_slice(gt))
    assert ov["relaxed_training_nodes"] == 0
    assert ov["fixed_slice_training_nodes"] > 0


# --------------------------------------------------------------------------
# multi-start selection
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,d", MOLECULES)
def test_selection_rules(name, d):
    from benchmarks.validation.relaxed_scans import SELECTION_RULES, select_starts
    from parametrizani2.types import wrap_deg

    scans = _scans(name)
    n_expected = int(scans["d"]) * len(scans["scan_angles"])
    origin = np.asarray(scans["slice_origin"], dtype=float)

    for rule in SELECTION_RULES:
        chosen = select_starts(scans, rule=rule)
        assert len(chosen) == n_expected, (rule, len(chosen))

    assert all(
        r["start"] == 0 for r in select_starts(scans, rule="first").values()
    )

    pools: dict = {}
    for r in scans["records"]:
        if r["ok"]:
            pools.setdefault((r["dim"], r["angle"]), []).append(r)

    low = select_starts(scans, rule="lowest_e_ref")
    for key, rec in low.items():
        assert rec["e_ref"] == min(x["e_ref"] for x in pools[key])

    def drift(r):
        got = np.asarray(r["angles_all_mm"], dtype=float)
        keep = [j for j in range(got.size) if j != int(r["dim"])]
        return float(np.max(np.abs(wrap_deg(got[keep] - origin[keep]))))

    basin = select_starts(scans, rule="in_basin")
    for key, rec in basin.items():
        assert drift(rec) == pytest.approx(min(drift(x) for x in pools[key]))

    with pytest.raises(ValueError):
        select_starts(scans, rule="nonsense")


@pytest.mark.parametrize("name,d", MOLECULES)
@pytest.mark.parametrize("design_mode", ["nominal", "shared"])
def test_relaxed_points_are_fittable_in_both_design_modes(name, d, design_mode):
    """``build_fit_data`` accepts them, instance-keying verification included.

    ``shared`` mode cross-checks the instance list against the measured
    driven angles and raises on a mismatch, so this also asserts that the
    relaxed scans measured their instance angles on the geometry they claim.
    """
    from dataclasses import replace

    from benchmarks.validation.gtfit import instances_from_grid, specs_from_grid
    from benchmarks.validation.joint_vs_separate_relaxed import points_from_scans
    from parametrizani2 import fitting
    from parametrizani2.types import FitSettings

    gt = _grid(name)
    scans = _scans(name)
    base = replace(FitSettings(), design_mode=design_mode, angle_source="mm")
    specs = specs_from_grid(gt)
    inst = instances_from_grid(gt) if design_mode == "shared" else None
    by_dim = points_from_scans(scans)
    for dim, pts in sorted(by_dim.items()):
        data = fitting.build_fit_data(pts, specs, inst, base)
        assert data.n_points == len(pts)
        assert not data.n_dropped, data.n_dropped


# --------------------------------------------------------------------------
# v1's own protocol: the sequential warm-start chain
# --------------------------------------------------------------------------


@pytest.mark.record_pin
@pytest.mark.parametrize("name,d", MOLECULES)
def test_v1_chain_is_a_single_start_chain(name, d):
    scans = _scans(name, chain=True)
    assert scans["scan_mode"] == "v1-warm-start-chain"
    assert scans["n_starts"] == 1
    assert scans["v1_position_constraint"] == [0.05, 200.0]
    assert all(r["start"] == 0 for r in scans["records"])
    assert len(scans["records"]) == int(scans["d"]) * len(scans["scan_angles"])
    assert scans["n_ok"] == scans["n_points"]


@pytest.mark.parametrize("name,d", MOLECULES)
def test_v1_chain_profile_is_smoother_than_independent_starts(name, d):
    """What a warm-start chain buys: no basin hopping between scan points.

    The chain carries the previous angle's geometry forward, so the
    *unscanned* torsions move continuously along the scan.  Independent
    multi-start selection by lowest ``E_ref`` can put consecutive points in
    different basins, which puts a step in the profile the Fourier series
    then has to absorb.  Measured as the largest step between consecutive
    scan points.
    """
    from parametrizani2.types import wrap_deg

    chain = _scans(name, chain=True)
    indep = _scans(name)

    def worst_step(scans):
        out = 0.0
        for dim in range(int(scans["d"])):
            arr = _unscanned(scans, dim)
            if arr.shape[0] < 2:
                continue
            # wrap-around included: a scan is periodic in the scanned angle
            steps = np.abs(wrap_deg(np.diff(arr, axis=0)))
            out = max(out, float(np.max(steps)))
        return out

    chain_step = worst_step(chain)
    # multi-start by lowest E_ref: the rule used for the headline comparison
    from benchmarks.validation.relaxed_scans import select_starts

    sel = select_starts(indep, rule="lowest_e_ref")
    picked = {"d": indep["d"], "records": list(sel.values())}
    indep_step = worst_step(picked)
    assert chain_step < indep_step, (chain_step, indep_step)


# --------------------------------------------------------------------------
# coupling vs coverage
# --------------------------------------------------------------------------


def _fair(name: str):
    path = os.path.join(
        REPO, "reports", "data", f"joint_vs_separate_fair_{name}.json"
    )
    if not os.path.isfile(path):
        pytest.skip(f"{path} not generated")
    with open(path) as fh:
        res = json.load(fh)
    if "coupling_vs_coverage" not in res["design_modes"]["nominal"]:
        pytest.skip(f"{path} predates the coupling-vs-coverage control")
    return res


@pytest.mark.record_pin
@pytest.mark.parametrize("name,d", MOLECULES)
def test_joint_fit_on_the_scan_lines_is_a_real_control(name, d):
    """The control trains the joint fitter on the separate fits' own points.

    The decomposition is only meaningful if the joint fit on those points is
    well posed -- otherwise "joint fitting buys nothing" could just mean "the
    joint fit on two lines is rank deficient".  It is not: full rank, and a
    condition number far below ``cond_warn``.
    """
    res = _fair(name)
    for dm, r in res["design_modes"].items():
        e = r["coupling_vs_coverage"]["fixed_slice_lines"]
        assert e["n_training_points"] == r["budget_nodes"]
        assert e["rank"] == e["n_columns"]
        assert e["rank_deficient"] is False
        assert np.isfinite(e["joint_rmse_heldout"])


@pytest.mark.record_pin
@pytest.mark.parametrize("name,d", MOLECULES)
def test_in_nominal_mode_the_advantage_is_coverage_not_joint_fitting(name, d):
    """The null result, pinned.

    In ``nominal`` mode -- one parameter set per driven torsion, which is
    v1's basis -- fitting jointly on the separate fits' own points does not
    help: the coverage term is strictly larger than the joint-fitting term on
    every training set.  That is what the additive form predicts (no cross
    terms), and it is the finding that retires the coupling explanation.
    """
    res = _fair(name)
    r = res["design_modes"]["nominal"]
    cvc = r["coupling_vs_coverage"]
    checked = 0
    pairs = [
        ("fixed_slice_lines", r["separate_fixed_slice"]["rmse_heldout"],
         str(r["budget_nodes"])),
    ]
    key = f"multistart_{res['n_starts_in_scans']}"
    if "relaxed_multistart" in cvc and key in r["separate_relaxed"]:
        pairs.append((
            "relaxed_multistart",
            r["separate_relaxed"][key]["rmse_heldout"],
            str(cvc["relaxed_multistart"]["n_training_points"]),
        ))
    for ckey, sep, nb in pairs:
        if nb not in r["joint_by_budget"]:
            continue
        jsame = cvc[ckey]["joint_rmse_heldout"]
        jrand = r["joint_by_budget"][nb]["heldout"]["median"]
        joint_fitting = sep - jsame
        coverage = jsame - jrand
        assert coverage > joint_fitting, (ckey, joint_fitting, coverage)
        checked += 1
    assert checked >= 1


@pytest.mark.record_pin
@pytest.mark.parametrize("name,d", MOLECULES)
def test_in_shared_mode_joint_fitting_dominates(name, d):
    """The identifiability result: on the fixed-slice lines, joint wins big.

    ``shared`` mode puts several type quartets on one central bond, and a 1-D
    scan can only constrain their sum.  A joint fit on the *same* points can
    decompose it, so the joint-fitting term is large and positive -- an
    identifiability argument, not a coupling one.
    """
    res = _fair(name)
    r = res["design_modes"]["shared"]
    e = r["coupling_vs_coverage"]["fixed_slice_lines"]
    sep = r["separate_fixed_slice"]["rmse_heldout"]
    jrand = r["joint_by_budget"][str(r["budget_nodes"])]["heldout"]["median"]
    joint_fitting = sep - e["joint_rmse_heldout"]
    coverage = e["joint_rmse_heldout"] - jrand
    assert joint_fitting > 0.5, joint_fitting
    assert joint_fitting > coverage, (joint_fitting, coverage)


@pytest.mark.record_pin
@pytest.mark.parametrize("name,d", MOLECULES)
def test_cost_accounting_is_recorded_and_consistent(name, d):
    """Reference calls, not points, is the primary axis -- and it adds up."""
    res = _fair(name)
    gn = res["grid_n_starts"]
    assert gn >= 1
    assert res["cost_model"]["primary_axis"] == "equal_reference_calls"
    for dm, r in res["design_modes"].items():
        # a fixed slice reuses grid nodes, so it pays the grid's per-node cost
        s = r["separate_fixed_slice"]
        assert s["n_reference_calls"] == s["n_training_nodes"] * gn
        # a relaxed scan pays its own start count
        for tag, v in r["separate_relaxed"].items():
            starts = v["max_starts"] or 1
            assert v["n_reference_calls"] == v["n_training_points"] * starts
        # a joint point costs the grid's per-node cost
        for nb, j in r["joint_by_budget"].items():
            assert j["n_reference_calls"] == j["n_points"] * gn
        # every separate protocol is matched to a joint budget that exists
        for mtag, h in r["head_to_head"].items():
            assert str(h["joint_budget_equal_reference_calls"]) in \
                r["joint_by_budget"]
            assert str(h["joint_budget_equal_points"]) in r["joint_by_budget"]


# --------------------------------------------------------------------------
# E_MM variant: the scans' zeroing and the grid's field must agree
# --------------------------------------------------------------------------


def test_e_mm_zeroing_pairs_are_declared_not_assumed():
    from benchmarks.validation.linearity import E_MM_ZEROING

    assert E_MM_ZEROING["e_mm"] == "atom_indices"
    assert all(v in ("atom_indices", "atom_types") for v in E_MM_ZEROING.values())


def test_mismatched_zeroing_is_refused_before_any_compute():
    """A scan on one ``E_MM`` may not be scored against the other.

    The two zeroings differ by ~0.1 kcal/mol centred RMS on 1-butanol, which
    is the size of the joint-vs-separate effect, so pairing them wrongly
    would silently invert the verdict.  Both the generator and the comparison
    refuse it.
    """
    from benchmarks.validation.relaxed_scans import (
        ZEROING_CHOICES,
        _require_matching_e_mm,
        mm_kw,
    )

    assert set(ZEROING_CHOICES) == {"atom_indices", "atom_types"}
    _require_matching_e_mm("atom_indices", "e_mm")       # the matching pair
    with pytest.raises(ValueError, match="atom_indices"):
        _require_matching_e_mm("atom_types", "e_mm")
    with pytest.raises(ValueError, match="no declared zeroing"):
        _require_matching_e_mm("atom_indices", "e_mm_invented")
    with pytest.raises(ValueError):
        mm_kw("nonsense")
    # type-level zeroing IS the DESIGN 6.1 invariant, so a mismatch there is
    # a bug and must raise rather than warn
    assert mm_kw("atom_types")["on_zeroing_mismatch"] == "raise"
    assert mm_kw("atom_indices")["on_zeroing_mismatch"] == "warn"


@pytest.mark.parametrize("name,d", MOLECULES)
@pytest.mark.parametrize("chain", [False, True])
def test_comparison_refuses_a_scan_file_on_the_other_e_mm(name, d, chain):
    from benchmarks.validation.joint_vs_separate_relaxed import _require_same_e_mm

    scans = _scans(name, chain=chain)
    assert scans["mm_settings"]["zeroing"] == "atom_indices"
    _require_same_e_mm("scan", scans, "e_mm")
    with pytest.raises(ValueError, match="Regenerate"):
        _require_same_e_mm("scan", scans, "e_mm_types")


@pytest.mark.parametrize("name,d", MOLECULES)
def test_grid_identity_records_the_e_mm_field(name, d):
    from benchmarks.validation.linearity import grid_identity, load_grid

    _grid(name)  # skip cleanly when the grid is absent
    ident = grid_identity(name)
    assert ident["e_mm_field"] == "e_mm"
    assert ident["e_mm_zeroing"] == "atom_indices"
    assert "e_mm" in ident["e_mm_fields_present"]
    gt = load_grid(name)
    assert gt.meta["e_mm_field"] == "e_mm"
    with pytest.raises(KeyError):
        load_grid(name, e_mm_field="e_mm_not_there")


# --------------------------------------------------------------------------
# the relaxed scans are on the grid's own force field
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name,d", MOLECULES)
@pytest.mark.parametrize("chain", [False, True])
def test_scan_topology_matches_the_grid(name, d, chain):
    """Atom types and the torsion-instance list are the grid's own.

    Without this the fitted series from a relaxed scan would not be additively
    combinable with the grid's ``E_MM`` and the comparison would be measuring
    two force fields rather than two sampling strategies.
    """
    gt = _grid(name)
    scans = _scans(name, chain=chain)
    assert list(scans["atom_types"]) == list(gt.meta["atom_types"])
    assert [list(q) for q in scans["instances"]] == [
        list(q) for q in gt.meta["instances"]
    ]
    assert [list(q) for q in scans["dihedrals"]] == [
        list(q) for q in gt.meta["dihedrals"]
    ]


@pytest.mark.record_pin
@pytest.mark.parametrize("name,d", MOLECULES)
def test_recorded_topology_consistency_is_small(name, d):
    """The stored consistency check: ``E_MM`` reproduces the grid's.

    Generated by ``relaxed_scans.py --check-json``; the threshold is set an
    order of magnitude below the smallest effect the comparison reports
    (~0.1 kcal/mol), so a force-field mismatch would fail here rather than
    quietly bias the verdict.
    """
    path = os.path.join(REPO, "reports", "data", f"relaxed_scans_check_{name}.json")
    if not os.path.isfile(path):
        pytest.skip(f"{path} not generated")
    with open(path) as fh:
        chk = json.load(fh)
    assert chk["atom_types_match"] is True
    assert chk["instance_list_match"] is True
    assert chk["e_mm"]["rms_centred"] is not None
    assert chk["e_mm"]["rms_centred"] < 0.01, chk["e_mm"]
    assert chk["e_ref"]["rms_centred"] < 0.05, chk["e_ref"]
