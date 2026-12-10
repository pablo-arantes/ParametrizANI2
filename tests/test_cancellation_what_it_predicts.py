"""Audit item 4, second half: what the cancellation ratio predicts, and what it does not.

The audit's charge: the ratio "has a false negative on the project's own
declared failure (acetanilide ridged, 9.63, no warning) and three false
positives, and does not predict force magnitude (ccssco raw: 204 kcal/mol/A
at a ratio of 18.2)".  ``benchmarks/validation/cancellation_invariance.py``
re-measured every leg with a recorded MD outcome under the current code and
set the ratio beside direct force diagnostics.  What it found, and what these
tests hold the record to:

* **The severe tier (> 100) separates every recorded blow-up from every
  integrable export**, 3 of 3 and 0 false alarms in 14, with a 37x gap
  (16.0 is the worst integrable, 590 the mildest blow-up; 13 / 30x / 18.4 /
  559 before the 2026-12-09 regeneration, which also gave butane's current
  export a recorded outcome; 28.8x, 19.8 and 570 since the 2026-12-10 one).
* **The warn tier (10-100) has no recorded failure in it.**  Its four
  members -- all *unregularised* fits production never ships -- integrate
  and are thermally faithful at the corrected 5 ps equilibration.
* **The "false negative" was a 0.5 ps verdict**, retracted by SUMMARY -1;
  at 5 ps acetanilide's ridged export is faithful.
* **Force magnitude at the sampled geometries does not predict blow-up at
  all** -- acetanilide's raw exports put ~500 kcal/mol/A on an atom and
  integrate; glycol's puts 133 and explodes -- so the audit's observation is
  true and is not a defect of the ratio.  (On 2026-12-09 the *recorded*
  force at the MD start node separated the three blow-ups, by 1.06x; since
  the 2026-12-10 regeneration it does not, 0.19; see the test.)  No
  fit-time force diagnostic
  separates the blow-ups as widely as the ratio does, which is why none was
  added to ``FitResult``.

These are **record checks** against ``reports/data/cancellation_invariance.json``:
they cannot fail from a code change, only from the record changing.  That is
deliberate -- the grids are being regenerated, and when the file is re-run the
conclusions must be re-read rather than inherited.  They pin structure
(orderings, separations, tiers), not the cells.  The one live test is the
gradient the force diagnostics are built on.
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data", "cancellation_invariance.json")

#: the diagnostics a fit could compute from its own data, without building a
#: topology or running a minimiser
FIT_TIME = (
    "max_abs_pk",
    "torque_max_kcal_per_rad",
    "torque_over_target_gradient",
    "correction_gradient_over_target_gradient",
    "cartesian_force_max_kcal_per_A",
    "cartesian_force_node0_kcal_per_A",
)


def _data():
    if not os.path.exists(DATA):
        pytest.skip("reports/data/cancellation_invariance.json not built")
    with open(DATA) as fh:
        return json.load(fh)


def _rows():
    return _data()["remeasure"]["rows"]


def _row(mol, leg):
    for r in _rows():
        if r["molecule"] == mol and r["leg"] == leg:
            return r
    raise AssertionError(f"no row {mol}/{leg}")


# --------------------------------------------------------------------------
# the live test
# --------------------------------------------------------------------------


def test_the_dihedral_gradient_matches_finite_differences():
    """The force diagnostics are only as good as this gradient."""
    from benchmarks.validation.cancellation_invariance import _dihedral_and_gradient
    from parametrizani2.topology import measure_dihedrals

    rng = np.random.default_rng(20261209)
    x = rng.normal(scale=1.5, size=(8, 3))
    quads = np.array([[0, 1, 2, 3], [4, 1, 2, 5], [7, 6, 3, 2], [1, 2, 3, 6]])
    phi, grad = _dihedral_and_gradient(x, quads)
    ref = np.radians(measure_dihedrals(x, [tuple(q) for q in quads]))
    sign = 1.0 if np.max(np.abs(np.angle(np.exp(1j * (phi - ref))))) < 1e-9 else -1.0
    assert np.max(np.abs(np.angle(np.exp(1j * (sign * phi - ref))))) < 1e-9
    h = 1e-6
    for s, q in enumerate(quads):
        for a in range(4):
            for c in range(3):
                xp, xm = x.copy(), x.copy()
                xp[q[a], c] += h
                xm[q[a], c] -= h
                fp = math.radians(measure_dihedrals(xp, [tuple(q)])[0])
                fm = math.radians(measure_dihedrals(xm, [tuple(q)])[0])
                fd = math.remainder(fp - fm, 2 * math.pi) / (2 * h)
                assert sign * grad[s, a, c] == pytest.approx(fd, abs=1e-6)


@pytest.mark.record_pin
def test_the_measurement_checked_its_own_gradient():
    for mol, chk in _data()["force"]["gradient_self_check"].items():
        assert chk["max_angle_mismatch_rad"] < 1e-9, mol
        assert chk["max_gradient_fd_error"] < 1e-6, mol


# --------------------------------------------------------------------------
# re-measured under the current code
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_every_md_leg_reproduces_its_recorded_ratio():
    """Finding 11's fix A took acetanilide's *whole-inventory* export from 13
    quartets to 6.  The MD benchmark fits were always built on the consistent
    (zeroed-central-bond) set, so they did not move: every leg whose MD JSON
    records a ratio is reproduced by today's code to 1e-6, and acetanilide's
    are 6-set fits.
    """
    n = 0
    for r in _rows():
        if r.get("ratio_recorded") is None:
            continue
        assert r["ratio"] == pytest.approx(r["ratio_recorded"], rel=1e-6), r["leg"]
        assert r["n_parameter_sets"] <= 7
        if r["molecule"].startswith("acetanilide"):
            assert r["n_parameter_sets"] == 6
        n += 1
    assert n >= 12


@pytest.mark.record_pin
def test_canonicalising_moved_no_md_leg():
    """One term per (type, |n|) in every fit: canonical == as written."""
    assert all(r["canonical_equals_as_written"] for r in _rows())


@pytest.mark.record_pin
def test_the_false_negative_is_still_there_at_0p5ps_and_gone_at_5ps():
    """acetanilide 30 deg ridged: 9.63, under warn, as the audit said.

    The "declared failure" it was matched against is a 0.5 ps single-run
    verdict (354.1 K).  At the corrected 5 ps equilibration the same export
    is within the 15% band, so against the project's current record it is a
    true negative.
    """
    r = _row("acetanilide", "ridge")
    assert r["ratio"] < 10.0
    assert r["tier"] == "clean"
    assert r["faithful_declared_05"] is False
    assert abs(r["ratio_5_to_target"] - 1.0) <= 0.15
    cls = _data()["remeasure"]["classification"]
    assert any(n.startswith("acetanilide/ridge") for n in cls["declared_05ps_vs_warn"]["fn"])
    assert cls["unfaithful_5ps_vs_warn"]["fn"] == []


@pytest.mark.record_pin
def test_the_warn_band_holds_raw_fits_only_and_none_failed():
    """The audit's three false positives are four, and all are raw fits."""
    warn = [r for r in _rows() if r["tier"] == "warn"]
    assert {(r["molecule"], r["leg"]) for r in warn} == {
        ("ccssco", "raw"), ("acetanilide", "raw"),
        ("acetanilide24", "raw"), ("acetanilide24s8", "raw"),
    }
    for r in warn:
        assert r["blew_up"] is False
        assert abs(r["ratio_5_to_target"] - 1.0) <= 0.15
    # and production never ships one: ridge_auto takes every one under warn
    for mol in ("ccssco", "acetanilide", "acetanilide24", "acetanilide24s8"):
        ridged = _row(mol, "ridge")
        assert ridged["tier"] == "clean" and ridged["ridge_used"] > 0.0


# --------------------------------------------------------------------------
# what predicts the recorded failures
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_severe_separates_every_recorded_blowup():
    cls = _data()["remeasure"]["classification"]["blowup_vs_severe"]
    assert len(cls["tp"]) == 3
    assert cls["fp"] == [] and cls["fn"] == []
    blew = [r["ratio"] for r in _rows() if r.get("blew_up") is True]
    held = [r["ratio"] for r in _rows() if r.get("blew_up") is False]
    assert max(held) < 100.0 < min(blew)
    assert min(blew) / max(held) > 10.0


@pytest.mark.record_pin
def test_no_fit_time_force_diagnostic_separates_blowups_as_widely():
    ev = _data()["force"]["evaluation"]
    ratio_gap = ev["ratio"]["blowup_separation_min_pos_over_max_neg"]
    for key in FIT_TIME:
        gap = ev[key]["blowup_separation_min_pos_over_max_neg"]
        assert gap < ratio_gap, key


@pytest.mark.record_pin
def test_force_magnitude_does_not_predict_blowup():
    """The audit's observation, measured: true, and not a defect of the ratio.

    The largest Cartesian force the correction exerts on any sampled
    geometry *fails* to separate the blow-ups: integrable exports exceed
    them.  Cancellation is precisely what keeps forces small at the
    geometries a fit saw; what kills a run is what happens off them.

    **Re-read on 2026-12-09**, after the branch-consistency regeneration
    (``reports/changes/branch_consistent_emm.md``).  The two fit-time force
    diagnostics still fail to separate (gaps 0.23 and 0.86).  The *recorded*
    total force at the MD start node -- which needs a built topology, so is
    not a fit-time quantity -- now separates the three blow-ups **by 1.06x**:
    1-butanol's raw export, the mildest blow-up, rose 15.5 -> 39.4
    kcal/mol/A and ccssco's raw export, the strongest integrable one, fell
    65.0 -> 37.1.  It used to fail at 0.24.  A 6% margin over three positives
    is not a predictor, and it is 35x narrower than the ratio's; both are
    asserted rather than the old "does not separate", which the record no
    longer says.

    **Re-read on 2026-12-10**, after the reference-side regeneration and the
    audit's keyed CV folds (``reports/changes/branch_consistent_eref.md``).
    The 1.06x separation did not survive: the recorded node force is back to
    failing, at 0.19.  glycol's raw export, a blow-up, now puts 6.9
    kcal/mol/A on its start node (was 63.1; its keyed-fold fit is a
    different one, ratio 1068 -> 810), below every integrable ``shared``
    export but the acetanilides'.  So the record says "does not separate"
    for all three force measures again, and that is what is asserted; the
    two fit-time ones are at 0.28 and 0.13 (were 0.23 and 0.86).  The ratio
    still separates, at 28.8x (was 37.0x).
    """
    ev = _data()["force"]["evaluation"]
    for key in ("cartesian_force_max_kcal_per_A", "cartesian_force_node0_kcal_per_A"):
        assert not ev[key]["blowup_perfectly_separated"], key
    node = ev["node_force_recorded"]
    # 2026-12-09: separated, by 1.0637 (abs 1e-3)
    assert not node["blowup_perfectly_separated"]
    assert node["blowup_separation_min_pos_over_max_neg"] == pytest.approx(0.1914, abs=1e-3)
    assert (ev["ratio"]["blowup_separation_min_pos_over_max_neg"]
            > 30.0 * node["blowup_separation_min_pos_over_max_neg"])
    assert ev["ratio"]["blowup_separation_min_pos_over_max_neg"] == pytest.approx(
        28.84, abs=0.05
    )
    worst_held = max(r["cartesian_force_max_kcal_per_A"] for r in _rows()
                     if r.get("blew_up") is False)
    mildest_blown = min(r["cartesian_force_max_kcal_per_A"] for r in _rows()
                        if r.get("blew_up") is True)
    assert worst_held > mildest_blown


@pytest.mark.record_pin
def test_the_ratio_ranks_the_start_geometry_transient_best():
    """The 0.5 ps excess (leg minus GAFF2, 12 paired replicas) over 9 legs.

    It is a start-geometry transient, not a thermal defect (SUMMARY -1), so
    this is the weaker of the two outcomes; but it is the one the node force
    was said to rank "exactly", and over 9 legs it does not rank it best.
    """
    ev = _data()["force"]["evaluation"]
    rho = {k: v["excess_05_spearman"] for k, v in ev.items()
           if isinstance(v, dict) and v.get("excess_05_spearman") is not None}
    assert ev["ratio"]["excess_05_n"] == 9
    assert max(rho, key=rho.get) == "ratio"


@pytest.mark.record_pin
def test_the_tleap_measurement_on_the_real_export():
    """Section 1b, on the shipped 1-butanol ridge export, through tleap."""
    inv = _data()["invariance"]
    for r in inv["in_memory_additive"]:
        assert r["shape_dev"] < 1e-9
        assert r["ratio_canonical"] == pytest.approx(
            inv["in_memory_additive"][0]["ratio_canonical"], rel=1e-9)
    t = inv["through_tleap"]
    base = t["original"]["witness"]["sum_abs_pk"]
    # dead records: the same prmtop, and a witness that does not move
    assert t["dead_records"]["prmtop_shape_dev_vs_original"] == 0.0
    assert t["dead_records"]["witness"]["sum_abs_pk"] == base
    assert t["dead_records"]["ratio_as_written_over_original_range"] > 100.0
    # the audit's split: NOT the same prmtop, and the witness says by how much
    for s in (1, 50, 500):
        leg = t[f"split_s{s}"]
        assert leg["prmtop_shape_dev_vs_original"] > 1.0
        assert leg["witness"]["sum_abs_pk"] == pytest.approx((1 + s) * base, rel=1e-6)
