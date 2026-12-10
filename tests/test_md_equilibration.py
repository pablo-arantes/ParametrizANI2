"""Audit finding 18: every "runs N% too hot" verdict was an equilibration artefact.

The independent audit's blocking finding, and the code fix for it.

Every thermostat verdict in items 9, 9b and 9c was measured with **0.5 ps** of
Langevin equilibration, starting from a stored grid-node geometry.  That
geometry is a stationary point of the *reference* surface, not of the
**exported** potential, so each fitted leg begins with strain it has to shed;
read as a mean kinetic temperature over the following 10 ps, the transient is
indistinguishable from "this force field runs hot".

The auditor measured the dependence with OpenMM ``LangevinMiddleIntegrator``
(BAOAB) -- deliberately a different integrator from the project's
``ase.md.langevin.Langevin`` -- and wrote that *"a re-run of section 4.2
inside the project's own ASE harness would settle it beyond argument, and I
did not do that (the brief forbids using ``benchmarks/**`` as an
instrument)."*  These tests cover that re-run and the code change that stops
the protocol being inherited silently.

Measured, acetanilide 30 deg, leg minus GAFF2 in K (12 replicas, paired on the
replica seed, 10 ps production, sweeping only the equilibration).
**Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals)**;
the pre-fix values are in the second table.

=============  ===================  ===================
equilibration  ridged               raw
=============  ===================  ===================
**0.5 ps**     **+31.8 (t=+6.56)**  **+39.1 (t=+6.60)**
2 ps           +9.6 (+2.47)         +8.9 (+1.50)
**5 ps**       **+1.0 (+0.25)**     **+6.5 (+0.94)**
10 ps          +0.1 (+0.01)         +15.2 (+1.88)
=============  ===================  ===================

Before the fix (was):

=============  ==================  ==================
equilibration  ridged             raw
=============  ==================  ==================
**0.5 ps**     **+32.5 (t=+3.79)**  **+40.8 (t=+7.04)**
2 ps           +8.0 (+0.99)        +7.8 (+1.40)
**5 ps**       **+7.5 (+0.94)**     **+0.5 (+0.07)**
10 ps          +4.7 (+0.54)        +8.5 (+1.14)
=============  ==================  ==================

The finding survives the re-measurement: a 31-39 K excess at 0.5 ps with
``t`` > 6 shrinks to +1.0 / +6.5 K with ``|t|`` < 1 at 5 ps.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data")
EQ_JSONS = {
    "acetanilide": os.path.join(DATA, "item9d_md_acetanilide30_eqsweep.json"),
    "acetanilide24": os.path.join(DATA, "item9d_md_acetanilide24_eqsweep.json"),
    "acetanilide24s8": os.path.join(
        DATA, "item9d_md_acetanilide24s8_eqsweep.json"
    ),
}

#: the band item 9b judges a thermostat on: 15% of the target
BAND = 0.15
TARGET_K = 300.0


def _sweep(name):
    path = EQ_JSONS[name]
    if not os.path.isfile(path):
        pytest.skip(
            f"{os.path.relpath(path, REPO)} has not been measured here; "
            "rerun md_extension.py with --sweep-replicas N"
        )
    with open(path) as fh:
        md = json.load(fh)
    sweep = md.get("equilibration_sweep")
    if not sweep:
        pytest.skip(f"{name} has no equilibration sweep in its JSON")
    return {r["equilibration_ps"]: r["legs"] for r in sweep["rows"]}


# --------------------------------------------------------------------------
# the code fix
# --------------------------------------------------------------------------


def test_the_harness_no_longer_defaults_to_the_published_equilibration():
    """``ladder_settings`` had ``0.5`` hardcoded; it is now a parameter.

    The default is 5.0, the published value survives as a named constant so
    every item 9 number stays reproducible by a one-line change, and the knob
    reaches both callers whose numbers were published -- so a future run
    cannot inherit 0.5 without saying so.
    """
    import inspect

    from benchmarks.md_populations import stability

    assert stability.PUBLISHED_EQUILIBRATION_PS == 0.5
    assert stability.DEFAULT_EQUILIBRATION_PS == 5.0
    assert stability.ladder_settings(300.0, 10.0).equilibration_ps == 5.0
    assert stability.ladder_settings(
        300.0, 10.0, stability.PUBLISHED_EQUILIBRATION_PS
    ).equilibration_ps == 0.5
    for fn in (stability.temperature_ladder, stability.sustained_replica):
        assert "equilibration_ps" in inspect.signature(fn).parameters, fn
    from benchmarks.md_populations import md_extension

    assert "equilibration_ps" in inspect.signature(
        md_extension.run_molecule
    ).parameters
    assert hasattr(md_extension, "equilibration_sweep")


def test_every_md_result_records_the_equilibration_it_used():
    """A result that does not carry its own protocol cannot be audited.

    This is the half of the fix that is not about the default: the ladder, the
    sustained replica and the replica spread all now report
    ``equilibration_ps``, so no future reader has to go and find out which
    protocol produced a number.
    """
    from benchmarks.md_populations import stability

    st = stability.ladder_settings(300.0, 1.0)
    assert "equilibration_ps" in st.as_dict()
    for name, path in EQ_JSONS.items():
        if not os.path.isfile(path):
            continue
        with open(path) as fh:
            md = json.load(fh)
        assert md.get("equilibration_ps") is not None, name
        assert md["ladder"].get("equilibration_ps") is not None, name
        for leg, res in md["sustained"]["results"].items():
            assert res.get("equilibration_ps") is not None, (name, leg)
        if md.get("sustained_spread"):
            assert md["sustained_spread"].get("equilibration_ps") is not None


# --------------------------------------------------------------------------
# the finding itself
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_the_too_hot_verdict_is_an_equilibration_artefact():
    """**The blocking finding, confirmed in the project's own harness.**

    At the published 0.5 ps the 30 deg acetanilide legs sit 32-39 K above
    GAFF2 (was 33-41) with paired ``t`` of +6.6 (ridged; was +3.8) and +6.6
    (raw; was +7.0) -- which is what item 9b read as "acetanilide FAILS, and
    the ridge does not fix it".  By 5 ps the same force fields, the same
    geometry and the same seeds give +1.0 K ridged (t = +0.25; was +7.5 K,
    t = +0.94) and +6.5 K raw (t = +0.94; was +0.5 K, t = +0.07).  Numbers
    re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals);
    the finding is unchanged.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** still unchanged.  At 0.5 ps the legs sit +36.0 K raw
    (t = +6.16) and +38.2 K ridged (t = +12.58; was +31.8 K, t = +6.56)
    above GAFF2; by 5 ps they are -7.5 K raw (t = -1.05) and -2.5 K ridged
    (t = -0.41), i.e. slightly *below* GAFF2 and not resolved from it.
    """
    rows = _sweep("acetanilide")
    assert 0.5 in rows and 5.0 in rows

    # 2026-12-09: fitted 6.60, fitted_ridge 6.56
    for leg, t_published in (("fitted", 6.16), ("fitted_ridge", 12.58)):
        at_05, at_50 = rows[0.5][leg], rows[5.0][leg]
        # the published protocol finds a large, "significant" excess ...
        assert at_05["paired_vs_reference_K"] > 25.0, leg
        assert at_05["paired_t"] == pytest.approx(t_published, abs=1.2), leg
        assert at_05["paired_t"] > 2.0, leg
        # ... and adequate equilibration removes it
        assert at_50["paired_vs_reference_K"] < 12.0, leg
        assert abs(at_50["paired_t"]) < 2.0, leg
        assert at_50["paired_vs_reference_K"] < 0.4 * at_05[
            "paired_vs_reference_K"
        ], leg


@pytest.mark.record_pin
def test_once_equilibrated_every_leg_holds_the_thermostat():
    """Including the **unregularised** 30 deg export, which was the failure.

    This is what makes the retraction a retraction rather than a hedge: at
    5 ps no leg of the molecule that was declared an MD failure has a single
    replica outside the 15% band, and the mean ratios (GAFF2 / raw / ridged)
    are 0.987 / 1.009 / 0.991 (were 0.987 / 0.989 / 1.012).

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    the 5 ps half holds unchanged.  The contrast with the published 0.5 ps
    protocol is smaller than it was: it puts 4 of 36 replica-legs out of band
    (GAFF2 1, raw 2, ridged 1; was 6 = 1 + 3 + 2), so the old ">= 5", i.e.
    "several", no longer holds; what remains is 4 at 0.5 ps against 0 at 5 ps.

    **Re-measured 2026-12-10 (fourth floor change):** 3 of 36 at 0.5 ps
    (GAFF2 1, raw 1, ridged 1; was 4 = 1 + 2 + 1) against 0 at 5 ps, and the
    5 ps mean ratios are 0.987 / 0.962 / 0.979.
    """
    rows = _sweep("acetanilide")
    for leg in ("gaff2", "fitted", "fitted_ridge"):
        assert rows[5.0][leg]["n_outside_band"] == 0, leg
        assert abs(rows[5.0][leg]["ratio_to_target"] - 1.0) <= BAND, leg
    # whereas the published protocol puts replicas out of band (was >= 5,
    # measured 6; 4 on 2026-12-09, {gaff2 1, fitted 2, fitted_ridge 1}; now 3)
    at_05 = {
        leg: rows[0.5][leg]["n_outside_band"]
        for leg in ("gaff2", "fitted", "fitted_ridge")
    }
    assert at_05 == {"gaff2": 1, "fitted": 1, "fitted_ridge": 1}
    assert sum(at_05.values()) == 3


@pytest.mark.record_pin
def test_gaff2_is_not_equilibrated_at_0_5_ps_either():
    """The protocol is biased *against* the fitted legs, which is why it fooled us.

    GAFF2 starts from the same grid-node geometry and is also not equilibrated
    at 0.5 ps (0.966 of target, rising to ~0.99), but its transient is a few
    kelvin where the fitted legs' is 30-40 -- because the node geometry is a
    stationary point of neither, and the fitted potentials are further from it.
    A *paired* comparison against GAFF2 therefore does not cancel the
    artefact, which is the trap.
    """
    rows = _sweep("acetanilide")
    g05, g50 = rows[0.5]["gaff2"], rows[5.0]["gaff2"]
    assert g05["ratio_to_target"] < g50["ratio_to_target"]
    assert g50["mean_K"] - g05["mean_K"] > 3.0
    # and the fitted legs move several times further over the same sweep
    for leg in ("fitted", "fitted_ridge"):
        fitted_shift = abs(rows[0.5][leg]["mean_K"] - rows[5.0][leg]["mean_K"])
        gaff_shift = abs(g05["mean_K"] - g50["mean_K"])
        assert fitted_shift > 2.0 * gaff_shift, leg


@pytest.mark.record_pin
def test_the_two_harnesses_agree_on_the_artefact():
    """My ASE numbers against the auditor's independent OpenMM BAOAB ones.

    The effect is a property of the force fields and the start geometry, not
    of one integrator.  The auditor's values are from ``audit/findings_M.md``
    section 4.2; agreement is required only to the replica spread (13-20 K on
    a 10 ps mean), so what is asserted is the sign, the magnitude and the
    large/small split rather than equality.
    """
    rows = _sweep("acetanilide")
    auditor = {
        (0.5, "fitted_ridge"): 38.1, (0.5, "fitted"): 43.5,
        (2.0, "fitted_ridge"): 15.5, (2.0, "fitted"): 11.1,
        (5.0, "fitted_ridge"): 4.9, (5.0, "fitted"): -0.3,
        (10.0, "fitted_ridge"): 2.7, (10.0, "fitted"): 5.9,
    }
    for (eq, leg), theirs in auditor.items():
        if eq not in rows:
            continue
        mine = rows[eq][leg]["paired_vs_reference_K"]
        assert abs(mine - theirs) < 20.0, (eq, leg, mine, theirs)
        assert (abs(mine) > 20.0) == (abs(theirs) > 20.0), (eq, leg)


@pytest.mark.record_pin
@pytest.mark.parametrize("name", sorted(EQ_JSONS))
def test_the_artefact_is_largest_where_the_export_is_roughest(name):
    """It scales with the node force, which is the mechanism.

    The transient is start-geometry strain, so it should be biggest for the
    export whose gradient at that geometry is biggest.  The 30 deg exports
    pull 7.1-7.5 kcal/mol/A at the node (was ~15) and shift 24-26 K between
    0.5 and 5 ps (was 19-34); the 24 deg / 8-start exports pull 0.8-2.2 (was
    2.5-3.4) and shift 8-13 K (was 4-16).  GAFF2, at 0.06-0.13 kcal/mol/A,
    moves least on every grid; any grid where that ordering reversed would
    mean the diagnosis is wrong.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    what is asserted still holds, but "it scales with the node force" no
    longer holds across grids: the 24 deg / 4-start exports now pull 5.2-6.2
    kcal/mol/A (was 16.2-16.9), *less* than the 30 deg exports' 7.1-7.5, yet
    shift 38-66 K (was 13-80), *more* than the 30 deg exports' 24-26 K.  The
    node force separates GAFF2 from the fitted legs, and the 30 deg grid from
    the 8-start one, but does not order the 4-start 24 deg grid.
    """
    rows = _sweep(name)
    if 0.5 not in rows or 5.0 not in rows:
        pytest.skip(f"{name} sweep lacks the 0.5/5.0 ps rows")
    shifts = {
        leg: abs(rows[0.5][leg]["mean_K"] - rows[5.0][leg]["mean_K"])
        for leg in ("gaff2", "fitted", "fitted_ridge")
    }
    # GAFF2, whose node force is ~0.1 kcal/mol/A, moves least on every grid
    assert shifts["gaff2"] <= max(shifts["fitted"], shifts["fitted_ridge"])
    if name == "acetanilide":
        assert shifts["fitted"] > 20.0
        assert shifts["fitted_ridge"] > 15.0
