"""Audit M 5.6: "thermostat-faithful" was only ever evaluated at 300 K.

Which is the least sensitive place to look, and following the pointer showed
**my own fix for finding 18 was incomplete**.

`DEFAULT_EQUILIBRATION_PS = 5.0` removes the start-geometry transient at a
300 K target. It does **not** at 1 K. The transient is a fixed amount of
*energy* — strain at a geometry that is a stationary point of the reference
surface but not of the exported potential — so the colder the target, the more
of it the thermostat must remove relative to the target and the longer that
takes.

Measured on acetanilide 30 deg at a **1 K** target, 12 replicas, against a
±15% band of ±0.15 K (`reports/data/item9e_md_acetanilide30_1K.json`),
**re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals)**,
pre-fix values in parentheses:

========= ========== =============== =============== =========================
eq        GAFF2      raw export      ridged export   fitted out of band
========= ========== =============== =============== =========================
0.5 ps    0.94 K     41.87 (48.03) K 28.13 (29.19) K 12/12 and 12/12
2 ps      0.95 K     10.20 (11.52) K 7.13 (7.25) K   12/12 and 12/12
**5 ps**  0.99 K     **1.47 (1.51)** **1.28 (1.31)** **12/12 and 11/12 (12/12)**
10 ps     1.00 K     1.00 (1.00) K   0.97 (0.98) K   **0/12 and 0/12**
========= ========== =============== =============== =========================

Before the fix the 0.5 ps figures reproduced the auditor's (48.0 and 30.1)
exactly; the re-measured 41.87 and 28.13 no longer do, because the auditor
measured the pre-fix exports. GAFF2 is inside the band at *every* length,
because it starts near its own minimum — which is the mechanism, cleanly
isolated.

**Re-measured 2026-12-10 (fourth floor change: branch-consistent reference
side, reports/changes/branch_consistent_eref.md):** 0.5 ps 44.23 / 38.93 K,
2 ps 10.60 / 9.49 K, **5 ps 1.43 / 1.43 K with 12/12 and 12/12 out of
band** (the ridged leg is back to 12/12, as before the branch fix), 10 ps
0.98 / 0.98 K and 0/12 and 0/12 (raw / ridged).  GAFF2 is unchanged.

So the fix: the default equilibration is now a **function of the target**,
5 ps at 100 K and above and 10 ps below, rather than one constant. That keeps
a 300 K run cheap while not inviting the 1 K verdict.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

ONE_K = os.path.join(REPO, "reports", "data", "item9e_md_acetanilide30_1K.json")
BAND = 0.15


def _sweep():
    if not os.path.isfile(ONE_K):
        pytest.skip(
            "the 1 K sweep has not been measured; run md_extension.py with "
            "--sustained-K 1 --sweep-replicas N"
        )
    with open(ONE_K) as fh:
        payload = json.load(fh)
    sweep = payload.get("equilibration_sweep")
    if not sweep:
        pytest.skip("no equilibration sweep in the 1 K run")
    return {r["equilibration_ps"]: r["legs"] for r in sweep["rows"]}


# --------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------


@pytest.mark.record_pin
def test_five_picoseconds_is_not_enough_at_one_kelvin():
    """**My own finding-18 fix, shown to be incomplete.**

    At 5 ps the fitted legs are still 12/12 (raw) and 11/12 (ridged)
    replicas outside the band at a 1 K target. It takes 10 ps.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    "every fitted leg is still 12/12 outside the band at 5 ps" did not
    survive exactly: the ridged leg is now 11/12 (was 12/12; mean 1.31 ->
    1.28 K), the raw leg still 12/12 (mean 1.51 -> 1.47 K).  5 ps is still
    inadequate at 1 K on both legs and 10 ps still brings both to 0/12.

    **Re-measured 2026-12-10 (fourth floor change):** both legs are 12/12
    outside the band at 5 ps again (ridged 11/12 -> 12/12, mean 1.28 ->
    1.43 K; raw mean 1.47 -> 1.43 K), and 10 ps still brings both to 0/12.
    """
    rows = _sweep()
    assert 5.0 in rows and 10.0 in rows
    # was 12 for both legs before the branch-consistency fix, and
    # {fitted 12, fitted_ridge 11} on 2026-12-09
    outside_at_5ps = {"fitted": 12, "fitted_ridge": 12}
    for leg in ("fitted", "fitted_ridge"):
        at5, at10 = rows[5.0][leg], rows[10.0][leg]
        assert at5["n_outside_band"] == outside_at_5ps[leg], (
            f"{leg}: 5 ps should still be inadequate at 1 K; if it is not, "
            "the target-aware default can be simplified away"
        )
        assert at10["n_outside_band"] == 0, f"{leg}: 10 ps must be enough"
        assert at5["mean_K"] > 1.2
        assert at10["mean_K"] == pytest.approx(1.0, abs=0.15)


@pytest.mark.record_pin
def test_the_published_protocol_reads_forty_four_kelvin_at_a_one_kelvin_target():
    """The 0.5 ps figures: 44.23 K raw and 38.93 K ridged at a 1 K target.

    **Re-measured 2026-12-09 (branch-consistency fix + 7/6 export decimals):**
    these were 48.03 and 29.19, reproducing the auditor's 48.0 and 30.1; on
    the branch-fixed exports they are 41.87 and 28.13, so "reproducing the
    auditor's figures" did not survive (the auditor measured the pre-fix
    exports) and the test name's "forty eight kelvin" became "forty two".
    The point of the test, that the published protocol reads tens of kelvin
    at a 1 K target, still holds.  Formerly
    ``test_the_published_protocol_reads_forty_eight_kelvin_at_a_one_kelvin_target``.

    **Re-measured 2026-12-10 (fourth floor change: branch-consistent
    reference side):** 44.23 K raw and 38.93 K ridged (were 41.87 and
    28.13), so "forty two" became "forty four".  Formerly
    ``test_the_published_protocol_reads_forty_two_kelvin_at_a_one_kelvin_target``.
    """
    rows = _sweep()
    # 2026-12-09: 41.87 and 28.13
    assert rows[0.5]["fitted"]["mean_K"] == pytest.approx(44.23, abs=1.5)
    assert rows[0.5]["fitted_ridge"]["mean_K"] == pytest.approx(38.93, abs=1.5)
    # ~39-44x the target (~28-42x on 2026-12-09, ~30-48x before), which is
    # why 300 K hid it: there the same transient is a 10-15% effect
    assert rows[0.5]["fitted"]["ratio_to_target"] > 30.0


@pytest.mark.record_pin
def test_gaff2_is_inside_the_band_at_every_equilibration_length():
    """The mechanism, isolated: GAFF2 starts near its own minimum.

    If GAFF2 were also out of band at 1 K, the effect would be the thermostat
    rather than the start geometry, and the diagnosis would be wrong.
    """
    rows = _sweep()
    for eq, legs in rows.items():
        assert legs["gaff2"]["n_outside_band"] == 0, eq
        assert legs["gaff2"]["mean_K"] == pytest.approx(1.0, abs=0.15), eq


@pytest.mark.record_pin
def test_the_transient_decays_monotonically_with_equilibration():
    """It is a transient, not a bias: more equilibration always helps."""
    rows = _sweep()
    for leg in ("fitted", "fitted_ridge"):
        means = [rows[eq][leg]["mean_K"] for eq in sorted(rows)]
        assert all(
            means[i + 1] <= means[i] + 1e-9 for i in range(len(means) - 1)
        ), (leg, means)


# --------------------------------------------------------------------------
# the fix
# --------------------------------------------------------------------------


def test_the_default_equilibration_is_a_function_of_the_target():
    """5 ps at 100 K and above, 10 ps below -- measured, not guessed."""
    from benchmarks.md_populations import stability

    assert stability.DEFAULT_EQUILIBRATION_PS == 5.0
    assert stability.COLD_EQUILIBRATION_PS == 10.0
    assert stability.COLD_TARGET_K == 100.0
    assert stability.recommended_equilibration_ps(300.0) == 5.0
    assert stability.recommended_equilibration_ps(100.0) == 5.0
    assert stability.recommended_equilibration_ps(99.0) == 10.0
    assert stability.recommended_equilibration_ps(1.0) == 10.0


def test_the_settings_pick_it_up_and_an_explicit_value_still_wins():
    """The knob must stay usable, including for reproducing old numbers."""
    from benchmarks.md_populations import stability

    assert stability.ladder_settings(300.0, 10.0).equilibration_ps == 5.0
    assert stability.ladder_settings(1.0, 10.0).equilibration_ps == 10.0
    # explicit beats the recommendation, which is how a published number is
    # reproduced
    assert stability.ladder_settings(
        1.0, 10.0, stability.PUBLISHED_EQUILIBRATION_PS
    ).equilibration_ps == 0.5


def test_a_ladder_spanning_the_boundary_gets_different_equilibrations():
    """The 1/100/300 K ladder now equilibrates its cold rung for longer.

    This is the practical consequence: the ladder was reading the transient at
    its 1 K rung and calling it a result, which is what M 5.6 objected to.
    """
    from benchmarks.md_populations import stability

    lengths = {
        T: stability.ladder_settings(T, 0.5).equilibration_ps
        for T in (1.0, 100.0, 300.0)
    }
    assert lengths[1.0] == 10.0
    assert lengths[100.0] == 5.0
    assert lengths[300.0] == 5.0
    assert lengths[1.0] > lengths[300.0]
