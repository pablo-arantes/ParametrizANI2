"""Phase 3 task 5: the ``angles_instances`` positional-keying hazard.

DESIGN 5.2: ``SamplePoint.angles_instances`` is a ``{position: angle}`` dict
keyed by index into a ``TorsionInstance`` list that the point does not carry.
The ground-truth grids store 18 instances per butanol point while
``topology.build_torsion_inventory`` yields 30 for the same molecule.

Phase 3 confirmed the hazard is real and that the training RMSE cannot
reveal it, then added ``FitSettings.verify_instance_keying`` (default
``"raise"``) to ``fitting.build_fit_data``.  These tests pin the guard.

The synthetic tests need nothing but NumPy.  The ones that use the grids
skip when the grids are absent.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from parametrizani2.fitting import (
    InstanceKeyingError,
    amber_correction,
    build_fit_data,
    fit,
)
from parametrizani2.types import (
    DihedralSpec,
    FitSettings,
    SamplePoint,
    TorsionInstance,
)

GRIDS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks", "ground_truth",
)


# --------------------------------------------------------------------------
# synthetic: the guard's three failure modes
# --------------------------------------------------------------------------


def _synthetic(n=60, seed=3):
    """Two driven torsions, three instances each, angles self-consistent."""
    rng = np.random.default_rng(seed)
    specs = [
        DihedralSpec((0, 1, 2, 3), ("c3", "c3", "c3", "c3"), name="t1"),
        DihedralSpec((1, 2, 3, 4), ("c3", "c3", "c3", "oh"), name="t2"),
    ]
    instances = [
        TorsionInstance((0, 1, 2, 3), "c3-c3-c3-c3", is_driven=True),   # 0
        TorsionInstance((5, 1, 2, 3), "c3-c3-c3-hc"),                   # 1
        TorsionInstance((6, 1, 2, 3), "c3-c3-c3-hc"),                   # 2
        TorsionInstance((1, 2, 3, 4), "c3-c3-c3-oh", is_driven=True),   # 3
        TorsionInstance((1, 2, 3, 7), "c3-c3-c3-h1"),                   # 4
        TorsionInstance((1, 2, 3, 8), "c3-c3-c3-h1"),                   # 5
    ]
    points = []
    for i in range(n):
        a, b = rng.uniform(-180, 180, size=2)
        inst = {
            0: a, 1: a + 120.0, 2: a - 120.0,
            3: b, 4: b + 120.0, 5: b - 120.0,
        }
        points.append(
            SamplePoint(
                point_id=i, target=(a, b),
                e_ref=float(np.cos(np.radians(3 * a)) + 0.4 * np.cos(np.radians(b))),
                e_mm=0.0,
                angles_mm=(a, b), angles_ref=(a, b),
                angles_instances=inst, ok=True,
            )
        )
    return points, specs, instances


def test_the_correct_instance_list_passes():
    points, specs, instances = _synthetic()
    data = build_fit_data(points, specs, instances,
                          FitSettings(design_mode="shared"))
    assert data.n_points == len(points)


def test_a_permuted_instance_list_raises():
    """Same length, different order: the silent-corruption case."""
    points, specs, instances = _synthetic()
    perm = [instances[i] for i in (3, 1, 2, 0, 4, 5)]
    with pytest.raises(InstanceKeyingError, match="not the list that measured"):
        build_fit_data(points, specs, perm, FitSettings(design_mode="shared"))


def test_a_truncated_instance_list_raises():
    """One instance dropped from the end leaves the driven positions intact."""
    points, specs, instances = _synthetic()
    with pytest.raises(InstanceKeyingError, match="keyed up to position"):
        build_fit_data(points, specs, instances[:-1],
                       FitSettings(design_mode="shared"))


def test_an_extended_instance_list_raises():
    points, specs, instances = _synthetic()
    longer = list(instances) + [TorsionInstance((9, 10, 11, 12), "c3-c3-c3-hc")]
    with pytest.raises(InstanceKeyingError, match="keyed up to position"):
        build_fit_data(points, specs, longer,
                       FitSettings(design_mode="shared"))


def test_the_guard_can_be_downgraded_to_a_warning_but_not_silenced_by_default():
    points, specs, instances = _synthetic()
    perm = [instances[i] for i in (3, 1, 2, 0, 4, 5)]
    assert FitSettings().verify_instance_keying == "raise"
    with pytest.warns(RuntimeWarning, match="not the list that measured"):
        build_fit_data(
            points, specs, perm,
            FitSettings(design_mode="shared", verify_instance_keying="warn"),
        )
    # and 'off' restores the old, silent behaviour for anyone who needs it
    data = build_fit_data(
        points, specs, perm,
        FitSettings(design_mode="shared", verify_instance_keying="off"),
    )
    assert data.n_points == len(points)


def test_an_unknown_verify_mode_is_rejected():
    points, specs, instances = _synthetic()
    with pytest.raises(ValueError, match="verify_instance_keying"):
        build_fit_data(
            points, specs, instances,
            FitSettings(design_mode="shared", verify_instance_keying="maybe"),
        )


def test_nominal_mode_is_unaffected():
    """The guard only applies to shared mode, which is the only mode keyed."""
    points, specs, instances = _synthetic()
    data = build_fit_data(points, specs, None,
                          FitSettings(design_mode="nominal"))
    assert data.n_points == len(points)


def test_instance_keying_error_is_a_value_error():
    """So the CLI's existing ``except ValueError`` fallback still works."""
    assert issubclass(InstanceKeyingError, ValueError)


# --------------------------------------------------------------------------
# on the real grids: how much damage the hazard actually does
# --------------------------------------------------------------------------


def _grid(name):
    if not os.path.isfile(os.path.join(GRIDS, f"{name}_grid.npz")):
        pytest.skip(f"ground-truth grid {name!r} not in this checkout")
    from benchmarks.ground_truth.loader import load_ground_truth

    return load_ground_truth(name)


@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_the_grids_instance_list_is_not_the_inventorys(name):
    """Confirm the DESIGN 5.2 observation on the committed data."""
    from benchmarks.validation.gtfit import instances_from_grid
    from benchmarks.validation.systems import cached_only

    gt = _grid(name)
    stored = instances_from_grid(gt)
    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip("no cached topology to compare the inventory against")
    assert len(stored) != len(sysinfo.inventory.instances), (
        "the two lists now agree; DESIGN 5.2's hazard description is stale"
    )


@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_a_permuted_list_is_caught_on_the_real_grids(name):
    from benchmarks.validation.gtfit import instances_from_grid, specs_from_grid

    gt = _grid(name)
    pts = [p for p in gt.as_points()[:80] if p.ok]
    inst = instances_from_grid(gt)
    perm = [inst[i] for i in np.random.default_rng(0).permutation(len(inst))]
    if [i.indices for i in perm] == [i.indices for i in inst]:
        pytest.skip("the permutation happened to be the identity")
    with pytest.raises(InstanceKeyingError):
        build_fit_data(pts, specs_from_grid(gt), perm,
                       FitSettings(design_mode="shared"))


def test_the_training_rmse_does_not_reveal_the_corruption():
    """The reason the guard has to exist: the training RMSE badly understates it.

    RE-MEASURED after the ground-truth rebuild (pre-audit item 5).  With the
    guard off, a permuted instance list on 1-butanol produces a true
    (full-grid) error far worse than the correct fit's while the *training*
    RMSE rises by much less -- so a run that only watches its own training
    residual cannot tell how bad the parameters are.

    How much less depends on the reference surface, and the rebuild changed
    it substantially:

    ==============  ==========  ==========  ========  ==========  ==========
    grid            train good  train bad   delta     grid good   grid bad
    ==============  ==========  ==========  ========  ==========  ==========
    single-start    0.2906      0.3040      +0.0135   0.3836      17.3436
    multi-start     0.2734      0.4565      +0.1831   0.3259      1.6644
    ==============  ==========  ==========  ========  ==========  ==========

    On the single-start grid the corruption was *invisible* in training (+0.01)
    and catastrophic in truth (45x).  On the clean grid it is partly visible
    (+0.18) and the damage is 5.1x.  The mechanism is the same in both
    directions: the single-start grid carried 0.47 kcal/mol (mean-centred RMS)
    of target-dependent reference error that the torsion basis cannot
    represent, which gave a corrupted fit somewhere to hide and licensed wild
    coefficients; a clean reference constrains it.

    So the original "the training RMSE is nearly unchanged" is a property of
    the *old reference data*, not of the bug, and the headline "wrong by 17
    kcal/mol" is likewise reference-dependent.  What survives on both grids,
    and what is asserted here, is the thing the guard exists for: the true
    error is several times worse than the correct fit's while the training
    RMSE rises by far less than the damage it conceals.
    """
    from benchmarks.validation.gtfit import (
        angle_blocks,
        instances_from_grid,
        specs_from_grid,
    )

    gt = _grid("butanol")
    allp = gt.as_points()
    pick = np.random.default_rng(0).choice(
        np.flatnonzero(gt.mask()), size=120, replace=False
    )
    pts = [allp[i] for i in sorted(pick)]
    specs = specs_from_grid(gt)
    inst = instances_from_grid(gt)
    blocks = angle_blocks(gt, "shared", "mm")
    off = FitSettings(design_mode="shared", verify_instance_keying="off")

    good = fit(build_fit_data(pts, specs, inst, off), off)
    perm = [inst[i] for i in np.random.default_rng(0).permutation(len(inst))]
    bad = fit(build_fit_data(pts, specs, perm, off), off)

    rmse_good = gt.rmse_against_reference(
        np.asarray(gt.e_mm) + amber_correction(good.parameter_sets, blocks)
    )
    rmse_bad = gt.rmse_against_reference(
        np.asarray(gt.e_mm) + amber_correction(bad.parameter_sets, blocks)
    )
    # the true error is several times worse than the correct fit's ...
    assert rmse_bad > 4.0 * rmse_good
    # ... while the training RMSE rises by far less than the damage it hides,
    # which is precisely why no in-fit diagnostic can be relied on here
    d_train = abs(bad.rmse_train - good.rmse_train)
    assert d_train < 0.25
    assert d_train < 0.25 * (rmse_bad - rmse_good)
