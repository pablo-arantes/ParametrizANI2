"""
Tests for the ground-truth grids and their generator.

The loader tests skip cleanly when the grids are not in the checkout.  The
generation test is a genuine end-to-end run of the driver with the real
backends (RDKit + AmberTools + OpenMM + ANI-2x) on two grid nodes, and skips
unless all of them are importable.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT_DIR = os.path.join(REPO, "benchmarks", "ground_truth")
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _has(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _amber_available() -> bool:
    bindir = os.path.dirname(os.path.abspath(sys.executable))
    return all(
        shutil.which(tool) or os.path.exists(os.path.join(bindir, tool))
        for tool in ("antechamber", "parmchk2", "tleap")
    )


needs_grids = pytest.mark.skipif(
    not os.path.exists(os.path.join(GT_DIR, "butanol_grid.npz")),
    reason="ground-truth grids are not in this checkout; run generate.py",
)


# ----------------------------------------------------------------- loader


@needs_grids
def test_loader_lists_and_loads():
    from benchmarks.ground_truth.loader import available, load_ground_truth

    names = available(GT_DIR)
    assert "butanol" in names
    gt = load_ground_truth("butanol", root=GT_DIR)
    assert gt.d == 2
    assert gt.step_deg == 15.0
    assert gt.n_points == 576
    assert gt.target.shape == (576, 2)
    assert gt.e_ref.shape == (576,)
    assert np.all(np.isfinite(gt.e_ref[gt.mask()]))


@needs_grids
def test_loader_rejects_an_unknown_name():
    from benchmarks.ground_truth.loader import load_ground_truth

    with pytest.raises(FileNotFoundError, match="available"):
        load_ground_truth("not-a-molecule", root=GT_DIR)


@needs_grids
def test_grid_covers_every_node_exactly_once():
    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.sampling import full_grid

    for name in ("butane", "butanol"):
        gt = load_ground_truth(name, root=GT_DIR)
        want = {tuple(row) for row in full_grid(gt.d, gt.step_deg)}
        have = {tuple(row) for row in gt.target}
        assert have == want, name


@needs_grids
def test_every_committed_grid_step_is_alias_free_for_the_default_basis():
    """A grid whose step aliases the basis cannot support the fit it is for."""
    from benchmarks.ground_truth.loader import available, load_ground_truth
    from parametrizani2.sampling import alias_report
    from parametrizani2.types import FitSettings

    periodicities = FitSettings().periodicities
    for name in available(GT_DIR):
        gt = load_ground_truth(name, root=GT_DIR)
        report = alias_report(gt.step_deg, periodicities)
        assert report.clean, f"{name}: {report.message()}"


@needs_grids
def test_both_mm_surfaces_and_the_restraint_diagnostic_are_present():
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butanol", root=GT_DIR)
    m = gt.mask()
    for key in ("e_mm", "e_gaff2", "e_mm_restraint", "e_gaff2_restraint"):
        assert np.all(np.isfinite(gt.arrays[key][m])), key
    # the GAFF2 baseline is a real, non-trivial number
    rmse = gt.gaff2_baseline_rmse()
    assert 0.01 < rmse < 10.0
    # zeroing the torsions must actually change the surface
    assert not np.allclose(gt.e_mm[m], gt.e_gaff2[m])


@needs_grids
def test_restraints_actually_held_the_target_angles():
    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.types import wrap_deg

    gt = load_ground_truth("butanol", root=GT_DIR)
    m = gt.mask()
    ref_err = np.max(np.abs(wrap_deg(gt.angles_ref[m] - gt.target[m])))
    mm_err = np.max(np.abs(wrap_deg(gt.angles_mm[m] - gt.target[m])))
    assert ref_err < 1.0          # the FixInternals tolerance
    assert mm_err < 10.0          # MM restraint, k = 1000 kJ/mol
    # the two sides relax independently, so they do differ -- that is the
    # physics judgement call in DESIGN section 11, and it must be visible
    assert np.max(np.abs(wrap_deg(gt.angles_ref[m] - gt.angles_mm[m]))) > 1e-3


@needs_grids
def test_instance_angles_are_stored_for_every_instance():
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butanol", root=GT_DIR)
    n_inst = len(gt.meta["instances"])
    assert n_inst > gt.d  # methyl groups and so on
    assert gt.angles_instances_mm.shape == (gt.n_points, n_inst)
    assert gt.angles_instances_ref.shape == (gt.n_points, n_inst)
    m = gt.mask()
    assert np.all(np.isfinite(gt.angles_instances_mm[m]))
    # the driven dihedral is the first instance of its central bond
    driven = np.asarray(gt.meta["dihedrals"][0])
    assert list(gt.meta["instances"][0]) == list(driven)


@needs_grids
def test_as_points_feeds_a_fitter_directly():
    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.driver import MinimalLLSFitter

    gt = load_ground_truth("butanol", root=GT_DIR)
    points = gt.as_points()
    assert len(points) == gt.n_points
    fitter = MinimalLLSFitter(2, quartet_keys=gt.quartet_keys)
    fit = fitter.fit(points)
    assert fit.n_points == int(np.sum(gt.mask()))
    assert np.isfinite(fit.rmse_train)
    assert not fit.rank_deficient
    # the fitted MM surface must beat default GAFF2 on the full grid
    model = gt.e_mm + fitter.evaluate(fit, gt.angles_for_fit("mm"))
    assert gt.rmse_against_reference(model) < gt.gaff2_baseline_rmse()


@needs_grids
def test_metadata_documents_how_the_grid_was_made():
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butanol", root=GT_DIR)
    meta = gt.meta
    assert meta["reference"]["fmax_eV_per_A"] == 0.01
    assert meta["reference"]["max_steps"] == 500
    assert "FixInternals" in meta["reference"]["constraint"]
    assert "ANI-2x" in meta["reference"]["backend"]
    assert meta["mm"]["restraint_energy"].startswith("removed")
    assert meta["mm"]["constraints"] is None
    assert meta["geometry"]["strategy"]
    assert "generation_stats" in meta
    stats = meta["generation_stats"]
    assert stats["n_in_store"] == gt.n_points
    assert stats["n_ok_in_store"] == int(np.sum(gt.mask()))
    assert stats["n_ok_in_store"] + stats["n_failed_in_store"] == gt.n_points
    assert stats["total_point_cpu_seconds"] > 0


@needs_grids
def test_geometries_are_requested_explicitly():
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butane", root=GT_DIR)
    assert gt.geometries is None
    path = os.path.join(GT_DIR, "butane_geoms.npz")
    if os.path.exists(path):
        g = load_ground_truth("butane", root=GT_DIR, with_geometries=True)
        assert g.geometries["geom_ref"].shape == (
            g.n_points, g.meta["natoms"], 3,
        )
    else:  # documented in the README as regenerable
        with pytest.raises(FileNotFoundError):
            load_ground_truth("butane", root=GT_DIR, with_geometries=True)


# --------------------------------- the active loop on a real ANI-2x surface


class _ReplayComputer:
    """Serve a stored ground-truth grid through the engine protocols.

    Lets the whole driver -- sampler, batches, store, production fitter,
    convergence monitor -- run against a *real* ANI-2x surface without
    recomputing any chemistry.  A node the grid does not have (or a node that
    failed when the grid was made) comes back as an honest failure.
    """

    name = "replay"

    def __init__(self, gt):
        self.gt = gt
        self._by_target = {
            tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)
        }
        self.mask = gt.mask()

    def _index(self, target):
        return self._by_target.get(tuple(np.round(np.asarray(target), 6)))

    def geometry_at(self, target, hint=None):
        i = self._index(target)
        if i is None:
            raise KeyError(f"{tuple(target)} is not a node of this grid")
        if not self.mask[i]:
            raise RuntimeError(f"node {tuple(target)} failed when the grid was made")
        return np.zeros((1, 3))

    def optimize(self, target, positions):
        from parametrizani2.driver import ReferenceOutcome

        i = self._index(target)
        return ReferenceOutcome(
            ok=True,
            e_ref=float(self.gt.e_ref[i]),
            positions=positions,
            angles=tuple(float(x) for x in self.gt.angles_ref[i]),
        )

    def minimize(self, target, positions):
        from parametrizani2.driver import MMOutcome

        i = self._index(target)
        return MMOutcome(
            ok=True,
            e_mm=float(self.gt.e_mm[i]),
            e_restraint=float(self.gt.e_mm_restraint[i]),
            positions=positions,
            angles=tuple(float(x) for x in self.gt.angles_mm[i]),
        )

    def computer(self):
        from parametrizani2.driver import PointComputer

        return PointComputer(self, self, self, strategy="replay")


def _run_real_loop(gt, tmp_path, corr_statistic="max", seed=3):
    from parametrizani2.driver import (
        ActiveLoop,
        ActiveLoopSettings,
        ConvergenceSettings,
        ProductionFitter,
    )
    from parametrizani2.sampling import Sampler, SamplingSettings
    from parametrizani2.store import PointStore

    fitter = ProductionFitter(gt.d, quartet_keys=gt.quartet_keys)
    store = PointStore.create(
        str(tmp_path / f"run-{corr_statistic}-{seed}"),
        meta={"d": gt.d, "molecule": gt.name, "dihedrals": gt.meta["dihedrals"]},
        natoms=1,
    )
    try:
        loop = ActiveLoop(
            gt.d,
            fitter=fitter,
            computer=_ReplayComputer(gt).computer(),
            sampler=Sampler(
                gt.d, SamplingSettings(grid_step_deg=gt.step_deg, seed=seed)
            ),
            store=store,
            settings=ActiveLoopSettings(batch_size=4),
            convergence=ConvergenceSettings(corr_statistic=corr_statistic),
        )
        res = loop.run()
    finally:
        store.close()
    model = gt.e_mm + fitter.evaluate(res.fit, gt.angles_for_fit("mm"))
    return res, fitter, gt.rmse_against_reference(model)


@needs_grids
def test_the_active_loop_produces_a_good_fit_on_the_real_butanol_surface(tmp_path):
    """End to end on real ANI-2x data: sample, fit, beat GAFF2 on the whole grid."""
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butanol", root=GT_DIR)
    res, fitter, rmse = _run_real_loop(gt, tmp_path)

    assert res.n_failed == 0
    assert res.n_ok <= res.guidelines["max_points"]
    # the fitted surface beats default GAFF2 over the WHOLE 576-node grid
    assert rmse < gt.gaff2_baseline_rmse()
    # and lands essentially on the full-grid fit
    full = fitter.fit(gt.as_points())
    full_rmse = gt.rmse_against_reference(
        gt.e_mm + fitter.evaluate(full, gt.angles_for_fit("mm"))
    )
    assert rmse <= full_rmse + 0.02
    # a small fraction of the grid, either way
    assert res.n_ok < gt.n_points


@needs_grids
def test_the_max_criterion_is_decided_at_the_third_decimal_place(tmp_path):
    """RE-MEASURED after the ground-truth rebuild (pre-audit item 5).

    The Phase 1 finding was that on the real ANI-2x surface the change of the
    fitted correction is a noisy series whose typical value decays below the
    0.05 kcal/mol tolerance long before its *maximum over five consecutive
    refits* does, so the specified max-over-the-window rule ran to the hard
    cap even though the surface was already at the full-grid floor
    (reports/sampling_and_ground_truth.md section 6).

    That finding was measured against the **single-start** butanol grid, which
    carried 0.47 kcal/mol (mean-centred RMS) of target-dependent reference
    error.  On the multi-start rebuild the rule **does** certify, and the max
    and median statistics become indistinguishable:

    ==============  =========  =========  ====  ==========  ===================
    grid            statistic  converged  n_ok  grid RMSE   corr max / window
    ==============  =========  =========  ====  ==========  ===================
    single-start    max        False      300   0.4002      0.0497
    single-start    median     True       256   0.4003      0.0563
    multi-start     max        **True**   240   0.3129      0.0453
    multi-start     median     True       240   0.3129      0.0397
    ==============  =========  =========  ====  ==========  ===================

    **This is not "the rule works now".**  On the old grid it missed a 0.05
    tolerance by 0.0003.  The honest conclusion, and what this test asserts,
    is that the outcome at ``d = 2`` is decided at the third decimal place of
    a noisy statistic and is therefore **not robust**: the same rule flips on
    a reference-side change that has nothing to do with the stopping question.
    So what is asserted is the thing that holds on both grids -- the CV
    criterion is satisfied well before the correction-change rule resolves,
    the window maximum sits within a hair of the tolerance either way, and the
    surface is already at the floor when the argument is still going on.
    """
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butanol", root=GT_DIR)
    res, _fitter, rmse = _run_real_loop(gt, tmp_path, corr_statistic="max", seed=0)
    final = res.final_convergence
    # the CV criterion is satisfied on either grid: it is never the blocker
    assert final.cv_ok is True
    # the fit is at the full-grid floor whichever way the rule goes
    assert rmse < 0.41
    # the window maximum is within a hair of the tolerance, in both directions:
    # 0.0497 (old, refused) and 0.0453 (new, accepted) against 0.05
    assert 0.03 < final.corr_change_max_window < 0.07
    # the median is never above the max, and is the looser of the two
    assert final.corr_change_median_window <= final.corr_change_max_window
    # discrete term-set switching is what injects the jumps, and it is visible
    assert any(r.convergence.term_set_changed for r in res.history if r.convergence)
    # and the verdict follows the margin, rather than being a property of the
    # rule: on the rebuilt grid it certifies, on the old one it hit the cap
    if res.converged:
        assert final.corr_ok is True
        assert res.n_ok < res.guidelines["max_points"]
    else:
        assert final.corr_ok is False
        assert "hard cap" in res.stop_reason


@needs_grids
def test_the_median_statistic_certifies_the_same_surface(tmp_path):
    """The looser (documented, opt-in) statistic stops at the same RMSE.

    On the single-start grid it stopped *earlier* than the max statistic (256
    points vs the 300-point cap); on the multi-start rebuild both stop at the
    same iteration (240).  What survives either way is that it certifies, that
    it does so inside the budget, and that the surface it certifies is at the
    floor -- so that is what is asserted.
    """
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth("butanol", root=GT_DIR)
    res, _f, rmse = _run_real_loop(gt, tmp_path, corr_statistic="median", seed=0)
    assert res.converged
    assert res.n_ok < res.guidelines["max_points"]
    assert rmse < gt.gaff2_baseline_rmse()
    assert rmse < 0.42
    # the deviation from the specification is recorded, not silent
    assert any("LOOSER" in n for n in res.final_convergence.notes)


# ------------------------------------------------------- real generation


@pytest.mark.slow
@pytest.mark.needs_rdkit
@pytest.mark.needs_openmm
@pytest.mark.needs_ml
@pytest.mark.needs_ambertools
@pytest.mark.skipif(
    not (_has("rdkit") and _has("openmm") and _has("torchani") and _has("ase")),
    reason="needs RDKit, OpenMM, ASE and TorchANI",
)
@pytest.mark.skipif(not _amber_available(), reason="needs antechamber/parmchk2/tleap")
def test_generate_two_real_grid_nodes_end_to_end(tmp_path):
    """The real pipeline, on two nodes: topology, ANI-2x, OpenMM, store."""
    from benchmarks.ground_truth.generate import GRIDS, generate
    from parametrizani2.store import PointStore

    spec = GRIDS["butane"]
    stats = generate(
        spec,
        out_dir=str(tmp_path / "out"),
        work_root=str(tmp_path / "work"),
        workers=1,
        limit=2,
    )
    assert stats["n_computed"] == 2
    assert stats["n_ok"] == 2, stats["failure_reasons"]

    store = PointStore.open(str(tmp_path / "work" / "butane" / "store"))
    try:
        p = store.points[0]
        assert p.ok and p.e_ref is not None and p.e_mm is not None
        assert p.geom_ref.shape == (14, 3)
        # periodic: 179.99999999999994 and -180 are the same angle (the
        # unwrapped difference read 360 on GitHub's Linux runner, 2026-12-10)
        from parametrizani2.types import wrap_deg
        assert abs(wrap_deg(p.angles_ref[0] - p.target[0])) < 1.0
        assert abs(p.e_mm_restraint) < 0.5
        assert "mm_e_gaff2" in p.meta
        assert p.meta["ref_fmax_reached"] <= 0.011
        assert len(p.angles_instances) == len(store.meta["instances"])
    finally:
        store.close()

    # re-running must compute nothing (resume) and still export
    again = generate(
        spec,
        out_dir=str(tmp_path / "out"),
        work_root=str(tmp_path / "work"),
        workers=1,
        limit=2,
    )
    assert again["n_computed"] == 0
    assert again["n_skipped"] == 2
    assert os.path.exists(os.path.join(str(tmp_path / "out"), "butane_grid.npz"))
