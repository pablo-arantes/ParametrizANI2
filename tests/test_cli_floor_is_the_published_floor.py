"""The CLI's ground-truth floor IS the published floor, on every grid.

**The defect (2026-12-09).**  ``refit --ground-truth NAME --term-search none
--no-ridge-auto`` fitted the grid's stored *index*-level ``e_mm`` with its
stored index-level instance list, while every published floor
(``gtfit.consistent_full_grid_fit``) is the *type*-level ``E_MM`` with every
torsion on a driven central type bond, measured on the stored geometries:

=========  ===========  ===========  =================
grid       CLI before   published    CLI after
=========  ===========  ===========  =================
butane     0.0037898    0.0038687    equal to 1e-12
butanol    0.1919341    0.1877133    equal to 1e-12
ccssco     1.0258229    1.0258229    equal to 1e-12
=========  ===========  ===========  =================

Swapping only the surface was measured and is *worse* (0.2117 on butanol):
type-level zeroing with the 18-instance index list leaves nine zeroed
torsions with no column.  The repair is one implementation: the CLI builds
its design through ``benchmarks.ground_truth.consistent.consistent_design``,
which ``gtfit.consistent_full_grid_fit`` itself calls.

The acceptance test is **structural**: the CLI number is compared with
``consistent_full_grid_fit`` computed live, on every grid that carries a
type-level sidecar (the development grids and every one under ``unseen/``),
so it stays true when the grids' data are regenerated.  No floor is pinned
here.  Every CLI run writes under ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2 import cli  # noqa: E402


def _sidecar_grids():
    """``(name, root)`` of every committed grid with a type-level sidecar."""
    try:
        cli._ensure_benchmarks_importable()
        from benchmarks.ground_truth.consistent import typelevel_files
        from benchmarks.ground_truth.loader import available
        from benchmarks.unseen.molecules import UNSEEN_DIR
    except Exception:  # noqa: BLE001
        return []
    out = []
    for root in (None, UNSEEN_DIR):
        for name in available(root):
            if typelevel_files(name, root)[0]:
                out.append((name, root))
    return out


GRIDS = _sidecar_grids()


def _ids(grids):
    return [name for name, _root in grids]


def _refit(tmp_path, tag, name, root, *extra):
    out = tmp_path / tag
    argv = ["refit", "--ground-truth", name, "--out", str(out), "--no-plots",
            "--no-export", "--log-level", "ERROR", "--quiet", *extra]
    if root:
        argv += ["--root", root]
    assert cli.main(argv) == 0
    return json.loads((out / "run.json").read_text())["fit"]


def _published(name, root, **kw):
    from benchmarks.ground_truth.consistent import grid_system
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation import gtfit

    load_kw = {"root": root} if root else {}
    gt = load_ground_truth(name, zeroing="type", with_geometries=True, **load_kw)
    sysinfo = grid_system(name)
    res, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo, **kw)
    return gt, sysinfo, res, rmse


def test_the_development_grids_and_the_unseen_ones_are_all_covered():
    """The parametrization below must not be vacuous (a parser matching nothing)."""
    names = set(_ids(GRIDS))
    if not names:
        pytest.skip("no ground-truth grids in this checkout")
    assert {"butane", "butanol", "ccssco"} <= names
    assert any(root for _n, root in GRIDS), "no unseen grid with a sidecar found"


@pytest.mark.parametrize("name,root", GRIDS, ids=_ids(GRIDS))
def test_the_cli_floor_is_consistent_full_grid_fit(tmp_path, name, root):
    """The acceptance test: CLI floor == the published floor's function, to 1e-6."""
    pytest.importorskip("rdkit")
    fit = _refit(tmp_path, "floor", name, root, "--term-search", "none",
                 "--no-ridge-auto")
    _gt, sysinfo, res, published = _published(name, root)
    assert fit["rmse_train_kcal_relative"] == pytest.approx(published, abs=1e-6)
    assert fit["n_params"] == int(res.n_params)
    assert fit["ridge_used"] == 0.0 and fit["ridge_auto"] is False

    design = fit["ground_truth_design"]
    assert design["zeroing_requested"] == "auto"
    assert design["zeroing_used"] == "type"
    assert design["is_published_floor_design"] is True
    from benchmarks.ground_truth.consistent import instances_on_zeroed_type_bonds

    assert design["n_instances"] == len(
        instances_on_zeroed_type_bonds(None, sysinfo))


def test_the_cli_and_the_floor_share_one_implementation(tmp_path, monkeypatch):
    """Not a copy: the CLI goes through the very function the floor calls.

    ``gtfit`` re-exports the moved functions, so both names are one object,
    and a refit calls ``consistent.instances_on_zeroed_type_bonds`` -- the
    function ``consistent_full_grid_fit`` reaches through
    ``consistent_design`` -- exactly once.
    """
    if not any(n == "butane" for n, _r in GRIDS):
        pytest.skip("butane grid not on disk")
    from benchmarks.ground_truth import consistent
    from benchmarks.validation import gtfit

    for fn in ("instances_on_zeroed_type_bonds", "points_with_instances",
               "measure_instance_angles", "angle_blocks_for",
               "specs_from_grid", "consistent_design"):
        assert getattr(gtfit, fn) is getattr(consistent, fn), fn

    calls = []
    real = consistent.instances_on_zeroed_type_bonds

    def spy(gt, sysinfo):
        calls.append(gt.name)
        return real(gt, sysinfo)

    monkeypatch.setattr(consistent, "instances_on_zeroed_type_bonds", spy)
    _refit(tmp_path, "spy", "butane", None, "--term-search", "none",
           "--no-ridge-auto")
    assert calls == ["butane"]


def test_index_is_the_old_surface_and_says_it_is_not_a_floor(tmp_path, capsys):
    """``--zeroing index`` reproduces the pre-fix number and labels it.

    It is the grid's stored ``e_mm`` with its stored list, i.e.
    ``gtfit.full_grid_fit(gt, "shared")`` on the index-level grid -- kept for
    comparison, never presented as a floor.
    """
    if not any(n == "butanol" for n, _r in GRIDS):
        pytest.skip("butanol grid not on disk")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation import gtfit

    fit = _refit(tmp_path, "index", "butanol", None, "--term-search", "none",
                 "--no-ridge-auto", "--zeroing", "index")
    design = fit["ground_truth_design"]
    assert design["zeroing_used"] == "index"
    assert design["is_published_floor_design"] is False
    assert design["n_instances"] == 18
    _res, index_floor = gtfit.full_grid_fit(load_ground_truth("butanol"),
                                            "shared", "mm")
    assert fit["rmse_train_kcal_relative"] == pytest.approx(index_floor, abs=1e-6)
    _gt, _s, _r, published = _published("butanol", None)
    # the two surfaces really are different numbers on 1-butanol
    assert abs(fit["rmse_train_kcal_relative"] - published) > 1e-3

    capsys.readouterr()
    assert cli.main(["refit", "--ground-truth", "butanol", "--zeroing", "index",
                     "--term-search", "none", "--no-ridge-auto", "--no-plots",
                     "--no-export", "--out", str(tmp_path / "printed"),
                     "--log-level", "ERROR"]) == 0
    printed = capsys.readouterr().out
    assert "NOT the published floors' design" in printed
    assert "18 torsions" in printed


def test_the_surface_and_the_instance_count_are_printed(tmp_path, capsys):
    if not any(n == "butanol" for n, _r in GRIDS):
        pytest.skip("butanol grid not on disk")
    assert cli.main(["refit", "--ground-truth", "butanol", "--term-search",
                     "none", "--no-ridge-auto", "--no-plots", "--no-export",
                     "--out", str(tmp_path / "r"), "--log-level", "ERROR"]) == 0
    printed = capsys.readouterr().out
    assert "E_MM surface      type-level" in printed
    assert "27 torsions" in printed
    # the type-level design carries its geometries, so the keying is fully
    # verified and the stored list is not "re-derived": neither warning fires
    assert "PARTIALLY verified" not in printed
    assert "could not reduce the instance list" not in printed


def _grid_without_sidecar(tmp_path):
    from benchmarks.ground_truth.loader import HERE

    root = tmp_path / "grids"
    root.mkdir()
    for f in ("butane_grid.npz", "butane_geoms.npz"):
        shutil.copy(os.path.join(HERE, f), root / f)
    return str(root)


def test_auto_falls_back_to_the_grids_own_surface_and_says_why(tmp_path, capsys):
    if not any(n == "butane" for n, _r in GRIDS):
        pytest.skip("butane grid not on disk")
    root = _grid_without_sidecar(tmp_path)
    fit = _refit(tmp_path, "auto", "butane", root, "--term-search", "none",
                 "--no-ridge-auto")
    design = fit["ground_truth_design"]
    assert design["zeroing_requested"] == "auto"
    assert design["zeroing_used"] == "index"
    assert "no type-level E_MM sidecar" in design["auto_fallback_reason"]


def test_type_refuses_rather_than_falling_back(tmp_path):
    if not any(n == "butane" for n, _r in GRIDS):
        pytest.skip("butane grid not on disk")
    root = _grid_without_sidecar(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["refit", "--ground-truth", "butane", "--root", root,
                  "--zeroing", "type", "--no-plots", "--out",
                  str(tmp_path / "x"), "--log-level", "ERROR"])
    assert "--zeroing type" in str(exc.value)
    assert "sidecar" in str(exc.value)


def test_plot_fits_the_same_design_as_refit(tmp_path):
    """``plot --ground-truth`` draws the refit's fit, not a second one.

    Before 2026-12-09 the figure's fit was the driver's in-loop fitter, which
    has no instance list and so fitted ``nominal`` on the index-level surface.
    Its full-grid RMSE (the model surface the figure draws) is now the
    published floor itself.
    """
    pytest.importorskip("matplotlib")
    if not any(n == "butane" for n, _r in GRIDS):
        pytest.skip("butane grid not on disk")
    out = tmp_path / "figs"
    assert cli.main(["plot", "--ground-truth", "butane", "--which", "params",
                     "--term-search", "none", "--no-ridge-auto", "--out",
                     str(out), "--dpi", "60", "--log-level", "ERROR"]) == 0
    record = json.loads((out / "settings.json").read_text())["ground_truth_fit"]
    assert record["design"]["zeroing_used"] == "type"
    refit = _refit(tmp_path, "r", "butane", None, "--term-search", "none",
                   "--no-ridge-auto")
    assert record["rmse_train_kcal_relative"] == pytest.approx(
        refit["rmse_train_kcal_relative"], abs=1e-12)
    _gt, _s, _r, published = _published("butane", None)
    assert record["rmse_full_grid_kcal_relative"] == pytest.approx(
        published, abs=1e-9)


def test_info_names_the_surface_refit_uses(capsys):
    if not any(n == "butanol" for n, _r in GRIDS):
        pytest.skip("butanol grid not on disk")
    assert cli.main(["ground-truth", "--info", "butanol"]) == 0
    printed = capsys.readouterr().out
    assert "18 stored with the grid" in printed
    assert "type-level" in printed and "27 torsions" in printed
    assert cli.main(["ground-truth", "--list"]) == 0
    assert "type-level E_MM" in capsys.readouterr().out
