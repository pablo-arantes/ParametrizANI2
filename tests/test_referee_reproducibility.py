"""Audit item 10: a referee must be able to reproduce the headline.

    "A referee cannot reproduce the headline on their own molecule: no way to
    build a grid, no GAFF2 baseline in any run output, and ``--ground-truth``
    fails from every directory."

Each of the three parts is pinned here.

1. **GAFF2 in every run output.** ``fit`` and ``refit`` record the default
   GAFF2 RMSE next to the fitted RMSE, over **the same points**, in
   ``run.json`` and in the printed report. Checked against the grids' own
   ``gaff2_baseline_rmse`` and, for the computed baseline, against the unseen
   grids' committed ``e_gaff2`` column, which was produced by a separate
   script with the same protocol.
2. **A grid for your own molecule.** ``fit --full-grid`` is the item 7 recipe
   (``benchmarks/unseen/export_grid.py``) as one flag; it changes which points
   are computed and nothing about how. ``refit --store ... --term-search none
   --no-ridge-auto`` is its floor, and on the published unseen grids that
   reproduces the benchmark harness's floor (``gtfit.consistent_full_grid_fit``)
   -- so there is one floor, reached two ways, not two implementations.
3. **``--ground-truth`` from any directory**, tested from a temp working
   directory both as an editable install sees the package and as a wheel
   does.

Every CLI run here writes under ``tmp_path``; none writes into the repository.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2 import cli  # noqa: E402
from parametrizani2.fitting import rmse_relative  # noqa: E402

PY = sys.executable


def _grids_available(*names, root=None) -> bool:
    try:
        cli._ensure_benchmarks_importable()
        from benchmarks.ground_truth.loader import available

        have = set(available(root))
        return all(n in have for n in names)
    except Exception:  # noqa: BLE001
        return False


def _unseen_dir():
    cli._ensure_benchmarks_importable()
    from benchmarks.unseen.molecules import UNSEEN_DIR

    return UNSEEN_DIR


def _have_unseen(name) -> bool:
    try:
        return _grids_available(name, root=_unseen_dir())
    except Exception:  # noqa: BLE001
        return False


def _refit(tmp_path, tag, *argv):
    out = tmp_path / tag
    rc = cli.main(["refit", *argv, "--out", str(out), "--no-plots",
                   "--log-level", "ERROR"])
    assert rc == 0
    return json.loads((out / "run.json").read_text())["fit"]


needs_butanol = pytest.mark.skipif(not _grids_available("butanol"),
                                   reason="butanol grid not on disk")


# --------------------------------------------------------------------------
# 1. the GAFF2 baseline, on the same points
# --------------------------------------------------------------------------


@needs_butanol
def test_refit_records_gaff2_next_to_the_fit_on_the_same_points(tmp_path, capsys):
    from benchmarks.ground_truth.loader import load_ground_truth

    fit = _refit(tmp_path, "r", "--ground-truth", "butanol")
    g = fit["gaff2_baseline"]
    assert g["available"] is True
    assert g["same_points_as_fit"] is True
    assert g["n_points"] == fit["n_points"] == g["n_points_scored_by_fit"]
    gt = load_ground_truth("butanol")
    # the grid's own published definition of the baseline
    assert g["rmse_gaff2_kcal_relative"] == pytest.approx(
        gt.gaff2_baseline_rmse(), abs=1e-12)
    # uniform weights + a free constant: the centred RMSE IS rmse_train
    assert g["rmse_fit_kcal_relative"] == pytest.approx(
        fit["rmse_train_kcal_relative"], abs=1e-9)
    assert g["improvement_kcal"] == pytest.approx(
        g["rmse_gaff2_kcal_relative"] - g["rmse_fit_kcal_relative"])
    assert g["fit_beats_gaff2"] is True
    printed = capsys.readouterr().out
    assert "default GAFF2" in printed and "on the same 576 points" in printed


@needs_butanol
def test_the_energy_cap_moves_both_numbers_to_the_same_subset(tmp_path):
    """"Same points" means the fit's *scored* set, after the cap."""
    from benchmarks.ground_truth.loader import load_ground_truth

    cap = 2.0
    fit = _refit(tmp_path, "cap", "--ground-truth", "butanol",
                 "--energy-cap", str(cap))
    g = fit["gaff2_baseline"]
    gt = load_ground_truth("butanol")
    m = gt.mask()
    e_ref = np.asarray(gt.arrays["e_ref"], float)[m]
    e_g = np.asarray(gt.arrays["e_gaff2"], float)[m]
    keep = (e_ref - e_ref.min()) <= cap + 1e-12
    assert 0 < keep.sum() < m.sum()
    assert fit["n_points"] == int(keep.sum()) == g["n_points"]
    assert g["same_points_as_fit"] is True
    assert g["rmse_gaff2_kcal_relative"] == pytest.approx(
        rmse_relative(e_ref[keep], e_g[keep]), abs=1e-12)
    # and it is NOT the whole-grid number
    assert abs(g["rmse_gaff2_kcal_relative"] - gt.gaff2_baseline_rmse()) > 1e-3


@pytest.mark.skipif(not _grids_available("butane"),
                    reason="butane grid not on disk")
def test_a_store_carries_its_baseline_into_refit_and_says_when_it_has_none(tmp_path):
    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.store import PointStore

    gt = load_ground_truth("butane", with_geometries=True)
    root = str(tmp_path / "store")
    store = PointStore.create(root, meta=dict(gt.meta),
                              natoms=int(gt.meta["natoms"]))
    for p in gt.as_points(include_geometries=True):
        store.append(p)
    store.close()

    none = _refit(tmp_path, "none", "--store", root)
    assert none["gaff2_baseline"]["available"] is False
    assert "no GAFF2 energies" in none["gaff2_baseline"]["reason"]

    store = PointStore.open(root)
    store.update_meta({cli.GAFF2_META_KEY: cli._gaff2_from_grid(gt)})
    store.close()
    have = _refit(tmp_path, "have", "--store", root)
    # The store holds the grid's INDEX-level surface and list (it was built
    # from load_ground_truth("butane") above), so the like-for-like grid refit
    # is --zeroing index.  Since 2026-12-09 `refit --ground-truth` defaults to
    # the type-level design the published floors use
    # (reports/changes/cli_floor_consistency.md); that is a different
    # surface, and comparing a store of one with a refit of the other at
    # 1e-12 would test nothing.
    grid = _refit(tmp_path, "grid", "--ground-truth", "butane",
                  "--zeroing", "index")
    for key in ("rmse_gaff2_kcal_relative", "rmse_fit_kcal_relative", "n_points"):
        assert have["gaff2_baseline"][key] == pytest.approx(
            grid["gaff2_baseline"][key], abs=1e-12), key


def _have_mm_stack() -> bool:
    try:
        import openmm  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.needs_openmm
@pytest.mark.skipif(not (_have_mm_stack() and _have_unseen("acetanilide")),
                    reason="needs OpenMM and the unseen acetanilide grid")
def test_the_computed_baseline_reproduces_a_committed_grid_column():
    """``fit``'s GAFF2 evaluation against an independently produced column.

    The unseen grids' ``e_gaff2`` is written by a script, not by the CLI.
    ``cli._compute_gaff2_baseline`` must give the same energies from the same
    start, or the number a ``fit`` run reports is a different quantity from
    the published one. The stored geometries are float32, so the minimiser
    starts a rounding away from where the original run did.

    History of the column:

    - **Item 7:** ``benchmarks/unseen/export_grid.py`` wrote it as an
      unzeroed restrained minimisation from the then-stored ``geom_mm``.
      Measured max |diff| was 0.0064 kcal/mol over 144 nodes.
    - **2026-12-09, the third floor change:** the MM side's branch fix
      replaced ``geom_mm`` at (-90, -150) and (90, 150) and left ``e_gaff2``
      alone. From the new ``geom_mm`` those two nodes came out 0.143 kcal/mol
      higher than the column.
    - **2026-12-09, the fourth floor change**
      (``reports/changes/branch_consistent_eref.md``): ``e_gaff2`` was
      recomputed with the same multi-start policy as ``E_MM``, and the start
      each node's value came from is now stored as ``geom_gaff2``.

    So this asserts three things:

    1. From ``geom_gaff2``, the CLI reproduces the committed column.
    2. From the start the superseded column was computed from (the
       pre-branch-fix ``geom_mm``), the CLI reproduces the **superseded**
       column. That is the old assertion, kept on the data it was made on.
    3. From the current ``geom_mm``, the CLI's one start is never *below*
       the committed column, which is the lowest of the starts tried. It is
       above it only at the nodes listed.
    """
    from benchmarks.ground_truth.branch_consistent_eref import (
        load_superseded_state,
        superseded_path,
    )
    from benchmarks.ground_truth.loader import load_ground_truth

    root = cli._ensure_benchmarks_importable()
    gt = load_ground_truth("acetanilide", root=_unseen_dir(),
                           with_geometries=True)
    prmtop = os.path.join(root, "benchmarks", "ground_truth", "topology",
                          "acetanilide.prmtop")
    ctx = {"prmtop": prmtop,
           "dihedrals": [tuple(q) for q in gt.meta["dihedrals"]]}
    ids = np.asarray(gt.arrays["point_id"]).astype(int)
    committed = np.asarray(gt.arrays["e_gaff2"], float)
    e_ref = np.asarray(gt.arrays["e_ref"], float)

    # next to the grid that was loaded, not under `root`, which is the
    # checkout the CLI resolves and need not be the one under test
    sup_dir = os.path.join(os.path.dirname(_unseen_dir()), "superseded")
    pre_branch = os.path.join(sup_dir, "pre_branch_fix", "acetanilide_mm_side.npz")
    if not (os.path.isfile(pre_branch)
            and os.path.isfile(superseded_path("acetanilide", "gaff2"))):
        pytest.skip("the superseded acetanilide sides are not in this checkout")
    with np.load(os.path.join(_unseen_dir(), "acetanilide_geoms.npz"),
                 allow_pickle=True) as z:
        geom_gaff2 = np.asarray(z["geom_gaff2"], dtype=float)
    with np.load(pre_branch, allow_pickle=True) as z:
        started_from = np.asarray(z["geom_mm"], dtype=float)

    pts = gt.as_points(include_geometries=True)
    current_geom = [p.geom_mm for p in pts]

    def baseline_from(geoms):
        for p, g in zip(pts, geoms):
            p.geom_mm = g
        out = cli._compute_gaff2_baseline(pts, ctx)
        assert not out.get("unavailable"), out.get("unavailable")
        return np.array([out["by_point_id"].get(str(i), np.nan) for i in ids])

    # 1. from the stored GAFF2 geometry: the committed column, reproduced
    ours = baseline_from(geom_gaff2)
    both = np.isfinite(ours) & np.isfinite(committed)
    assert both.sum() == gt.mask().sum()
    assert np.max(np.abs(ours[both] - committed[both])) < 0.02
    assert rmse_relative(e_ref[both], ours[both]) == pytest.approx(
        gt.gaff2_baseline_rmse(), abs=2e-3)

    # 2. from the pre-branch-fix geom_mm: the SUPERSEDED column, reproduced
    old = load_superseded_state("acetanilide", "pre_eref_fix")
    old_col = np.asarray(old.arrays["e_gaff2"], float)
    then = baseline_from(started_from)
    assert np.max(np.abs(then[both] - old_col[both])) < 0.02

    # 3. from the current geom_mm: never below the committed column
    from_now = baseline_from(current_geom)
    diff = from_now - committed
    assert diff[both].min() > -0.02
    moved = np.flatnonzero(diff > 0.02)
    targets = np.asarray(gt.arrays["target"], float)[moved]
    assert sorted(map(tuple, targets.tolist())) == [(-90.0, -150.0), (-90.0, 30.0),
                                                       (90.0, -30.0), (90.0, 150.0)]
    # The four nodes are two mirror pairs (phi -> -phi; acetanilide is
    # achiral, so the two nodes of a pair are equivalent). Each pair's MEAN is
    # pinned, to 2e-3. The single nodes of the (-90, 30) / (90, -30) pair are
    # not reproducible to 2e-3 across machines. They gave 0.2083 / 0.2120 on
    # macOS arm64, then on GitHub's Linux runners 0.2134 / 0.2081 (run
    # 48657441977) and 0.2102 / 0.2112 (run 48668278604): they vary run to
    # run, for a cause not established. The pair mean was 0.2102, 0.2108 and
    # 0.2107. That pattern was found AFTER seeing those numbers (owner
    # decision, 2026-12-10). History: until 2026-12-10 this asserted the node
    # order [0.143, 0.208, 0.212, 0.143]. Briefly it asserted each pair as an
    # unordered pair, on a wrong "two minima swap" explanation.
    by_node = {tuple(t): d for t, d in zip(targets.tolist(), diff[moved])}
    for pair, want in ((((-90.0, -150.0), (90.0, 150.0)), 0.143),
                       (((-90.0, 30.0), (90.0, -30.0)), 0.210)):
        got = [by_node[n] for n in pair]
        assert np.mean(got) == pytest.approx(want, abs=2e-3), (pair, got)
    # and, as before this change, a `fit` run's one-start baseline still reads
    # the grid's baseline to 2e-3 (1.5527 against 1.5534)
    assert rmse_relative(e_ref[both], from_now[both]) == pytest.approx(
        gt.gaff2_baseline_rmse(), abs=2e-3)
    # the four, by cause: two are the MM branch fix's (the current geom_mm
    # sits in a higher GAFF2 basin, as before this change); two are this
    # change's (multi-start found a lower GAFF2 minimum the old start missed)
    lowered = np.flatnonzero(np.abs(committed - old_col) > 0.02)
    assert sorted(map(tuple, np.asarray(gt.arrays["target"], float)[lowered].tolist())) \
        == [(-90.0, 30.0), (90.0, -30.0)]
    assert np.all(committed[lowered] < old_col[lowered])


# --------------------------------------------------------------------------
# 2. a grid for your own molecule, and its floor
# --------------------------------------------------------------------------


def _dry(tmp_path, *extra):
    out = tmp_path / "dry"
    rc = cli.main(["fit", "--smiles", "CCOC", "--dihedrals", "0,1,2,3",
                   "--out", str(out), "--dry-run", "--log-level", "ERROR",
                   *extra])
    return rc, out


def test_full_grid_is_the_enumeration_recipe_and_nothing_else(tmp_path):
    rc, out = _dry(tmp_path, "--full-grid", "--grid-step", "24")
    assert rc == 0
    payload = json.loads((out / "settings.json").read_text())
    n = 15  # 360 / 24, d = 1
    assert payload["full_grid"]["n_nodes"] == n
    assert payload["sampling_settings"]["mode"] == "grid-random"
    loop = payload["loop_settings"]
    assert loop["max_points"] == n and loop["max_attempts"] == n
    assert loop["n_min"] == n + 1          # no in-loop fit, so no early stop
    # nothing about HOW a point is computed changes: fit settings untouched
    rc2, out2 = _dry(tmp_path / "plain", "--grid-step", "24")
    plain = json.loads((out2 / "settings.json").read_text())
    assert payload["fit_settings"] == plain["fit_settings"]
    for key in ("n_starts", "reference", "fmax", "opt_steps", "mm_mode",
                "mm_force_constant", "mm_tolerance", "zero_scope"):
        assert payload["flags"][key] == plain["flags"][key], key
    assert plain["full_grid"] is None


@pytest.mark.parametrize("extra", [["--max-points", "10"], ["--n-min", "3"],
                                   ["--mode", "continuous-random"],
                                   ["--max-attempts", "99"]])
def test_full_grid_refuses_a_contradicting_flag(tmp_path, extra):
    with pytest.raises(SystemExit) as exc:
        _dry(tmp_path, "--full-grid", "--grid-step", "24", *extra)
    assert "--full-grid sets" in str(exc.value)


def test_full_grid_needs_a_step_that_divides_360(tmp_path):
    with pytest.raises(SystemExit) as exc:
        _dry(tmp_path, "--full-grid", "--grid-step", "7")
    assert "divides 360" in str(exc.value)


@pytest.mark.skipif(not _have_unseen("acetanilide"),
                    reason="unseen acetanilide grid not on disk")
def test_the_cli_floor_is_the_benchmark_floor(tmp_path):
    """One floor, two routes: ``refit`` and ``gtfit.consistent_full_grid_fit``.

    The unseen grids were built by ``fit`` itself (item 7), so they are what
    ``fit --full-grid`` produces for a user's molecule. Their published floor
    and default-GAFF2 baseline (reports/SUMMARY.md section 4: acetanilide
    1.9104 / 0.6591) must come out of the CLI unchanged.
    """
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.unseen.export_grid import unseen_system
    from benchmarks.validation import gtfit

    fit = _refit(tmp_path, "floor", "--ground-truth", "acetanilide",
                 "--root", _unseen_dir(), "--term-search", "none",
                 "--no-ridge-auto")
    gt = load_ground_truth("acetanilide", root=_unseen_dir(), zeroing="type",
                           with_geometries=True)
    _, harness = gtfit.consistent_full_grid_fit(gt, unseen_system("acetanilide"))
    assert fit["rmse_train_kcal_relative"] == pytest.approx(harness, abs=1e-6)
    g = fit["gaff2_baseline"]
    assert g["same_points_as_fit"] is True
    assert g["rmse_gaff2_kcal_relative"] == pytest.approx(
        gt.gaff2_baseline_rmse(), abs=1e-12)
    assert fit["ridge_used"] == 0.0 and fit["ridge_auto"] is False


def _chemistry_ready() -> bool:
    if shutil.which("antechamber") is None and not os.path.exists(
            os.path.join(os.path.dirname(PY), "antechamber")):
        return False
    try:
        status = cli._stage_status()
    except Exception:  # noqa: BLE001
        return False
    return all(info.get("factory") for info in status.values())


@pytest.mark.slow
@pytest.mark.needs_ml
@pytest.mark.needs_ambertools
@pytest.mark.skipif(not _chemistry_ready(),
                    reason="needs AmberTools, OpenMM, RDKit and ANI-2x")
def test_a_new_molecule_end_to_end_grid_fit_floor_and_gaff2(tmp_path):
    """The whole referee path on a molecule no benchmark uses (~10 s).

    Methoxyethane, d = 1, 30 deg (12 nodes), one start per node: the
    cheapest real run. ``fit --full-grid`` must compute every node and record
    the shipped fit next to default GAFF2; the floor refit of its store must
    see the same GAFF2 on the same points and sit at or below the shipped fit.
    """
    out = tmp_path / "grid"
    res = subprocess.run(
        [PY, "-m", "parametrizani2", "fit", "--smiles", "CCOC",
         "--dihedrals", "0,1,2,3", "--full-grid", "--grid-step", "30",
         "--n-starts", "1", "--no-plots", "--out", str(out),
         "--log-level", "WARNING"],
        cwd=str(tmp_path), capture_output=True, text=True, timeout=900,
        env={**os.environ, "PYTHONPATH": REPO},
    )
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    run = json.loads((out / "run.json").read_text())
    assert run["loop"]["n_ok"] + run["loop"]["n_failed"] == 12
    g = run["fit"]["gaff2_baseline"]
    assert g["available"] is True
    assert g["n_points"] == run["fit"]["n_points"] == run["loop"]["n_ok"]
    assert "default GAFF2" in res.stdout

    from parametrizani2.store import PointStore

    store = PointStore.open(str(out / "store"), load_geometries=False)
    stored = store.meta[cli.GAFF2_META_KEY]
    store.close()
    assert len(stored["by_point_id"]) + len(stored["failed"]) == run["loop"]["n_ok"]

    floor = _refit(tmp_path, "floor", "--store", str(out / "store"),
                   "--term-search", "none", "--no-ridge-auto")
    fg = floor["gaff2_baseline"]
    assert fg["rmse_gaff2_kcal_relative"] == pytest.approx(
        g["rmse_gaff2_kcal_relative"], abs=1e-12)
    assert floor["rmse_train_kcal_relative"] <= \
        run["fit"]["rmse_train_kcal_relative"] + 1e-9


# --------------------------------------------------------------------------
# 3. --ground-truth from any directory
# --------------------------------------------------------------------------


def _cli(cwd, pythonpath, *argv):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = pythonpath
    return subprocess.run([PY, "-m", "parametrizani2", *argv], cwd=str(cwd),
                          capture_output=True, text=True, timeout=300, env=env)


@needs_butanol
def test_ground_truth_commands_work_from_an_unrelated_directory(tmp_path):
    """As an editable install sees it: the package imported from the checkout.

    ``plot`` needs matplotlib, the ``[plots]`` extra.  The core CI job
    installs NumPy and SciPy only, so there it must fail cleanly and name the
    missing package; with matplotlib it must succeed.  (Until 2026-12-10 this
    test required success everywhere, and failed in every core CI job.)
    """
    import importlib.util

    have_mpl = importlib.util.find_spec("matplotlib") is not None
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    for argv in (["ground-truth", "--list"],
                 ["ground-truth", "--info", "butanol"],
                 ["refit", "--ground-truth", "butanol", "--no-plots",
                  "--out", str(tmp_path / "refit")]):
        res = _cli(cwd, REPO, *argv)
        assert res.returncode == 0, (argv, res.stderr[-2000:])
    plot = ["plot", "--ground-truth", "butane", "--which", "params",
            "--term-search", "none", "--out", str(tmp_path / "figs")]
    res = _cli(cwd, REPO, *plot)
    if have_mpl:
        assert res.returncode == 0, (plot, res.stderr[-2000:])
    else:
        assert res.returncode != 0, (plot, res.stdout[-2000:])
        assert "matplotlib" in res.stderr, res.stderr[-2000:]
    assert (tmp_path / "refit" / "run.json").is_file()
    assert os.listdir(cwd) == []          # nothing written into the cwd


@needs_butanol
def test_a_non_editable_install_finds_the_grids_through_root(tmp_path):
    """As a wheel sees it: the package copied away from the checkout.

    Without help it must fail and say where it looked; ``--root`` pointing at
    a checkout's grids is enough, from any directory, without shadowing the
    installed package with ``PYTHONPATH``.
    """
    site = tmp_path / "site"
    shutil.copytree(os.path.join(REPO, "parametrizani2"),
                    site / "parametrizani2",
                    ignore=shutil.ignore_patterns("__pycache__"))
    cwd = tmp_path / "elsewhere"
    cwd.mkdir()
    grids = os.path.join(REPO, "benchmarks", "ground_truth")

    lost = _cli(cwd, str(site), "ground-truth", "--list")
    assert lost.returncode != 0
    assert "Looked for" in lost.stderr and "--root" in lost.stderr

    found = _cli(cwd, str(site), "ground-truth", "--list", "--root", grids)
    assert found.returncode == 0, found.stderr[-2000:]
    assert "butanol" in found.stdout
    refit = _cli(cwd, str(site), "refit", "--ground-truth", "butanol",
                 "--root", grids, "--no-plots", "--out", str(tmp_path / "r"))
    assert refit.returncode == 0, refit.stderr[-2000:]
    assert "default GAFF2" in refit.stdout
    # the copy, not the checkout, is what ran
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(site)
    probe = subprocess.run(
        [PY, "-c", "import parametrizani2; print(parametrizani2.__file__)"],
        cwd=str(cwd), capture_output=True, text=True, env=env, timeout=60)
    assert probe.stdout.strip().startswith(str(site))
    assert os.listdir(cwd) == []
