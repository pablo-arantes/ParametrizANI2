"""Figures build headless, from synthetic data, with no display.

Nothing here needs RDKit, OpenMM, AmberTools or a reference potential: the
surfaces are analytic and the parameter sets are built by hand, so these tests
run anywhere matplotlib imports.  They assert three things:

* every public figure function returns a :class:`matplotlib.figure.Figure`
  and writes a non-empty file when given ``save``;
* the backend stays non-interactive and ``pyplot.show`` is never called;
* the energy bookkeeping of DESIGN section 3.3 holds -- the figures are
  functions of **relative** energies only, so adding a constant to an input
  surface cannot change what is drawn.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")

from parametrizani2 import plots  # noqa: E402
from parametrizani2.types import FitTerm, ParameterSet  # noqa: E402

from matplotlib.figure import Figure  # noqa: E402


# --------------------------------------------------------------------------
# synthetic data
# --------------------------------------------------------------------------


def _all_titles(fig) -> str:
    """Titles from every alignment, plus the suptitle."""
    parts = []
    for ax in fig.axes:
        for loc in ("center", "left", "right"):
            parts.append(ax.get_title(loc=loc))
    if fig._suptitle is not None:
        parts.append(fig._suptitle.get_text())
    return " ".join(p for p in parts if p)


def _images(fig):
    return [im for ax in fig.axes for im in ax.get_images()]


def grid(d: int, step: float = 30.0) -> np.ndarray:
    axis = np.arange(-180.0, 180.0, step)
    mesh = np.meshgrid(*([axis] * d), indexing="ij")
    return np.column_stack([m.ravel() for m in mesh])


def analytic(angles: np.ndarray, scale: float = 1.0, offset: float = 0.0):
    """A smooth additive surface with a 3-fold and a 1-fold component."""
    angles = np.atleast_2d(angles)
    e = np.full(angles.shape[0], float(offset))
    for i in range(angles.shape[1]):
        phi = np.radians(angles[:, i])
        e += scale * (1.2 * np.cos(3 * phi) + 0.4 * np.cos(phi - 0.7))
    return e


def parameter_sets(n: int = 2):
    out = {}
    for i in range(n):
        key = f"c3-c3-c{i}-oh"
        out[key] = ParameterSet(
            quartet_key=key,
            atom_types=("c3", "c3", f"c{i}", "oh"),
            terms=[
                FitTerm(periodicity=1, pk=0.73, phase=155.0),
                FitTerm(periodicity=3, pk=1.35 - 0.2 * i, phase=0.0),
                FitTerm(periodicity=6, pk=0.11, phase=360.0),
            ],
        )
    return out


@pytest.fixture
def surf2():
    angles = grid(2)
    ref = analytic(angles, 1.0)
    mm = analytic(angles, 0.6)
    fit = ref + 0.05 * np.sin(np.radians(angles[:, 0]))
    return angles, ref, mm, fit


# --------------------------------------------------------------------------
# headless behaviour
# --------------------------------------------------------------------------


def test_pyplot_is_never_imported():
    """Headless by construction: plots.py must not pull in pyplot at all.

    pyplot is what selects a backend, opens windows and keeps every figure
    alive in a global registry.  Building bare Figures avoids all three.
    """
    source = open(plots.__file__).read()
    assert "import matplotlib.pyplot" not in source
    assert "pyplot." not in source
    assert not hasattr(plots, "plt")


def test_figures_do_not_land_in_the_pyplot_registry(surf2):
    """A bare Figure is owned by the caller and never retained globally."""
    import matplotlib.pyplot as plt

    before = len(plt.get_fignums())
    angles, ref, mm, fit = surf2
    plots.surface_panels(angles, {"reference": ref, "MM": mm, "fit": fit})
    plots.convergence_curves({"grid-random": {"n": [10, 20], "rmse_mean": [1.0, 0.5],
                                              "rmse_sd": [0.2, 0.1]}})
    plots.parameter_series(parameter_sets())
    plots.surface_3d(angles, ref)
    assert len(plt.get_fignums()) == before


def test_rc_params_are_not_mutated_globally(surf2):
    import matplotlib as mpl

    before = dict(mpl.rcParams)
    angles, ref, mm, fit = surf2
    plots.surface_panels(angles, {"reference": ref, "fit": fit})
    changed = [k for k in plots._RC if mpl.rcParams[k] != before[k]]
    assert changed == [], f"rcParams leaked: {changed}"


# --------------------------------------------------------------------------
# the relative-energy contract (DESIGN 3.3)
# --------------------------------------------------------------------------


def test_relative_puts_the_minimum_at_zero():
    out = plots.relative([3.0, 5.0, 4.0])
    assert out.min() == pytest.approx(0.0)
    assert out.max() == pytest.approx(2.0)


def test_relative_ignores_nan():
    out = plots.relative([np.nan, 2.0, 5.0])
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(0.0)


def test_align_surfaces_removes_each_constant_and_keeps_differences():
    a = np.array([0.0, 1.0, 2.0])
    b = a + 100.0                      # same shape, absurd offset
    out = plots.align_surfaces({"a": a, "b": b})
    assert np.allclose(out["a"], out["b"]), "a constant offset must vanish"
    assert min(out["a"].min(), out["b"].min()) == pytest.approx(0.0)


def test_align_surfaces_preserves_the_residual():
    a = np.array([0.0, 1.0, 2.0, 3.0])
    b = np.array([0.0, 1.1, 1.9, 3.2]) + 7.0
    out = plots.align_surfaces({"a": a, "b": b})
    resid = out["b"] - out["a"]
    expected = (b - b.mean()) - (a - a.mean())
    assert np.allclose(resid, expected)


def test_align_surfaces_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="different shapes"):
        plots.align_surfaces({"a": np.zeros(3), "b": np.zeros(4)})


def test_align_surfaces_masks_to_the_common_finite_set():
    a = np.array([0.0, 1.0, np.nan, 3.0])
    b = np.array([5.0, 6.0, 7.0, 8.0])
    out = plots.align_surfaces({"a": a, "b": b})
    assert np.isnan(out["a"][2])
    # the shift used only columns 0, 1, 3, where the two surfaces agree
    assert np.allclose(out["b"][[0, 1, 3]], out["a"][[0, 1, 3]])


@pytest.mark.parametrize("shift", [0.0, 12.5, -1e5])
def test_panels_are_invariant_under_a_constant_shift(surf2, shift):
    """An absolute offset is not physics and must not change the figure."""
    angles, ref, mm, fit = surf2
    base = plots.surface_panels(angles, {"reference": ref, "MM": mm, "fit": fit})
    moved = plots.surface_panels(
        angles,
        {"reference": ref + shift, "MM": mm + shift, "fit": fit + shift},
    )
    for im_a, im_b in zip(_images(base), _images(moved)):
        assert np.allclose(im_a.get_array(), im_b.get_array(), atol=1e-9)
        assert np.allclose(im_a.get_clim(), im_b.get_clim(), atol=1e-9)


# --------------------------------------------------------------------------
# reshaping helpers
# --------------------------------------------------------------------------


def test_grid_from_points_reshapes_a_full_grid():
    angles = grid(2, 90.0)
    values = analytic(angles)
    xs, ys, Z = plots.grid_from_points(angles, values)
    assert xs.size == ys.size == 4
    assert Z.shape == (4, 4)
    assert np.all(np.isfinite(Z))


def test_grid_from_points_leaves_missing_cells_nan():
    angles = grid(2, 90.0)
    values = analytic(angles)
    keep = np.arange(angles.shape[0]) != 5
    xs, ys, Z = plots.grid_from_points(angles[keep], values[keep])
    assert np.isnan(Z).sum() == 1, "a sparse sample must plot as sparse"


def test_grid_from_points_reduce_min_projects_d3():
    angles = grid(3, 120.0)
    values = analytic(angles)
    xs, ys, Z = plots.grid_from_points(angles, values, dims=(0, 1), reduce="min")
    assert Z.shape == (3, 3)
    # each cell is the minimum over the projected third dihedral
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            sel = (angles[:, 0] == x) & (angles[:, 1] == y)
            assert Z[i, j] == pytest.approx(values[sel].min())


def test_grid_from_points_rejects_bad_dims():
    with pytest.raises(ValueError, match="dims"):
        plots.grid_from_points(grid(2, 120.0), analytic(grid(2, 120.0)), dims=(0, 3))


def test_grid_from_points_rejects_length_mismatch():
    with pytest.raises(ValueError, match="values"):
        plots.grid_from_points(grid(2, 120.0), [1.0, 2.0])


def test_slice_indices_is_periodic():
    angles = np.array([[0.0, -180.0], [0.0, 180.0], [0.0, 90.0]])
    idx = plots.slice_indices(angles, {1: 180.0})
    assert sorted(idx.tolist()) == [0, 1], "+-180 are the same node"


def test_aggregate_runs_over_ragged_curves():
    runs = [
        {"n": [10, 20, 30], "rmse": [1.0, 0.5, 0.25]},
        {"n": [10, 20], "rmse": [1.2, 0.7]},
    ]
    out = plots.aggregate_runs(runs)
    assert out["n"] == [10, 20, 30]
    assert out["rmse_mean"][0] == pytest.approx(1.1)
    assert out["n_runs_at_n"] == [2, 2, 1]
    assert out["rmse_sd"][2] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# every public figure builds
# --------------------------------------------------------------------------


def test_surface_heatmap(tmp_path, surf2):
    angles, ref, _, _ = surf2
    path = os.path.join(tmp_path, "heat.png")
    fig = plots.surface_heatmap(angles, ref, title="t", labels=["a", "b"],
                                save=path)
    assert isinstance(fig, Figure)
    assert os.path.getsize(path) > 1000


def test_residual_heatmap_is_symmetric_about_zero(surf2):
    angles, ref, _, fit = surf2
    fig = plots.residual_heatmap(angles, fit - ref)
    images = fig.axes[0].get_images()
    assert images, "no image was drawn"
    vmin, vmax = images[0].get_clim()
    assert vmin == pytest.approx(-vmax), "the neutral colour must be zero"


def test_residual_heatmap_handles_an_all_zero_residual(surf2):
    angles, ref, _, _ = surf2
    fig = plots.residual_heatmap(angles, np.zeros_like(ref))
    vmin, vmax = fig.axes[0].get_images()[0].get_clim()
    assert vmax > 0 and vmin == pytest.approx(-vmax)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_surface_panels_every_dimension(tmp_path, d):
    angles = grid(d, 60.0 if d == 3 else 30.0)
    ref = analytic(angles)
    mm = analytic(angles, 0.5)
    fit = ref + 0.02
    path = os.path.join(tmp_path, f"panels{d}.png")
    fig = plots.surface_panels(
        angles, {"reference": ref, "MM": mm, "fit": fit},
        labels=[f"t{i}" for i in range(d)], save=path)
    assert isinstance(fig, Figure)
    assert os.path.getsize(path) > 1000


def test_surface_panels_without_a_residual_panel(surf2):
    angles, ref, mm, _ = surf2
    fig = plots.surface_panels(angles, {"reference": ref, "MM": mm},
                               residual_of=None)
    # two energy panels, one shared colour bar, no diverging panel
    assert len([ax for ax in fig.axes if ax.get_images()]) == 2


def test_surface_panels_matches_residual_names_loosely(surf2):
    angles, ref, mm, fit = surf2
    fig = plots.surface_panels(
        angles, {"reference (ANI-2x)": ref, "MM (zeroed)": mm, "fit (N=34)": fit})
    assert "fit (N=34) - reference (ANI-2x)" in _all_titles(fig)


def test_surface_panels_rejects_an_empty_input():
    with pytest.raises(ValueError, match="no surfaces"):
        plots.surface_panels(grid(2, 120.0), {})


def test_surface_panels_with_sampled_overlay(surf2):
    angles, ref, mm, fit = surf2
    fig = plots.surface_panels(angles, {"reference": ref, "fit": fit},
                               sampled=angles[::7])
    assert isinstance(fig, Figure)


def test_slice_panels(tmp_path):
    angles = grid(3, 60.0)
    ref = analytic(angles)
    mm = analytic(angles, 0.5)
    path = os.path.join(tmp_path, "slices.png")
    fig = plots.slice_panels(angles, {"reference": ref, "MM": mm},
                             fixed_dim=2, n_slices=3, save=path)
    assert isinstance(fig, Figure)
    assert os.path.getsize(path) > 1000


def test_slice_panels_default_slices_are_real_nodes_and_include_zero():
    angles = grid(3, 60.0)
    fig = plots.slice_panels(angles, {"reference": analytic(angles)},
                             fixed_dim=2, n_slices=3)
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert any("= 0 deg" in t for t in titles), titles
    for t in titles:
        if "=" in t:
            value = float(t.split("=")[1].split("deg")[0])
            assert value in set(np.arange(-180.0, 180.0, 60.0))


def test_slice_panels_refuses_d2():
    angles = grid(2, 90.0)
    with pytest.raises(ValueError, match="d >= 3"):
        plots.slice_panels(angles, {"reference": analytic(angles)})


def test_slice_panels_rejects_a_bad_fixed_dim():
    angles = grid(3, 120.0)
    with pytest.raises(ValueError, match="fixed_dim"):
        plots.slice_panels(angles, {"reference": analytic(angles)}, fixed_dim=9)


def test_surface_3d(tmp_path, surf2):
    angles, ref, _, _ = surf2
    path = os.path.join(tmp_path, "s3d.png")
    fig = plots.surface_3d(angles, ref, save=path)
    assert isinstance(fig, Figure)
    assert os.path.getsize(path) > 1000


def test_convergence_curves_markers_and_guidelines(tmp_path):
    runs = [
        {"n": [20, 30, 40, 50], "rmse": [0.8, 0.6, 0.5, 0.45]},
        {"n": [20, 30, 40, 50], "rmse": [0.9, 0.7, 0.52, 0.47]},
    ]
    path = os.path.join(tmp_path, "conv.png")
    fig = plots.convergence_curves(
        {"grid-random": {"runs": runs}},
        rmse_full_grid=0.3938, rmse_gaff2=0.7538, d=2, nmax=5,
        n_grid_nodes=576, save=path)
    ax = fig.axes[0]
    ys = sorted(line.get_ydata()[0] for line in ax.get_lines()
                if len(set(line.get_ydata())) == 1 and len(line.get_ydata()) == 2)
    assert pytest.approx(0.3938, abs=1e-9) in ys
    assert pytest.approx(0.7538, abs=1e-9) in ys
    text = " ".join(t.get_text() for t in ax.texts)
    for label in ("2*d*nmax = 20", "4*d*nmax = 40", "6*d*nmax = 60"):
        assert label in text
    assert "full-grid fit" in text and "default GAFF2" in text
    assert os.path.getsize(path) > 1000


def test_convergence_curves_accepts_a_bare_run_list():
    fig = plots.convergence_curves(
        {"sobol": [{"n": [10, 20], "rmse": [1.0, 0.5]}]})
    assert isinstance(fig, Figure)


def test_convergence_curves_accepts_preaggregated():
    fig = plots.convergence_curves(
        {"grid-random": {"n": [10, 20], "rmse_mean": [1.0, 0.5],
                         "rmse_sd": [0.1, 0.05]}})
    assert isinstance(fig, Figure)


def test_convergence_curves_rejects_an_unknown_shape():
    with pytest.raises(ValueError, match="rmse_mean"):
        plots.convergence_curves({"bad": {"x": [1], "y": [2]}})


def test_convergence_curves_log_scale():
    fig = plots.convergence_curves(
        {"a": {"n": [10, 20], "rmse_mean": [1.0, 0.5], "rmse_sd": [0.5, 0.4]}},
        logy=True)
    assert fig.axes[0].get_yscale() == "log"


def test_convergence_curves_series_colours_are_assigned_in_order():
    curves = {f"mode{i}": {"n": [10, 20], "rmse_mean": [1.0, 0.5]}
              for i in range(3)}
    fig = plots.convergence_curves(curves)
    colours = [ln.get_color() for ln in fig.axes[0].get_lines()
               if ln.get_label() in curves]
    assert colours == list(plots.SERIES[:3])


def test_sampled_points_single_panel(tmp_path, surf2):
    angles, ref, _, _ = surf2
    path = os.path.join(tmp_path, "sp.png")
    fig = plots.sampled_points(angles, ref, angles[::5], n_grid_nodes=len(ref),
                               save=path)
    assert isinstance(fig, Figure)
    assert len([ax for ax in fig.axes if ax.get_images()]) == 1
    assert os.path.getsize(path) > 1000


def test_sampled_points_three_panels_and_caption(surf2):
    angles, ref, _, fit = surf2
    fig = plots.sampled_points(angles, ref, angles[::5], fitted=fit,
                               n_grid_nodes=len(ref), rmse=0.47)
    assert len([ax for ax in fig.axes if ax.get_images()]) == 3
    caption = fig._suptitle.get_text()
    assert "white circles" in caption
    assert "RMSE vs the full grid 0.470" in caption


def test_sampled_points_slice_splits_in_and_out(surf2):
    angles = grid(3, 60.0)
    ref = analytic(angles)
    sampled = angles[::11]
    fig = plots.sampled_points(angles, ref, sampled, slice_at={2: 0.0})
    caption = fig._suptitle.get_text()
    assert "lie in it" in caption
    assert "off this slice" in caption


def test_sampled_points_rejects_an_empty_slice(surf2):
    angles = grid(3, 60.0)
    with pytest.raises(ValueError, match="no grid rows match"):
        plots.sampled_points(angles, analytic(angles), angles[::11],
                             slice_at={2: 17.0})


def test_sampled_points_with_no_points(surf2):
    angles, ref, _, _ = surf2
    fig = plots.sampled_points(angles, ref, np.zeros((0, 2)))
    assert isinstance(fig, Figure)


def test_parameter_series(tmp_path):
    path = os.path.join(tmp_path, "ps.png")
    fig = plots.parameter_series(parameter_sets(2), save=path)
    assert isinstance(fig, Figure)
    assert os.path.getsize(path) > 1000


def test_parameter_series_annotates_the_unexportable_constant():
    sets = parameter_sets(1)
    fig = plots.parameter_series(sets)
    titles = _all_titles(fig)
    total = sum(t.pk for t in next(iter(sets.values())).terms)
    assert "NOT exportable" in titles
    assert f"{total:.4f}" in titles


def test_parameter_series_normalises_a_360_degree_phase():
    fig = plots.parameter_series(parameter_sets(1))
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert not any("360" in t for t in texts), texts
    assert any(t.startswith("0") for t in texts), texts


def test_parameter_series_single_series_has_no_legend_box():
    fig = plots.parameter_series(parameter_sets(1))
    assert all(ax.get_legend() is None for ax in fig.axes)


def test_parameter_series_with_a_reference_overlay_gets_a_legend():
    fitted = parameter_sets(1)
    ref = {k: ParameterSet(quartet_key=k, atom_types=v.atom_types,
                           terms=[FitTerm(periodicity=3, pk=1.4, phase=0.0)])
           for k, v in fitted.items()}
    fig = plots.parameter_series(fitted, reference_sets=ref)
    assert any(ax.get_legend() is not None for ax in fig.axes)


def test_parameter_series_tolerates_an_empty_set():
    empty = {"a-b-c-d": ParameterSet(quartet_key="a-b-c-d", atom_types=None,
                                     terms=[])}
    fig = plots.parameter_series(empty)
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert any("below export tolerance" in t for t in texts)


def test_parameter_series_rejects_nothing_to_plot():
    with pytest.raises(ValueError, match="no parameter sets"):
        plots.parameter_series({})


# --------------------------------------------------------------------------
# missing data must never be smoothed away
# --------------------------------------------------------------------------


def test_interpolation_falls_back_to_nearest_when_cells_are_missing(surf2):
    angles, ref, _, _ = surf2
    ref = ref.copy()
    ref[7] = np.nan
    fig = plots.surface_heatmap(angles, ref, interpolation="bicubic")
    image = fig.axes[0].get_images()[0]
    assert image.get_interpolation() == "nearest"


def test_interpolation_is_respected_when_the_grid_is_complete(surf2):
    angles, ref, _, _ = surf2
    fig = plots.surface_heatmap(angles, ref, interpolation="bicubic")
    assert fig.axes[0].get_images()[0].get_interpolation() == "bicubic"


def test_save_figure_creates_the_parent_directory(tmp_path, surf2):
    angles, ref, _, _ = surf2
    path = os.path.join(tmp_path, "deep", "nested", "f.png")
    fig = plots.surface_heatmap(angles, ref)
    assert plots.save_figure(fig, path, dpi=60) == path
    assert os.path.getsize(path) > 500
