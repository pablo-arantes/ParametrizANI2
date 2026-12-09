"""
Figures for ParametrizANI2.

Every public function in this module

* **takes data and returns a** :class:`matplotlib.figure.Figure`;
* accepts an optional ``save`` path and writes the file itself if given;
* is **headless by construction**: nothing here imports ``pyplot``.  Figures
  are built as bare :class:`~matplotlib.figure.Figure` objects, so no backend
  is ever selected, no window can open, ``show()`` cannot be called, and the
  figures do not accumulate in ``pyplot``'s global registry -- the caller owns
  each figure and is free to drop it.  The same call therefore works
  identically in pytest, in a script and in a Colab cell (where
  ``IPython.display.display(fig)`` renders it).
* changes no global state: the house ``rcParams`` are applied through
  :func:`matplotlib.rc_context` for the duration of one figure build only.

Relative energies, always
-------------------------
DESIGN section 3.3: the fitted global constant ``c0`` is **not exportable**,
so an absolute energy produced by this package has no transferable meaning.
Every energy surface that enters a figure here is therefore passed through
:func:`align_surfaces` (or :func:`relative`), which

1. mean-centres each surface -- the least-squares-optimal constant between two
   surfaces is the difference of their means, so mean-centring is exactly the
   shift that an honest comparison is allowed to make, and
2. applies **one** common shift to the whole set so that the minimum of the
   aligned group is zero and the panels remain directly comparable.

Residuals are then differences of mean-centred surfaces, i.e. the residual a
constant offset cannot explain away.  Colour-bar labels say
``Relative energy`` for this reason, and the functions have no way to plot an
absolute energy.

Colour
------
* **Magnitude** (an energy surface) -- one perceptually uniform sequential
  map, ``viridis`` by default: monotone in lightness, colour-vision-deficiency
  safe, and the map Pablo's own ``reference/rotprof_2D`` scripts use.
* **Polarity** (a residual) -- a two-hue diverging map with a neutral
  midpoint, ``RdBu_r``, with limits forced symmetric about zero so the neutral
  colour *is* zero.
* **Identity** (series in a line plot) -- :data:`SERIES`, assigned in fixed
  order and never cycled, each with its own marker and dash so identity never
  rests on colour alone.
"""

from __future__ import annotations

import os
import textwrap
from contextlib import contextmanager
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "SERIES",
    "SEQUENTIAL_CMAP",
    "DIVERGING_CMAP",
    "relative",
    "align_surfaces",
    "grid_from_points",
    "slice_indices",
    "aggregate_runs",
    "save_figure",
    "surface_heatmap",
    "surface_panels",
    "residual_heatmap",
    "slice_panels",
    "surface_3d",
    "convergence_curves",
    "sampled_points",
    "parameter_series",
]

# --------------------------------------------------------------------------
# palette
# --------------------------------------------------------------------------

#: Categorical series colours, **assigned in this fixed order, never cycled**.
#: A validated colour-vision-deficiency-safe order; the first three slots are
#: safe for all-pairs forms (scatter/small multiples), which is why no figure
#: here puts more than three series in a scatter.  Past eight series, fold the
#: rest into one "other" entry rather than inventing a hue.
SERIES: Tuple[str, ...] = (
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#6250d6",  # violet
    "#e34948",  # red
)

#: Marker and dash per series slot: the secondary encoding that keeps identity
#: readable in greyscale, in print and for colour-vision-deficient readers.
_MARKERS: Tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")
_DASHES: Tuple[Any, ...] = ("-", "--", "-.", (0, (3, 1, 1, 1)),
                            ":", (0, (5, 2)), (0, (1, 1)), (0, (6, 2, 1, 2)))

#: Sequential map for magnitude (an energy surface).
SEQUENTIAL_CMAP = "viridis"
#: Diverging map for polarity (a residual), always centred on zero.
DIVERGING_CMAP = "RdBu_r"

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8a84"
SURFACE = "#ffffff"
#: Colour of a marker drawn on top of a sequential surface.  Not a series
#: colour: the sampled points are not a series, they are an annotation.
OVERLAY_FACE = "#ffffff"
OVERLAY_EDGE = "#0b0b0b"

_RC = {
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK_MUTED,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": INK_MUTED,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "xtick.color": INK_SECONDARY,
    "ytick.color": INK_SECONDARY,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": INK_MUTED,
    "lines.linewidth": 2.0,
    "lines.markersize": 4.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
}


def _mpl():
    """The matplotlib top-level module.  Deliberately *not* ``pyplot``."""
    import matplotlib

    return matplotlib


@contextmanager
def _style(extra: Optional[Mapping[str, Any]] = None):
    """Apply the house rcParams for the duration of one figure build.

    A context manager rather than a module-level ``rcParams.update`` so that
    importing :mod:`parametrizani2.plots` never changes how anybody else's
    figures look.  Yields a tiny namespace with the one constructor the
    figure functions need, so no ``pyplot`` import ever happens.
    """
    import matplotlib
    from matplotlib.figure import Figure

    rc = dict(_RC)
    if extra:
        rc.update(extra)
    with matplotlib.rc_context(rc):
        yield Figure


# --------------------------------------------------------------------------
# energy bookkeeping: relative, always
# --------------------------------------------------------------------------


def relative(values: Sequence[float]) -> np.ndarray:
    """Shift a surface so its minimum over the finite entries is zero.

    Use for a single surface shown on its own.  For two or more surfaces that
    share a colour scale use :func:`align_surfaces`, which removes each
    surface's own constant before applying one common shift.
    """
    arr = np.asarray(values, dtype=float).copy()
    finite = np.isfinite(arr)
    if np.any(finite):
        arr -= np.min(arr[finite])
    return arr


def align_surfaces(
    surfaces: Mapping[str, Sequence[float]],
    *,
    mask: Optional[Sequence[bool]] = None,
) -> Dict[str, np.ndarray]:
    """Put several surfaces on one honest, comparable relative scale.

    Each surface is mean-centred over the points where **every** surface is
    finite (and where ``mask`` is true, if given), which is the
    least-squares-optimal constant shift between them -- the only shift
    DESIGN section 3.3 permits.  A single common offset is then added to the
    whole group so the minimum of the aligned set is zero, which keeps the
    panels on one colour scale while leaving every *difference between*
    surfaces untouched.

    Returns a new dict; the inputs are not modified.
    """
    if not surfaces:
        return {}
    arrays = {k: np.asarray(v, dtype=float).copy() for k, v in surfaces.items()}
    shapes = {a.shape for a in arrays.values()}
    if len(shapes) != 1:
        raise ValueError(f"surfaces have different shapes: {sorted(shapes)}")
    common = np.ones(next(iter(arrays.values())).shape, dtype=bool)
    for a in arrays.values():
        common &= np.isfinite(a)
    if mask is not None:
        common &= np.asarray(mask, dtype=bool)
    if not np.any(common):
        # nothing comparable; fall back to per-surface relative
        return {k: relative(v) for k, v in arrays.items()}
    for k, a in arrays.items():
        a -= float(np.mean(a[common]))
    lo = min(float(np.min(a[common])) for a in arrays.values())
    for a in arrays.values():
        a -= lo
    return arrays


# --------------------------------------------------------------------------
# reshaping scattered (angle, value) data onto a grid
# --------------------------------------------------------------------------


def _unique_axis(values: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    vals = np.sort(np.unique(np.round(np.asarray(values, dtype=float) / tol) * tol))
    return vals


def grid_from_points(
    angles: Sequence[Sequence[float]],
    values: Sequence[float],
    *,
    dims: Tuple[int, int] = (0, 1),
    tol: float = 1e-6,
    reduce: str = "min",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reshape scattered points onto the implied 2-D grid.

    Parameters
    ----------
    angles
        ``(N, d)`` dihedral angles in degrees.
    values
        ``(N,)`` energies.
    dims
        Which two dihedral columns become the x and y axes.
    reduce
        What to do when several rows land on the same ``(x, y)`` cell -- which
        happens whenever ``d > 2`` and the data is being projected.  ``min``
        (default) keeps the lowest value, ``mean`` averages, ``first`` keeps
        the first.

    Returns
    -------
    (x_axis, y_axis, Z)
        ``Z`` has shape ``(len(y_axis), len(x_axis))`` and holds ``nan`` in
        every cell no point reached, so a sparse sample plots as a sparse
        image rather than as a lie about zero.
    """
    ang = np.atleast_2d(np.asarray(angles, dtype=float))
    val = np.asarray(values, dtype=float).ravel()
    if ang.shape[0] != val.size:
        raise ValueError(
            f"angles has {ang.shape[0]} rows but values has {val.size} entries"
        )
    ix, iy = dims
    if ang.shape[1] <= max(dims):
        raise ValueError(
            f"dims={dims} needs at least {max(dims) + 1} dihedrals, got {ang.shape[1]}"
        )
    xs = _unique_axis(ang[:, ix], tol)
    ys = _unique_axis(ang[:, iy], tol)
    Z = np.full((ys.size, xs.size), np.nan, dtype=float)
    counts = np.zeros_like(Z)
    xi = np.searchsorted(xs, np.round(ang[:, ix] / tol) * tol)
    yi = np.searchsorted(ys, np.round(ang[:, iy] / tol) * tol)
    for r, c, v in zip(yi, xi, val):
        if not np.isfinite(v):
            continue
        if np.isnan(Z[r, c]):
            Z[r, c] = v
            counts[r, c] = 1.0
        elif reduce == "min":
            Z[r, c] = min(Z[r, c], v)
        elif reduce == "mean":
            Z[r, c] += v
            counts[r, c] += 1.0
        elif reduce == "first":
            pass
        else:
            raise ValueError(f"unknown reduce={reduce!r}")
    if reduce == "mean":
        with np.errstate(invalid="ignore"):
            Z = np.where(counts > 0, Z / np.maximum(counts, 1.0), np.nan)
    return xs, ys, Z


def slice_indices(
    angles: Sequence[Sequence[float]],
    fixed: Mapping[int, float],
    *,
    tol: float = 1e-6,
) -> np.ndarray:
    """Row indices whose angles match ``{dim: value}`` within ``tol`` degrees.

    Angles are compared periodically, so ``-180`` matches ``+180``.
    """
    from .types import wrap_deg

    ang = np.atleast_2d(np.asarray(angles, dtype=float))
    keep = np.ones(ang.shape[0], dtype=bool)
    for dim, value in fixed.items():
        delta = np.abs(wrap_deg(ang[:, dim] - float(value)))
        keep &= delta <= tol
    return np.flatnonzero(keep)


def _extent(xs: np.ndarray, ys: np.ndarray) -> List[float]:
    """imshow extent covering whole cells, not cell centres."""

    def half(a: np.ndarray) -> float:
        return float(np.min(np.diff(a))) / 2.0 if a.size > 1 else 0.5

    hx, hy = half(xs), half(ys)
    return [float(xs[0]) - hx, float(xs[-1]) + hx,
            float(ys[0]) - hy, float(ys[-1]) + hy]


def _angle_ticks(ax, axis: str = "both", step: float = 90.0) -> None:
    ticks = np.arange(-180.0, 180.0 + step, step)
    if axis in ("x", "both"):
        ax.set_xticks(ticks)
    if axis in ("y", "both"):
        ax.set_yticks(ticks)


def _label(i: int, labels: Optional[Sequence[str]], prefix: str = "phi") -> str:
    if labels is not None and i < len(labels) and labels[i]:
        return f"{labels[i]}  (deg)"
    return f"{prefix}{i + 1}  (deg)"


def save_figure(fig, path: str, *, dpi: int = 300, **kwargs) -> str:
    """Save a figure, creating the parent directory.  Returns the path.

    ``bbox_inches="tight"`` is used for 2-D figures, where it is what keeps a
    long caption or an outside legend in frame.  It is **not** used when the
    figure contains a 3-D axes: matplotlib does not include an ``Axes3D``
    axis label in the tight bounding box, so the z-axis label would be
    cropped off a figure that otherwise looks correct.
    """
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    if "bbox_inches" not in kwargs:
        has_3d = any(getattr(ax, "name", "") == "3d" for ax in fig.axes)
        kwargs["bbox_inches"] = None if has_3d else "tight"
    fig.savefig(path, dpi=dpi, **kwargs)
    return path


# --------------------------------------------------------------------------
# 1. heatmaps of reference / MM / fit / residual
# --------------------------------------------------------------------------


def _draw_heatmap(
    ax,
    xs: np.ndarray,
    ys: np.ndarray,
    Z: np.ndarray,
    *,
    cmap: str,
    vmin: Optional[float],
    vmax: Optional[float],
    interpolation: str,
    missing_color: str = "#e6e5e1",
):
    import matplotlib as mpl

    cm = mpl.colormaps[cmap].copy()
    cm.set_bad(missing_color)
    if interpolation != "nearest" and not np.all(np.isfinite(Z)):
        # a smoothing kernel spreads a masked cell over its whole
        # neighbourhood, so one failed point would read as a large hole.
        # Missing data wins: show the cells as they are.
        interpolation = "nearest"
    im = ax.imshow(
        np.ma.masked_invalid(Z),
        extent=_extent(xs, ys),
        origin="lower",
        cmap=cm,
        aspect="equal",
        interpolation=interpolation,
        norm=mpl.colors.Normalize(vmin=vmin, vmax=vmax),
    )
    ax.grid(False)
    _angle_ticks(ax)
    return im


def surface_heatmap(
    angles: Sequence[Sequence[float]],
    values: Sequence[float],
    *,
    title: str = "",
    labels: Optional[Sequence[str]] = None,
    dims: Tuple[int, int] = (0, 1),
    diverging: bool = False,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cmap: Optional[str] = None,
    interpolation: str = "nearest",
    colorbar: bool = True,
    colorbar_label: Optional[str] = None,
    figsize: Tuple[float, float] = (4.6, 4.0),
    save: Optional[str] = None,
):
    """One 2-D energy (or residual) heatmap.

    ``values`` are made relative with :func:`relative` unless ``diverging`` is
    true, in which case they are plotted as given on a scale forced symmetric
    about zero -- the convention for a residual, where the neutral colour must
    mean "no error".
    """
    xs, ys, Z = grid_from_points(angles, values, dims=dims)
    if diverging:
        cmap = cmap or DIVERGING_CMAP
        if vmax is None:
            finite = Z[np.isfinite(Z)]
            vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
            vmax = vmax if vmax > 0 else 1.0
        vmin = -vmax if vmin is None else vmin
        colorbar_label = colorbar_label or "Residual (kcal/mol)"
    else:
        cmap = cmap or SEQUENTIAL_CMAP
        Z = Z - np.nanmin(Z) if np.any(np.isfinite(Z)) else Z
        colorbar_label = colorbar_label or "Relative energy (kcal/mol)"
    with _style() as Figure:
        fig = Figure(figsize=figsize)
        ax = fig.subplots()
        im = _draw_heatmap(ax, xs, ys, Z, cmap=cmap, vmin=vmin, vmax=vmax,
                           interpolation=interpolation)
        ax.set_xlabel(_label(dims[0], labels))
        ax.set_ylabel(_label(dims[1], labels))
        if title:
            ax.set_title(title, color=INK)
        if colorbar:
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.set_label(colorbar_label, color=INK)
            cb.outline.set_edgecolor(INK_MUTED)
        fig.tight_layout()
    if save:
        save_figure(fig, save)
    return fig


def residual_heatmap(
    angles: Sequence[Sequence[float]],
    residual: Sequence[float],
    *,
    title: str = "Residual  (fit - reference)",
    **kwargs,
):
    """A residual heatmap: diverging map, limits symmetric about zero."""
    kwargs.setdefault("diverging", True)
    return surface_heatmap(angles, residual, title=title, **kwargs)


def _surface_panels_1d(
    angles: np.ndarray,
    aligned: Dict[str, np.ndarray],
    residual: Optional[Tuple[str, np.ndarray]],
    *,
    labels: Optional[Sequence[str]],
    title: str,
    figsize: Tuple[float, float],
    sampled: Optional[np.ndarray],
):
    """d = 1: a profile plot is the honest form, not a 1-pixel-tall image."""
    order = np.argsort(angles[:, 0])
    x = angles[order, 0]
    nrow = 2 if residual is not None else 1
    with _style() as Figure:
        fig = Figure(figsize=figsize)
        axes = fig.subplots(
            nrow, 1, sharex=True,
            gridspec_kw={"height_ratios": [3, 1][:nrow]},
        )
        axes = np.atleast_1d(axes)
        ax = axes[0]
        nser = len(aligned)
        for i, (name, arr) in enumerate(aligned.items()):
            # stagger the marker phase so series that lie on top of each other
            # (a good fit does) stay individually visible
            step = max(2, len(x) // 18)
            ax.plot(x, arr[order], _DASHES[i % len(_DASHES)],
                    marker=_MARKERS[i % len(_MARKERS)],
                    color=SERIES[i % len(SERIES)], label=name,
                    markevery=(int(i * step / max(nser, 1)), step),
                    zorder=3 + 0.1 * i)
        if sampled is not None and sampled.size:
            ax.plot(sampled[:, 0], np.full(sampled.shape[0], ax.get_ylim()[0]),
                    "|", color=OVERLAY_EDGE, markersize=7, markeredgewidth=1.0,
                    label=f"sampled ({sampled.shape[0]})", zorder=4)
        ax.set_ylabel("Relative energy\n(kcal/mol)")
        ax.legend(ncols=2)
        if title:
            ax.set_title(title, color=INK)
        if residual is not None:
            rname, rvals = residual
            axr = axes[1]
            axr.axhline(0.0, color=INK_MUTED, lw=0.8)
            axr.plot(x, rvals[order], "-", color=SERIES[7], lw=1.6)
            axr.set_ylabel("Residual\n(kcal/mol)")
            axr.set_title(rname, fontsize=8, color=INK_SECONDARY, loc="left")
            lim = float(np.nanmax(np.abs(rvals))) if np.any(np.isfinite(rvals)) else 1.0
            axr.set_ylim(-1.15 * max(lim, 1e-9), 1.15 * max(lim, 1e-9))
        axes[-1].set_xlabel(_label(0, labels))
        axes[-1].set_xticks(np.arange(-180, 181, 60))
        fig.tight_layout()
    return fig


def surface_panels(
    angles: Sequence[Sequence[float]],
    surfaces: Mapping[str, Sequence[float]],
    *,
    residual_of: Optional[Tuple[str, str]] = ("fit", "reference"),
    labels: Optional[Sequence[str]] = None,
    dims: Tuple[int, int] = (0, 1),
    mask: Optional[Sequence[bool]] = None,
    title: str = "",
    interpolation: str = "nearest",
    shared_scale: bool = True,
    sampled: Optional[Sequence[Sequence[float]]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    save: Optional[str] = None,
):
    """Reference / MM / fit / residual side by side on one relative scale.

    Parameters
    ----------
    surfaces
        ``{name: energies}``, e.g.
        ``{"reference (ANI-2x)": e_ref, "MM (torsions zeroed)": e_mm,
        "fit": e_fit}``.  All are aligned together by
        :func:`align_surfaces`, so the panels are directly comparable and no
        absolute energy is ever shown.
    residual_of
        ``(a, b)`` -- add a residual panel showing ``aligned[a] - aligned[b]``
        on a diverging scale centred at zero.  Names are matched
        case-insensitively on a prefix, so the default ``("fit",
        "reference")`` finds ``"fit (N=34)"`` and ``"reference (ANI-2x)"``.
        ``None`` suppresses the panel.
    shared_scale
        One colour scale across the energy panels (the default; it is what
        makes the comparison readable).  Set false to let each panel use its
        own range.
    sampled
        Optional ``(M, d)`` sampled angles, drawn as an overlay on the first
        panel.

    Notes
    -----
    Works for ``d = 1`` (profile plots) and ``d >= 2`` (heatmaps of the
    ``dims`` pair; for ``d > 2`` the extra dihedrals are projected by keeping
    the lowest energy in each cell, which is stated in the panel title --
    use :func:`slice_panels` for a true slice).
    """
    ang = np.atleast_2d(np.asarray(angles, dtype=float))
    aligned = align_surfaces(surfaces, mask=mask)
    if not aligned:
        raise ValueError("no surfaces to plot")

    residual: Optional[Tuple[str, np.ndarray]] = None
    if residual_of is not None:
        a = _match_key(aligned, residual_of[0])
        b = _match_key(aligned, residual_of[1])
        if a is not None and b is not None:
            residual = (f"{a} - {b}", aligned[a] - aligned[b])

    d = ang.shape[1]
    if d == 1:
        fig = _surface_panels_1d(
            ang, aligned, residual, labels=labels, title=title,
            figsize=figsize or (6.4, 5.0),
            sampled=None if sampled is None else np.atleast_2d(
                np.asarray(sampled, dtype=float)),
        )
        if save:
            save_figure(fig, save)
        return fig

    panels: List[Tuple[str, np.ndarray, bool]] = [
        (name, arr, False) for name, arr in aligned.items()
    ]
    if residual is not None:
        panels.append((residual[0], residual[1], True))

    grids = []
    for name, arr, is_resid in panels:
        xs, ys, Z = grid_from_points(ang, arr, dims=dims)
        grids.append((name, xs, ys, Z, is_resid))

    vmin = vmax = None
    if shared_scale:
        pool = np.concatenate([
            g[3][np.isfinite(g[3])].ravel() for g in grids if not g[4]
        ]) if any(not g[4] for g in grids) else np.array([])
        if pool.size:
            vmin, vmax = float(np.min(pool)), float(np.max(pool))

    n = len(grids)
    # when one colour bar serves several energy panels it must not look as if
    # it belonged to the residual panel next to it, so an empty column is
    # inserted to hold it
    use_spacer = shared_scale and any(g[4] for g in grids) and n > 1
    widths: List[float] = []
    for g in grids:
        if g[4] and use_spacer:
            widths.append(0.34)
        widths.append(1.0)
    figsize = figsize or (3.5 * n + 1.6, 3.9)
    with _style() as Figure:
        fig = Figure(figsize=figsize)
        raw = list(fig.subplots(
            1, len(widths), squeeze=False,
            gridspec_kw={"width_ratios": widths, "wspace": 0.16},
        )[0])
        axes = []
        cursor = 0
        for g in grids:
            if g[4] and use_spacer:
                raw[cursor].set_axis_off()
                cursor += 1
            axes.append(raw[cursor])
            cursor += 1
        energy_im = None
        for ax, (name, xs, ys, Z, is_resid) in zip(axes, grids):
            if is_resid:
                lim = Z[np.isfinite(Z)]
                lim = float(np.max(np.abs(lim))) if lim.size else 1.0
                lim = lim if lim > 0 else 1.0
                im = _draw_heatmap(ax, xs, ys, Z, cmap=DIVERGING_CMAP,
                                   vmin=-lim, vmax=lim,
                                   interpolation=interpolation)
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cb.set_label("Residual (kcal/mol)", color=INK)
                cb.outline.set_edgecolor(INK_MUTED)
                rms = float(np.sqrt(np.nanmean(Z[np.isfinite(Z)] ** 2))) \
                    if np.any(np.isfinite(Z)) else float("nan")
                ax.set_title(f"{name}\nRMS {rms:.3f} kcal/mol", color=INK)
            else:
                im = _draw_heatmap(ax, xs, ys, Z, cmap=SEQUENTIAL_CMAP,
                                   vmin=vmin, vmax=vmax,
                                   interpolation=interpolation)
                energy_im = im
                ax.set_title(name, color=INK)
                if not shared_scale:
                    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cb.set_label("Relative energy (kcal/mol)", color=INK)
                    cb.outline.set_edgecolor(INK_MUTED)
            ax.set_xlabel(_label(dims[0], labels))
        axes[0].set_ylabel(_label(dims[1], labels))
        for ax in axes[1:]:
            ax.set_yticklabels([])

        if sampled is not None:
            pts = np.atleast_2d(np.asarray(sampled, dtype=float))
            if pts.size:
                axes[0].plot(
                    pts[:, dims[0]], pts[:, dims[1]], "o",
                    markerfacecolor="none", markeredgecolor=OVERLAY_FACE,
                    markeredgewidth=1.2, markersize=4.5, zorder=5,
                    label=f"sampled ({pts.shape[0]})",
                )
                axes[0].legend(loc="upper right", fontsize=7)

        if shared_scale and energy_im is not None:
            energy_axes = [ax for ax, g in zip(axes, grids) if not g[4]]
            cb = fig.colorbar(energy_im, ax=energy_axes, fraction=0.034,
                              pad=0.015, location="right")
            cb.set_label("Relative energy (kcal/mol)", color=INK)
            cb.outline.set_edgecolor(INK_MUTED)

        head = title or ""
        if d > 2:
            extra = [i for i in range(d) if i not in dims]
            note = ("projected over "
                    + ", ".join(_label(i, labels).split(" ")[0] for i in extra)
                    + " (lowest energy per cell)")
            head = f"{head}  -  {note}" if head else note
        if head:
            fig.suptitle(head, color=INK, fontsize=10.5, y=1.02)
        if not shared_scale:
            fig.tight_layout()
    if save:
        save_figure(fig, save)
    return fig


def _match_key(mapping: Mapping[str, Any], wanted: str) -> Optional[str]:
    """Find a key by exact match, then by case-insensitive prefix/substring."""
    if wanted in mapping:
        return wanted
    low = wanted.lower()
    for key in mapping:
        if key.lower().startswith(low):
            return key
    for key in mapping:
        if low in key.lower():
            return key
    return None


# --------------------------------------------------------------------------
# 2. slices through a d >= 3 surface, in the style of plot_4d_slices.py
# --------------------------------------------------------------------------


def slice_panels(
    angles: Sequence[Sequence[float]],
    surfaces: Mapping[str, Sequence[float]],
    *,
    fixed_dim: int = 2,
    fixed_values: Optional[Sequence[float]] = None,
    n_slices: int = 5,
    labels: Optional[Sequence[str]] = None,
    mask: Optional[Sequence[bool]] = None,
    tol: float = 1e-6,
    interpolation: str = "nearest",
    shared_scale: bool = True,
    title: str = "",
    figsize: Optional[Tuple[float, float]] = None,
    save: Optional[str] = None,
):
    """Rows of surfaces x columns of slices through a ``d >= 3`` surface.

    One row per entry in ``surfaces``, one column per value of the dihedral
    ``fixed_dim``, which is held fixed while the other two vary -- the layout
    of ``reference/rotprof_2D/plot_4d_slices.py``, gathered into a single
    figure so the rows can share one colour scale.

    All surfaces are aligned together **once, over the whole data set** (not
    per slice), so energies are comparable between slices as well as between
    rows.  ``fixed_values`` defaults to ``n_slices`` values spread over the
    grid nodes that actually exist.
    """
    ang = np.atleast_2d(np.asarray(angles, dtype=float))
    if ang.shape[1] < 3:
        raise ValueError(
            f"slice_panels needs d >= 3, got d={ang.shape[1]}; "
            "use surface_panels for d <= 2"
        )
    if not 0 <= fixed_dim < ang.shape[1]:
        raise ValueError(f"fixed_dim={fixed_dim} out of range for d={ang.shape[1]}")
    aligned = align_surfaces(surfaces, mask=mask)
    if not aligned:
        raise ValueError("no surfaces to plot")

    nodes = _unique_axis(ang[:, fixed_dim], tol)
    if fixed_values is None:
        if nodes.size <= n_slices:
            fixed_values = [float(v) for v in nodes]
        else:
            # slices symmetric about 0 and excluding the +-180 duplicate, each
            # snapped to a node that actually exists
            wanted = np.linspace(-180.0, 180.0, n_slices + 2)[1:-1]
            picked = [float(nodes[int(np.argmin(np.abs(nodes - w)))])
                      for w in wanted]
            fixed_values = list(dict.fromkeys(picked))
    fixed_values = [float(v) for v in fixed_values]

    dims = tuple(i for i in range(ang.shape[1]) if i != fixed_dim)[:2]

    cells: Dict[Tuple[str, float], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name, arr in aligned.items():
        for val in fixed_values:
            idx = slice_indices(ang, {fixed_dim: val}, tol=max(tol, 1e-6))
            if idx.size == 0:
                cells[(name, val)] = (np.array([0.0]), np.array([0.0]),
                                      np.full((1, 1), np.nan))
                continue
            cells[(name, val)] = grid_from_points(
                ang[idx], arr[idx], dims=dims)

    vmin = vmax = None
    if shared_scale:
        pool = np.concatenate([
            Z[np.isfinite(Z)].ravel() for (_, _, Z) in cells.values()
        ]) if cells else np.array([])
        if pool.size:
            vmin, vmax = float(np.min(pool)), float(np.max(pool))

    names = list(aligned.keys())
    nrow, ncol = len(names), len(fixed_values)
    figsize = figsize or (2.5 * ncol + 1.4, 2.5 * nrow + 0.7)
    with _style() as Figure:
        fig = Figure(figsize=figsize)
        axes = fig.subplots(nrow, ncol, squeeze=False)
        im = None
        for r, name in enumerate(names):
            for c, val in enumerate(fixed_values):
                ax = axes[r][c]
                xs, ys, Z = cells[(name, val)]
                im = _draw_heatmap(ax, xs, ys, Z, cmap=SEQUENTIAL_CMAP,
                                   vmin=vmin, vmax=vmax,
                                   interpolation=interpolation)
                if r == 0:
                    ax.set_title(
                        f"{_label(fixed_dim, labels).split(' ')[0]} = {val:g} deg",
                        color=INK, fontsize=9,
                    )
                if c == 0:
                    ax.set_ylabel(f"{name}\n{_label(dims[1], labels)}", fontsize=8)
                else:
                    ax.set_yticklabels([])
                if r == nrow - 1:
                    ax.set_xlabel(_label(dims[0], labels), fontsize=8)
                else:
                    ax.set_xticklabels([])
        if im is not None:
            cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.022,
                              pad=0.02)
            cb.set_label("Relative energy (kcal/mol)", color=INK)
            cb.outline.set_edgecolor(INK_MUTED)
        if title:
            fig.suptitle(title, color=INK, fontsize=10.5, y=1.0)
    if save:
        save_figure(fig, save)
    return fig


def surface_3d(
    angles: Sequence[Sequence[float]],
    values: Sequence[float],
    *,
    labels: Optional[Sequence[str]] = None,
    dims: Tuple[int, int] = (0, 1),
    title: str = "",
    cmap: str = SEQUENTIAL_CMAP,
    elev: float = 28.0,
    azim: float = -125.0,
    figsize: Tuple[float, float] = (6.2, 4.6),
    save: Optional[str] = None,
):
    """A 3-D relief of one 2-D surface, as ``plot_dat_files.py`` draws it.

    Decorative next to :func:`surface_heatmap` -- a 3-D relief hides data
    behind peaks -- but it is the view that makes a barrier landscape
    immediately legible, so it is kept for talks and for the notebook.
    """
    xs, ys, Z = grid_from_points(angles, values, dims=dims)
    Z = Z - np.nanmin(Z) if np.any(np.isfinite(Z)) else Z
    X, Y = np.meshgrid(xs, ys)
    import mpl_toolkits.mplot3d  # noqa: F401  registers the "3d" projection

    with _style({"axes.grid": False}) as Figure:
        fig = Figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X, Y, np.ma.masked_invalid(Z), cmap=cmap,
                        linewidth=0, antialiased=True, rstride=1, cstride=1)
        ax.set_xlabel(_label(dims[0], labels), labelpad=10)
        ax.set_ylabel(_label(dims[1], labels), labelpad=10)
        ax.set_zlabel("Relative energy (kcal/mol)", labelpad=10)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xticks(np.arange(-180, 181, 90))
        ax.set_yticks(np.arange(-180, 181, 90))
        if title:
            ax.set_title(title, color=INK)
        # no tight_layout: it mis-measures a 3-D axes and can clip the z label.
        # bbox_inches "tight" at save time keeps every label in frame.
    if save:
        save_figure(fig, save)
    return fig


# --------------------------------------------------------------------------
# 3. RMSE vs N convergence
# --------------------------------------------------------------------------


def aggregate_runs(runs: Sequence[Mapping[str, Sequence[float]]],
                   *, n_key: str = "n", y_key: str = "rmse") -> Dict[str, List[float]]:
    """Mean and SD over repeat runs that need not share the same ``n`` grid.

    ``runs`` is a list of ``{"n": [...], "rmse": [...]}`` dicts, which is what
    ``benchmarks/preliminary_convergence.run_one`` returns.  Produces the
    ``{"n", "rmse_mean", "rmse_sd", "n_runs_at_n"}`` shape
    :func:`convergence_curves` consumes.
    """
    all_n = sorted({int(n) for r in runs for n in r[n_key]})
    out: Dict[str, List[float]] = {"n": [], "rmse_mean": [], "rmse_sd": [],
                                   "n_runs_at_n": []}
    for n in all_n:
        vals = []
        for r in runs:
            ns = list(r[n_key])
            if n in ns:
                vals.append(float(r[y_key][ns.index(n)]))
        vals = [v for v in vals if np.isfinite(v)]
        if not vals:
            continue
        out["n"].append(n)
        out["rmse_mean"].append(float(np.mean(vals)))
        out["rmse_sd"].append(float(np.std(vals)))
        out["n_runs_at_n"].append(len(vals))
    return out


def convergence_curves(
    curves: Mapping[str, Mapping[str, Sequence[float]]],
    *,
    rmse_full_grid: Optional[float] = None,
    rmse_gaff2: Optional[float] = None,
    guidelines: Optional[Mapping[str, float]] = None,
    d: Optional[int] = None,
    nmax: int = 5,
    n_grid_nodes: Optional[int] = None,
    title: str = "",
    ylabel: str = "RMSE vs full reference grid (kcal/mol)",
    xlabel: str = "number of sampled points N",
    logy: bool = False,
    show_sd: bool = True,
    xmax: Optional[float] = None,
    figsize: Tuple[float, float] = (6.8, 4.6),
    save: Optional[str] = None,
):
    """RMSE against the full reference grid as points are added.

    Parameters
    ----------
    curves
        ``{label: curve}``.  A curve is either the aggregated shape
        ``{"n", "rmse_mean", "rmse_sd"}`` or ``{"runs": [{"n", "rmse"}, ...]}``
        / a bare list of such per-run dicts, which is aggregated here with
        :func:`aggregate_runs`.  The band is mean +- 1 SD over the repeats.
    rmse_full_grid, rmse_gaff2
        Horizontal markers: the RMSE of a fit to **every** grid node (the
        floor a sparse fit is converging to) and the RMSE of the **default
        GAFF2** surface (the number it has to beat).  Drawn in annotation ink,
        never in a series colour, because they are not series.
    guidelines, d, nmax
        Vertical markers for the thesis point counts.  Pass ``guidelines``
        explicitly as ``{"2*d*nmax": 20, ...}``, or pass ``d`` and let them be
        computed as ``2/4/6 * d * nmax`` (DESIGN section 1).  These are the
        thesis's rules of thumb -- ``2*d*nmax`` the parameter count,
        ``4*d*nmax`` "beats default GAFF", ``6*d*nmax`` "reasonable parameters
        without exception" -- not crossing points measured by this project.

    Notes
    -----
    All energies are RMSEs of mean-centred surfaces, i.e. relative energies
    (DESIGN section 3.3).
    """
    prepared: Dict[str, Dict[str, List[float]]] = {}
    for label, curve in curves.items():
        if isinstance(curve, Mapping) and "rmse_mean" in curve:
            prepared[label] = {k: list(v) for k, v in curve.items()
                               if isinstance(v, (list, tuple, np.ndarray))}
        elif isinstance(curve, Mapping) and "runs" in curve:
            prepared[label] = aggregate_runs(curve["runs"])
        elif isinstance(curve, (list, tuple)):
            prepared[label] = aggregate_runs(curve)
        else:
            raise ValueError(
                f"curve {label!r}: expected keys 'rmse_mean' or 'runs', "
                f"got {sorted(curve) if isinstance(curve, Mapping) else type(curve)}"
            )
    if not prepared:
        raise ValueError("no curves to plot")

    if guidelines is None and d is not None:
        guidelines = {f"{k}*d*nmax": k * d * nmax for k in (2, 4, 6)}

    with _style() as Figure:
        fig = Figure(figsize=figsize)
        ax = fig.subplots()

        if guidelines:
            # vertical guideline labels go at the BOTTOM, rotated: the top of
            # the axes belongs to the horizontal markers and the legend
            for name, x in sorted(guidelines.items(), key=lambda kv: kv[1]):
                ax.axvline(float(x), color=INK_MUTED, lw=0.9, ls=":", zorder=1)
                ax.annotate(
                    f"{name} = {int(x)}", xy=(float(x), 0.015),
                    xycoords=ax.get_xaxis_transform(),
                    xytext=(-3, 0), textcoords="offset points",
                    fontsize=7, color=INK_SECONDARY, va="bottom", ha="right",
                    rotation=90,
                )

        for i, (label, c) in enumerate(prepared.items()):
            n = np.asarray(c["n"], dtype=float)
            mean = np.asarray(c["rmse_mean"], dtype=float)
            colour = SERIES[i % len(SERIES)]
            if show_sd and "rmse_sd" in c and len(c["rmse_sd"]) == n.size:
                sd = np.asarray(c["rmse_sd"], dtype=float)
                ax.fill_between(n, np.maximum(mean - sd, 1e-12) if logy else mean - sd,
                                mean + sd, color=colour, alpha=0.18, lw=0,
                                zorder=2)
            ax.plot(n, mean, _DASHES[i % len(_DASHES)], color=colour,
                    marker=_MARKERS[i % len(_MARKERS)],
                    markevery=max(1, n.size // 14), label=label, zorder=3)

        # the two horizontal markers are not series -- annotation ink, left
        # edge, so they never fight the legend on the right
        if rmse_full_grid is not None:
            ax.axhline(float(rmse_full_grid), color=INK, lw=1.3, ls="--", zorder=2)
            ax.annotate(
                f"full-grid fit  {rmse_full_grid:.3f}"
                + (f"  ({n_grid_nodes} nodes)" if n_grid_nodes else ""),
                xy=(0.012, float(rmse_full_grid)),
                xycoords=ax.get_yaxis_transform(),
                xytext=(0, 3), textcoords="offset points",
                fontsize=7.5, color=INK, ha="left", va="bottom",
            )
        if rmse_gaff2 is not None:
            ax.axhline(float(rmse_gaff2), color=INK_SECONDARY, lw=1.3,
                       ls="-.", zorder=2)
            ax.annotate(
                f"default GAFF2  {rmse_gaff2:.3f}",
                xy=(0.012, float(rmse_gaff2)),
                xycoords=ax.get_yaxis_transform(),
                xytext=(0, 3), textcoords="offset points",
                fontsize=7.5, color=INK_SECONDARY, ha="left", va="bottom",
            )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        else:
            # headroom so the top annotation and the legend do not overlap
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi + 0.14 * (hi - lo))
        ax.set_xlim(left=0, right=float(xmax) if xmax is not None else None)
        if title:
            ax.set_title(title, color=INK)
        ax.legend(loc="upper right")
        fig.tight_layout()
    if save:
        save_figure(fig, save)
    return fig


# --------------------------------------------------------------------------
# 4. the sampled points on the surface -- the figure that shows the method
# --------------------------------------------------------------------------


def sampled_points(
    angles: Sequence[Sequence[float]],
    reference: Sequence[float],
    sampled: Sequence[Sequence[float]],
    *,
    fitted: Optional[Sequence[float]] = None,
    labels: Optional[Sequence[str]] = None,
    dims: Tuple[int, int] = (0, 1),
    slice_at: Optional[Mapping[int, float]] = None,
    mask: Optional[Sequence[bool]] = None,
    order: Optional[Sequence[int]] = None,
    annotate_first: int = 0,
    interpolation: str = "bicubic",
    n_grid_nodes: Optional[int] = None,
    rmse: Optional[float] = None,
    title: str = "",
    figsize: Optional[Tuple[float, float]] = None,
    save: Optional[str] = None,
):
    """The headline figure: a sparse sample, and the surface it recovers.

    Panel 1 is the full reference surface -- the thing a relaxed grid scan
    pays ``(360/h)^d`` constrained optimizations for -- with the sampled
    points drawn on top, plus a rug on each axis showing how the sample covers
    each dihedral separately.  If ``fitted`` is given, panel 2 is the surface
    fitted from **only those points** on the same colour scale, and panel 3 is
    the residual on a diverging scale centred at zero, with the same points
    overlaid so the reader can see the fit is also right *away* from the data.

    Parameters
    ----------
    sampled
        ``(M, d)`` angles of the points that were actually computed.
    order
        Optional draw order (indices into ``sampled``); only used by
        ``annotate_first``.
    annotate_first
        Number the first ``k`` points, to show the order the loop added them.
    slice_at
        For ``d >= 3``: ``{dim: value}`` to slice the background surface on.
        Sampled points are then split into those *in* the slice (solid) and
        the rest (small, faint), and the caption says how many of each --
        projecting a 3-D sample onto a 2-D panel without saying so would
        misrepresent the coverage.
    n_grid_nodes, rmse
        Shown in the caption if given: the saving and what it cost.

    Notes
    -----
    All energies are relative (DESIGN section 3.3): ``reference`` and
    ``fitted`` are aligned together by :func:`align_surfaces`.
    """
    ang = np.atleast_2d(np.asarray(angles, dtype=float))
    pts = np.atleast_2d(np.asarray(sampled, dtype=float)) if np.size(sampled) \
        else np.zeros((0, ang.shape[1]))
    d = ang.shape[1]

    surfaces: Dict[str, Sequence[float]] = {"reference": reference}
    if fitted is not None:
        surfaces["fit"] = fitted
    aligned = align_surfaces(surfaces, mask=mask)

    rows = np.arange(ang.shape[0])
    in_slice = pts
    out_slice = np.zeros((0, d))
    slice_note = ""
    if slice_at:
        rows = slice_indices(ang, slice_at, tol=1e-6)
        if rows.size == 0:
            raise ValueError(f"no grid rows match slice_at={dict(slice_at)}")
        keep = slice_indices(pts, slice_at, tol=1e-6) if pts.size else np.array([], int)
        in_slice = pts[keep] if pts.size else pts
        out_slice = np.delete(pts, keep, axis=0) if pts.size else pts
        slice_note = (
            "slice at "
            + ", ".join(
                f"{_label(k, labels).split(' ')[0]}={v:g} deg"
                for k, v in sorted(slice_at.items())
            )
            + f"; {in_slice.shape[0]} of {pts.shape[0]} sampled points lie in it"
        )

    panels: List[Tuple[str, np.ndarray, bool]] = [
        ("reference surface, full grid", aligned["reference"][rows], False)
    ]
    if "fit" in aligned:
        panels.append(
            (f"fit from {pts.shape[0]} sampled points", aligned["fit"][rows], False)
        )
        panels.append(
            ("residual  (fit - reference)",
             (aligned["fit"] - aligned["reference"])[rows], True)
        )

    grids = [(name, *grid_from_points(ang[rows], arr, dims=dims), is_r)
             for name, arr, is_r in panels]
    pool = np.concatenate([g[3][np.isfinite(g[3])].ravel()
                           for g in grids if not g[4]])
    vmin, vmax = (float(np.min(pool)), float(np.max(pool))) if pool.size else (None, None)

    n = len(grids)
    use_spacer = n == 3
    widths: List[float] = []
    for g in grids:
        if g[4] and use_spacer:
            widths.append(0.22)
        widths.append(1.0)
    figsize = figsize or (3.9 * n + 1.4, 4.3)
    with _style() as Figure:
        fig = Figure(figsize=figsize)
        raw = list(fig.subplots(
            1, len(widths), squeeze=False,
            gridspec_kw={"width_ratios": widths, "wspace": 0.16},
        )[0])
        axes = []
        cursor = 0
        for g in grids:
            if g[4] and use_spacer:
                raw[cursor].set_axis_off()
                cursor += 1
            axes.append(raw[cursor])
            cursor += 1

        energy_im = None
        for ax, (name, xs, ys, Z, is_resid) in zip(axes, grids):
            if is_resid:
                finite = Z[np.isfinite(Z)]
                lim = float(np.max(np.abs(finite))) if finite.size else 1.0
                lim = lim if lim > 0 else 1.0
                im = _draw_heatmap(ax, xs, ys, Z, cmap=DIVERGING_CMAP,
                                   vmin=-lim, vmax=lim,
                                   interpolation=interpolation)
                cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cb.set_label("Residual (kcal/mol)", color=INK)
                cb.outline.set_edgecolor(INK_MUTED)
            else:
                im = _draw_heatmap(ax, xs, ys, Z, cmap=SEQUENTIAL_CMAP,
                                   vmin=vmin, vmax=vmax,
                                   interpolation=interpolation)
                energy_im = im
            ax.set_title(name, color=INK)
            ax.set_xlabel(_label(dims[0], labels))
            ax.set_xlim(xs[0] - 7.5, xs[-1] + 7.5)
            ax.set_ylim(ys[0] - 7.5, ys[-1] + 7.5)
        axes[0].set_ylabel(_label(dims[1], labels))
        for ax, g in list(zip(axes, grids))[1:]:
            ax.set_ylabel("")
            if not g[4]:
                # panels that touch their neighbour drop the duplicate ticks;
                # the residual panel sits across a gap and keeps its own
                ax.set_yticklabels([])
        if energy_im is not None:
            energy_axes = [ax for ax, g in zip(axes, grids) if not g[4]]
            cb = fig.colorbar(energy_im, ax=energy_axes, fraction=0.034,
                              pad=0.015, location="right")
            cb.set_label("Relative energy (kcal/mol)", color=INK)
            cb.outline.set_edgecolor(INK_MUTED)

        # the overlay goes on the reference panel and on the residual panel
        overlay_axes = [axes[0]] + ([axes[-1]] if n == 3 else [])
        for ax in overlay_axes:
            if out_slice.size:
                ax.plot(out_slice[:, dims[0]], out_slice[:, dims[1]], ".",
                        color=OVERLAY_FACE, alpha=0.35, markersize=2.5,
                        zorder=4)
            if in_slice.size:
                ax.plot(
                    in_slice[:, dims[0]], in_slice[:, dims[1]], "o",
                    markerfacecolor=OVERLAY_FACE, markeredgecolor=OVERLAY_EDGE,
                    markeredgewidth=0.9, markersize=5.5, linestyle="none",
                    zorder=5,
                )
        # per-dihedral coverage rug on the first panel
        if in_slice.size:
            ax = axes[0]
            for col, which in ((dims[0], "x"), (dims[1], "y")):
                vals = in_slice[:, col]
                if which == "x":
                    ax.plot(vals, np.full(vals.size, 0.0),
                            "|", color=OVERLAY_EDGE, markersize=5,
                            markeredgewidth=0.9, clip_on=False, zorder=6,
                            transform=ax.get_xaxis_transform())
                else:
                    ax.plot(np.full(vals.size, 0.0), vals,
                            "_", color=OVERLAY_EDGE, markersize=5,
                            markeredgewidth=0.9, clip_on=False, zorder=6,
                            transform=ax.get_yaxis_transform())
        # no legend box: the only "series" is the surface, and a legend put
        # anywhere inside these axes covers the very points it would label.
        # The caption below names the markers instead.

        if annotate_first and in_slice.size:
            idx = list(order) if order is not None else list(range(in_slice.shape[0]))
            for rank, i in enumerate(idx[:annotate_first]):
                if i >= in_slice.shape[0]:
                    continue
                axes[0].annotate(
                    str(rank + 1),
                    xy=(in_slice[i, dims[0]], in_slice[i, dims[1]]),
                    xytext=(4, 3), textcoords="offset points",
                    fontsize=6.5, color=OVERLAY_FACE, zorder=7,
                )

        caption_bits = []
        if n_grid_nodes:
            caption_bits.append(
                f"{pts.shape[0]} points instead of {n_grid_nodes} grid nodes "
                f"({n_grid_nodes / max(pts.shape[0], 1):.0f}x fewer "
                "constrained optimizations)"
            )
        if rmse is not None:
            caption_bits.append(f"RMSE vs the full grid {rmse:.3f} kcal/mol")
        if in_slice.size:
            marker_note = f"white circles: the {in_slice.shape[0]} sampled points"
            if out_slice.size:
                marker_note += (
                    f"; faint dots: {out_slice.shape[0]} points off this slice"
                )
            caption_bits.append(marker_note)
        if slice_note:
            caption_bits.append(slice_note)
        head = title
        if caption_bits:
            caption = textwrap.fill("  -  ".join(caption_bits), width=108,
                                    break_long_words=False)
            head = (head + "\n" if head else "") + caption
        if head:
            n_lines = head.count("\n") + 1
            fig.suptitle(head, color=INK, fontsize=10,
                         y=1.0 + 0.030 * n_lines)
        # no tight_layout: the shared colour bar is attached to a list of axes,
        # which tight_layout cannot reflow.  The gridspec and bbox_inches
        # "tight" at save time do the job.
    if save:
        save_figure(fig, save)
    return fig


# --------------------------------------------------------------------------
# 5. the fitted series, per atom-type quartet
# --------------------------------------------------------------------------


def parameter_series(
    parameter_sets: Mapping[str, Any],
    *,
    reference_sets: Optional[Mapping[str, Any]] = None,
    reference_label: str = "default GAFF2",
    title: str = "",
    pk_tol: float = 1e-10,
    figsize: Optional[Tuple[float, float]] = None,
    save: Optional[str] = None,
):
    """One row per fitted :class:`~parametrizani2.types.ParameterSet`.

    Left: the AMBER terms as they go into the frcmod -- ``PK`` per
    periodicity, with ``PHASE`` written on each bar.  Right: the same
    parameters as the curve ``sum PK (1 + cos(PN phi - PHASE))``, plotted
    **relative** to its own minimum.  The constant part of that series,
    ``sum PK/IDIVF``, is annotated because it is exactly the piece DESIGN
    section 3.3 says is not exportable and must never be compared across
    models.

    ``reference_sets`` optionally overlays the pre-fit parameters (e.g. what
    ``parmchk2`` assigned) for the same quartet keys, so the figure shows what
    the fit *changed*.
    """
    keys = list(parameter_sets.keys())
    if not keys:
        raise ValueError("no parameter sets to plot")
    nrow = len(keys)
    figsize = figsize or (8.4, 2.5 * nrow + 0.5)
    phi = np.linspace(-180.0, 180.0, 721)

    with _style() as Figure:
        fig = Figure(figsize=figsize)
        axes = fig.subplots(nrow, 2, squeeze=False,
                            gridspec_kw={"width_ratios": [1.0, 1.35]})
        for r, key in enumerate(keys):
            ps = parameter_sets[key]
            terms = [t for t in getattr(ps, "terms", []) if abs(t.pk) > pk_tol]
            types = getattr(ps, "atom_types", None)
            label = "-".join(types) if types else key

            # ---- left: the frcmod terms
            axb = axes[r][0]
            if terms:
                pns = [t.periodicity for t in terms]
                pks = [t.pk / max(t.idivf, 1) for t in terms]
                bars = axb.bar(pns, pks, width=0.55, color=SERIES[0],
                               edgecolor=SURFACE, linewidth=1.0, zorder=3)
                for t, b in zip(terms, bars):
                    phase = float(t.phase) % 360.0
                    if round(phase) in (0, 360):
                        phase = 0.0
                    axb.annotate(
                        f"{phase:.0f}" + chr(176),
                        xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7,
                        color=INK_SECONDARY,
                    )
                axb.set_xticks(sorted(set(pns)))
                lo, hi = min(pns), max(pns)
                axb.set_xlim(lo - 0.7, hi + 0.7)
                top = max(pks)
                axb.set_ylim(0, top * 1.18 if top > 0 else 1.0)
            else:
                axb.text(0.5, 0.5, "all terms below export tolerance",
                         transform=axb.transAxes, ha="center", va="center",
                         fontsize=8, color=INK_SECONDARY)
            axb.set_xlabel("periodicity PN")
            axb.set_ylabel("PK / IDIVF\n(kcal/mol)")
            axb.set_title(f"{label}   ({len(terms)} terms, phase labelled)",
                          color=INK, fontsize=9, loc="left")

            # ---- right: the curve
            axc = axes[r][1]
            curve = np.asarray(ps.energy(phi), dtype=float)
            const = float(sum(t.pk / max(t.idivf, 1) for t in getattr(ps, "terms", [])))
            has_ref = bool(reference_sets and key in reference_sets)
            if has_ref:
                ref_curve = np.asarray(reference_sets[key].energy(phi), dtype=float)
                axc.plot(phi, relative(ref_curve), _DASHES[1], color=SERIES[1],
                         lw=1.6, label=reference_label, zorder=2)
            axc.plot(phi, relative(curve), "-", color=SERIES[0], lw=2.0,
                     label="fitted", zorder=3)
            axc.set_xlim(-180, 180)
            axc.set_xticks(np.arange(-180, 181, 60))
            axc.set_xlabel("phi  (deg)")
            axc.set_ylabel("Relative energy\n(kcal/mol)")
            if has_ref:
                # one series needs no legend box: the panel title names it
                axc.legend(loc="best", fontsize=7.5)
            axc.set_title(
                "sum PK/IDIVF = "
                f"{const:.4f} kcal/mol  (constant part, NOT exportable)",
                color=INK_SECONDARY, fontsize=7.5, loc="left",
            )
        if title:
            fig.suptitle(title, color=INK, fontsize=10.5, y=1.0)
        fig.tight_layout()
    if save:
        save_figure(fig, save)
    return fig
