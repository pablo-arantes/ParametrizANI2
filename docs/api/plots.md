# plots -- the figures

Every public function **takes data and returns a
`matplotlib.figure.Figure`**, accepts an optional `save` path, and changes no
global state.

**Headless by construction.** Nothing in this module imports `pyplot`. Figures
are built as bare `Figure` objects, so no backend is ever selected, no window
can open, `show()` cannot be called, and the figures do not accumulate in
`pyplot`'s global registry -- the caller owns each one. The house `rcParams`
are applied through `matplotlib.rc_context` for the duration of one figure
build only. In a notebook, render with `IPython.display.display(fig)`.

**Relative energies, by construction.** Every energy surface passes through
`align_surfaces`, which mean-centres each surface -- the least-squares-optimal
constant between two surfaces is the difference of their means, so mean-centring
is exactly the shift an honest comparison is allowed to make -- and then applies
**one** common shift so the minimum of the aligned group is zero. These
functions have no way to plot an absolute energy, and a test asserts that adding
a constant to an input surface does not change the rendered figure.

**Colour**

| job | encoding |
|---|---|
| magnitude (an energy surface) | one perceptually uniform sequential map, `viridis`: monotone in lightness, colour-vision-deficiency safe |
| polarity (a residual) | a two-hue diverging map with a neutral midpoint, `RdBu_r`, with limits forced **symmetric about zero** so the neutral colour *is* zero |
| identity (series in a line plot) | `SERIES`, assigned in fixed order and never cycled, each with its own marker and dash so identity never rests on colour alone |

Missing data is never smoothed away: a grid cell no point reached holds `nan`
and renders in a neutral grey, and a smoothing interpolation is **downgraded to
`nearest`** when any cell is missing, because a smoothing kernel would spread
one failed point over its whole neighbourhood.

**The figures**

| function | what it draws |
|---|---|
| `surface_heatmap` | one 2-D surface, or a residual on a zero-centred diverging scale |
| `surface_panels` | reference / MM / fit side by side on one shared relative scale, plus a residual panel. At `d = 1` these become profile plots; at `d > 2` the extra dihedrals are projected and the title says so. |
| `slice_panels` | rows of surfaces x columns of slices through a `d >= 3` surface, aligned **once over the whole data set** so slices are comparable with each other |
| `surface_3d` | a 3-D relief |
| `convergence_curves` | RMSE versus `N`, mean +- SD bands over repeats, with horizontal markers for the full-grid fit and default GAFF2 (in annotation ink, because they are not series) and vertical markers for `2/4/6*d*nmax` |
| `sampled_points` | the full reference surface with the sampled points on it, the surface fitted from **only those points**, and the residual with the same points overlaid |
| `parameter_series` | per quartet: `PK` by periodicity with `PHASE` labelled, and the same parameters as a curve, annotated with the unexportable constant part `sum PK/IDIVF` |

`save_figure` creates the parent directory and uses `bbox_inches="tight"` for
2-D figures -- but **not** for a figure containing a 3-D axes, because
matplotlib does not include an `Axes3D` axis label in the tight bounding box
and the z-label would be cropped off a figure that otherwise looks correct.

## API reference

::: parametrizani2.plots
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
