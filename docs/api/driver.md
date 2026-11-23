# driver -- the active loop

Sample, compute, refit, test -- until the fit stops moving.

**The three expensive stages are narrow protocols**, so the loop can be tested
against a synthetic surface and each stage can be developed independently:

| protocol | method | implemented by |
|---|---|---|
| `GeometrySource` | `geometry_at(target, hint=None) -> (natoms, 3)` | `conformers.py` |
| `ReferenceEngine` | `optimize(target, positions) -> ReferenceOutcome` | `reference.py` |
| `MMEngine` | `minimize(target, positions) -> MMOutcome` | `mm.py` |
| `Fitter` | `n_free_params`, `fit(points)`, `evaluate(fit, angles)` | `ProductionFitter`, which delegates to `fitting.py` |

`PointComputer` glues the three into `target -> SamplePoint`. It is the only
object shipped to a worker process, so with `n_workers > 1` the loop needs a
**picklable factory** rather than a built computer: an ANI model and an OpenMM
context cannot be pickled.

!!! note "The in-loop fit is `nominal`; the exported fit must be `shared`"
    `ProductionFitter` forces `design_mode="nominal"` because the driver only
    knows the *driven* dihedrals -- the instance-aware `shared` mode needs the
    `TorsionInstance` list from `topology.py`. The substitution is recorded in
    `FitResult.warnings` rather than made quietly. Do the final, exported fit
    yourself with `fitting.build_fit_data(points, specs, inventory.instances,
    settings)`; the CLI does this for you.

`SyntheticSurface` plants known Fourier terms on an analytic surface and serves
as all three stages at once, which is how the loop is tested without any
chemistry.

## API reference

::: parametrizani2.driver
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
