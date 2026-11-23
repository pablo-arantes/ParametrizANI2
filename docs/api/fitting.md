# fitting -- the least-squares engine

The analytic fit, the model search, the diagnostics and the AMBER export.

**Entry points**

| function | use |
|---|---|
| `build_fit_data(points, specs, instances, settings)` | assemble `FitData` from the driver's sample table. This is the entry point for `shared` design mode. |
| `fit_data_from_arrays(angles, e_ref, e_mm, ...)` | assemble `FitData` from bare arrays |
| `fit(data, settings, specs=...)` | the fit, including the term search |
| `fit_surface(angles, e_ref, e_mm, ...)` | the one-call convenience wrapper |
| `amber_correction(parameter_sets, angles)` | the exported correction, **instance-aware** |
| `fitted_energies(result, angles, e_mm)` | `E_fit` at given angles |
| `rmse_relative(a, b)` | RMSE after the optimal constant shift -- the only honest comparison |
| `to_frcmod(result, ...)` | the frcmod `DIHE` block |
| `fit_v1_profile(...)` | the `d = 1` v1-compatibility path |

**Scoring.** Model selection uses **k-fold CV RMSE**, never training RMSE.
`FitResult` carries `rmse_train`, `rmse_cv`, `rank`, `condition_number`,
`rank_deficient`, `dependent_columns`, `n_dropped` (points excluded, by
reason), `selection_trace` (every candidate model visited) and `warnings`.

!!! warning "Energies"
    `FitResult.constant` is the fitted `c0`. It is **not exportable**:
    `to_frcmod` warns, loudly and with the number, that
    `E_fit - E_frcmod` is a constant. Use `rmse_relative` for every comparison.

## API reference

::: parametrizani2.fitting
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
