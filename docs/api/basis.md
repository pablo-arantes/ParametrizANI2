# basis -- terms and design-matrix columns

Builds the design matrix as **one global constant column** plus **pure cos/sin
columns**, two per periodicity per parameter set:

```
E_corr(phi) = c0 + sum_q sum_n [ a cos(n*phi_q) + b sin(n*phi_q) ]
```

This is deliberately *not* the `(1 + cos(n*phi - delta))` form of v1 and
`rotprof.py`: every such column contains a constant, so the constants of all
active terms are mutually collinear and a `mult=0` term on more than one
dihedral is exactly singular. See
[what is new](../whats-new.md#1-one-global-constant-instead-of-collinear-ones).

`duplicate_column_pairs` reports columns that are *identical* rather than
merely collinear -- `cos(3*phi - 360)` is `cos(3*phi)`, so an offset-120 column
at `n = 3` or `n = 6` duplicates its offset-0 partner. With a cos/sin pair per
periodicity the hazard cannot arise, and the function exists to prove that
about a legacy basis.

`legacy` and `legacy_design_matrix` reproduce the v1 / `rotprof.py` columns for
the `d = 1` regression.

## API reference

::: parametrizani2.basis
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
