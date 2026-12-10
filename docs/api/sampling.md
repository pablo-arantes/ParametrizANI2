# sampling -- drawing the points

`sobol` (the default), `grid-random` (the mode that reproduces Hopkins) and
`continuous-random` on the periodic torus, plus the **alias check** that decides which periodicities a given grid
step can identify at all.

See [Sampling and convergence](../sampling.md) for the method, the point-count
guidelines and the aliasing table.

`alias_report`, `coarsest_alias_free_step` and `check_identifiable` implement
the three aliasing clauses; `SamplingSettings.on_alias` is `warn` (default) or
`raise`, and there is deliberately **no silent option**.

## API reference

::: parametrizani2.sampling
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
