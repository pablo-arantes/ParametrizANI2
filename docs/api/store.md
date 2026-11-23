# store -- the results table

An **append-only** table of `SamplePoint`s: a JSON-lines record per point plus a
flat binary file of geometries and a JSON metadata sidecar. File handles stay
open for appending and are `fsync`-ed after every point, so a crash loses at
most the point in flight -- and a truncated tail is **repaired** on open rather
than being a parse error.

Two things it buys:

* **Resume.** `ActiveLoop` marks every stored target as used in the sampler, so
  **no reference calculation is ever repeated**, and the continuation is exactly
  the tail of the same seeded sequence.
* **Free refits.** `parametrizani2 refit` reads the table and fits again with
  different settings for the cost of some linear algebra. `PointStore.open(...,
  load_geometries=False)` skips the coordinates, which a pure refit does not
  need.

`open_or_create` checks the compatibility keys (`format_version`, `natoms`,
`d`, `molecule`, `dihedrals`) and **raises** on a mismatch: two different
molecules, or two different dihedral selections, must never share a table.

Record in the metadata whatever a later refit will need -- in particular the
**instance list**, because `SamplePoint.angles_instances` is keyed by position
in the list that measured it, and `shared` design mode can only be reproduced
with the same list. The CLI writes `instances` and `instance_quartets` for this
reason.

## API reference

::: parametrizani2.store
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
