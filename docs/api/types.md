# types -- shared data contracts

The *interface* between the independently developed sub-packages. It
deliberately has no heavy dependencies beyond NumPy, so it can be imported
anywhere.

**Conventions, enforced here and relied on everywhere else:**

* all angles are **degrees**, wrapped to the half-open interval
  `[-180, 180)` by `wrap_deg`, with `+180 -> -180` so the two names of the same
  grid node collapse onto one -- this is what makes periodic de-duplication and
  grid sampling without replacement well defined;
* all energies are **kcal/mol**;
* `DihedralSpec.quartet_key` is the canonical, **reversal-invariant** key for an
  atom-type quartet (`a-b-c-d == d-c-b-a`, the lexicographically smaller
  spelling wins), because AMBER torsion types are symmetric under reversal. Two
  `DihedralSpec`s with the same key are **one parameter set**;
* a `SamplePoint` is usable in a fit only when `ok` is `True`. Failures are kept
  in the table with a reason, never dropped silently, so a run can be audited
  and resumed;
* `FitTerm` is already in frcmod conventions:
  `E = pk * (1 + cos(periodicity * phi - phase))` with `pk >= 0`.

!!! warning "`FitResult.correction` is the `nominal`-mode evaluator only"
    It takes one angle array per parameter set and therefore accounts for
    exactly one torsion instance per set. In `shared` mode a set is carried by
    *every* matching instance in the molecule, and using this method on a
    `shared` fit silently **under-counts** the correction. Use
    `fitting.amber_correction` or `fitting.fitted_energies` instead.

## API reference

::: parametrizani2.types
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
