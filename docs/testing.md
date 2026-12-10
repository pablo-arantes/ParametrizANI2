# What the test suite guards, and what it does not

The suite is large, and its size is easy to misread as coverage. This page
says which tests can catch a bug in the code, which can only catch an edited
record, and what nothing checks.

## Running it

```bash
python -m pytest -q -p no:randomly                    # everything
python -m pytest -q -p no:randomly -m "not record_pin"  # only tests that can see a code change
python -m pytest -q -p no:randomly -m record_pin      # only the record pins
python -m pytest --collect-only -q | tail -1          # how many tests there are today
```

Do not trust a suite total quoted in prose, including on this page: the count
changes with every commit. Count it with the last command, or read the CI run
(`.github/workflows/ci.yml` runs the core suite on Linux and macOS, the full
chemistry stack, and the strict docs build). Tests that need an optional
backend carry `needs_rdkit`, `needs_openmm`, `needs_ambertools` or `needs_ml`
and skip cleanly where it is missing.

Two things a plain clone lacks make tests skip silently, and CI supplies
both:

- **The ParametrizANI v1 examples** for the `d = 1` regression. Without
  them, 17 of its 27 tests skip. CI clones
  [ParametrizANI](https://github.com/pablo-arantes/ParametrizANI) at a pinned
  commit and points `PANI2_V1_DIR` at it. Locally, clone it into
  `reference/ParametrizANI_v1` (gitignored) or set `PANI2_V1_DIR`.
- **The git history.** Tests that compare against superseded grids read them
  with `git show`, and skip in a shallow clone. That is 21 tests in the full
  stack. CI checks out the full history.

CI prints every skip and its reason (`pytest -rs`).

## Three kinds of test

**Code tests.** They call `parametrizani2` or the `benchmarks/` harness and
assert on what comes back. These are the tests that can fail when the code
changes.

**Record pins** (`@pytest.mark.record_pin`). They read a committed record
(a JSON under `reports/data/`, a committed grid, or an exported frcmod) and
assert that it still says the number the reports publish. They touch no
package code.

- They catch a record that was hand-edited, regenerated without updating the
  text, or deleted.
- They **cannot** catch a bug in the code that produced the number. If the
  producer was wrong when it ran, the record and its pin agree with each other
  and both are wrong. Only rerunning the producer (the reproduction commands in
  each `reports/changes/*.md` fragment) checks the number itself.

**Lints of the documentation, the notebook and the environment.** For example
`tests/test_notebook.py` (a static check of the notebook's JSON; it never runs
it), `tests/test_notebook_api.py`, `tests/test_docs_*.py` and
`tests/test_installation_environment.py`. They fail when a page drifts from the
code or from a record. They are not labelled `record_pin`, and some of them do
read the package (`test_notebook_api.py` resolves every name the notebook uses;
`test_docs_build.py` lints docstrings), so they stay in the `not record_pin`
selection.

## How the labels were placed

1. The audit's own static detector, `audit/F_vacuous.py`, was run on the
   current `tests/`. It flags a test that references no name bound to
   `parametrizani2` or `benchmarks`, directly or through a helper or fixture.
2. Its false positives were removed: tests that reach the package through
   `pytest.importorskip("benchmarks...")` or by running the CLI in a
   subprocess, which the detector does not see, and the lints above.
3. What remained was checked by hand: every one reads a committed record.

`tests/test_record_pin_marker.py` keeps this honest. It fails if the marker is
unregistered, unused, or on a test that reaches package code or reads no
record, so a pin that starts exercising code must lose its label. It does
**not** prove the converse: the classification is static and conservative, so
an unlabelled test is not thereby shown to exercise the code in a way that
could catch a bug.

At the time of writing (2026-12-10) the split was: 1,531 tests collected,
**290 of them record pins** (159 test functions in 24 modules), 1,241 not.
Recount with the commands above; by module:

```bash
python -m pytest -m record_pin --collect-only -q | grep "::" | cut -d: -f1 | sort | uniq -c
```

## The unit conversion guard

`reference.ReferenceSettings.energy_scale` is the only unit conversion in the
package: it turns every reference energy into kcal/mol. The audit swapped eV
and Hartree in it, a 27.2x error on every reference energy, and **all 928
tests then in the suite still passed**. Two files now guard it.

- `tests/test_reference_units.py`: the two constants against the CODATA
  values, the dispatch for every spelling of the unit, and both call sites
  through an injected calculator of known energy (no ML potential needed).
- `tests/test_reference_energy_scale_physics.py`:
    - the scale against constants computed from `scipy.constants` and
      `ase.units`, not typed into the test;
    - a relative energy with a known physical value, through the real
      `ReferenceOptimizer` and ANI-2x: ethane's H-C-C-H rotational barrier.
      ANI-2x gives **3.036 kcal/mol**; the experimental gas-phase barrier is
      about 2.9-3.0. The test accepts 2.0-4.0. Under a unit swap the same
      calculation gives 82.6 (or 0.11 the other way). This test is
      `needs_ml` and skips where `torchani` is absent; the other checks run
      everywhere.

**The mutation proof.** The audit's swap was applied to a copy of the package
outside the repository, never to the repository itself:

```bash
# in a scratch directory holding a copy of parametrizani2/, tests/, pyproject.toml,
# with energy_scale returning HARTREE_TO_KCAL for "eV" and EV_TO_KCAL for "hartree"
PYTHONPATH=$PWD python -m pytest -q -p no:randomly tests/test_reference_energy_scale_physics.py
#   4 failed   (unmutated: 4 passed); the ethane barrier reads 82.6251 kcal/mol
PYTHONPATH=$PWD python -m pytest -q -p no:randomly tests/test_reference_units.py
#   5 failed, 1 passed
```

## What the audit found, and what changed

| audit finding (`audit/findings_F.md`) | then | now |
|---|---|---|
| a 27.2x eV/Hartree swap in `energy_scale` survives the suite | survived all 928 tests | fails 9 tests across the two files above |
| tests that read a committed record and cannot fail from a code change | 63 of 928, unlabelled, counted in published totals | labelled `record_pin`; 290 collected items at the time of writing, selectable either way |
| `tests/test_acetanilide_24deg.py` failed under 0 of 17 code mutants | true | not re-measured; its 28 record pins are now labelled as what they are, and its 7 other tests reference package code |
| three published suite totals were all wrong | 874 / 906 / 571 | totals are not quoted as current; count them |

The number of record pins grew because the re-measurements since the audit
added many tests that pin regenerated records (the branch-consistency and
floor-definition modules carry most of them).

## What remains unguarded

- **The numbers behind the record pins.** A pin says a record was not edited.
  Whether the number in it is right rests on rerunning its producer. Several
  records were measured on earlier grids and not regenerated; their pins pin
  historic values (`reports/changes/branch_consistent_eref.md` §13 lists
  them).
- **The converse of the label.** Nothing checks that every unlabelled test can
  catch a code bug. The audit measured that 82% of its deliberate bugs were
  caught by the suite of the time; that has not been re-measured.
- **Mutation testing is not part of CI.** The mutation proofs on this page and
  in the audit were run by hand.
- **ML-dependent checks skip without ANI-2x.** Where `torchani` is not
  installed (the core CI job), the unit guard is the constant, dispatch and
  call-site tests only, not the ethane barrier.
