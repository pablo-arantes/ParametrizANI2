# Item 6 - bookkeeping invariances (the reordered-instance-angles bug class)

Agent J. Branch `worktree-agent-aecf6fffebf0fdc9a` off `pre-audit-fixes`
(`4b23009`), targeting `pre-audit-fixes`.

Env: `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`
(the dedicated clone described in `ENV.md`; AmberTools 24.8, OpenMM 8.5.1,
ParmEd 4.3.1, NumPy 2.4.6). Nothing was installed into any env.

New tests: `tests/test_validation_invariance.py` -- 36 test functions, 40
collected items (four parametrizations). The AmberTools / OpenMM / ParmEd ones
carry `needs_ambertools` / `needs_openmm` and skip cleanly; the grid ones skip
when the committed NPZs are absent.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
$PY -m pytest -q                                    # 611 passed, 20 skipped
$PY -m pytest -q tests/test_validation_invariance.py # 40 passed
$PY -m pytest -q tests/test_validation_invariance.py -m 'not needs_ambertools'
                                                    # 31 passed, 9 deselected
$PY -m pytest -q tests/test_v1_regression.py tests/test_validation_v1_regression.py
```

Baseline before any change: **571 passed, 20 skipped**. After: **611 passed,
20 skipped** (571 + 40 new items). No test was weakened, skipped or deleted. The
`d = 1` v1 regression is untouched (single parameter set, so every ordering
change below is a no-op there) and still exact.

---

## One row per invariant

| # | invariant | status | what it cost / what was wrong |
|---|---|---|---|
| 1 | **permuted atom order** -> identical parameters and frcmod | **FIXED** | model selection visited parameter sets in `FitData.angles` insertion order = `TorsionInstance` order = atom numbering. On n-butane relabelling moved whole terms between quartets: driven `c3-c3-c3-c3` came out **empty**, worst \|dPK\| **0.196 kcal/mol**. Now 7.4e-15 |
| 2 | **reversed dihedral** `a-b-c-d` vs `d-c-b-a` | **holds** | end to end: resolved types, `is_driven` flags, term sets, parameters and the whole `to_frcmod` text identical. `measure_dihedral` reversal-symmetric to < 1e-9 deg over 200 random geometries |
| 3 | **symmetric molecule, 3 instances on one quartet**; `shared` sums them; exported `PK`/`IDIVF` reproduce the total | **holds** (one *statement* fixed) | design column = exact sum over instances; exported vs fitted correction agree to < 1e-10 (relative) for `IDIVF` 1, 2, 3; the rebuilt prmtop reproduces the 3-instance total to < 1e-5 kcal/mol absolute. **But** `to_frcmod` stated the unexportable constant as if one instance per set: **6.1416 claimed vs 3.6797 true** on butane |
| 4 | **two fitted dihedrals -> one type quartet** (tied) | **holds** | one parameter set, one angle block of 2 columns, `n_params` 7 vs 13 for the untied pair; `update_frcmod` refuses two sets for one canonical quartet |
| 5 | **several quartets on one central bond** / type-level zeroing | **holds** (one option **still unsafe**, now loud) | NMF's amide bond carries 4 quartets; each gets exactly one explicit specific zero, the baseline wildcard is zeroed in place, the IMPROPER record is untouched, and `tleap` returns every non-fitted proper on the bond at zero. `zero_wildcards=False` **leaks 1.100 kcal/mol per term** - see below |
| 6 | **periodic duplicates** (-180 vs +180) never double-counted | **FIXED** | exact +-180 was already collapsed by `wrap_deg`; the de-duplication *bucket key was not periodic*, so `+180 - 1e-7` and `-180` (1e-7 deg apart on the circle, 360 apart numerically) survived as two points inside the 1e-6 default tolerance |
| 7 | **0- vs 1-based across RDKit / mol2 / prmtop / ASE** | **holds** | mol2 is the only 1-based source and is converted at the one place that reads it; `read_prmtop_atom_types`, ParmEd `atom.idx`, OpenMM `atom.index`, RDKit `GetIdx`, ASE `FixInternals` are all 0-based and agree atom for atom through `antechamber` + `tleap`. The 1-based spelling of a torsion is refused, not shifted |
| 8 | **wildcard precedence in tleap** on a molecule where GAFF2 has a specific entry | **holds for the shipped default**; non-default **documented as unsafe** | with `zero_wildcards=True` nothing leaks past the zeroing even against a deliberately loud `X -c3-c3-X 9 9.900`; with `False` it leaks (new warning + two new tests) |
| 9 | **proper vs improper** (central atom third) | **holds** | an IMPROPER record spelling a proper quartet does not suppress the proper zero (`update_frcmod` reads only `DIHE`), the improper line survives byte-for-byte, and through `parmchk2` + `tleap` on NMF the propers on the fitted bond come back zeroed while both impropers keep their force constants |
| 10 | **`angles_instances` positional keying**, beyond the shipped guard | **FIXED** (the documented residual gap) | a permutation that leaves every *driven* position in place passed the guard silently and is **not** benign: 1-butanol true full-grid RMSE **0.376 -> 24.20 kcal/mol** (training +0.042), CH3CH2SSCH2OH **2.37 -> 134.83** (training unchanged to 4 decimals) |
| 11 | **`angle_source` honoured in `shared` mode** | **FIXED** | `'target'` was accepted and silently served the MM-measured instance angles; `'ref'` raised a misleading `InstanceKeyingError` blaming the instance list |
| 12 | exported `PHASE` inside the documented `[0, 360)` | **FIXED** | a term whose sine coefficient is numerically `-0` was written `360.0000`, and which of `+0`/`-0` came out depended on the atom numbering, so the shipped file was not reproducible |
| 13 | `verify_frcmod_round_trip` does not cry wolf | **FIXED** | reported `expected 1 term(s), found 2 - check the PN signs` on a round trip whose `PK` and `PHASE` were **exact**, because `tleap` appends the zeroed wildcard as an extra `PK = 0` term |

---

## The bugs, with magnitudes

### B1 - model selection was keyed on the atom numbering (fixed)

`select_term_sets` accepts a candidate only when it beats the incumbent by
more than `cv_tol`, so **tied candidates are decided by the visit order**.
Ties are not exotic here: a methyl's three instances make its `cos(3 phi)`
design column proportional to the driven quartet's, so on n-butane every `hc`
quartet is aliased with `c3-c3-c3-c3`. The visit order was
`list(FitData.angles)`, which in `shared` mode is the `TorsionInstance` order,
which is the input atom numbering.

Measured on n-butane (synthetic additive truth, 120 geometries, default
`FitSettings(design_mode="shared", random_state=0)`), same molecule with its
14 atoms relabelled:

| quantity | original numbering | relabelled | after fix |
|---|---|---|---|
| `c3-c3-c3-c3` (the **driven** set) | `n=1 PK 0.2470`, `n=3 PK 0.2921` | **no terms at all** | identical both ways |
| `c3-c3-c3-hc` | `n=3 PK 0.1495` | `n=1 PK 0.2320`, `n=3 PK 0.2965` | identical both ways |
| `hc-c3-c3-hc` | `n=2 PK 0.0224` | `n=1 PK 0.2178`, `n=2 PK 0.0224`, `n=3 PK 0.0740` | identical both ways |
| worst \|dPK\| between the two numberings | **0.1955 kcal/mol** | | **7.4e-15** |
| relative energy of the two fits, on the training points | 1.4e-14 | | 7.1e-15 |

The *energy on the training molecule* was always right (butane's aliasing is
exact), which is why nothing caught it - but the exported frcmod was a
different force field, and a torsion parameter is only worth exporting because
it is meant to be transferable.

Fix: `select_term_sets` now visits `FitData.driven_keys` first and the
spectator sets after, each group sorted. **Column** order is unchanged
(`FitData.angles`'s), so coefficients, labels, rank and condition number are
untouched for any caller whose keys were already sorted - which is every
existing test. New `FitData.driven_keys` field, filled by `build_fit_data`
and `fit_data_from_arrays`.

Both halves of the order are load-bearing. Plain `sorted()` alone is
numbering-independent but scientifically worse: it hands an aliased amplitude
to whichever quartet sorts first, which on 1-butanol at `cv_tol = 0.05` is the
methyl spectator `c3-c3-c3-h1` rather than the driven `c3-c3-c3-oh`.

| report | quantity | old | plain `sorted()` | shipped (driven-first) | reason |
|---|---|---|---|---|---|
| validation.md:686 | butanol `shared` floor at `cv_tol=0.05` | 0.4225 | 0.4252 | **0.4225** | driven-first keeps the amplitude on the driven quartet |
| validation.md:686 | ccssco `shared` floor at `cv_tol=0.05` | 1.8398 | 1.8386 | **1.8398** | same |
| validation.md:684 | butanol `shared` floor at `cv_tol=1e-4` | 0.3254 | 0.3254 | **0.3254** | unchanged |
| validation.md:684 | ccssco `shared` floor at `cv_tol=1e-4` | 1.6217 | 1.6217 | **1.6217** | unchanged |
| validation.md:684 | butanol / ccssco `nominal` floors | 0.3951 / 1.8302 | unchanged | unchanged | single-instance sets, no ties |
| SUMMARY.md:17 | full-grid joint fit (the floor) | 0.325 / 1.622 | 0.325 / 1.622 | **unchanged** | |

**No number recorded in any report changed.** The shipped order reproduces
every one of them to 4 decimals (`0.325434`, `1.621682`, `0.422538`,
`1.839841`, `0.395068`, `1.830197`, butane `0.009398`). Reproduce with
`python /dev/stdin` over `benchmarks.validation.audit.cv_tol_floors(name)`.

`tests/test_validation_audit.py::test_a_loose_cv_tol_collapses_shared_onto_nominal_on_butanol`
is the test that fails under plain `sorted()` and passes under driven-first;
it was **not** modified.

### B2 - the documented residual instance-keying gap, worth 24 kcal/mol (fixed)

`_verify_instance_keying`'s own docstring named it: "A swap of non-driven
instances across *different* keys with all driven positions fixed is the one
residual gap." Nothing pinned it and nothing closed it. Measured on the
committed grids with `verify_instance_keying="off"`, 160 training points
(`default_rng(0)`), only the **non-driven** positions permuted
(`default_rng(1)`), every driven position left exactly in place:

| molecule | instances | non-driven | driven positions | training RMSE | **true full-grid RMSE** | worst \|dPK\| |
|---|---|---|---|---|---|---|
| 1-butanol | 18 | 16 | 0, 9 | 0.3387 -> 0.3805 (**+0.042**) | **0.3764 -> 24.1997** | 14.28 |
| CH3CH2SSCH2OH | 7 | **4** | 0, 3, 4 | 1.4475 -> **1.4475** | **2.3733 -> 134.8275** | 128.60 |
| butane | 9 | 8 | 0 | 0.0094 -> 0.0158 | 0.0094 -> 0.0585 | 116.86 |

Same signature as the Phase 3 finding, and worse: on ccssco the training RMSE
does not move **at all**, to four decimals, while the true error is 57x the
correct fit's. On butanol the driven `c3-c3-c3-c3` loses its parameters
entirely and `hc-c3-c3-oh` acquires a 14.3 kcal/mol `n = 1` term. ccssco has
only **four** non-driven instances, so a short instance list is not a safe one.

A permutation **within** one quartet key is genuinely harmless - those
instances enter the design matrix as a sum - so a test must use a permutation
that moves an instance **across** keys or it proves nothing. My first
measurement of ccssco used `default_rng(1)` and reported 2.3733 -> 2.3733,
i.e. no damage; that permutation turned out to be the **identity** on ccssco's
four free positions. `_non_driven_permutation` in the test now rejects the
identity and any within-key-only permutation, and the corrected number is the
largest in this fragment. Recorded here because the first version of this row
said ccssco was immune, and it is not.

Fix: a third check that uses no positional convention at all. When the point
carries the geometry the angles were measured on (`geom_mm`, or `geom_ref` for
`angle_source='ref'`), **every** instance is re-measured from its own
`(i,j,k,l)` and compared with `angles_instances[position]`. That catches any
wrong list, including one from another molecule (an index outside the
geometry is reported as such). `cmd_refit` now opens the store with
`load_geometries=True` for a `shared`-mode refit so the shipped path gets the
exact check.

When the check cannot run - no geometry on any point - the gap is **reported**
instead of being silent: a note in `FitData.notes`, hence in
`FitResult.warnings` and the run record, plus a `logger.warning`, quoting both
measurements. The `"raise"`/`"warn"`/`"off"` setting is
unchanged and the default still raises.

*Not* fixed, and deliberately: `angles_instances` remains keyed by position.
Re-keying it by the index quartet (the real fix its docstring names) changes
the store format and the committed ground-truth NPZs, which is beyond a
pre-audit change. Without a stored geometry the positional trust remains, and
the code now says so in the run record.

### B3 - `to_frcmod` understated the unexportable constant (fixed)

Every AMBER term contributes `+PK/IDIVF` **once per torsion instance**, and
`to_frcmod` summed it once per *parameter set*.

| quantity | old | new | reason |
|---|---|---|---|
| butane `shared`, stated `E_fit - E_frcmod` | **6.141644** | **3.679737** | the true value, `c0 - sum_q n_q sum_n PK/IDIVF` with `n = {c3-c3-c3-c3: 1, c3-c3-c3-hc: 10, hc-c3-c3-hc: 16}` |

A 2.46 kcal/mol misstatement in the one free-text line of the shipped frcmod
and in a `logger.warning`. **Nothing computed depended on it** - the offset is
a constant and every comparison in the package is mean-centred
(`rmse_relative`) - so no fitted or exported parameter was ever wrong because
of it. New `FitResult.instances_per_set` (recorded by `fit`) and public
`fitting.constant_offset(result)`; `to_frcmod` also names the multiplicities
in the title line.

### B4 - `angle_source` was silently ignored in `shared` mode (fixed)

`shared` mode reads `SamplePoint.angles_instances`, which `mm.py` measures on
the **MM** geometry, regardless of `angle_source`:

* `angle_source='target'` was accepted and served the MM angles. There is no
  per-instance target - only the `d` driven torsions have one - so this is now
  a `ValueError` naming the problem.
* `angle_source='ref'` raised `InstanceKeyingError` complaining about the
  *instance list*, which was a false accusation: the list was fine, the guard
  was comparing MM-measured instance angles against `angles_ref`. It is now
  served correctly by re-measuring every instance on `geom_ref`, and refused
  with a clear message when no point carries one.

Only `tests/test_fitting.py::test_angle_source_selects_the_geometry` covered
`angle_source`, in `nominal` mode, so neither was visible.

### B5 - the periodic de-duplication key was not periodic (fixed)

`wrap_deg` already maps `+180 -> -180`, so the two *exact* names of the node
collapse. The bucket key `round(x / tol)` is not periodic, so `+180 - 1e-7`
and `-180` - 1e-7 deg apart on the circle, inside the 1e-6 default tolerance -
were kept as two points. Narrow (it needs two points within `dedup_tol_deg`
straddling the cut, which grid targets never are and measured MM angles
essentially never are) but it is a hole in "never double-counted", so it is
closed: anything within `tol` of the seam is snapped to `-180` before
bucketing. No existing collapse changes (the 127 duplicates of
`test_ref_3d_sampling_cannot_support_the_full_gaff_basis` are exact `+-180`
grid nodes).

### B6 - `zero_wildcards=False` leaks, and the docs said it was a spare (documented, warned; NOT fixed)

`tleap` resolves a wildcard against a specific record by **file order**, which
is not in the frcmod format and is not warned about anywhere.
`update_frcmod` inserts its lines at the top of the `DIHE` section, i.e. in
the losing order. Measured on AmberTools 24.8, n-butane, baseline carrying
`X -c3-c3-X  9  9.900  0.000  3.000` (so `PK/IDIVF = 1.100`):

| frcmod `DIHE` order | `c3-c3-c3-hc` in the rebuilt prmtop |
|---|---|
| specific zero, then wildcard (what `update_frcmod` writes when `zero_wildcards=False`) | `(1, 0.0)` **and `(3, 1.100)`** - leaked |
| wildcard, then specific zero | `(1, 0.0)` only |
| wildcard zeroed in place (**the shipped default**) | `(1, 0.0)` only |
| no wildcard | `(1, 0.0)` only |

With `zero_wildcards=False` that 1.100 kcal/mol lands on **both**
`c3-c3-c3-hc` and `hc-c3-c3-hc`, i.e. on 26 of butane's 27 `c3-c3` torsion
terms - GAFF energy `E_MM` had removed, exactly the DESIGN 6.1 failure the
rest of the machinery exists to prevent.

**This corrects a claim in `reports/topology_export.md` 4.4**, which states "a
leftover non-zero wildcard does **not** leak once every molecular quartet has
one (verified: 0 residual non-zero `c3-c3` torsions in all three of
wildcard-non-zero / wildcard-zeroed / no-wildcard)". That is false for a
non-zero wildcard in the **frcmod** written *below* the specific zeros, which
is what `update_frcmod(zero_wildcards=False)` produces. The report's
"wildcard-non-zero" case must have had the wildcard above the specific lines,
or in `gaff2.dat` rather than in the frcmod. The module docstring's
description of the in-place wildcard zeroing as "a second line of defence" is
likewise wrong: it is load-bearing, and both docstrings now say so with the
measured numbers.

Not changed to a hard error, for two reasons: moving the insertion point below
the baseline records would rely on the same undocumented `tleap` ordering, and
refusing the flag outright would break
`tests/test_topology.py::test_update_frcmod_can_leave_wildcards_alone`, which
I am not allowed to weaken. Instead the configuration records a loud warning
in `FrcmodUpdate.warnings` quantifying the leak, and three new tests pin the
default's safety, the non-default's leak, and the order-dependence itself.
**A caller who sets `zero_wildcards=False` on a baseline with a non-zero
wildcard on a fitted bond still gets a wrong force field** - now with a
warning that says so, which is the honest state of it.

### B7 - the written `PHASE` could leave `[0, 360)` and depended on the numbering (fixed)

`amber_terms_from_coefficients` builds `PHASE = degrees(atan2(b, a)) % 360`.
A term whose sine coefficient is numerically zero but very slightly
**negative** comes out at `359.9999999999996` - legal as a float, rendered
`360.0000`, which is outside the documented range - and whether that last bit
is `+0` or `-0` depends on the order the design-matrix columns were summed in.
So the exported file differed between two numberings of the same molecule
(`360.0000` vs `0.0000`) with identical physics. New
`topology.phase_in_range(phase, decimals)` rounds first and wraps after; used
by `format_dihe_line` and `fitting.frcmod_dihe_lines`. `FitTerm.phase` itself
can still differ by ~4e-13 deg between numberings; that is floating point,
worth < 1e-15 kcal/mol, and is not snapped.

### B8 - `verify_frcmod_round_trip` reported a false failure (fixed)

When the baseline carried a wildcard on the fitted bond, `tleap` appends the
zeroed wildcard to the **fitted** quartet's series as an extra `PK = 0` term.
The round-trip check counted it:

| quantity | old | new |
|---|---|---|
| butane + baseline wildcard, `report.ok` | **False** | **True** |
| its message | `prmtop c3-c3-c3-c3: expected 1 term(s), found 2 - check the PN signs` | `ignored 1 PK=0 term(s) that AMBER appended ...` |
| `max_pk_error`, `max_phase_error_deg` | 0.0, 0.0 (both already exact) | unchanged |

A failure that was not one, blamed on a cause that was not the cause. Zero-`PK`
terms are now ignored on the actual side and counted in `messages`; a fitted
term is never zero, and a wrongly signed series shows up as **fewer** terms, so
the truncation detection is intact (asserted in the same test).

### B9 - minor determinism (fixed)

`TorsionInventory.zero_targets()` and `TorsionInventory.type_bond_quartets`
returned their quartet lists in instance-discovery order, i.e. in atom-numbering
order. They are consumed as sets everywhere, so nothing was computed wrongly,
but they are *reported* (`FrcmodUpdate`, `ZeroingReport`, `inventory.describe()`)
and two logs of the same molecule disagreed. Now sorted.

---

## What did NOT survive, got worse, or is still open

* **`zero_wildcards=False` is still unsafe** (B6). Warned and tested, not
  fixed. It is a non-default diagnostic flag, but it is public API and it was
  documented as harmless.
* **`reports/topology_export.md` 4.4 contains a false claim** (B6). I did not
  edit the report, per the brief; the correction is in this fragment.
* **`angles_instances` is still keyed by position** (B2). The gap is closed
  whenever a geometry is on the point and *reported* otherwise, but a refit
  from a geometry-free table still trusts the ordering.
* **`TorsionInstance.idivf` is dead weight.** `build_torsion_inventory(idivf=N)`
  stamps it on every instance and nothing in `fitting.py` reads it: the
  `shared` design column is the plain sum over instances and the exported
  `IDIVF` comes from `FitSettings.idivf`. The two agree in the shipped path
  (the CLI passes `fs.idivf` to both) so no number is wrong, but a caller who
  set only the inventory's `idivf` would get no effect and no warning. Left
  alone: changing it would change the meaning of a public field.
* **Plain alphabetical scan order would have cost 0.0027 kcal/mol** on the
  butanol `cv_tol = 0.05` floor (0.4225 -> 0.4252). Recorded above because it
  was my first fix and it was worse; the shipped driven-first order recovers
  the published number exactly.
* My first `ccssco` measurement of B2 read "no damage" because the permutation
  I drew was the identity. Corrected above: it is the **worst** of the three
  systems (2.37 -> 134.83 kcal/mol with an unchanged training RMSE). Recorded
  because a wrong "this molecule is immune" is exactly how the gap survived
  Phase 3.
* Butane's atom-relabelling damage (B1) was invisible in the **energy** of the
  training molecule (1.4e-14 kcal/mol). Only the exported parameters moved. If
  the audit's criterion is energy-on-the-fitted-molecule, B1 would read as a
  non-finding; the case for it is transferability.

## Where each number is reproduced

Every measurement in this fragment is a test with a fixed seed, so the
reproduction command is the test id. Seeds are stated in the test bodies
(`numpy.random.default_rng(...)`); nothing here depends on an ambient seed.

| number | test |
|---|---|
| atom relabelling: worst \|dPK\| 0.196 -> 7.4e-15, driven set emptied | `test_relabelling_the_atoms_leaves_the_fitted_parameters_invariant` (perm `[11,10,7,6,4,1,12,3,8,0,2,9,5,13]`, geometries seed 0) |
| atom relabelling: identical exported DIHE lines | `test_relabelling_the_atoms_leaves_the_exported_frcmod_identical` |
| scan order, no chemistry | `test_the_term_search_scan_order_is_canonical_not_positional` (seed 0) |
| butanol 0.3764 -> 24.1997, ccssco 2.3733 -> 134.8275 | `test_a_non_driven_permutation_costs_tens_of_kcal_per_mol[butanol-...]` / `[ccssco-...]` (160 points from `default_rng(0)`, permutation from `default_rng(1)` upward until it crosses a key) |
| the same corruption refused with geometries loaded | `test_the_butanol_permutation_is_caught_once_the_geometries_are_loaded` |
| butane `to_frcmod` offset 6.1416 -> 3.6797 | `test_the_stated_constant_offset_counts_instances_not_parameter_sets` (geometries seed 0) |
| wildcard leak 1.100 kcal/mol, and the file-order mechanism | `test_leaving_the_wildcard_alone_leaks_and_says_so`, `test_the_order_of_the_dihe_lines_is_what_decides_the_merge` |
| the shipped default does not leak | `test_the_shipped_zeroing_survives_a_loud_nonzero_wildcard` |
| round-trip false alarm | `test_an_appended_zero_term_is_not_a_round_trip_failure` |
| `IDIVF` 1 / 3 give the same prmtop energy | `test_the_rebuilt_prmtop_reproduces_the_shared_mode_total[1]` / `[3]` |
| the `cv_tol` floors (table above) | `benchmarks.validation.audit.cv_tol_floors(name)` for `name` in butanol / ccssco / butane; pinned by `tests/test_validation_audit.py` |

## Files touched

```
parametrizani2/fitting.py    B1 B2 B3 B4 B5 B7(renderer)
parametrizani2/topology.py   B6(warning+docs) B7 B8 B9
parametrizani2/types.py      FitResult.instances_per_set
parametrizani2/cli.py        load_geometries for a shared-mode refit
tests/test_validation_invariance.py   new, 36 functions / 40 items
```

No report under `reports/` other than this fragment was edited.
