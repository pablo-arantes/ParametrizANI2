# Methods and settings

Every scientific knob, its default, and why. The knobs come from the
dataclasses that own them -- `FitSettings`, `SamplingSettings`,
`ActiveLoopSettings`, `ConvergenceSettings` -- but **this page is
hand-written Markdown and can drift from them.** It has:
`cond_warn` stood at `1e8` here long after the code moved to `1000.0`, five
orders of magnitude on the knob that decides whether an ill-conditioned fit
is flagged (audit H-7). `parametrizani2 info --defaults` reads the
dataclasses at runtime and is the authority; where the two disagree, the
command is right and this page is stale.

---

## The model

```
E_fit(phi_1..phi_d) = c0 + E_MM_zeroed(phi_1..phi_d)
                      + sum_q sum_{n in N_q} A_{q,n} cos(n*phi_q - delta_{q,n})
```

* `q` runs over **atom-type quartets** (parameter sets), not over driven
  torsions. Two driven torsions whose canonical quartet is the same are **one
  parameter set** sharing one column group, so the fit has fewer parameters
  than `2*d*nmax` in that case, and the reported parameter count reflects it.
* `N_q` is the periodicity set chosen by the model search.
* There are **no cross terms**. The coupling that makes a joint fit different
  from `d` separate 1-D fits comes from `E_MM_zeroed` (which depends on all the
  torsions at once) and from geometry relaxation (which depends on the whole
  vector).

Internally the fit is linear in a cos/sin basis and exported to AMBER form:

```
E_corr(phi) = c0 + sum_q sum_n [ a_{q,n} cos(n*phi_q) + b_{q,n} sin(n*phi_q) ]
A = hypot(a, b) >= 0        delta = atan2(b, a)
```

so `PK` is **positive by construction** and the phase is free.

## The energy reference

!!! danger "The fitted constant is not exportable"
    `E_fit` includes the fitted `c0`. The exported AMBER energy is
    `sum_q sum_n A_{q,n} (1 + cos(...))`, whose constant part is `sum A`. So

    ```
    E_fit - E_amber = c0 - sum A = const
    ```

    **by construction**. Every round-trip check, RMSE and figure in this
    package is therefore computed on **relative** energies, after subtracting a
    common reference. For 1-butanol at `d = 2` the unexportable constant is
    3.5573 kcal/mol.

Nothing is shifted by its own minimum. v1 shifts each profile by its minimum,
which in an incremental loop is not a constant -- the minimum moves as points
are added, so the "same" fit changes meaning between iterations. Absolute
`E_ref` and `E_MM` go in and `c0` absorbs the offset.

## The basis

| `basis` | periodicities | free parameters per quartet | note |
|---|---|---|---|
| **`gaff`** (default) | `{1, 2, 3, 4, 6}` | 10 asymmetric / 5 symmetric | the GAFF periodicities. `nmax = 5`, so `2*d*nmax` matches the thesis exactly |
| `hopkins` | `{1, 2, 3, 4, 5}` | 10 / 5 | the thesis's `nmax = 5` |
| `v1` | v1's term list and run sequences | -- | `d = 1` regression only |

`--periodicities 1,3` overrides the set explicitly.

### `phase_mode`

| value | columns | parameters per quartet | when |
|---|---|---|---|
| **`asymmetric`** (default) | cos + sin, free phase | 10 | best fit. This is what Rotational Profiler does. |
| `symmetric` | cos only, `PHASE in {0, 180}` via the sign of `a` | 5 | **better transferability across stereoisomers** |

No automatic choice is made between them. The free-phase form fits well and
transfers poorly; the symmetric form is the transferable option.

## The design matrix

| `design_mode` | column for parameter set `q` |
|---|---|
| **`shared`** (default) | `sum over every torsion instance carrying q` of `cos(n*phi_i)` and `sin(n*phi_i)`, with the angles **measured on the relaxed geometry** |
| `nominal` | one column per *driven* dihedral, using its requested scan angle. What v1 and `rotprof.py` do; kept for comparison. |

`shared` is the physically correct basis: it handles symmetric molecules (a
methyl contributes three instances), several quartets sharing a central bond,
and non-restrained torsions that move during relaxation.

!!! warning "`nominal` can export wrong parameters with a perfect training RMSE"
    With three rigidly offset instances of one quartet, `nominal` fits the
    *training* surface just as well as `shared` (both ~5e-15) but its exported
    parameters are wrong by **1.33 kcal/mol** once applied to all three -- an
    error **no training RMSE would ever reveal**. With an instance that relaxes
    non-rigidly, `nominal` cannot fit at all (0.60 against 2.4e-15).

`shared` needs the `TorsionInstance` list
(`topology.build_torsion_inventory`) and `SamplePoint.angles_instances`. The
driver's in-loop fitter only knows the driven torsions, so it fits `nominal`
and the final, exported fit is done separately with the inventory in hand. Any
fallback is recorded in `FitResult.warnings` and in `run.json`, never silent.

`IDIVF = 1` is the natural companion to `shared`, since the sum over instances
is explicit.

### `angle_source`

Which geometry the angles are measured on: **`mm`** (default), `ref` or
`target`. The series corrects `E_MM`, so it must be evaluated where `E_MM` was
evaluated. The reference and MM sides relax independently from the same start,
so their achieved angles differ slightly; the size of that difference is a
reported diagnostic.

## Weights and capping

| `weight_mode` | `w` |
|---|---|
| **`uniform`** (default) | 1 |
| `boltzmann` | `exp(-(E_ref - E_ref_min) / kT)`, `kT = 0.593` kcal/mol (298.15 K) |

Weighted least squares multiplies rows by `sqrt(w)`, so it minimizes
`sum w r^2`. (v1 multiplies by `w` and so minimizes `sum w^2 r^2` -- harmless
at uniform weights, wrong otherwise.)

`energy_cap` **drops** points more than `X` kcal/mol above the minimum. No cap
by default. **A cap is mandatory, not optional, for ring torsions**: the
reachable set spans 88 kcal/mol on cyclohexylmethanol.

## Model selection

Scored by **k-fold CV RMSE** (`n_folds = 5`, shuffled, fixed `random_state`),
**never** training RMSE.

| `term_search` | what it does |
|---|---|
| **`greedy`** (default) | forward stepwise over `(quartet, periodicity)` pairs, admitting a term only when it improves CV RMSE by at least `cv_tol` |
| `ladder` | climb the pre-ordered nested ladders -- v1's run sequences |
| `exhaustive` | the product of the per-quartet ladders |
| `none` | use the full basis, no selection |

The ladder is a trap, because it is **pre-ordered**: a useful term can sit
behind a useless one and never be reached. On a clean 3-fold profile that also
has an `n = 2` component, the rung `(3,) -> (1,3)` buys nothing, the climb
stops, and `n = 2` is never tried -- CV RMSE **0.576 (ladder) against 0.008
(forward stepwise)**. At `6*d*nmax` points the better search costs 4.5 / 19 /
78 ms for `d = 1 / 2 / 3`.

`cv_tol = 1e-4` kcal/mol is the shipped default and **is the main lever on how
long a run takes** -- see
[the stopping rule](sampling.md#the-number-that-is-not-cheap).

Pre-audit item 8 tested `0.01` and `0.05` against it on five molecules, two of
them never used in development, and **kept `1e-4`**. Re-measured on the
current grids (2026-12-10), `0.01` lands further from the achievable fit
on every molecule: as the shipped fit on the full grid over five CV seeds it
costs +0.017 (glycol) and +0.218 (acetanilide, 0.000-0.352 depending on the
CV seed), and +0.002 to +0.062 on the development molecules. On *held-out*
nodes the comparison is mixed, `1e-4` better in 17 of 28 cells (equal in 3, worse in 8) at one CV
seed, so the case for `1e-4` rests on the full-grid fit. *(This used to say
26 of 28 cells and up to +0.36 kcal/mol, measured on the grids of 2026-11-24,
and that the terms `1e-4` admits "generalise". That cost was published as one
"on the achievable floor"; a model-selection tolerance cannot move the floor,
which is the basis minimum and has no model selection --
`reports/SUMMARY.md` §7 item 10.)* What a looser tolerance did buy was a *reproducible* selected model,
because at `1e-4` the greedy search was sensitive to the row order of the
training matrix (the CV folds assigned folds by row position until
2026-12-10). The cheaper fix for that was to key the folds on point identity,
and it was done on 2026-12-10 (`reports/changes/row_order_invariance.md`): the
shipped fitter's folds are keyed on the points, so it no longer depends on the
row order; a different `random_state` (the `--fit-seed` flag) still selects a
different, equally valid partition.

## Numerics

| knob | default | why |
|---|---|---|
| `rcond` | `1e-10` | on the **column-scaled** matrix, and **never `None`**: the NumPy default depends on the matrix shape and the machine epsilon, which makes rank decisions irreproducible |
| `cond_warn` | `1000.0` | warn on a formally full-rank but ill-conditioned matrix. Was `1e8`, three orders of magnitude too loose to fire on the case it existed for; `1e3` is where a 0.1% perturbation of the data moves coefficients by 100% (DESIGN 3.8a) |
| `on_rank_deficient` | `warn` | or `raise` |
| zero-column guard | `1e-12 x largest norm` | without it, column scaling promotes an aliased column of norm ~1e-15 to unit norm and hands rounding noise a large coefficient |

`scipy.linalg.qr` with pivoting diagnoses *which* columns are dependent, and
their labels appear in `FitResult.dependent_columns`.

## Regularisation and amplitude health

These change the parameters that ship and were undocumented until audit H-8.

| knob | default | why |
|---|---|---|
| `ridge` | `0.0` | explicit L2 penalty on the **column-scaled** matrix. `0.0` is a true least-squares fit |
| `ridge_auto` | `True` | **on.** When the unregularised fit's `cancellation_ratio` exceeds `cancellation_warn`, the smallest penalty on `ridge_ladder` that brings it under is selected and reported in `FitResult.ridge_used`. This is the project's answer to "the reference force field is not integrable" (DESIGN 3.8b) |
| `ridge_ladder` | `1e-8 ... 1.0` (9 steps) | the penalties tried, smallest first |
| `cancellation_warn` | `10.0` | warn when `cancellation_ratio` exceeds this. The ratio is the canonical `sum abs(Z_n)` (one phasor `sum PK/IDIVF e^{i PHASE}` per torsion type and `abs(n)`, so rewriting the same potential cannot move it) divided by the range of the correction over the sampled geometries. Also the level `ridge_auto` brings a `shared` fit under. It means "these amplitudes are fixed by cancellation, not by the data": they move with `n_starts` and the geometry set. **It is not an MD prediction**: every recorded export between 10 and 100 (four unregularised fits, 12.5-19.8) integrated and was thermally faithful at 5 ps. `nominal` fits sit at 0.54-0.72 |
| `cancellation_severe` | `100.0` | above this the warning says to assume the force field is **not integrable** and not to run dynamics with it. Measured on every export with an MD record: all three that blew up are above it (570, 810, 991) and all fourteen that integrated are below it (at most 19.8), a 28.8x gap |
| `instance_keying_tol_deg` | `1.0` | how far a stored per-instance angle may sit from the instance it is keyed to before the mismatch is an error (DESIGN 5.2) |
| `verify_instance_keying` | `raise` | or `warn`. A silent mis-keying is a wrong fit, so this refuses by default |
| `term_priority` | `None` | optional order the greedy search tries periodicities in; `None` uses the basis order |
| `v1_max_terms` | `6` | cap on terms per quartet in the `v1` basis |

**`ridge_auto` is not free**, and `docs/limitations.md` has the measured cost
per molecule. Read `cancellation_ratio`, `ridge_used` and `ridge_failed` from
`run.json` before running dynamics: above `cancellation_severe`, don't. Below
it the ratio does not certify thermal fidelity or bound the forces, and no
fit-time force diagnostic tested does better
(`reports/changes/cancellation_invariance.md`). A short stability run is the
check that does.

**On the command line** (`fit`, `refit` and `plot` all take both; audit H-8,
closed):

| flag | sets | effect |
|---|---|---|
| *(neither)* | `ridge = 0.0`, `ridge_auto = True` | the defaults above, unchanged |
| `--no-ridge-auto` | `ridge_auto = False` | no automatic escalation; with `ridge` left at `0.0` this is the unregularised fit |
| `--ridge LAMBDA` | `ridge = LAMBDA`, `ridge_auto = False` | a **fixed** penalty, `LAMBDA >= 0`. An explicit `--ridge LAMBDA` implies `--no-ridge-auto`: otherwise the value would only be the first rung of the ladder and the fit could use a different penalty from the one typed |

The log line that reports an automatic selection ends *"Set ridge_auto=False
to disable (command line: --no-ridge-auto, or a fixed --ridge LAMBDA)"*.
Whatever was used is in `run.json` (`fit.ridge_used`, `fit.ridge_auto`) and in
`settings.json` (`fit_settings.ridge`, `fit_settings.ridge_auto`).

The published **floor** is `--term-search none --no-ridge-auto`: every
periodicity, no penalty (DESIGN 3.2a).

## Periodic de-duplication

All angles are wrapped to `[-180, 180)` on entry (`types.wrap_deg`, with
`+180 -> -180`), so the two names of the same grid node collapse onto one.
Points whose wrapped `d`-vectors agree within `dedup_tol_deg = 1e-6` are
collapsed (`dedup_mode`: `first`, `mean` or `off`), so a `-180`/`+180` pair is
never double-counted. Grid sampling draws from the canonical node set, so the
collision cannot be created in the first place.

## The reference side

One `ase.constraints.FixInternals(dihedrals_deg=[...])` holding **all `d`**
dihedrals, then BFGS.

| knob | default |
|---|---|
| backend | `ani2x` (TorchANI ANI-2x) |
| `fmax` | 0.01 eV/A |
| `steps` | 500 |
| device | `cpu` |

Backends, unchanged from v1:

| value | model | level of theory |
|---|---|---|
| `ani2x` | ANI-2x (default) | wB97X/6-31G* |
| `ani1x` | ANI-1x | wB97X/6-31G* |
| `ani1ccx` | ANI-1ccx | CCSD(T)/CBS |
| `ani2xr`, `ani2dr`, `ani2xr_snn`, `ani_mbis` | the 2x-dataset ANI models | B97-3c |
| `wb97m_d3` | AIMNet2 | wB97M-D3 |
| `b97_3c` | AIMNet2 | B97-3c |
| `aimnet2` | AIMNet2, same files as `wb97m_d3` | wB97M-D3 |
| `mace` | MACE-OFF (medium) | DFT (SPICE) |
| `xtb`, `gfn2xtb` | GFN2-xTB | GFN2-xTB |
| `torchani` | the TorchANI family name; resolves to the default ANI model | see above |

`parametrizani2 fit --help` generates its `--reference` list from
`reference.SUPPORTED_BACKENDS`, so the help and the code cannot disagree. This
table is hand-written and `tests/test_cli_backend_names.py` pins it against
the same dict -- audit H-12 found these three sources naming three different
sets.

!!! danger "Non-convergence is a hard failure"
    A diverging SHAKE iteration inside `FixInternals` **does not raise**: ASE
    emits a `RuntimeWarning: overflow`, continues with NaN coordinates, and
    because `nan > tol` is `False` the optimizer reports success. Both sides
    therefore assert finite coordinates **and** finite energies after every
    optimization, and a non-converged point is a logged
    `SamplePoint(ok=False, reason=...)`, never a silently used point. At 45 deg
    on `d = 3`, `FixInternals` can return dihedrals correct to 1e-8 with an
    energy **62 kcal/mol too high**.

## The MM side

OpenMM restrained minimization with the fitted torsions zeroed.

| knob | default | note |
|---|---|---|
| restraint | `CustomTorsionForce`, `k*(1 - cos(theta - theta0))` on all `d` torsions | |
| `force_constant` | 1000 kJ/mol | |
| `tolerance` | 0.001 kJ/mol/nm | |
| `mm_mode` | `relaxed` | minimize independently -- v1's behaviour and the approved default. `single_point_at_reference` removes the two-geometry inconsistency but leaves `E_MM` off an MM minimum, so the fit absorbs MM strain. *(`MMSettings.mm_mode = "relaxed"`; the CLI spells it `--mm-mode relax` and translates it.)* |
| `mm_starts` | `single` | which starts a `relaxed` point's MM side is minimised from. `single` uses the generator's chosen start, the behaviour before 2026-12-09. `all_available` also uses the reference-relaxed geometry and every other usable generator candidate, and keeps the lowest restrained objective (`E_MM` + restraint penalty). It is not a global search, only the best of the starts the point already has, and it costs up to `n_starts + 1` MM minimisations per point; the CLI then computes `E_GAFF2` from the same starts. It is ignored by `single_point_at_reference`. There is no CLI flag; set it with `mm.make_mm_engine(..., mm_starts=...)` or `MMSettings(mm_starts=...)`. Measured in `reports/data/mm_starts_production.json`. |
| `position_constraints` | off | v1's constraints on non-driven atoms measurably hurt acyclic systems (p95 1.69 vs 1.50, 3.70 vs 2.78); for ring torsions only |
| `constraints` | `None` | `HBonds` is **dropped**, so `E_MM` is on the same unconstrained X-H surface as the reference |
| `zero_scope` | `central_bond` | |

**The restraint energy is removed from `E_MM`.** It gets its own force group
and is subtracted; the penalty is kept as a diagnostic, and a large penalty
flags a point whose target was not reached.

### The type-level zeroing invariant

Zeroing is unavoidably at the level of atom **types**, not atom indices.
Zeroing a fitted central bond removes GAFF torsion energy from *every* instance
of *every* quartet on that type pair -- for 1-butanol at `d = 2` that is **25
of the molecule's 30 torsions**.

!!! warning "The two zeroed sets must be equal"
    The fit is correct only if the MM side zeroes **exactly the same set** the
    frcmod zeroes. If they differ, `E_MM` is missing energy the force field
    still contains (or vice versa) and the fitted series silently absorbs the
    difference. `topology.FrcmodUpdate.zeroed_quartets` and
    `topology.TorsionInventory.zero_targets()` exist precisely so the two sides
    can be compared as sets. The notebook checks it explicitly and prints
    `ZEROING INVARIANT VIOLATED` with the symmetric difference if they disagree.

The concrete risk: v1's `_contains_central_pattern` matches the **outer** bond
as well as the central one, so in v1, fitting the `C-C-O-H` torsion of
1-butanol also zeroes `c3-c3-c3-oh`, whose central bond is `c3-c3`.
ParametrizANI2 matches the central bond only.

## Conformer generation

| knob | default | note |
|---|---|---|
| strategy | `multistart` | RDKit sequential embedding from `n_starts` genuinely different starts, keeping the lowest `E_ref` |
| `n_starts` | 4 | enough at `d = 2` (0.001 kcal/mol from the best branch); 0.066 at `d = 3`, so it should scale with the number of non-driven rotamers |
| `warm_step_deg` | 15 | the maximum step when driving from a neighbour |

`SetDihedralDeg` on one bond leaves other **acyclic** dihedrals unchanged --
verified, and it holds exactly: across 24 embeddings per system, other torsions
move by <= 1.1e-13 deg, bond lengths by <= 1.3e-15 A, the target is hit to
5.7e-14 deg, and sequential application is order-independent to machine
precision. Torsions sharing the central bond *do* move, by up to 180 deg, and
must -- which matters for the `shared` design matrix: sibling columns are
**determined**, not free.

See [what is new](whats-new.md#conformer-generation-at-an-arbitrary-n-d-point)
for the measured policy comparison, and why warm start alone is a trap.

## Molecule preparation and charges

| knob | default |
|---|---|
| `force_field` | `gaff2` |
| `charge_method` | `bcc` (AM1-BCC), as v1 |
| `residue_name` | `MOL` |

!!! note "Charges are not refitted"
    Any AM1-BCC charge error is absorbed into the torsion terms. A known
    limitation, shared with v1.

## Export

| format | path |
|---|---|
| AMBER | `frcmod -> tleap -> prmtop` + `inpcrd`, `pdb`, `lib` |
| GROMACS | via ParmEd: `system.top`, `system.gro`, `system.pdb` |
| OpenMM | via ParmEd: `system.xml`, `system.pdb` |

`PK` is written with 7 decimals and `PHASE` with 6
(`topology.DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS`, decided
2026-12-09). A text round trip then costs ~1e-6 kcal/mol instead of ~1e-3,
and the line is one column wider than AMBER's classic 54, which `tleap` reads
without complaint. Terms below `export_pk_tol = 1e-10` are not written. All but the last term of a type carries a **negative `PN`** -- a
multi-term series with all-positive `PN` is read as several terms by `tleap`
but as **one** by ParmEd, and the GROMACS and OpenMM exports both go *through*
ParmEd.

## Where each default lives

```bash
parametrizani2 info --defaults            # human-readable
parametrizani2 info --defaults --json     # machine-readable
```

and in a run, `<out>/settings.json` records the fully resolved settings, the
environment, and the exact `argv`.
