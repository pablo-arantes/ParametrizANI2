# Item 7 — two unseen molecules through the documented interface

**Verdict: `parametrizani2 fit` -- the documented headline command -- could
not run at all.** Not "ran and gave a poor answer": it stopped before any
chemistry, in a complete checkout, with all three chemistry stages reported
MISSING while all three modules were present, importable and complete. Four
patches were needed before a first point could be computed, and a fifth before
more than one worker could be used. After them the pipeline ran clean on both
unseen molecules: 1,872 reference nodes, **zero failed points**.

The second verdict is about the *reference*, not the code: at the grid step
this item specifies (30 deg) and the shipped `n_starts = 4`, **the drug-like
molecule's grid breaks the mirror symmetry of an achiral molecule by 0.48
kcal/mol RMS** -- 64x the rebuilt butanol grid -- and the shipped `gaff` basis
carries **2.45 kcal/mol of amplitude that a 30 deg grid can neither fit nor
score**. Both are quantified below; neither was tuned away.

## The two molecules, and why

| | **acetanilide** | **ethylene glycol** |
|---|---|---|
| SMILES | `CC(=O)Nc1ccccc1` | `OCCO` |
| `d` | 2 | 3 |
| driven | `0,1,3,4` (amide omega, C-N) and `1,3,4,5` (anilide twist, N-C_ar) | `4,0,1,2`, `0,1,2,3`, `1,2,3,9` (H-O-C-C, O-C-C-O, C-C-O-H) |
| grid | 30 deg, 12^2 = **144** nodes | 30 deg, 12^3 = **1,728** nodes |
| atoms | 19 | 10 |
| why | the item's drug-like fragment: an amide **plus** an aromatic-adjacent torsion. It is paracetamol's acetamido head without the ring hydroxyl, so a fragment of a marketed drug rather than a model compound. New stresses: a conjugated high-barrier torsion, an aromatic `ca` type inside a driven quartet, 19 atoms instead of 10-15, and two driven central bonds that **share** an atom (the nitrogen) -- a coupling topology neither butanol nor CH3CH2SSCH2OH has | heteroatom-rich: 2 of 4 heavy atoms are oxygen, **every** rotatable torsion is driven, and the surface is dominated by an intramolecular O-H...O hydrogen bond, i.e. by the non-bonded physics an additive torsion series cannot represent and must absorb. Small enough that a second `d = 3` grid is affordable at all -- the project's entire d=3 evidence rests on one molecule whose grid is "improved but NOT clean" |

Neither is butane, 1-butanol, CH3CH2SSCH2OH, N-methylformamide, H-S-S-H or
vinyl acetate, neither appears in `benchmarks/`, `reports/` or `tests/` before
this item, and neither has a driven torsion inside a ring. Both are achiral
with no stereocentre (asserted by a test), so `E(-phi) = E(phi)` must hold
node-for-node and the project's cheapest guard applies to both.

## Every manual fix the pipeline needed

Ordered by how early it stops a user. 1-5 are *blocking*: without them no
point is computed. The rest are things that had to be guessed, worked around,
or that silently did the wrong thing.

### Blocking

| # | what happened | why | fixed |
|---|---|---|---|
| 1 | `fit` stops with "the following are not usable yet: conformers / reference / mm", listing names it looked for | `cli.STAGE_MODULES` discovers each stage by name and **none of the three modules defined any of the names `docs/api/cli.md` promises**. The modules ship `make_generator`, `ReferenceOptimizer`, `RestrainedMinimizer`; the CLI looks for `make_geometry_source`, `make_reference_engine`, `make_mm_engine`. `parametrizani2 info` reports the same thing, so the gap was visible and unreported | yes: the three factories added, assembled from the shipped classes exactly as `generate.MultiStartFactory` does |
| 2 | the `e_ref` start selector has no scorer | the CLI builds the conformer stage and the reference stage independently and never introduces them, but `conformers.make_generator(selection="e_ref")` needs a `scorer` callable from the reference side. The documented context offers no way to pass one | yes: `reference.shared_reference_optimizer`, a per-process cache keyed on the full configuration, so both factories receive the **same** object and the winning start's optimization is served from its memo. Without this a point costs `n_starts + 1` reference optimizations instead of `n_starts` |
| 3 | `--workers 2` dies instantly: `AttributeError: Can't get local object '_build_computer_factory.<locals>._Factory'` | the factory shipped to each worker was a class defined **inside** a function, so it cannot be pickled. `--workers 1`, the default, never pickles it, so the bug was invisible at the default and fatal for every parallel run -- including the `n_workers=4` in `docs/quickstart.md` section 7 | yes: moved to module level as `cli._StageFactory` |
| 4 | `python -m parametrizani2 info` -> `No module named parametrizani2.__main__`; `parametrizani2 info` -> command not found | `pyproject.toml` declares the console script, but the canonical env (`ENV.md`) has the package **not installed**, and there is no `__main__.py`, so every command in the documentation appears not to exist. "Install nothing into any env" makes `pip install -e .` unavailable | yes: `parametrizani2/__main__.py` |
| 5 | three CLI spellings have no counterpart in the module they configure | `--mm-mode relax` against `MMSettings.mm_mode="relaxed"` (a straight pass-through raises); `--zero-scope central_bond|exact` against `MMSettings.zeroing="atom_types"|"atom_indices"` -- **different concepts**, and `exact` has no implementation; `--position-constraints`, documented as "v1's position constraints on non-driven atoms", does not exist in `mm.py` at all (the real knob is `ConformerSettings.position_constraints`, on the MMFF pre-minimization) | translated (`relax`) or **refused loudly** (`exact`, `--position-constraints`), never silently ignored |

### Not blocking, but had to be guessed or worked around

| # | what | consequence |
|---|---|---|
| 6 | **there is no documented way to compute a full grid for a new molecule.** `ground-truth --generate` accepts only the three names hard-coded in `generate.GRIDS`; `fit` is an active loop that stops on convergence or a point cap | the full grid had to be coaxed out of `fit` by exploiting two unrelated flags: `--mode grid-random` draws without replacement, so `--max-points` above `12^d` **and** `--n-min 100000` (no in-loop refit ever happens, therefore the convergence rule can never fire) exhausts the grid. Nothing documents this, and `--n-min 100000` is a lie about the user's intent |
| 7 | the conformer **base seed is not exposed**. `--seed` is the *sampling* seed; `ConformerSettings.base_seed` (1000) is unreachable from the CLI | a grid cannot be rebuilt with independent conformer seeds through the documented interface, which is exactly what `benchmarks/ground_truth/hysteresis.py` needs to measure a grid's own branch bias. Not fixed |
| 8 | the **reference optimizer is not selectable**. `reference.DEFAULT_OPTIMIZER = "BFGS"`, the shipped grids were built with LBFGS (via a benchmark script), and the CLI has no `--optimizer` | the new grids are BFGS and the old ones LBFGS. Both are the documented default of their own code path; recorded in the grid metadata. Not fixed |
| 9 | **no default-GAFF2 baseline.** `driver.PointComputer` computes `E_MM` with the driven torsions zeroed and never the same minimization with GAFF2 intact, so "the number a sparse fit has to beat" does not exist in a `fit` run | recomputed afterwards through the public API (`RestrainedMinimizer(zero_driven=False)`), starting from the stored `geom_mm` because **the driver does not store the generator's starting geometry**. Protocol difference from the shipped grids, where both minimizations start from the same geometry; recorded as `mm.gaff2_started_from` in the grid |
| 10 | the `fit` store and the ground-truth NPZ are **different schemas** and nothing converts between them: `meta["atom_types"]` is `{quartet_key: types}` in one and a per-atom list in the other; the store's instance list is the whole inventory; and the driver writes the reference instance angles under `meta["ref_angles_instances"]` while `generate.export_grid` reads `meta["ref_instance_angles"]` | ~200 lines of translation in `benchmarks/unseen/export_grid.py`. The last one is a silent `NaN` column, not an error |
| 11 | a grid built by the shipped `mm.py` **cannot be loaded by the validation harness's reference path**. `gtfit.consistent_full_grid_fit` requires `load_ground_truth(..., zeroing="type")`, which requires a `*_emm_typelevel.npz` sidecar -- but the shipped `mm.py` zeroes at the atom-type level *already*, so the grid's own `e_mm` **is** the type-level surface | an identity sidecar is written, and a test asserts it is an identity so nobody reads a difference into it |
| 12 | `benchmarks/validation/systems.py:get_system` and `tests/test_ground_truth_quality.py` are both keyed to `generate.GRIDS`, and two of those tests require every grid in `benchmarks/ground_truth/` to have a superseded **single-start** twin | the new grids live in `benchmarks/ground_truth/unseen/`, which `loader.available()` does not scan, and `tests/test_unseen_grids.py` applies the same guards explicitly. A grid dropped next to the shipped three would have failed a test for a reason unrelated to its quality |
| 13 | **the CLI's ring refusal cannot fire.** `cli._check_ring_refusal` tests `DihedralSpec.in_ring`, which `fit` never sets and `resolve_dihedral_specs` never derives -- it is passed through from the input and defaults to `False` | verified: two endocyclic torsions on cyclohexane pass `_check_ring_refusal` untouched. The refusal *does* happen, from `conformers.check_ring_policy` (`RingPolicyError`) -- but only when the generator is constructed, i.e. **after** antechamber, parmchk2 and tleap have run. Not fixed; the real guard works, the documented one is dead code |
| 14 | the row order of a store is the **draw** order, and `tests/test_ground_truth_quality.py` asserts C order for a grid | the export sorts into C order. Harmless in itself -- but see finding 15, which it uncovered |
| 15 | **the fitted model depends on the row order of the training matrix, not just on the set of points.** `fitting._fold_indices` permutes row *positions* with a fixed `random_state`, so which point lands in which CV fold depends on the order | the identical 144 acetanilide points gave full-grid fits of **0.8368** (draw order) and **0.7806** (C order), selecting 27 and 33 columns. Quantified across all five molecules in item 8, where it qualified two *published* floors (butane's 0.0092 is 0.0146 +- 0.0058 over 10 row permutations, butanol's 0.2158 is 0.2247 +- 0.0054). **FIXED for the floors on 2026-12-06** (audit finding 1): the published floor is now the basis minimum, which has no model selection to perturb and is invariant to 1e-12 over row orders -- butane 0.0039, butanol 0.2024, acetanilide 0.6591 (the first two were 0.0042 and 0.2085 until the A-P1 sidecar fix of 2026-12-08). Still **not fixed for the shipped fitter**, which selects terms greedily on positional folds; keying the folds on point identity is a separate item |

Suite effect of the fixes: **743 passed / 1 skipped -> 759 / 2** at the
blocking-fix commit, then 770 / 2 with the grid guards, and **829 / 2** after
merging item 1's work. The single flip is
`test_build_computer_factory_refuses_without_the_stages`, which skips *itself*
when "the chemistry stages are available in this checkout" -- its own words.
No test was weakened, and the path it covered is now covered live by
`tests/test_cli_stages.py` (17 new tests).

Two test *literals* changed, both forced by the item 8 default change and
neither weakening its test: `tests/test_cli.py` asserted the CLI's default
sampling mode is `"grid-random"` and now asserts `"sobol"` (the equality to
the dataclass default, which is the point of the test, is untouched), and
`tests/test_driver_heldout.py::test_the_reserve_is_a_fair_sample_of_the_torus`
built its sampler without naming a mode -- so it silently tested whatever the
default was -- and now names `grid-random` explicitly, with a new companion
test measuring that a *systematic* reserve is **not** fair under `sobol`.

## What the runs produced

| | acetanilide | glycol |
|---|---|---|
| nodes | 144 / 144 usable | **1,728 / 1,728 usable** |
| failed points | **0** | **0** |
| wall time | 452 s at 4 workers | 1,285 s at 4 workers |
| strategy recorded | `multi-start/rdkit-sequential`, `n_starts = 4` | same |
| non-driven rotamers | none (the methyl is a symmetric terminal rotor, correctly excluded) | none: every rotatable torsion is driven |
| parameter sets (driven) | `c3-c-ns-ca`, `c-ns-ca-ca` | `c3-c3-oh-ho`, `oh-c3-c3-oh` -- **two sets for three driven torsions**: H-O-C-C and C-C-O-H are the same atom-type quartet and are tied into one parameter set (DESIGN 3.5), which no development molecule exercises |
| torsion instances: inventory / on a driven central **type** bond | 38 / **8** | 15 / **15** -- every bond in the molecule is a driven central type bond, so `E_MM` has the molecule's *entire* torsion energy removed |

1,872 reference nodes, 7,488 constrained ANI-2x optimizations (4 starts per
node), **zero failures and zero non-convergences**. The shipped pipeline is
robust on molecules it has never seen; what is not robust is the conformer
policy's *branch* selection, below.

## Grid quality: the mirror-symmetry guard, and the bad news

`E(-phi) = E(phi)` must hold exactly for an achiral molecule, needs no
reference recomputation, and is the guard that caught the defect of item 5.

| grid | mirror violation, RMS | max | as % of the surface's own range | verdict |
|---|---|---|---|---|
| butane d=1 (shipped) | < 1e-7 | | | clean |
| butanol d=2 (shipped, rebuilt) | 0.0075 | | | clean |
| ccssco d=3 (shipped, rebuilt) | 0.1248 | 4.055 | | improved 10x, **not clean** |
| **acetanilide d=2, 30 deg** | **0.4805** | **3.121** | 2.70% of 17.78 | **fails the shipped 0.178 limit** |
| **glycol d=3, 30 deg** | **0.0001** | 0.002 | 0.00% of 16.25 | **clean -- the cleanest grid in the project** |

**The determinant is the molecule, not `d`, and not the rotamer count.** The
d=3 grid is clean to 1e-4 kcal/mol -- better than the rebuilt butanol d=2 grid
(0.0075) and three orders of magnitude better than the d=3 ccssco grid
(0.1248) -- with 0 discordant pairs out of 860 and a branch gap whose maximum
over 1,728 nodes is 0.002 kcal/mol. The d=2 grid fails. **Both molecules have
*zero* non-driven rotamers** by `conformers.nondriven_rotamer_torsions`, so:

* `d` does not predict the risk (d=3 clean, d=2 not);
* the **non-driven rotamer count does not predict it either**, and that is the
  input to DESIGN 4.1's scaling rule `recommended_n_starts(n_rotamers)` --
  which would therefore prescribe the *minimum* number of starts for exactly
  the molecule that needed more.

What acetanilide has and glycol has not: a 15-20 kcal/mol conjugated amide
barrier, a pyramidalizable amide nitrogen, and an aromatic ring whose
orientation is a discrete degree of freedom. None of those is a *rotamer*, and
all of them make the relaxed surface multi-valued. The hidden coordinates that
decide a branch are not only torsions.

**The violation is not diffuse noise: it is 2 nodes of 144.** Two discordant
mirror pairs out of 70 above a 0.05 kcal/mol tolerance, worst excess 3.121
kcal/mol, and the surface is otherwise symmetric to better than 0.05. Since a
relaxed scan can only ever *over*estimate the minimum, the higher member of a
discordant pair is the defective one, which identifies the bad nodes exactly.

This is the same failure mode as item 5's, at 1/4 the magnitude and from a
different cause: not a frozen hidden coordinate (there is none here) but
`n_starts = 4` finding the lower branch at one node of a mirror pair and not at
the other. The generator's own `branch_gap` shows it: median 1.9e-08, p95
0.000, **max 3.121** -- the same 3.121 -- and 1.4% (2 nodes) above 0.05.
`reports/conformer_benchmark.md` validates `n_starts = 4` at d=2 **on
10-atom butanol with one hydroxyl rotamer**; this is the first 19-atom
drug-like fragment it has been asked to handle, and it is not enough.

**Nothing in the shipped interface acts on `branch_gap`**, and there is no way
to recompute a named node with more starts: the store is append-only, `--resume`
skips any target it already holds, and the CLI cannot be given an explicit
target list.

### Does it invalidate the grid?

No, for one measured reason: **the floor is basis-limited, not
reference-limited.** Dropping the 2 defective nodes moves the consistent
`shared` floor from **0.6591 to 0.6539** kcal/mol (and the alias-free one from
0.8671 to 0.8354) -- i.e. by **0.8%**, against a floor of 0.66. The residual is
dominated by what an additive basis cannot represent, not by the two bad nodes.

> **Re-measured at the corrected floor definition (2026-12-06).** This read
> *"from 0.7806 to 0.8235 ... by less than 0.06"* at the superseded greedy
> definition, where dropping the nodes made the floor *worse* by 5%. At the
> basis minimum it makes it very slightly *better*, by 0.8%, so the conclusion
> is unchanged and sharper: the number barely moves either way. Compare the
> 24 deg grid, where dropping 5 of 225 nodes moves the floor by **-36%** and
> the floor really is reference-limited.
> `benchmarks/validation/floor_dependents.py` has both.

So:

* **item 8's paired comparisons are usable**: a reference defect shared by
  every arm inflates all RMSEs and largely cancels in a difference measured on
  the same grid;
* **no absolute claim about acetanilide below ~0.5 kcal/mol is resolved**,
  exactly as the ccssco grid's 0.1248 bounds d=3 claims.

## The 30 deg step aliases n = 6, and it bites the fit

DESIGN 3.9: a step `h` aliases `n` when `n*h` is a multiple of 180 deg. At
30 deg, `6 * 30 = 180`, so `sin(6 phi) = 0` at **every** node and the `n = 6`
phase is unidentifiable however many points are added. The coarsest alias-free
step for the `gaff` basis is 24 deg. The CLI says so, loudly and by default:

```
grid step 30 deg ALIASES the basis (1, 2, 3, 4, 6): sin(6*phi) is 0 at every
node (phase of n=6 is lost). That costs 1 column(s) per parameter set and no
number of extra points can recover them.
```

**What I did about it, and what it cost.** Three things.

1. The grids were built at 30 deg as the item specifies, and each grid stores
   the CLI's own alias report in its metadata, so no reader can miss it.
2. Every fit is run twice: with the shipped `gaff` basis `{1,2,3,4,6}` and with
   the **alias-free subset `{1,2,3,4}`** (verified clean at 30 deg by
   `sampling.alias_report`, and `coarsest_alias_free_step({1,2,3,4}) = 30`).
   Item 8's conclusions are required to hold in both.
3. The cost was measured in the *fitted model*, which is where DESIGN 3.9's
   rank argument does not reach.

The rank argument does not reach it because the design matrix is built on the
**achieved** angles (`angle_source="mm"`), which miss their node by a fraction
of a degree. So `sin(6 phi)` is tiny instead of exactly zero: the matrix is
formally full rank (61/61 columns with the full basis forced) and merely
ill-conditioned (cond 1.9e4), and the solver keeps a nearly null column instead
of reporting a rank loss the user would see.

In the exported AMBER form the consequence is exact. With `PK (1 + cos(6 phi -
PHASE))` at `phi = k * 30`:

* `cos(6 phi - PHASE) = cos(180 k - PHASE) = (-1)^k cos(PHASE)` -- every grid
  node sees only `cos(PHASE)`;
* at the mid-points `phi = 15 + k * 30` it sees only `sin(PHASE)`.

So `PK |sin(PHASE)|` is an excursion of the shipped force field that this grid
can neither fit nor score. Measured on acetanilide's consistent `shared` fit:

| parameter set | PK | PHASE | on-node `PK cos(PHASE)` | **unconstrained `PK sin(PHASE)`** |
|---|---|---|---|---|
| `c3-c-ns-ca` | 16.531 | 182.49 | 16.515 | **0.718** |
| `c3-c-ns-hn` | 10.466 | 356.46 | 10.446 | **0.647** |
| `ca-ns-c-o` | 16.047 | 1.63 | 16.041 | **0.458** |
| `hn-ns-c-o` | 8.912 | 175.95 | 8.890 | **0.630** |
| `ca-ca-ns-hn` | 0.156 | 179.30 | 0.156 | 0.002 |
| | | | | **total 2.454** |

The least-squares solution does push every phase to within 5 deg of the
identifiable axis -- the minimum-norm direction -- but the `shared`-mode `n = 6`
amplitudes are large (nearly cancelling sums over 8 instances, the pathology
`CHANGES_PRE_AUDIT.md` section 0 describes), so 5 deg of residual phase still
leaves **0.46-0.72 kcal/mol per parameter set and 2.45 kcal/mol in total**
free to be wrong. That is **3.7 times the floor** it was fitted against
(2.454 against 0.6591; it was quoted as "three times" against the superseded
0.7806).

Meanwhile the `gaff` basis *looks* better than the alias-free one on this grid
(0.7806 against 1.1436) -- and it partly is, because the `n = 6` **cosine** is
identifiable at 30 deg and is real physics for these torsions. But the score is
blind to precisely the component that is unconstrained, so the comparison
flatters it.

**Recommendation, not acted on:** the right step for the shipped basis is 24
deg (15^d nodes: 225 at d=2, 3,375 at d=3 -- about 12 and 63 minutes at 4
workers for these two molecules). It was not rebuilt, because the item
specifies 30 deg and the alias-free control answers the question the rebuild
would answer.

## Floors and baselines, glycol (d = 3)

| configuration | basis | RMSE | columns | cond |
|---|---|---|---|---|
| default GAFF2 (the bar) | - | **1.1635** | - | - |
| `nominal` full-grid fit, greedy | gaff | 0.6966 | 15 | 1.02 |
| `nominal` full-grid fit, greedy | {1,2,3,4} | 0.6981 | 13 | 1.01 |
| **`nominal` FLOOR** (`--term-search none`) | gaff | **0.6955** | 21 | 1.35 |
| consistent `shared` full-grid fit, greedy | gaff | 0.6545 | 23 | 6.5e4 |
| consistent `shared` full-grid fit, greedy | {1,2,3,4} | 0.6559 | 21 | 6.5e4 |
| **consistent `shared` FLOOR** (`--term-search none`) | gaff | **0.5991** | 51 | 1.2e5 |
| consistent `shared`, full basis | {1,2,3,4} | 0.6271 | 41 | 1.0e5 |

> **The published floors are the two rows marked FLOOR** (corrected
> 2026-12-06): 0.5991 `shared` and 0.6955 `nominal`, not the greedy rows above
> them. DESIGN 3.2a has the definition; the greedy rows are kept because every
> number published before that date is one of them.

Three things to note.

1. **The aliasing confound is negligible here**: 0.6545 against 0.6559, and the
   one `n = 6` term the search keeps has PK 0.031, leaving 0.0012 kcal/mol
   unconstrained. So glycol is a *clean* d=3 test bed for item 8 in a way
   acetanilide is not, and the two unseen molecules bracket the question.
2. **`nominal` and `shared` nearly coincide** (0.6955 against 0.5991 at the
   floor; 0.6966 against 0.6545 at the greedy search), unlike butanol (0.3550
   against 0.2024 at the floor). That is what the additive model predicts
   for a molecule where the driven torsions' own type quartets already cover
   most instances -- and it means the DESIGN 5.2 gap between the model the
   loop converges on and the model that ships is **molecule-dependent**, not a
   fixed property of the method.
3. The `shared` fit is **badly conditioned** (6.5e4, and 1.2e5 with the basis
   forced), far above `cond_warn = 1e8`'s... no: below it, so **nothing warns**,
   although 15 instances over 5 parameter sets on a 4-heavy-atom molecule is
   exactly the nearly-cancelling-coefficients regime that
   `CHANGES_PRE_AUDIT.md` section 0 identifies as dangerous. The fit is
   reported as healthy.

The method's improvement over default GAFF2 is **0.564 kcal/mol** at d=3 on
this molecule, against 1.178 on ccssco (published as 0.509 and 1.176 against
the superseded greedy floors). Two d=3 data points now exist and they differ by
more than a factor of two.

## Floors and baselines, acetanilide

All from `gtfit`, scored against ANI-2x on all 144 nodes, mean-centred.

| configuration | basis | RMSE | columns | cond |
|---|---|---|---|---|
| default GAFF2 (the bar) | - | **1.9104** | - | - |
| `nominal` full-grid fit, greedy | gaff | 1.6264 | 13 | 2.05 |
| `nominal` full-grid fit, greedy | {1,2,3,4} | 1.6816 | 11 | 1.03 |
| **`nominal` FLOOR** (`--term-search none`) | gaff | **1.6125** | 21 | 2.37 |
| consistent `shared` full-grid fit, greedy | gaff | 0.7806 | 33 | 456 |
| consistent `shared` full-grid fit, greedy | {1,2,3,4} | 1.1436 | 17 | 332 |
| **consistent `shared` FLOOR** (`--term-search none`) | gaff | **0.6591** | 61 | 1.9e4 |
| consistent `shared`, full basis | {1,2,3,4} | 0.8671 | 49 | 1.3e4 |

!!! warning "CORRECTED 2026-12-06 — the acetanilide floor is 0.6591, and it is not a distribution"
    This box used to read *"Quote the acetanilide floor as a distribution, not
    as 0.7806"*, and gave 0.8805 +- 0.1050 over 10 row permutations with the
    selected model ranging 21-35 columns. That was an accurate description of
    the quantity being published and the right warning to give about it. The
    quantity has since been replaced: the floor is the **basis minimum**
    (`term_search="none"`), which has no model selection for the positional CV
    folds to perturb, so it is **0.6591 and does not move with the row
    order** — 8.5e-14 kcal/mol over 10 permutations, against the 0.3044 spread
    of the number it replaced. See DESIGN 3.2a and
    `benchmarks/validation/floor_definition.py`.

    Two things carry over. The `shared`-beats-`nominal` and
    `shared`-beats-GAFF2 conclusions survive, and by more than before (0.6591
    against 1.6125 and 1.9104). And **the fit's coefficients are still
    unstable** — `cond` rises from 456 to 1.9e4 when the full basis is forced,
    40x, because a 30 deg grid cannot identify the `n = 6` phase at all. A
    floor is a residual, not a parameter set: the residual is bit-identical
    across every `rcond` from 1e-14 to 1e-6, and the coefficients must never be
    exported.

Two things worth stating about the `nominal` numbers. First, `nominal` barely
beats default GAFF2 here (1.61 against 1.91): on a molecule whose two driven
central bonds carry 8 torsion instances between them, fitting only the two
driven quartets leaves most of the energy unrepresentable -- which is DESIGN
3.4's argument, on a new molecule. Second, the `shared` improvement over
default GAFF2 is **1.251 kcal/mol** (published as 1.13 against the superseded
greedy floor), a fourth independent data point for the method's central claim,
on a molecule nobody tuned anything against.

## Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>

# 1. look before you leap (no chemistry; prints the alias report)
$PY -m parametrizani2 fit --smiles "CC(=O)Nc1ccccc1" \
    --dihedrals "0,1,3,4;1,3,4,5" --labels "C-C-N-C,C-N-C-C" \
    --grid-step 30 --out work/item7/acetanilide --dry-run

# 2. the full 144-node grid: the shipped CLI, 4 workers, ~8 min.
#    --n-min above --max-points is what stops the convergence rule firing,
#    and grid-random without replacement is what exhausts the grid.
OMP_NUM_THREADS=1 $PY -m parametrizani2 fit --smiles "CC(=O)Nc1ccccc1" \
    --dihedrals "0,1,3,4;1,3,4,5" --labels "C-C-N-C,C-N-C-C" \
    --grid-step 30 --mode grid-random --seed 20261124 --n-starts 4 \
    --max-points 200 --n-min 100000 --batch-size 8 --workers 4 \
    --out work/item7/acetanilide --overwrite --no-plots

# 3. the d=3 grid: 1,728 nodes, ~30 min at 4 workers
OMP_NUM_THREADS=1 $PY -m parametrizani2 fit --smiles "OCCO" \
    --dihedrals "4,0,1,2;0,1,2,3;1,2,3,9" --labels "H-O-C-C,O-C-C-O,C-C-O-H" \
    --grid-step 30 --mode grid-random --seed 20261124 --n-starts 4 \
    --max-points 1800 --n-min 100000 --batch-size 8 --workers 4 \
    --out work/item7/glycol --overwrite --no-plots

# 4. GAFF2 baseline + schema translation + the identity sidecar (OpenMM only)
$PY benchmarks/unseen/export_grid.py --molecule all --workers 4

# 5. every guard and every floor
$PY benchmarks/unseen/check_grid.py --molecule all

# 6. the guards as permanent tests
$PY -m pytest -q tests/test_unseen_grids.py tests/test_cli_stages.py
```

Env: the dedicated `parametrizani2` clone of `ENV.md`. **Nothing was installed
into any env.** CPU only, `OMP_NUM_THREADS=1`, at most 4 worker processes,
every seed fixed (sampling 20261124, conformer base seed 1000, fit
`random_state` 0).

Raw data: `reports/data/unseen_grids.json` (export record, file sizes),
`reports/data/unseen_grid_checks.json` (every number in this fragment).
Grids: `benchmarks/ground_truth/unseen/*.npz` (committed; 39 KB + 65 KB
compressed for acetanilide), topologies in
`benchmarks/ground_truth/topology/acetanilide.*`.

## Old -> new, in the form the fragment README asks for

Nothing previously published changes value: these are two new molecules. What
they add or qualify:

| report | quantity | old | new | reason |
|---|---|---|---|---|
| DESIGN 4.1 | "`n_starts = 4` suffices at d=2 (0.001 kcal/mol from the best branch)" | stated for d=2 without qualification | **holds on 10-15 atom molecules; fails on 19-atom acetanilide** (mirror 0.4805, 2 nodes on the wrong branch) | first drug-like fragment tested |
| DESIGN 4.1 | `recommended_n_starts(n_rotamers)` as the scaling rule | the non-driven rotamer count scales the starts | **the count does not predict branch risk**: both unseen molecules have 0 rotamers, one grid is clean to 1e-4 and the other fails | measured |
| DESIGN 5.2 | the `nominal` / `shared` gap | 0.3951 vs 0.3254 on butanol, presented as a property of the method | **molecule-dependent**: 1.63 vs 0.78 on acetanilide (2.1x), 0.70 vs 0.65 on glycol (1.07x) | two new molecules |
| DESIGN 3.9 | the alias as a rank loss | "costs 1 column per parameter set" | **no rank loss at all** in a real fit (achieved angles, not nodes), but 2.45 kcal/mol of unconstrained amplitude in the exported frcmod | measured on acetanilide |
| `validation.md` | method improvement over default GAFF2 | 0.04 (d=1), 0.54 (d=2), 1.18 (d=3) | **+1.13 (acetanilide d=2), +0.51 (glycol d=3)** | two new, independent data points |
| DESIGN 11.3 / `cli.py` | "two fitted torsions in one ring are refused" | a CLI refusal | the CLI's refusal is **dead code**; the real one is `RingPolicyError`, after antechamber | verified |

## What got worse, or did not survive

1. **The mirror-symmetry guard fails on the acetanilide grid** (0.4805 against
   a 0.178 limit). `n_starts = 4` is not enough for a 19-atom drug-like
   fragment at a 30 deg step. The grid is kept, with the defect measured, the
   2 bad nodes identified, and the floor shown to be insensitive to them.
   The d=3 glycol grid, by contrast, is the cleanest in the project (0.0001).
2. **The shipped `gaff` basis carries 2.45 kcal/mol of unconstrained amplitude
   on a 30 deg grid**, and the grid cannot detect it. DESIGN 3.9's rank
   argument does not catch this because the fit uses achieved angles, not
   nodes.
3. **`n_starts = 4` is now measured as insufficient at d=2** for a molecule of
   this size, which narrows a DESIGN 4.1 decision that was previously stated
   for d=2 without qualification.
4. **A published floor is reproducible only with its row order** (finding 15).
   This affects every floor in `reports/`, not only the new ones.
5. The CLI's ring refusal is **dead code** (finding 13) -- the project's
   headline refusal is enforced somewhere else and later than documented.
6. **A badly conditioned `shared` fit does not warn.** Glycol's shipped fit
   has condition number 6.5e4 (1.2e5 with the basis forced) on a 4-heavy-atom
   molecule with 15 instances over 5 parameter sets, and `cond_warn = 1e8`
   lets it through silently. The nearly-cancelling-coefficient regime that
   `CHANGES_PRE_AUDIT.md` section 0 blames for inflated magnitudes is
   therefore reachable without any warning. Not changed -- lowering
   `cond_warn` is a decision for the owner, and it would fire on the shipped
   butanol grid too (3.3e4).
