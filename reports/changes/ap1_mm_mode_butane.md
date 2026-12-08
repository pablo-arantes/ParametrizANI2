# A-P1 — `mm_mode`, measured on butane: which error is bigger?

> ### Superseded denominators — read this first (added 2026-12-08)
>
> **§5's recommendation was accepted and carried out**, in
> `reports/changes/ap1_sidecar.md`: the type-level `E_MM` sidecar is now a
> single point at `geom_mm`. Three consequences for this fragment:
>
> 1. **Every "x the floor" ratio below is against the superseded floor
>    0.0041950**, which is now **0.0038684826653928557**. The ratios are
>    therefore ~8% low; the quantities themselves are unaffected.
> 2. **Quantity (i) — the sidecar re-minimisation, 0.0502 sd — no longer
>    exists.** It was the defect, and it is fixed. §5's predictions were
>    confirmed exactly: floor 0.003868, production fit 0.015394, conditioning
>    4.339e6 unchanged, the auto-ridge no longer firing, `E_MM` exactly
>    reproducible.
> 3. **This fragment cannot be regenerated** — rerunning the harness would
>    measure (i) as zero and compare a surface with itself. It is frozen as the
>    measurement that justified the fix, and
>    `tests/test_mm_mode_default_is_unchanged.py` pins both the pre-fix floor
>    quoted here and the post-fix floor now published.
>
> **§6's integrability rider is also overtaken**: butane's exported
> near-degeneracy was largely an artefact of the old sidecar. On the corrected
> surface butane's unregularised `shared` fit has `cond` **1.165e3** (was
> 9.169e5) and max|PK| **17.51** (was 1103.66), so the 9.4x → 0.3x cancellation
> contrast no longer has the same meaning.
>
> **The recommendation stands unchanged**: `mm_mode` is still `"relaxed"`. It
> never rested on a floor — it rests on the strain being larger than the
> inconsistency, and neither quantity moved.

> **This fragment measures. It decides nothing and it changes no default.**
> `MMSettings.mm_mode` is still `"relaxed"` (DESIGN 11.1, the owner's decision
> of 2026-11-23). `tests/test_mm_mode_default_is_unchanged.py` pins that, pins
> the CLI translation, and pins the findings below so a later regeneration
> cannot flip them silently. No committed grid, sidecar or published
> `reports/data/` file was regenerated; the only new files are
> `benchmarks/validation/mm_mode_butane.py`,
> `reports/data/mm_mode_butane.json`, the test, and this fragment.
>
> **Butane only** (`d = 1`, 36 nodes, the cheapest grid). The other six grids
> were not touched and nothing here is a `d = 2` or `d = 3` claim.

## 0. The answer, in three numbers and one sentence

| | kcal/mol | x the current floor (0.0041950) |
|---|---|---|
| **target error removed** by `single_point_at_reference` — the sidecar re-minimisation, sd | **0.0502** | **11.97x** |
| **MM strain added** by `single_point_at_reference` — median above the MM minimum | **0.3264** | **77.8x** |
| …the same strain, mean-centred (the part no fitted `c0` can absorb) | **0.0933** | **22.2x** |
| **effect on the floor** — consistent `shared` basis minimum | 0.004195 → **0.009941** | **2.37x looser** |
| effect on the production (greedy + auto-ridge) fit | 0.016990 → **0.032154** | 1.89x worse |

**The strain costs more than the inconsistency. On butane the data argues for
keeping `mm_mode = "relaxed"`.** The error `single_point_at_reference` removes
is 0.050 sd; the error it introduces is 0.33 median / 0.093 centred RMS, and it
makes the measured floor 2.4x looser and the shipped fit 1.9x worse.

Two things that cut the other way are in §5 and §6 and are **not** rhetorical
concessions: the auditor's 0.049 is not a defect of `mm_mode` at all, and
`single_point_at_reference` produces a *dramatically* healthier exported force
field. Both are measured, both matter to the decision, and neither changes the
answer to the question as asked.

## 1. Three geometry inconsistencies, and only one of them is `mm_mode`

They get conflated, including in the assignment that commissioned this work.
Keeping them apart is most of the result.

| | definition | controlled by `mm_mode`? | butane sd | centred RMS | x floor (sd) |
|---|---|---|---|---|---|
| **(i)** | type-level sidecar `e_mm` − type-level single point at `geom_mm` (the geometry the design matrix uses) | **no** | **0.0502** | 0.0495 | 11.97 |
| **(ii)** | type-level single point at `geom_ref` − same at `geom_mm` | **yes** | 0.0946 | **0.0933** | 22.55 |
| (ii′) | same on the index-level system (what the `nominal` floor publishes) | yes | 0.0847 | 0.0835 | 20.18 |
| (ii″) | single point at `geom_ref` − the sidecar `e_mm` actually published, i.e. (i)+(ii) at once | yes | 0.1245 | 0.1228 | 29.68 |
| (iii) | index-level − type-level zeroing, both at `geom_mm` (already published) | no | 0.0298 | 0.0294 | 7.10 |

**(i) is the auditor's number and it is reproduced.** `audit/findings_A.md`
§4.3 reports butane sd **0.0494**, max deviation **0.111**. Measured here
independently: sd **0.05021**, max absolute centred deviation **0.11138**. That
is +1.6% on the sd and +0.3% on the max deviation — the auditor's finding
stands. The 5.4x they quoted was against the *superseded* floor 0.0091526
(0.0494/0.0091526 = 5.40, exact); against the corrected basis-minimum floor
0.0041950 the same quantity is **11.97x**, re-measured, not rescaled.

**But (i) is a defect of the benchmark's `E_MM` sidecar, not of the shipped
`mm_mode="relaxed"` code path, and changing `mm_mode` does not address it.**
`type_level_emm.py` produces the type-level `E_MM` by *re-minimising* from
`geom_mm` under type-level zeroing and does not ship the geometry it reaches
(its own module docstring says so and calls it second-order); the design matrix
then measures its angles on `geom_mm`. `parametrizani2.mm` in `relaxed` mode
does not do that: it minimises, and then measures `res.angles` and
`res.angles_instances` **on the geometry it minimised to**. The production
`relaxed` path is geometry-self-consistent by construction. §5 has what (i)
costs and what removes it.

So the quantity the `mm_mode` decision actually turns on is **(ii)**, and (ii)
uncentred *is* the strain. They are one array: centre it and it is the target
error the fit cannot absorb into `c0`; leave it uncentred and it is how far
above its own MM minimum `E_MM` would sit.

## 2. The strain `single_point_at_reference` introduces

`E_MM` evaluated at `geom_ref`, minus the restrained MM minimum at the same
node. Type-level zeroing (27 terms), all 36 nodes usable:

| | median | p95 | max | min | mean | centred RMS |
|---|---|---|---|---|---|---|
| type-level | **0.3264** | **0.5484** | 0.5606 | 0.2615 | 0.3607 | 0.0933 |
| index-level | 0.3252 | 0.5257 | 0.5261 | 0.2626 | 0.3607 | 0.0835 |
| x the floor | 77.8 | 130.7 | 133.6 | 62.3 | 86.0 | 22.2 |

**Nowhere below zero** (0/36 nodes) — the sign is right, so the grid's MM
minimisation did reach a genuine restrained minimum at every node, and this is
strain rather than a convergence artefact. The geometric cause, from the
committed geometries: driven-angle shift p95 0.40 deg / max 0.47 deg,
torsion-instance shift p95 2.83 deg / max 5.04 deg, RMS Cartesian displacement
0.028 A mean / 0.042 A max.

**87% of the strain is absorbable by the torsion series, and that is the whole
problem.** Projected on `{cos,sin}(n phi)` for `n = 1..6` in the driven angle,
the strain's 0.0933 centred RMS drops to a **0.0125** residual. So the series
can and does swallow most of it — by writing MM strain into the exported
torsion parameters, where it is not torsional physics. The 0.0125 residue is
the right order for the floor degradation actually observed (0.0042 → 0.0099).

## 3. What it does to the fit

All numbers below are the **basis minimum** (`gtfit.FLOOR_SETTINGS_OVERRIDES`:
`term_search="none"`, `ridge_auto=False`, `ridge=0.0`), scored against ANI-2x
with the *exported* parameter sets, on all 36 usable nodes, DESIGN 3.2a.
"production" is `FitSettings()` as shipped — greedy term search, automatic
ridge — i.e. the number a user would get.

### `shared`, the consistent configuration (27 type-level instances)

| `E_MM` | geometry | floor | cond | rank | production | production cond | ridge |
|---|---|---|---|---|---|---|---|
| sidecar, re-minimised — **as published** | `geom_mm` | **0.004195** | 4.339e6 | 31/31 | 0.016990 | 9.169e5 | 1e-7 |
| single point at `geom_mm` — relaxed, reproducible (§5) | `geom_mm` | **0.003868** | 4.339e6 | 31/31 | 0.015394 | 1.165e3 | 0 |
| single point at `geom_ref` — **`single_point_at_reference`** | `geom_ref` | **0.009941** | **5.749e5** | 31/31 | 0.032154 | **2.693e2** | 0 |

The published 0.004195 reproduces bit-for-bit through this harness
(`gtfit.consistent_full_grid_fit`, cond 4339051.979942906), which is what makes
the other two rows comparable.

### `nominal`, both `E_MM` surfaces

| `E_MM` | geometry | floor | cond | production |
|---|---|---|---|---|
| index-level, as published | `geom_mm` | **0.017067** | 1.015 | 0.017067 |
| index-level single point | `geom_mm` | 0.017067 | 1.015 | 0.017067 |
| index-level single point | `geom_ref` | **0.028430** | 1.000 | 0.029244 |
| type-level sidecar, as published | `geom_mm` | **0.026692** | 1.018 | 0.026692 |
| type-level single point | `geom_ref` | 0.028223 | 1.000 | 0.029153 |

**The floor gets looser, in every mode.** `shared` 2.37x (0.004195 →
0.009941), `nominal` index-level 1.67x (0.017067 → 0.028430). Against the
*relaxed-and-reproducible* floor of §5 the `shared` penalty is 2.57x.

**A fairness control, because part of the loosening is the geometry and not the
fit.** `geom_ref` is simply a worse place to evaluate GAFF2: the unmodified
GAFF2 single point scores 0.0816 centred RMSE against ANI-2x at `geom_mm` and
**0.1043** at `geom_ref`. Normalised by its own baseline the improvement
delivered is 19.4x (relaxed) against 10.5x (at the reference geometry), so
relaxed still wins, by 1.9x rather than 2.4x. Reported because it is the
honest denominator.

**And a caveat that cuts against making much of any of this.** Butane's floors
are 0.004–0.03 kcal/mol. The absolute gap between the two options is
**0.0057 kcal/mol** in the floor and 0.015 in the production fit — one to two
orders of magnitude below anything chemically meaningful, and below butane's
own 0.069 GAFF2 baseline. The ratios are large only because the denominator is
tiny. On butane this decision is nearly free in absolute terms; what butane
can establish is the **direction** and the **mechanism**, not the magnitude at
`d = 2` or `d = 3`.

## 4. The third term: the MM side's own hysteresis at `d = 1`

`mm.py`'s docstring flags an unresolved third error, larger than the reference
side's: at `d = 3`, warm start gave `E_ref` hysteresis 0.001 and `E_MM`
hysteresis **2.70 at p95**, 1.06 kcal/mol in `delta`. Measured on butane from
committed geometries only — the same type-level restrained minimisation at
every node from four starts (`geom_mm[i]` itself, `geom_ref[i]`, and
`geom_mm[i±1]`, which is the warm-start mechanism under suspicion), 4 x 36
OpenMM minimisations, 10.1 s:

| | median | p95 | max |
|---|---|---|---|
| spread over the four starts | **0.000315** | **0.001085** | 0.001851 |
| stored minus best branch | 0.000009 | 0.000478 | 0.000853 |
| sidecar `e_mm` minus a re-run from `geom_mm` | 0.0 | 0.0 | 0.0 |

**At `d = 1` the MM hysteresis does not dominate — it is negligible, 0.26x the
floor at p95, and the smallest of the three terms by three orders of
magnitude.** All 36 nodes converged from all four starts.

**This says nothing about `d = 3` and must not be quoted as if it did.** The
grid's own metadata records `n_nondriven_rotamers: 0` for butane: there is no
soft non-driven coordinate for the zeroed-torsion surface to lose hold of, so
butane cannot exhibit the mechanism that produced 2.70. The third row is also
worth keeping: re-running `type_level_emm.py`'s minimisation from `geom_mm`
reproduces the sidecar **exactly**, which confirms (i) is a real, deterministic
re-minimisation displacement and not solver noise.

No `d = 3` study was started.

## 5. The inconvenient part: the auditor's 0.049 is not `mm_mode`'s to fix

(i) is 0.0502 sd and **11.97x the floor it is used to measure**, which is the
auditor's P1 and it stands. But it is produced by the benchmark sidecar
re-minimising to a geometry it does not ship, and it has a cheaper fix than
changing how `E_MM` is defined: **single-point the type-level system at
`geom_mm` instead of re-minimising there.** On butane that gives

* floor **0.003868** — *tighter* than the published 0.004195, by 8%;
* the same conditioning (4.339e6), so nothing is traded;
* production fit 0.015394 against 0.016990, with the automatic ridge no longer
  firing (1e-7 → 0) and the condition number of the shipped fit falling from
  9.169e5 to **1.165e3**;
* `E_MM` exactly reproducible from committed files, which is the property the
  auditor actually asked for.

That is a benchmark change, not a production one, and it is **out of scope
here** — it would regenerate a committed sidecar that other published numbers
depend on. It is recorded because the decision the owner is being asked to make
("switch `mm_mode` to fix A-P1") would pay 0.33 kcal/mol of strain for a
problem that 0 kcal/mol of strain also fixes, and that should be on the table
before the trade is accepted.

## 6. The other inconvenient part: `single_point_at_reference` exports a far healthier force field

Energy accuracy is not the only axis, and on the other one the result reverses.
`shared` mode's near-collinear instance columns are this project's known
killer — the unregularised butanol fit reaches 0.2158 kcal/mol and destroys the
molecule within 20 fs. Exported-amplitude health of the **production** fit:

| `E_MM` | sum&#124;PK&#124;/IDIVF | max&#124;PK&#124; | correction range | cancellation | cond | ridge |
|---|---|---|---|---|---|---|
| sidecar at `geom_mm` — as published | 29.86 | 10.96 | 3.179 | **9.4x** | 9.169e5 | 1e-7 |
| single point at `geom_mm` | 26.29 | 17.51 | 3.157 | 8.3x | 1.165e3 | 0 |
| single point at `geom_ref` | **0.89** | **0.56** | 3.138 | **0.3x** | **2.693e2** | 0 |

A cancellation ratio of **0.3x** with max&#124;PK&#124; = 0.56 kcal/mol is a
clean, physically sized, plausibly integrable torsion correction; 9.4x with
max&#124;PK&#124; = 10.96 is not. The basis-minimum fits tell the same story
(1594x → 163x, max&#124;PK&#124; 1611 → 120). Mechanistically this is the same
fact as §2: because the strain is nearly a smooth function of the driven angle,
`delta` at the reference geometry is more torsion-shaped, so a small-amplitude
series fits it without cancellation.

**This does not change the answer to the question asked** — "which error is
bigger" is an accuracy question and the strain is bigger — but if the owner's
objective is a force field that runs rather than a floor that is low, these
rows are the ones to weigh, and they point the other way. Butane cannot settle
that: it has never failed an MD check, and the 20 fs failure is a `d = 2`
result.

## 7. The `d = 1` v1 regression — exact

butane is the `d = 1` molecule, so this is the one grid where the project's
strongest claim could be at risk. Re-run and diffed element by element against
`reports/data/v1_regression.json`:

| data set | best RMSE now | best RMSE frozen | change | max coeff change | max per-run RMSE change | ParametrizANI2 vs independent |
|---|---|---|---|---|---|---|
| `qm+mm` | 0.9410509142864782 | 0.9410509142864782 | **0.0** | **0.0** | **0.0** | **0.0** |
| `ani` | 0.5948789375318104 | 0.5948789375318104 | **0.0** | **0.0** | **0.0** | **0.0** |
| `ani2x_rotprof_1d` | 0.5955040582152167 | 0.5955040582152167 | **0.0** | **0.0** | **0.0** | **0.0** |
| `vinyl_acetate_workflow` | 0.44735434678337943 | 0.44735434678337943 | **0.0** | **0.0** | **0.0** | **0.0** |

Worst `|delta|` over every comparison: **5.555555526726152e-07**, identical to
the frozen record, against the 1e-6 requirement. **Exact, unchanged, passes.**

## 8. Published numbers: none moved

| report | quantity | old | new | reason |
|---|---|---|---|---|
| — | — | — | — | **nothing published was changed.** Every number in this fragment is new, lives in `reports/data/mm_mode_butane.json`, and is reported beside the published value it would compare against rather than replacing it. |

The published butane floor is still 0.0041950 (`reports/data/floor_definition.json`),
`mm_mode` is still `"relaxed"`, and the committed grids, sidecars and
`reports/data/` files are byte-identical.

## 9. Recommendation

**Keep `mm_mode = "relaxed"`, on this measurement:** the error it carries that
`single_point_at_reference` would remove is 0.050 kcal/mol sd (§1, quantity (i),
and that one is not `mm_mode`'s anyway), while the strain
`single_point_at_reference` would introduce is 0.326 median / 0.093 centred RMS
(§2), and the measured `shared` floor moves 0.004195 → 0.009941, 2.37x looser,
with the production fit 1.89x worse (§3). Relaxed also matches the physics the
grids are a model of: a relaxed scan compared against a relaxed scan, each side
at its own minimum, which is the comparison a conformational energy is.

**Two riders, both measured:**

1. A-P1 is still open and `mm_mode` is the wrong lever for it. The 0.0502 sd is
   the *benchmark sidecar's* re-minimisation, not the production MM path. §5
   measures the fix (single-point the sidecar at `geom_mm`): floor 0.003868,
   same conditioning, `E_MM` exactly reproducible — strictly better than
   today's published configuration on butane, at no strain cost. That belongs
   in a separate, benchmark-scoped change.
2. If integrability outranks the floor, §6 reverses the verdict (cancellation
   9.4x → 0.3x, max&#124;PK&#124; 10.96 → 0.56 kcal/mol). Butane cannot decide
   that, because butane's export has never failed an MD check.

## 10. What butane cannot tell us — measure before generalising

* **MM hysteresis.** butane has **zero** non-driven rotamers, so §4's
  0.0011 p95 is a structural near-zero, not evidence. The `d = 3` figure
  (p95 2.70, 1.06 in `delta`) comes from reference-degenerate geometries
  relaxing to different minima on the zeroed surface — a mechanism butane does
  not have. If that term is as large as the docstring says, it **dominates both
  terms measured here by a factor of 5-30** and reorders the whole question.
  Nothing in this fragment bears on it.
* **The strain's absorbability.** 87% of butane's strain is a smooth function
  of the one driven angle (§2), which is why the floor only loosened 2.4x
  instead of 22x. In 2 or 3 dimensions the non-driven relaxation can change
  branch between adjacent nodes, and a branch-switching strain is **not** a
  smooth function of the driven angles. The floor penalty at `d = 2`/`d = 3`
  could therefore be materially worse than 2.4x, and so could the exported
  amplitudes.
* **Magnitude.** The absolute gap is 0.0057 kcal/mol (§3). butanol's and
  ccssco's floors are 0.2158 and 1.5006, where the same *ratio* would be 0.3
  and 2.1 kcal/mol — chemically decisive rather than negligible. The ratio is
  what has to be re-measured, on the grid whose floor is big enough to care.
* **Sidecar artefact (i) does not scale with `d` in any simple way**: butane
  0.0502, butanol 0.1260, ccssco 0.00082 (`audit/findings_A.md` §4.3). butanol
  is the worst case and is the one to do next.
* **The index-vs-type zeroing term (iii, 0.0298 on butane)** is zero on
  ccssco (7 = 7 instances) and is a butane/butanol-specific effect.

Cheapest next step, if one is wanted: the same script pointed at **butanol**
(`d = 2`, 576 nodes). It is still only single points plus 4 x 576 OpenMM
minimisations, so minutes, and it is where (i) is largest and where the 20 fs
MD failure lives.

## Reproduce

```bash
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/path/to/envs/parametrizani2/bin/python

# everything in this fragment -> reports/data/mm_mode_butane.json  (~1 min)
$PY benchmarks/validation/mm_mode_butane.py

# the pins
$PY -m pytest -q -p no:randomly tests/test_mm_mode_default_is_unchanged.py

# the whole suite
$PY -m pytest -q -p no:randomly
```

No seeds are consumed: every number is a deterministic single point or
minimisation from a committed geometry, the hysteresis starts are the committed
`geom_mm`/`geom_ref` stacks rather than fresh embeddings, and the v1 regression
is seed-free. CPU only; no ANI-2x, no GPU, no AmberTools (the shipped prmtop
and the cached `benchmarks/ground_truth/work/butane/topology.json` are used).

**Env.** macOS 14.5 arm64, Python 3.12.13, NumPy 2.4.6, OpenMM 8.5.1,
RDKit 2025.09.5, single-threaded BLAS.

**Suite.** 1206 passed, 3 skipped, 0 failed on `audit` before this work;
**1217 passed, 3 skipped, 0 failed** after (the 11 new tests in
`tests/test_mm_mode_default_is_unchanged.py`). No test was weakened, skipped or
deleted.

## Files

| file | what |
|---|---|
| `benchmarks/validation/mm_mode_butane.py` | new — the measurement |
| `reports/data/mm_mode_butane.json` | new — every number above, plus the full per-node table |
| `tests/test_mm_mode_default_is_unchanged.py` | new — pins the default, the CLI translation, the harness's reproduction of the grid's `E_MM`, the direction of the finding, and the exact `d = 1` v1 regression |
| `reports/changes/ap1_mm_mode_butane.md` | this fragment |
