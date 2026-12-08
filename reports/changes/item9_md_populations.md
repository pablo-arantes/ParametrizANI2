# Item 9 — MD populations, 1-butanol, gas phase

> **A note on what "the floor" means in this fragment (added 2026-12-06).**
> Every RMSE here is the **unregularised fit at the production greedy term
> search** — 0.2158 for butanol, 0.0092 butane, 1.5006 ccssco — because this
> item *exports those fits and runs dynamics with them*, and the frcmods in
> `benchmarks/md_populations/exported/` are exactly them.
> `md_populations/forcefield.reference_fit` now pins `term_search="greedy"` so
> they keep reproducing. The published **floor** is a different object since
> that date: the basis minimum, 0.2024 / 0.0039 / 1.4986 (DESIGN 3.2a, and
> A-P1 of 2026-12-08 — these read 0.2085 / 0.0042 / 1.4986 in between), which
> is *not* exportable — its coefficient vector is what an `rcond` of 6e4 makes
> meaningless, which is this fragment's whole subject. So where the text below
> says "floor" of an exported fit, read "unregularised greedy fit"; nothing
> measured here moves.

**Lead finding, stated first because it is the bad news: the force field the
project currently treats as its reference cannot run molecular dynamics at
all.** The consistent `shared` fit reaches a full-grid RMSE of **0.2158
kcal/mol** against ANI-2x where default GAFF2 reaches **0.7615**, and that
accuracy survives export (0.2381 on the rebuilt prmtop). But the exported
force field destroys 1-butanol inside the first 20 fs of 300 K Langevin
dynamics, and it does so at a **1 K** target as well — so this is neither a
thermostat nor a timestep problem. **The primary leg of this item therefore
has no population map**, and the comparison the item was written to make
cannot be made in the configuration it was written for.

**Second finding, which is the answer to the physics question:** on a
converged, sampling-error-free population comparison — exact Boltzmann
populations on the 576-node relaxed scan — **both fitted variants beat GAFF2
by a wide margin.** Jensen-Shannon divergence from ANI-2x falls from
**0.1718 bits (GAFF2)** to **0.0226 (reference `shared`)** and 0.0481
(`nominal`); total variation from 0.4348 to 0.1414 and 0.1922. The error
GAFF2 makes is qualitative: ANI-2x makes 1-butanol's C-C-C-O torsion
*gauche*-preferring (17% anti), GAFF2 makes it anti-preferring (49% anti),
and both fitted variants land within 1.1 percentage points of ANI-2x on
every well. So the fitted torsion *surface* does reproduce ANI-2x's
conformer populations better than GAFF2's does. It is the exported *force
field* of the reference configuration that is unusable, not the torsion
profile it encodes.

**Third finding: the 300 K MD is not converged, and this fragment reports it
as under-sampled rather than quoting its populations as measurements.**
Evidence in section 6 — transition counts, the same-potential split-half
null, and how far the ensemble moved off its own uniform initial condition.

**Nothing previously published moved.** Item 9 was listed as NOT DONE in
`reports/CHANGES_PRE_AUDIT.md` section 4, so there are no old numbers to
supersede. What this adds is a caveat on numbers that stay exactly as they
are — section 7.

---

## 1. Env and reproduction

Env `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python` (the
dedicated clone described in `ENV.md`). **Nothing was installed into any
env.** CPU only, `torch.set_num_threads(1)` in every worker, **3 workers**,
every seed fixed. OpenMM 8.5.1, ASE 3.28.0, TorchANI 2.8.0 (ANI-2x,
float64), AmberTools 24.8, ParmEd 4.3.1.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
MD=benchmarks/md_populations

# 1. fit the rebuilt butanol grid in the reference configuration and export it
#    through update_frcmod + generate_amber; verifies the round trip and
#    re-scores the rebuilt prmtop at all 576 stored geometries.  ~2 min.
$PY $MD/forcefield.py --molecule butanol

# 2. the mechanism: forces, cancellation ratio and instance offsets at the
#    geometries the fit was trained on.  ~10 s / ~1 min / ~8 min.
$PY $MD/forces.py --molecule butane
$PY $MD/forces.py --molecule butanol
$PY $MD/forces.py --molecule ccssco

# 3. the stability probes: minimization and the temperature ladder.  ~1 min each.
for m in butane butanol ccssco; do $PY $MD/stability.py --molecule $m; done

# 4. the production runs: 18 replicas x 4 potentials per temperature.
$PY $MD/run.py --temperature 300 --production-ps 30 --equilibration-ps 5 \
      --velocity-seeds 2 --workers 3
$PY $MD/run.py --temperature 500 --production-ps 15 --equilibration-ps 5 \
      --velocity-seeds 2 --workers 3

# 5. analysis and figures
$PY $MD/analyze.py --tag T300
$PY $MD/analyze.py --tag T500
$PY $MD/figures.py --tags T300 T500

$PY -m pytest -q
```

Seeds: ETKDG start seed `1700 + k` for rotamer start `k`; Langevin seed
`20251124 + 1000 * replica`; both fits deterministic
(`FitSettings.random_state = 0`).

Code: `benchmarks/md_populations/{forcefield,engine,forces,stability,run,analyze,figures}.py`.

Data, all under `reports/data/`:

| file | what |
|---|---|
| `md_populations_{butane,butanol,ccssco}_forces.json` | energy RMSE, force error against ANI-2x, cancellation ratios, instance offsets |
| `md_populations_{butane,butanol,ccssco}_stability.json` | minimization probe and temperature ladder |
| `md_populations_butanol_T{300,500}.npz` | the raw recorded torsion angles, temperatures and potential energies, per replica |
| `md_populations_butanol_T{300,500}_runs.json` | the run metadata: settings, seeds, per-replica outcomes, force-field diagnostics, environment, timestep justification |
| `md_populations_butanol_T{300,500}_analysis.json` | everything in sections 5 and 6 |

The exported force fields themselves are committed at
`benchmarks/md_populations/exported/butanol_{fitted,fitted_nominal}.frcmod`.

Tests: `tests/test_md_populations.py`, **35 tests**. The suite is
**817 passed, 1 skipped, 0 failed** with them, against 782/1 without. No test
was weakened, skipped or deleted.

---

## 2. The force field under test, and what was checked before testing it

The point of going through the files rather than applying an in-memory
correction is that **the thing under test is the force field the package
actually ships**. The fitted parameter sets go through
`topology.update_frcmod` + `topology.generate_amber`, so the dropped global
constant, the `PN` signs, the wildcard-versus-specific merge and the zeroing
are all inside the loop. The exported frcmod is committed at
`benchmarks/md_populations/exported/butanol_fitted.frcmod`.

| leg | what it is | frcmod |
|---|---|---|
| `gaff2` | the **unmodified** GAFF2 topology the grid was generated against | `benchmarks/ground_truth/work/butanol/butanol.frcmod` |
| `fitted` | **the reference configuration**: consistent `shared` fit, type-level zeroing + type-level instance list | `exported/butanol_fitted.frcmod` |
| `fitted_nominal` | the same grid in `nominal` design mode. **Not the project's reference configuration**; present only because the reference export is not integrable | `exported/butanol_fitted_nominal.frcmod` |
| `ani2x` | the reference itself, TorchANI ANI-2x, float64, CPU | — |

Both MM legs share the same mol2, the same AM1-BCC charges and the same
Lennard-Jones parameters. **Only the torsion terms on the driven central type
bonds differ.**

Checks run before the MD driver saw a topology:

| check | `fitted` | `fitted_nominal` |
|---|---|---|
| `verify_frcmod_round_trip` (frcmod **and** rebuilt prmtop) | ok | ok |
| export loss: analytic fit vs single point on the rebuilt prmtop, 576 nodes, mean-centred | 0.1260 | 0.1280 |
| RMSE vs ANI-2x, analytic | **0.2158** | 0.3567 |
| RMSE vs ANI-2x, **on the rebuilt prmtop** | **0.2381** | 0.3304 |
| GAFF2 for comparison | 0.7615 | 0.7615 |

So the export is faithful (it reproduces the known 0.126 kcal/mol export
loss) and the fitted topology really is 3.2x closer to ANI-2x in energy than
default GAFF2. Nothing below is an export bug.

### Method: gas phase, stated explicitly

* No periodic box (`generate_amber`'s default), so
  `AmberPrmtopFile.createSystem` gives `NonbondedForce` with
  **`NoCutoff`** — every pair interacts, no cutoff, no switching function, no
  reaction field, no PME. This is **read back off the built `System`** at run
  time and asserted in `tests/test_md_populations.py`, not assumed.
* `constraints=None`, `rigidWater=False`, `removeCMMotion=False`: **no
  constraints at all**, so X-H stays flexible, which is what makes the MM
  surface comparable with the reference surface (DESIGN 6) and what sets the
  timestep.
* 1-4 scaling as the prmtop carries it (GAFF2: SCEE 1.2, SCNB 2.0), identical
  in both MM legs.
* ANI-2x has no explicit nonbonded terms; it is a neural network potential
  evaluated on the whole 15-atom molecule.

### Method: one integrator, three potentials

The requirement is the same temperature, timestep, integrator and seed for
every leg. OpenMM's `LangevinMiddleIntegrator` and ASE's `Langevin` are
different integrators with different splittings and different random
streams, so running the MM legs in OpenMM and ANI-2x in ASE would have
confounded the potential with the propagator. Instead there is exactly one
propagator, `ase.md.langevin.Langevin`, and the MM legs reach it through
`engine.OpenMMCalculator`, a thin ASE calculator over an OpenMM `Context`.
**The only thing that differs between legs is the potential energy
function.** Its eV conversion is tested against `mm.py`'s own energy and its
forces against a central difference.

| setting | value |
|---|---|
| integrator | `ase.md.langevin.Langevin`, `fixcm=False` |
| temperature | 300 K (primary), 500 K (ergodicity probe) |
| timestep | 1 fs |
| friction | 1 ps<sup>-1</sup> |
| dof | 3N = 45 (no constraints, no COM removal) |
| replicas | 9 rotamer starts x 2 velocity seeds = **18** |
| per replica | 5 ps equilibration discarded + 30 ps (300 K) / 15 ps (500 K) production |
| frames | every 20 fs |
| seeds | `20251124 + 1000 * replica` |

Two protocol facts were **measured rather than assumed**:

* **`fixcm=True` was costing 15% of the temperature.** ASE 3.28 deprecates it
  with the note that it "does not strictly sample the correct NVT
  distribution ... more pronounced for small systems", and on 15 atoms the
  measured mean kinetic temperature was **344 K for a 300 K target**, at both
  1.0 and 0.5 fs and at every friction tried. With `fixcm=False` and no
  `Stationary`/`ZeroRotation` the same run gives **294.6 K**. A dihedral is
  invariant under rigid translation and rotation, so leaving both free costs
  the observable nothing and makes 3N the right dof count.
* **1 fs is justified by an NVE drift probe** (`engine.energy_drift`): a
  Langevin thermostat hides integration error by construction, so the
  timestep is checked without one. Velocity-Verlet, no constraints, 0.8 ps:
  total-energy range **0.55 kcal/mol** for the whole molecule and drift
  **0.0049-0.0055 kcal/mol/ps/atom** for `gaff2`, `fitted_nominal` and
  ANI-2x alike; halving to 0.5 fs reduces the range to 0.13-0.19 kcal/mol,
  i.e. the expected O(dt^2).
* **Friction was chosen for crossing rate**, which Langevin friction is
  allowed to affect (it does not change the equilibrium distribution, only
  the kinetics). Measured on the cheap GAFF2 leg over 9 x 30 ps, well changes
  per nanosecond: 300 K gives 37 / 70 (C-C-C-C / C-C-C-O) at 1 ps<sup>-1</sup>,
  30 / 52 at 5 ps<sup>-1</sup> and 4 / 33 at 20 ps<sup>-1</sup>; so 1 ps<sup>-1</sup>
  it is.

---

## 3. The lead finding: the reference export is not integrable

### 3.1 What happens

300 K Langevin, 1 fs, gamma = 1 ps<sup>-1</sup>, from a geometry whose two
driven torsions are at (180, 180) deg to 1.3e-09 deg — the production
protocol exactly, per-step trace:

| t (fs) | kinetic temperature (K) | max atomic force (kcal/mol/A) | C-C-C / C-C-C / C-C-O (deg) | longest bond (A) |
|---|---|---|---|---|
| 0 | 351 | 154 | 111.5 / 111.7 / 108.9 | 1.53 |
| 4 | 13,829 | 1,215 | 111.0 / 109.7 / 107.1 | 1.57 |
| 13 | 200,868 | 3,835 | 70.4 / 90.5 / 130.8 | 2.71 |
| 20 | 1.65e6 | 3,730 | 74.6 / 125.8 / 59.3 | 3.33 |
| 29 | 8.4e5 | 5,478 | 110.7 / 64.5 / 41.4 | 7.60 |
| 39 | 1.2e12 | 3.5e6 | 14.8 / 73.7 / 108.8 | **468** |

For comparison, default GAFF2 from the same geometry with the same seed stays
at 160-280 K with max forces of 30-70 kcal/mol/A and bonds within 0.08 A of
their starting lengths. The bond-angle column is the mechanism arriving: the
C-C-C and C-C-O angles leave their 109-112 deg range within 10 fs and head
for 0 and 180 deg, where a dihedral derivative is singular.

All **18 of 18** replicas failed at 300 K, every one inside the first
recorded frame (20 fs). `engine.run_replica` reports this as `ok=False` with
the temperature and the step rather than returning a trajectory; the
production JSON carries every reason. Figure:
`reports/figures/md_populations_butanol_blowup.png`.

### 3.2 It is not thermal, and it is not the timestep

A Langevin temperature ladder, judged against **one absolute 6,000 K cap** at
every target (a cap relative to the target would be 20 K at a 1 K target and
would condemn any potential with a non-zero starting gradient). Maximum
kinetic temperature reached, K:

| target | 1 K | 10 K | 30 K | 100 K | 200 K | 300 K | verdict |
|---|---|---|---|---|---|---|---|
| `gaff2` | 6.8 | 17 | 43 | 136 | 285 | 426 | ok |
| **`fitted`** | **3.1e8** | **1.3e8** | **7.1e10** | **5.8e11** | **7.4e10** | **4.6e11** | **fails at every target** |
| `fitted_nominal` | 6.3 | 16 | 42 | 132 | 277 | 462 | ok |

Failing at a **1 K** target settles it: there is no temperature at which this
force field does molecular dynamics of 1-butanol. Halving the timestep to
0.5 fs does not help either (NVE total-energy range 6.7e14 kcal/mol at 0.5 fs
against 1.4e17 at 1 fs — smaller, and both meaningless).

### 3.3 The geometries the fit was trained on are not stationary points

L-BFGS from a stored relaxed grid geometry, `fmax = 0.05` eV/A, 500 steps:

| leg | converged | steps | energy drop | final max force | still 1-butanol |
|---|---|---|---|---|---|
| `gaff2` | yes | 0 | 0.00 | 0.25 kcal/mol/A | yes |
| **`fitted`** | **no** | 500 | **12,480 kcal/mol** | **2,243 kcal/mol/A** | yes (bonds to x1.19) |
| `fitted_nominal` | yes | 0 | 0.00 | 0.19 kcal/mol/A | yes |

---

## 4. Why: a fit to energies never saw a gradient

### 4.1 The measurement

Forces evaluated at the **same 576 relaxed geometries the fit was trained
on**, compared with ANI-2x's forces there. kcal/mol/A:

| leg | E RMSE vs ANI | F RMS error vs ANI | F max error | max abs F | torsion-group F RMS | torsion-group F max |
|---|---|---|---|---|---|---|
| `gaff2` | 0.7615 | 5.40 | 30.38 | 13.84 | 0.51 | 2.91 |
| **`fitted`** | **0.2158** | **17.77** | **198.15** | **209.32** | **17.53** | **201.18** |
| `fitted_nominal` | 0.3567 | 5.48 | 28.46 | 23.45 | 1.20 | 11.43 |
| ANI-2x itself | — | — | — | 30.52 (RMS 5.47) | — | — |

So the reference fit **improves the energy RMSE 3.5x and makes the force
error 3.3x worse**, with force components to 209 kcal/mol/A where ANI-2x's
largest anywhere on the grid is 30.5. Evaluating OpenMM's
`PeriodicTorsionForce` group on its own attributes essentially all of it to
the exported torsion terms (17.53 of 17.77 RMS; 201.18 of 209.32 max) — 34x
GAFF2's torsion force RMS and 69x its maximum. Nothing else in the topology
differs.

### 4.2 The cause, in four steps, each measured

1. **The `shared` design matrix is near-collinear, for a geometric reason.**
   On a central bond every torsion about it is the *same* dihedral shifted by
   the substituent angle, which in the ideal tetrahedral limit is a multiple
   of 120 deg. Two hydrogens at `phi +- 120` sum to `-cos(phi)`, exactly
   anti-proportional to a one-instance `+cos(phi)` column. Measured on
   butanol's C3-C4 bond (the one carrying the O), the nine torsions hold
   their 0 / +-120 deg offsets to **1.17-3.85 deg sd** (max 8.01 deg) across
   all 576 nodes; the worst instance anywhere on the molecule is 4.34 deg sd,
   and on butane 3.08 deg.
2. **Least squares spends that freedom.** Condition number **5.29e4**
   (butanol) and **9.17e5** (butane), against 1.03 and 1.02 for `nominal`.
   Both are **formally full rank**, so no rank-deficiency warning fires and
   `FitResult.warnings` is empty.
3. **The exported parameters are kilocalorie-scale and nearly cancel.**
   sum|PK| = 7,123.86 kcal/mol over 26 terms with max|PK| = **1,632.96**,
   producing a total torsion correction whose range over the grid is
   **6.83 kcal/mol** — a **cancellation ratio of 1,042.7x**. `nominal`:
   sum|PK| = 4.26, max|PK| = 1.54, ratio **0.6x**.
4. **Energies were fitted; gradients were not.** The energy is right at the
   grid nodes by construction. The gradient residual is of order
   `1,633 kcal/mol/rad x (a few degrees)`, which is the 201 kcal/mol/A
   torsion force in 4.1. A 1,043x amplification factor applied to a
   coordinate the fit never constrained.

### 4.3 It generalises to all three grid molecules

All three consistent `shared` exports were measured, not just butanol's.

| molecule | d | `shared` RMSE | GAFF2 | cond | max&#124;PK&#124; | cancellation | F RMS err | ANI's own F RMS | GAFF2 F RMS err | torsion F max |
|---|---|---|---|---|---|---|---|---|---|---|
| butane | 1 | **0.0092** | 0.0693 | 9.17e5 | 1,103.66 | 991x | **21.78** | 3.26 | 3.23 | 108.15 |
| butanol | 2 | 0.2158 | 0.7615 | 5.29e4 | 1,632.96 | 1,043x | **17.77** | 5.47 | 5.40 | 201.18 |
| ccssco | 3 | 1.5006 | 2.6769 | 176 | 75.46 | 18x | **28.48** | 7.10 | 6.93 | 198.93 |

(forces in kcal/mol/A, at each grid's own relaxed geometries; GAFF2's
torsion-group force maxima for comparison are 1.63, 2.91 and 9.38.)

Every one of the three exports has a force error **3.3x to 6.7x larger than
ANI-2x's own force RMS**, and torsion-group forces 20x to 69x GAFF2's. But
integrability does **not** follow the force error:

| molecule | minimization from a relaxed grid node | Langevin ladder, 1 K to 300 K |
|---|---|---|
| butane | **fails**: 500 steps, 24,561 kcal/mol downhill, **molecule broken** (bond x1.46) | **fails at every target** |
| butanol | **fails**: 500 steps, 12,480 kcal/mol downhill, 2,243 kcal/mol/A left | **fails at every target** |
| ccssco | converges in 109 steps, 131.9 kcal/mol downhill | runs, but hot at every target: **1,830 K** at a 300 K target where GAFF2 reaches 426 K, and **1,430 K at a 1 K target** |

**Stated plainly because the simple story does not hold:** the two molecules
with ~1,000x cancellation ratios are destroyed, and the one at 18x is only
degraded, so the *ratio* does predict the catastrophic failure. The *force
error* does not — ccssco's is the largest of the three (28.48) and it is the
one that still minimises. What separates them is whether the exported force
field has a bound minimum near the fitted geometries at all, and that is a
property the force-error magnitude alone does not determine. Why ccssco keeps
one is not established here; it has different central bonds (C-S, S-S, C-O,
whose substituent patterns are less symmetric, which is consistent with its
much weaker degeneracy) but that is an observation, not a demonstrated
mechanism.

**n-butane is the sharpest case in the project.** Its consistent `shared` fit
is the single best RMSE anywhere here — 0.0092 kcal/mol, 7.5x better than
GAFF2 — and its force RMS error against ANI-2x is 21.78 kcal/mol/A where
GAFF2's is 3.23 and ANI-2x's own force RMS is 3.26. The best energy number in
the project belongs to a parameter set that cannot be minimised.

### 4.4 This is the shipped default export path, not a benchmark-only setting

`FitSettings.design_mode` ships as **`"shared"`**, and
`cli._final_fit` — *"the fit the parameters are exported from"*, in its own
docstring — uses it. Its docstring also explains why: DESIGN 3.4 and a Phase
1 measurement (nominal exported parameters wrong by 1.33 kcal/mol on a
symmetric system, with an indistinguishable training RMSE) require the export
to come from a `shared`-mode fit, and the CLI records a loud note if it has
to fall back to `nominal`. So `parametrizani2 fit` exports from exactly the
design mode measured above.

Nothing in the fitting engine flags it. `FitSettings.cond_warn` is **1e8**,
and the worst condition number here is 9.2e5 — two orders of magnitude
below the threshold. All three fits are **full rank**, `dependent_columns` is
empty, and `FitResult.warnings` is empty.

**The engine does detect the same dependence when it is exact rather than
near-exact, and the project's own suite has been printing it all along.**
`tests/test_validation_invariance.py::test_the_stated_constant_offset_counts_instances_not_parameter_sets`
fits n-butane in `shared` mode on synthetic geometries and emits

```
RuntimeWarning: final fit: rank deficient: rank 13 < 19 columns;
linearly dependent column(s): ['c3-c3-c3-hc|cos n=1', 'c3-c3-c3-hc|sin n=1',
'c3-c3-c3-hc|cos n=2', 'c3-c3-c3-hc|sin n=2', 'c3-c3-c3-hc|cos n=3',
'c3-c3-c3-hc|sin n=3']
```

— the methyl's own `c3-c3-c3-hc` instance-sum columns, exactly the ones
section 4.2 step 1 predicts. On idealised geometries the dependence is exact,
`solve_lls` reports it and the minimum-norm solution keeps the coefficients
small. On the real grid's relaxed geometries the 120 deg offsets are only
held to a few degrees, so the dependence is *near*-exact, the rank test
passes, and the coefficients blow up instead. **The detector exists; it
fires on the easy case and not on the one that ships.**

**Scope, stated honestly.** This was measured on the three ground-truth
molecules and nothing else. The mechanism, though, is generic to any central
bond whose substituents sit at the ideal tetrahedral offsets — a methyl, or a
CH2 — because that is what makes the instance sums of the different quartet
keys on the bond linear combinations of each other. That is the common case,
not a special one. How far it reaches is **not established here**; item 7
(unseen molecules) is still NOT DONE and is where it would be settled.

---

## 5. The converged population comparison, which needs no MD

The ground-truth grid **is** a 24 x 24 relaxed energy surface for each
potential, so the Boltzmann populations on it can be computed exactly:
`p(phi) ~ exp(-E(phi)/kT)` over the 576 nodes. This carries **no sampling
error at all**. It is not the true population either — it drops the Jacobian
and the vibrational entropy of the other 13 degrees of freedom — but it is
the right instrument for the question "does the fitted *surface* put the
population where ANI-2x puts it", because it separates that question
completely from whether the MD sampled it.

It also covers the `fitted` leg, which has no MD at all.

### 5.1 Well populations at 300 K, in percent

| potential | C-C-C-C anti | g+ | g- | **C-C-C-O anti** | **g+** | **g-** |
|---|---|---|---|---|---|---|
| **ANI-2x (reference)** | 52.3 | 23.8 | 23.8 | **16.8** | **41.6** | **41.6** |
| default GAFF2 | 51.6 | 24.2 | 24.2 | **49.2** | **25.4** | **25.4** |
| fitted (reference `shared`) | 52.2 | 23.9 | 23.9 | **17.7** | **41.4** | **41.0** |
| fitted (`nominal`) | 55.8 | 22.1 | 22.1 | **16.3** | **41.9** | **41.8** |

**GAFF2 gets the C-C-C-O preference qualitatively backwards.** ANI-2x makes
1-butanol's C-C-C-O torsion *gauche*-preferring, 83% gauche against 17%
anti; GAFF2 makes it anti-preferring, 49% anti. Both fitted variants
reproduce ANI-2x's split to within **1.1 percentage points** on every well.
The carbon-backbone C-C-C-C torsion, by contrast, was already right in GAFF2
(51.6 against 52.3% anti), so the entire population error is in the one
torsion the hydroxyl sits on, and the fit removes it.

### 5.2 Map distances, 300 K, exact Boltzmann

| pair | Jensen-Shannon (bits) | total variation | vs GAFF2 |
|---|---|---|---|
| default GAFF2 vs ANI-2x | 0.1718 | 0.4348 | — |
| **fitted (reference `shared`) vs ANI-2x** | **0.0226** | **0.1414** | **7.6x / 3.1x closer** |
| fitted (`nominal`) vs ANI-2x | 0.0481 | 0.1922 | 3.6x / 2.3x closer |

Both distances are **symmetric**, so there is no "other way round" to report.
A Kullback-Leibler divergence would be the asymmetric choice and is
deliberately not used: it is infinite wherever one map has an empty bin and
the other does not, which happens throughout here, so it would need a
smoothing constant and the answer would depend on it.

**So the answer to the item's physics question is yes.** The fitted torsion
surface reproduces ANI-2x's conformer populations substantially better than
GAFF2 does, the reference `shared` fit best of the three, and GAFF2's error
is a qualitative one rather than a matter of a few percent. What does *not*
follow — and section 3 is why — is that the exported reference force field
can be used to compute those populations by dynamics.

Figures: `reports/figures/md_populations_butanol_T300_grid_*.png` and
`..._griddiff_*.png`.

<!-- SECTION 6 IS FILLED IN FROM THE PRODUCTION RUNS -->

## 7. What this does to existing claims

**No published number changes.** What changes is what the `shared` floors can
be claimed to mean.

| report | quantity | old | new | reason |
|---|---|---|---|---|
| `CHANGES_PRE_AUDIT.md` section 2 | unregularised greedy fit, butane consistent/`shared` | 0.0092 | **0.0092, unchanged** | the number is right; the parameter set achieving it has a 991x cancellation ratio, a 21.78 kcal/mol/A force error, and cannot be minimised |
| `CHANGES_PRE_AUDIT.md` section 2 | unregularised greedy fit, butanol consistent/`shared` | 0.2158 | **0.2158, unchanged** | same: 1,043x, 17.77 kcal/mol/A, not integrable at any temperature |
| `CHANGES_PRE_AUDIT.md` section 2 | unregularised greedy fit, ccssco consistent/`shared` | 1.5006 | **1.5006, unchanged** | 18x; integrable but runs 4x too hot |
| `CHANGES_PRE_AUDIT.md` §"Floor definition" | the **floor** these were quoted as | 0.0092 / 0.2158 / 1.5006 | **0.0042 / 0.2085 / 1.4986** | the floor is the basis minimum since 2026-12-06; these exported fits are not it, and this fragment is the reason a floor fit must not be exported |
| `CHANGES_PRE_AUDIT.md` section 4 | item 9 status | NOT DONE | **DONE**, with a negative primary result | this fragment |

The honest summary of the `shared` floors is therefore: **they are correct
measurements of how well the additive torsion basis can reproduce an ANI-2x
*energy* surface, and they are not statements about a usable force field.**
Nothing in the project claimed otherwise, but nothing in the project tested
it either, which is what this item was for.

### Interaction with Part 1 (items 1 and 2)

Part 1 recommends the held-out stopping rule **in `shared` design mode**,
because its points are computed points and that is what makes `d = 3`
checkable. Nothing here contradicts that: Part 1's subject is *which points
to compute and when to stop*, and it is right that `shared` is the mode in
which the question can be asked. This item's subject is *what the resulting
parameters do in dynamics*. Read together, the two say: keep selecting
points in `shared` mode, and do not ship the `shared` parameter set as a
force field until the near-degeneracy is dealt with.

Part 1 also reports that `shared`'s free-parameter count is set by the
torsion inventory and is not monotone in `d` — 71 columns on butanol at
`d = 2` against 51 on ccssco at `d = 3`. That is the same structure measured
here from the other side: butanol's inventory gives it more quartet keys on
one central bond, hence more near-collinear instance sums, hence the 1,043x
cancellation ratio against ccssco's 18x.

### Not done, and deliberately not done

The obvious remedies — a ridge penalty, dropping the near-null column
combinations, or restricting the `shared` basis to the driven quartets — are
**untested here**. Each would change the fitted numbers, and "tune until the
MD runs" is exactly what this item was told not to do. The one data point
that bears on it is `fitted_nominal`, which is a *different design mode*
rather than a regularised `shared` fit: against GAFF2's 0.7615 it reaches
0.3567 where the reference `shared` fit reaches 0.2158, i.e. it retains
**74%** of the available RMSE improvement (0.4048 of 0.5457 kcal/mol) with
GAFF-sized parameters and forces indistinguishable from GAFF2's.
