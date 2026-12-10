# Item 9c — acetanilide at an alias-free 24 deg step: does it fix the MD?

> ## FLOOR DEFINITION — every floor in this fragment moved on 2026-12-06
>
> The published floor is now the **basis minimum** (`term_search="none"`,
> unregularized, on every usable node) rather than the greedy term search at
> the stored row order, because the latter was one draw of a row-order lottery
> and was beaten by some reordering on all five grids. DESIGN 3.2a has the
> definition and the argument; `CHANGES_PRE_AUDIT.md` §"Floor definition" has
> every number old → new. For the three acetanilide grids:
>
> | consistent `shared` floor | as published | **corrected** |
> |---|---|---|
> | acetanilide, 30 deg / 4 starts | 0.7806 | **0.6591** |
> | acetanilide24, 24 deg / 4 starts | 0.8484 | **0.7979** |
> | acetanilide24s8, 24 deg / 8 starts | 0.5807 | **0.5355** |
>
> The `nominal` floors likewise: 1.6264 → **1.6125**, 1.7688 → **1.7352**,
> 1.5821 → **1.5760**. Every comparison in this fragment is a *paired* one on
> the same grid, so **no conclusion here changes direction** — but the
> sensitivities whose *both sides* are floors were re-measured rather than
> rescaled, and one of them weakened by a factor of nine (§15.11's companion:
> the reflection repair makes the 30 deg floor worse by +0.0099, not +0.0882).
> Exported fits and MD legs are untouched: those are the greedy fits, which is
> what `md_populations/forcefield.reference_fit` now pins explicitly, and a
> floor fit must never be exported.

> ## RETRACTION — the MD half of this item does not stand (§15)
>
> **The independent audit's blocking finding 18 is correct, and I have now
> confirmed it with this project's own harness.** Every thermostat verdict
> below was measured at **0.5 ps of Langevin equilibration** from a stored
> grid-node geometry. That geometry is a stationary point of the *reference*
> surface, not of the **exported** potential, so each fitted leg begins with
> strain it has to shed — and read as a kinetic temperature over the next
> 10 ps, that transient looks exactly like "this force field runs hot".
>
> Lengthening the equilibration alone, on the same force fields, the same
> geometries and the same replica seeds, removes the effect. acetanilide at
> 30 deg, ridged leg minus GAFF2, 12 replicas:
>
> | equilibration | 0.5 ps (published) | 2 ps | 5 ps | 10 ps |
> |---|---|---|---|---|
> | ridged − GAFF2 | **+32.5 K (t = +3.79)** | +8.0 (+0.99) | **+7.5 (+0.94)** | +4.7 (+0.54) |
> | raw − GAFF2 | **+40.8 K (t = +7.04)** | +7.8 (+1.40) | **+0.5 (+0.07)** | +8.5 (+1.14) |
> | replicas outside the 15% band | 2/12 and 3/12 | 0/12 | 0/12 | 1/12 and 0/12 |
>
> **So the 30 deg export was never thermally unfaithful, and there was no MD
> defect for 24 deg to fix.** Three claims are withdrawn:
>
> 1. "acetanilide FAILS the MD check and the ridge does not fix it";
> 2. "24 deg flips the shipped export from unfaithful to faithful";
> 3. "it takes an alias-free step **and** enough starts" — **as an MD
>    result**. The −12.2 K / t = −3.37 arithmetic is exact, but what it
>    compares is how much start-geometry strain each export carries at the
>    node geometry, which is gone by 5 ps.
>
> **What survives is the model-level half, and it survives intact**: the alias
> is real, its arithmetic is confirmed exactly by the auditor, the 24 deg step
> removes it, the grid-quality measurements (mirror violations, floors, branch
> defects) stand, and the reflection repair stands. Those never depended on
> the MD. Sections 1-14 are left as written, with the specific errors the
> audit found corrected in place and marked; **§15 is the audit response and
> is the part to read.**

> **Original verdict (superseded by §15 on the MD claims only; the
> model-level claims stand).** At `n_starts = 4`, 24 deg fixes the force field
> the package ships and nothing else. With `n_starts = 8` as well — 545 s
> against 248 s — the cancellation ratio drops to **4.06**, under the warning
> threshold for the first time on this molecule, node forces land in GAFF2's
> régime, the floor is the lowest ever measured on it (**0.5807**), and the
> mirror violation (0.4006) falls below the 30 deg grid's — though still above
> the guard's limit, which the reflection repair of §12 closes **exactly and
> at zero cost**.

**Verdict of the experiment as specified, stated first: yes for the force
field the package ships, no for the unregularised one, and the grid itself got
worse while that happened.**

* The **alias is gone, completely.** At 24 deg no periodicity of the `gaff`
  basis is aliased, the exported `PK |sin(PHASE)|` content that no node can
  constrain falls from **2.4543 to exactly 0.0000** kcal/mol, and the `n = 6`
  amplitudes collapse from **50.9 kcal/mol summed (max 15.5)** to **1.27 (max
  0.67)**. **Corrected (audit M 2.3d):** this fragment originally called the
  10-16 kcal/mol `n = 6` terms "an artefact of the alias: restore the sine
  column and least squares stops putting amplitude there". That does **not**
  generalise — at the same alias-free 24 deg step with 8 starts the raw export
  puts **13.65** kcal/mol back into `n = 6` (max 4.58), ridged 14.38 (max
  4.13). So the collapse to 1.27 was a property of *that fit*, not of the
  step. What the step does guarantee is that the amplitude is now
  **identifiable**, whatever its size.
* The **shipped (ridge-regularised) export becomes thermally faithful.** On
  the item 9b protocol, sustained 10 ps at a 300 K target: **354.1 K → 320.6
  K**, i.e. from outside the 15% band to inside it. Over 48 replicas the
  improvement is **−12.2 ± 25.1 K, paired t = −3.37**, the ratio goes 1.074 →
  **1.033**, and the band-exceedance rate goes 8/48 → **1/48**, which is
  GAFF2's own rate.
* The **unregularised export gets worse**: 352.0 K → **418.9 K** (replica 0),
  332.5 → **372.7 K** over 48 replicas, cancellation ratio 11.7 → 18.4, max
  exported amplitude 68.1 → **143.4** kcal/mol. The alias was not its only
  problem and **the ridge is still load-bearing.**
* **The confound is real and is not argued away.** The 24 deg grid *also*
  fails the mirror-symmetry guard, and by more: **1.0049 kcal/mol RMS (max
  9.756) from 5 of 225 nodes**, against 0.4805 (max 3.121) from 2 of 144. So
  the two grids differ in their branch error as well as in their step, and
  this experiment does **not** separate the two. What it does rule out is the
  reverse reading: a reference that got *worse* cannot be why the dynamics got
  *better*.
* **One published number is weaker than it looked**, and this fragment says so
  rather than leaning on it: the single-replica "unfaithful" verdict for the
  30 deg ridged export (354.1 K) is **1.6 standard deviations into the upper
  tail** of that leg's own replica distribution (322.1 ± 20.3 K), whose mean
  ratio 1.074 is *inside* the band. The robust statistic is the exceedance
  rate, not the single trajectory.

---

## 1. Env and reproduction

`PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`, macOS
(darwin 23.5.0), CPU only, nothing installed into any environment,
`OMP_NUM_THREADS=1` for every command below.

```bash
# 1. the grid, through the shipped CLI (248 s at 9 workers, 225/225 nodes, 0 failed)
$PY -m parametrizani2 fit --smiles "CC(=O)Nc1ccccc1" \
    --dihedrals "0,1,3,4;1,3,4,5" --grid-step 24 --mode grid-random \
    --seed 20261124 --n-starts 4 --max-points 300 --n-min 100000 \
    --batch-size 8 --workers 9 --out work/item7/acetanilide24

# 2. the grid NPZ + the GAFF2 baseline + the shipped topology
$PY benchmarks/unseen/export_grid.py --molecule acetanilide24 \
    --run work/item7/acetanilide24 --workers 9

# 3. the quality guards
$PY benchmarks/unseen/check_grid.py --molecule acetanilide24

# 4. fit, export, MD (both steps, so the comparison is same-session)
$PY benchmarks/md_populations/md_extension.py --molecule acetanilide24 \
    --replicas 48 --out reports/data/item9c_md_acetanilide24.json
$PY benchmarks/md_populations/md_extension.py --molecule acetanilide \
    --replicas 48 --out reports/data/item9c_md_acetanilide30_replicas.json
```

Seeds: sampling `20261124` (as item 7), conformer base seed 1000
(`ConformerSettings` default, not reachable from the CLI — item 7 finding 7),
ETKDG template seed `0xF00D`, MD seed 20251124 with replica `r` on stream
`seed + 1000*r`. `--n-min 100000` is the item 7 trick that stops the active
loop ever refitting, so `grid-random` (which draws without replacement)
exhausts the grid; `--max-points 300 > 15^2`.

Data written: `reports/data/unseen_grid_checks.json` (`acetanilide24` entry),
`reports/data/unseen_grids.json`, `reports/data/item9c_md_acetanilide24.json`,
`reports/data/item9c_md_acetanilide30_replicas.json`, the grid NPZs in
`benchmarks/ground_truth/unseen/`, the topology in
`benchmarks/ground_truth/topology/`, the exported frcmods in
`benchmarks/md_populations/exported/`.

### The experiment is controlled

`acetanilide24` is a **new** `UnseenMolecule` entry, not a mutation of
`acetanilide` (the dataclass is frozen), so every published 30 deg number
stays reproducible. The two runs produced **bit-identical GAFF2 topologies**:
same atom order, `max |dq| = 0.0`, identical bond list, byte-identical
`parmchk2` frcmod. The MD legs therefore start from the same molecule, the
same charges and the same Lennard-Jones, from the same `(-180, -180)` start
node, and the GAFF2 leg's sustained mean is identical to the last digit in
both runs (305.14 K). The only difference between the two experiments is the
grid step. Asserted by
`tests/test_acetanilide_24deg.py::test_the_two_grids_were_computed_on_the_same_gaff2_topology`
and `::test_the_gaff2_leg_is_identical_between_the_two_md_runs`.

## 2. The grid's own quality, before any fitting

| guard | 30 deg | 24 deg |
|---|---|---|
| nodes / usable / failed | 144 / 144 / **0** | 225 / 225 / **0** |
| complete torus, C order, no node at +180 | yes | yes |
| max offset from a node | 0.0 deg | 0.0 deg |
| seam continuity `max_seam/range` | 0.189 | 0.183 |
| seam vs bulk `seam_max/bulk_max` | 0.278 | 0.241 |
| **mirror violation, RMS** (limit 0.178) | **0.4805 FAIL** | **1.0049 FAIL** |
| mirror violation, max | 3.121 | **9.756** |
| mirror violation, p95 | 0.00046 | 0.00135 |
| discordant mirror pairs | 2 / 70 | **5 / 112** |
| defective nodes | 2 / 144 (1.4%) | **5 / 225 (2.2%)** |
| branch gap: median / p95 / max | 1.9e-08 / 0.000 / 3.121 | 1.9e-08 / 0.000 / **4.126** |
| nodes with branch gap > 0.05 | 1.4% | 1.3% |
| non-driven rotamers (reported, not skipped) | none | none |
| potential stereocentres | none | none |
| instance keying, worst disagreement | 0.0000 deg | 0.0000 deg |
| GAFF2 baseline RMSE | 1.9104 | **2.7501** |

**The seam, the torus and the keying are clean on both.** So is the MM side:
`e_mm` and `e_gaff2` are mirror-symmetric to 6e-4 and 1.5e-3 kcal/mol RMS, and
the entire violation sits in `e_ref`. It is a *reference* defect — ANI-2x
relaxed-scan branches — not a topology, zeroing or keying defect.

**The violation is a tail, not noise, on both grids**: 95% of mirror pairs
agree to 1.4e-3 kcal/mol at 24 deg (4.6e-4 at 30 deg). Five nodes carry all of
it.

**The worst node is beyond what `n_starts = 4` could see.** Its mirror excess
is 9.756 kcal/mol while the largest branch gap the generator recorded anywhere
on the grid is 4.126, so at that node all four starts landed on the upper
branch and the generator had no signal that anything was wrong. This is the
same item 7 finding — `recommended_n_starts` is driven by the rotamer count,
this molecule has *no* non-driven rotamer, and it is nevertheless the one that
needs more starts — now reproduced at a second step and 1.6x worse.

**Consequence for interpretation, stated plainly: the aliasing and the branch
error are confounded in this experiment.** Both changed. The 24 deg grid is
*not* a clean control for the 30 deg one, and if the only evidence were "24
deg MD is better" the inference would be unsound. Two things rescue it:

1. the **direction** — the reference degraded while the dynamics improved, so
   the reference cannot be the cause of the improvement;
2. the **mechanism is measured directly** (section 3): the `n = 6` amplitudes
   that the 30 deg grid could not constrain are gone from the exported model,
   which is a statement about the model, not about the MD.

### The floor is reference-limited at 24 deg, unlike at 30 deg

| | 30 deg | 24 deg |
|---|---|---|
| consistent `shared` floor, gaff basis (ridge off) | **0.6591** | **0.7979** |
| same, defective nodes dropped (ridge off) | **0.6539 (−0.8%)** | **0.5113 (−36%)** |

> **Re-measured at the corrected floor definition (2026-12-06, DESIGN 3.2a,
> `benchmarks/validation/floor_dependents.py`).** The published pair was
> 0.7806 / 0.8235 (**+0.04**) and 0.8484 / 0.5362 (**−0.31**). Both sides of
> both arrows are floors, so both moved. The 30 deg sign flips from +5% to
> −0.8%, which makes the conclusion *stronger*: the number barely moves in
> either direction.

Dropping 2 of 144 nodes moves the 30 deg floor by **0.8%**, which is what
licensed item 8's use of that grid. Dropping 5 of 225 moves this one by
**36%**. So **no absolute claim below ~1 kcal/mol is supportable on the 24 deg
grid**, and its floor (0.7979) should be read as "0.51 of basis error plus a
reference tail", not as a basis limit. Paired comparisons on the same grid
remain usable, as before.

## 3. The alias audit

| | 30 deg | 24 deg |
|---|---|---|
| periodicities the step aliases (n ≤ 24) | 6, 12, 18, 24 | **15** (none in the basis) |
| `gaff` basis identifiable | **no** | **yes** |
| alias-free subset of the basis | {1,2,3,4} | **{1,2,3,4,6}** = the whole basis |
| `n = 6` terms kept by the fit | 5 | 3 |
| summed `n = 6` PK (fit) | **52.11** | **1.830** |
| largest `n = 6` PK (fit) | **16.531** | **1.038** |
| summed `n = 6` PK (shipped frcmod, ridged) | 50.861 | **1.270** |
| **unconstrained `PK*abs(sin PHASE)`, raw export** | **2.4543** | **0.0000** |
| … ridged export | 2.3967 | **0.0000** |
| node torque, raw export | 14.73 kcal/mol/rad | **0.00** |
| … ridged export | 14.38 kcal/mol/rad | **0.00** |
| de-alias (phase-snap) diagnostic | applicable, and made it *worse* (567.6 K) | **not applicable: nothing to snap** |

Per-quartet `n = 6` amplitude, consistent `shared` fit:

| parameter set | 30 deg PK | PHASE | 24 deg PK | PHASE |
|---|---|---|---|---|
| `c3-c-ns-ca` | 16.531 | 182.49 | **1.038** | 178.20 |
| `ca-ns-c-o` | 16.047 | 1.63 | — (dropped) | |
| `c3-c-ns-hn` | 10.466 | 356.46 | — (dropped) | |
| `hn-ns-c-o` | 8.912 | 175.95 | **0.739** | 185.02 |
| `ca-ca-ns-hn` | 0.156 | 179.30 | **0.053** | 319.75 |

Note the third column of the 30 deg block: every phase within 5 deg of 0 or
180, i.e. pinned to the only axis the grid could see. At 24 deg the surviving
`ca-ca-ns-hn` phase is 319.75 deg — off-axis, because it is now identifiable.
That is the alias, visible in the exported file.

**This is the strongest part of the causal chain**, because it is a property
of the model and the frcmod rather than of a trajectory, and it reproduces
exactly on the 30 deg side (2.4543 kcal/mol, as item 7 published).

## 4. Fit and export at 24 deg

Floors on the new grid (`benchmarks/unseen/check_grid.py`):

| configuration | basis | RMSE | columns | rank | cond |
|---|---|---|---|---|---|
| default GAFF2 (the bar) | — | **2.7501** | — | — | — |
| `nominal` full grid | gaff | 1.7688 | 11 | 11 | 1.03 |
| **consistent `shared` full grid** | gaff | **0.8484** | 35 | 35 | 452 |
| `shared`, full basis forced | gaff | 0.7979 | 61 | 61 | 1.37e4 |
| alias-free control | = gaff at this step | identical | | | |

The alias-free control leg is now an **exact duplicate** of the `gaff` leg,
which is itself the point: at 24 deg there is no subset to fall back to.

Exported legs (the ones MD runs on):

| leg | RMSE vs ANI-2x | CV RMSE | cancellation | max abs PK | sum abs PK | ridge used | export loss | round trip |
|---|---|---|---|---|---|---|---|---|
| GAFF2 | 2.7501 | — | — | — | — | — | — | — |
| raw `shared` | **0.8484** | 0.9792 | **18.39** | **143.42** | 422.60 | 0 | 2.2e-4 | ok |
| `shared` + ridge | **1.0183** | 0.9792 | **9.42** | **41.11** | 207.50 | **1e-4** | 9.9e-5 | ok |

Against 30 deg: raw 0.7806 / 11.68 / 68.14, ridged 0.7875 / 9.63 / 48.46 with
`ridge = 1e-5`. Three things to read here.

1. **Training RMSE got worse and cross-validated RMSE got better** (CV 1.0778
   → 0.9792). The 30 deg fit was spending amplitude on a direction the data
   could not test; and part of the 24 deg grid's higher training RMSE is its
   own 5 bad nodes (section 2, 0.8484 → 0.5362 without them).
2. **The ridge now costs more accuracy** (0.8484 → 1.0183, against 0.7806 →
   0.7875 at 30 deg) because the penalty selected is 10x larger. The raw
   `shared` fit at 24 deg is *less* integrable than at 30 deg, not more.
3. **The huge amplitudes moved, they did not disappear**: `c3-c-ns-ca` carries
   PK = 143.4 (raw) / 41.1 (ridged) at `n = 1`, and `ca-ns-c-o` 100.6 / 17.0
   at `n = 1`. The near-degeneracy of the `shared` instance-sum columns
   (`CHANGES_PRE_AUDIT.md` §0) is a property of the design matrix, not of the
   step, and an alias-free grid does nothing about it.

The export is faithful on both legs — the rebuilt prmtop reproduces the
analytic fit to 1e-4 kcal/mol over all 225 nodes and the frcmod round trip
passes — so everything below is a property of the model, not of the writer.

## 5. The MD check

Protocol identical to item 9b: L-BFGS probe from the stored relaxed geometry
of the first usable node, a 1/100/300 K Langevin ladder at 0.5 ps judged
against one absolute 6000 K cap, then a sustained 10 ps replica at 300 K with
dt = 1 fs, γ = 1 ps⁻¹, `fixcm=False`, float64. Faithful = production mean
kinetic temperature within 15% of the target (and, equivalently here, of the
GAFF2 leg, which sits at 1.017 of target).

| leg | strain | intact | ladder (max T, K) | sustained mean / max | integrable | **faithful** |
|---|---|---|---|---|---|---|
| GAFF2 | 1.0000 | yes | 1.3 / 129 / 422 | 305.1 / 486.6 | yes | **yes** |
| raw `shared` | 1.0020 | yes | 1300 / 1240 / 1980 | **418.9 / 1978.6** | yes | **NO** |
| `shared` + ridge | 1.0022 | yes | 236 / 391 / 660 | **320.6 / 659.9** | yes | **YES** |

Every leg survives the ladder and the molecule is intact everywhere (worst
bond strain 0.22%), as at 30 deg. The force at the node the fit was scored at
is essentially unchanged (16.2 kcal/mol/Å ridged, against 15.2 at 30 deg), so
**the node forces are not what moved** — which is consistent with the alias
being a *between-node* defect, exactly as item 9b argued when it computed the
node torque.

### 48 replicas, because one trajectory cannot resolve 10%

Every published sustained number in items 9 and 9b is one 10 ps replica at
index 0. That is plenty to say "3.9e12 K is not a seed effect" and not enough
to compare two means 30 K apart. `sustained_replica` gained a `replica=`
argument (default 0 = the published protocol) and `md_extension.py` a
`--replicas N` flag (default 0 = off, so every other molecule's output is
unchanged).

| leg | mean ± sd (K) | ratio | min / max of the means | outside the 15% band | worst instantaneous T |
|---|---|---|---|---|---|
| GAFF2 (both runs) | 288.0 ± 19.1 | 0.960 | 254.4 / 330.7 | **1/48** | 567.9 |
| raw, 30 deg | 332.5 ± 16.0 | 1.108 | 304.7 / 362.1 | 11/48 | 949.1 |
| raw, **24 deg** | 372.7 ± 48.3 | **1.242** | 283.6 / 450.7 | **32/48** | **2142.1** |
| ridged, 30 deg | 322.1 ± 20.3 | 1.074 | 293.0 / 366.3 | 8/48 | 952.3 |
| ridged, **24 deg** | **309.9 ± 17.8** | **1.033** | 267.0 / 362.1 | **1/48** | **659.9** |

Paired on the RNG stream (same seed, same start geometry, same topology, so
the pairing is exact):

| paired difference | mean | sd | t (n = 48) |
|---|---|---|---|
| ridged 24 − ridged 30 | **−12.2 K** | 25.1 | **−3.37** |
| raw 24 − raw 30 | **+40.3 K** | 47.5 | **+5.87** |
| ridged 24 − GAFF2 | +21.9 K | 19.8 | +7.64 |
| ridged 30 − GAFF2 | +34.1 K | 28.4 | +8.31 |

So the 24 deg ridged export is **significantly cooler than the 30 deg one**,
**significantly warmer than GAFF2 still**, and **inside the band on every
statistic**: mean ratio 1.033, 1 replica of 48 outside the band — the same
rate as GAFF2 itself, whose coldest replica (254.4 K) also misses the band.
The ±15% band on a 10 ps mean of a 19-atom gas-phase molecule is about as wide
as the thermostat's own replica spread, which is worth knowing before any
future verdict is read off a single run.

## 6. 30 vs 24 deg, and the verdict

| quantity | 30 deg | 24 deg | better? |
|---|---|---|---|
| nodes (cost) | 144 | 225 (+56%) | — |
| aliased periodicities in the basis | n = 6 | none | **yes** |
| unconstrained `PK*abs(sin PHASE)` | 2.4543 | **0.0000** | **yes** |
| summed `n = 6` PK (ridged export) | 50.861 | **1.270** | **yes** |
| mirror violation RMS / max | 0.4805 / 3.121 | 1.0049 / 9.756 | **no** |
| defective nodes | 2/144 | 5/225 | **no** |
| GAFF2 baseline RMSE | 1.9104 | 2.7501 | — (different grid) |
| `shared` floor, ridge off | 0.6591 | 0.7979 | no |
| …without the defective nodes | 0.6539 | **0.5113** | **yes** |
| *(as published, superseded greedy definition)* | *0.7806 / 0.8235* | *0.8484 / 0.5362* | |
| CV RMSE of the exported fit | 1.0778 | **0.9792** | **yes** |
| raw cancellation ratio | 11.68 | 18.39 | **no** |
| ridged cancellation ratio | 9.63 | 9.42 | ~ |
| ridged max abs PK | 48.46 | **41.11** | **yes** |
| ridge selected | 1e-5 | 1e-4 | no (10x stronger) |
| **ridged sustained mean (replica 0)** | **354.1 K (1.18)** | **320.6 K (1.07)** | **YES** |
| ridged sustained mean (48 replicas) | 322.1 (1.074) | **309.9 (1.033)** | **yes, t = −3.37** |
| ridged replicas outside the band | 8/48 | **1/48** | **yes** |
| ridged worst instantaneous T | 952.3 K | **659.9 K** | **yes** |
| **raw sustained mean (replica 0)** | 352.0 K (1.17) | **418.9 K (1.40)** | **NO** |
| raw replicas outside the band | 11/48 | **32/48** | **NO** |

**Did the step fix it?**

> **Partly, and the part it fixed is the part that ships.** The 24 deg step
> removes the alias completely and flips the production (ridge-regularised)
> export from thermally unfaithful to faithful, by the same criterion on the
> same protocol: 354.1 K → 320.6 K at a 300 K target on the published
> protocol, 1.074 → 1.033 and 8/48 → 1/48 band exceedances over 48 replicas,
> with a paired improvement of 12.2 K at t = −3.37. It does **not** fix the
> unregularised fit, which gets significantly worse (+40.3 K, t = +5.87), and
> it does **not** fix the grid: the mirror-symmetry violation doubles. The
> aliasing diagnosis is therefore **supported but not isolated** — the
> mechanism is confirmed directly in the exported model (2.45 → 0.00 kcal/mol
> of unconstrainable amplitude; `n = 6` PK 50.9 → 1.3 summed), while the MD
> improvement rests on a grid whose reference error moved in the *opposite*
> direction to the result.

## 7. What got worse, or did not survive (mandatory)

1. **The mirror-symmetry guard.** 0.4805 → 1.0049 kcal/mol RMS, max 3.121 →
   9.756, defective nodes 2/144 → 5/225. `n_starts = 4` is worse at this step,
   not better. Nothing was tuned to hide this and the failing number is pinned
   by a test.
2. **The 24 deg floor is reference-limited.** Dropping the defective nodes
   moves it by **36%** against **0.8%** at 30 deg, so the grid supports paired
   comparisons but no absolute claim below ~1 kcal/mol. Its `NOISE_FLOORS`
   entry says `do_not_resolve_below_kcal = 1.0`. *(Published as 37% against
   +5%, against the superseded greedy floors.)*
3. **The raw `shared` export is worse in every way**: RMSE 0.7806 → 0.8484,
   cancellation 11.7 → 18.4, max PK 68.1 → 143.4, sustained 352.0 → 418.9 K,
   worst instantaneous 820 → 2142 K, 11/48 → 32/48 replicas outside the band.
4. **The ridge costs more accuracy here**: 0.8484 → 1.0183 (−0.17 kcal/mol)
   against 0.7806 → 0.7875 (−0.007) at 30 deg, with a 10x stronger penalty.
5. **The fitted amide minimum is displaced from planarity.** In the sustained
   run the 24 deg legs sit at C-C-N-C ≈ −150 ± 4 deg (ridged) rather than at
   ±180, where GAFF2 and the 30 deg legs sit. The exported model holds the
   torsion rigidly (std 4.0 deg, no basin change in 10 ps) but about 30 deg
   off planar. This is a *new* observation about the 24 deg export and it is
   not an improvement; it is also not the question this item asked, and it is
   not pinned by a test beyond the raw numbers being recorded in the JSON.
6. **A published number is now known to be a tail draw.** Item 9b's 354.1 K
   for the 30 deg ridged export is 1.6 sd above that leg's own replica mean,
   which is inside the band. The *fact* that the 30 deg export is the worse of
   the two survives on 48 replicas; the binary "fails the criterion" does not,
   and §8 records it.
7. **A latent reproducibility trap, found while measuring, not fixed by
   re-measuring.** `check_grid.mirror_pairs` computed its dropped-node floor
   with a bare `FitSettings()`, i.e. with `ridge_auto=True` (the production
   default), while `floors()` uses `gtfit.FLOOR_SETTINGS_OVERRIDES` (penalty
   off). The two are not comparable, and the acetanilide numbers published in
   `item7_unseen_molecules.md` (0.8235 / 0.9571) are the ridge-off ones:
   recomputing that field today gives **0.9430 / 1.0832**. Verified not to be
   caused by this work — the pre-change checker gives 0.9430 too. A
   `..._unridged` field is added **alongside** the old one, the `acetanilide`
   JSON entry is patched additively (its branch-gap block, which needs the
   gitignored `fit` store, is preserved byte for byte), and a test pins both.
   **Had anyone regenerated `unseen_grid_checks.json`,
   `test_acetanilide_floor_is_basis_limited_not_reference_limited` would have
   failed with no change to the data.**

   **Resolved while this item was running** (coordinator, `8911955`, merged
   into this branch): the un-suffixed field *is* the ridge-off one, because it
   is a floor sensitivity and is only meaningful against a floor measured the
   same way; `_unridged` stays as an identical alias and the production-ridge
   variant moved to `_ridged`. The two grids added by this item were
   regenerated under that convention, so their un-suffixed numbers are 0.5362
   (24 deg / 4 starts) and 0.5325 (24 deg / 8 starts), with 1.1849 and 1.1862
   under `_ridged`. DESIGN records the rule.

## 8. Numbers that changed in published reports

Nothing previously published was recomputed into a different value. Two
entries are **qualified**, and one new grid is added.

| report | quantity | old | new | reason |
|---|---|---|---|---|
| `item9_md_populations.md` / item 9b data | acetanilide, ridged export, sustained 300 K mean | 354.1 K, **unfaithful** | unchanged as a single-replica measurement; **qualified**: 322.1 ± 20.3 K over 48 replicas, ratio 1.074 (inside the band), 8/48 replicas outside | one 10 ps replica cannot resolve a 10% difference of means; replica 0 is 1.6 sd into the upper tail. The *comparison* with 24 deg survives (paired t = −3.37); the absolute pass/fail does not |
| `item7_unseen_molecules.md` | acetanilide `floor_without_defective` (gaff / alias-free) | 0.8235 / 0.9571 | unchanged, **but** only reproducible as the ridge-**off** measurement; today's default `FitSettings()` gives 0.9430 / 1.0832 | `FitSettings.ridge_auto` defaults to True and `mirror_pairs` did not override it, unlike `floors()`. New `..._unridged` fields record the comparable pair |
| `validation.md`, `SUMMARY.md` | acetanilide grid, 30 deg | — | unchanged | the 30 deg grid, its floors and its frcmods were re-measured in this session and reproduce exactly (0.7806 / 0.7875 / 1.9104 / 2.4543, frcmods byte for byte) |
| (new) | `acetanilide24`: 24 deg grid, 225 nodes, mirror 1.0049 FAIL, `shared` floor 0.8484, GAFF2 2.7501, ridged export faithful at 320.6 K | — | — | this item |

The coordinator owns `CHANGES_PRE_AUDIT.md`, `SUMMARY.md`, `validation.md` and
`DESIGN.md`; none of them was edited here. DESIGN 3.9's recommendation (24 deg
is the coarsest alias-free step for the `gaff` basis) is confirmed by
measurement and the item 7 "recommendation, not acted on" is now acted on.

## 9. Code and tests

Additive throughout; no test was weakened or deleted.

* `benchmarks/unseen/molecules.py` — new `acetanilide24` entry (the dataclass
  is frozen, so a mutation was impossible anyway, and a copy keeps every 30
  deg number reproducible).
* `benchmarks/unseen/check_grid.py` — `alias_free_subset(step)` and
  `aliased_periodicities(step)` replace the hard-coded 30 deg constants, so
  the `alias_free` control leg and the unconstrained-amplitude total mean what
  they say at any step. At 30 deg both reduce to exactly the old values
  (verified by re-running the 30 deg grid: every published number reproduces).
  `alias_cost` additionally reports `n = 6` whatever the step. New
  `floor_without_defective_*_unridged` fields (§7.7).
* `benchmarks/md_populations/md_extension.py` — `amplitude_content()` (the
  `n = 6` content of an export whatever its step, since `alias_audit` is
  correctly silent at 24 deg), `sustained_spread()` and `--replicas N` (off by
  default), `NOISE_FLOORS["acetanilide24"]`, and
  `sustained_mean_over_target` / `thermostat_faithful_vs_target` in the
  verdict next to the existing GAFF2-referenced ratio.
* `benchmarks/md_populations/stability.py` — `sustained_replica(...,
  replica=0)`; the default is the published protocol.
* `tests/test_unseen_grids.py` —
  `test_the_30_deg_grid_aliases_n6_and_says_so` is **re-measured** as
  `test_each_grid_records_whether_its_own_step_aliases_the_basis`. It was
  parametrized over every grid in `unseen/` and asserted `clean is False`,
  which was true while every grid there was at 30 deg. The 30 deg assertions
  are kept verbatim in the aliasing branch (they still run for `acetanilide`
  and `glycol`); the new branch asserts the converse for an alias-free grid.
  Net coverage is higher: the old claim plus "an alias-free grid must record a
  clean report".
* `tests/test_acetanilide_24deg.py` — 20 new tests: the two molecules differ
  only in the step; the topologies are identical; DESIGN 3.9's alias-free step
  list; the grid is complete with no failed node; **the mirror guard fails and
  by more**; the worst defect is beyond the generator's own branch gap; the
  floor is reference-limited unlike the 30 deg one; the ridge-off sensitivity
  is the published number; zero unconstrained amplitude; the `n = 6` collapse;
  the ridged export is faithful and the raw one is not; the GAFF2 control is
  identical; nothing left for the de-alias probe; the 48-replica spread, the
  paired t, the single-replica caveat, the halved worst excursion; and that
  the published 30 deg MD numbers reproduce.

Suite: **906 passed, 2 skipped, 0 failed** (from 879 / 2: +20 new tests and +7
parametrizations over the new grid). Everything that reads a measurement reads
it from `reports/data/` and skips when it is absent; the arithmetic tests need
no optional dependency.

## 10. What this does not settle

* **Whether 24 deg would fix the other three molecules** — they do not need
  fixing (butanol, ccssco and glycol are already faithful), but their exports
  carry aliased `n = 6` content too, so their numbers are also blind to it.
* **Whether the branch defect can be fixed at all through the shipped
  interface.** It cannot, today: the store is append-only, `--resume` skips
  targets it already holds, and the CLI accepts no explicit target list, so
  there is no way to recompute the 5 bad nodes with more starts (item 7
  finding, unchanged). Five nodes of 225 are worth ~2 minutes of compute and
  are unreachable.
* **Whether `n_starts = 8` or a higher `--grid-step` with more starts would be
  the better trade.** Not measured. The 24 deg grid cost 248 s at 9 workers;
  `n_starts = 8` at 24 deg would cost ~500 s and is the obvious next
  experiment.
* **The displaced amide minimum of the 24 deg export** (§7.5). Recorded, not
  explained.

---

## 11. Follow-up: can the branch defect be fixed? (`n_starts = 8`)

Section 7.1 leaves the grid failing the mirror guard, which is what keeps the
alias and the branch error confounded. The direct lever is more conformer
starts, so the same grid was rebuilt at `n_starts = 8`:

```bash
$PY -m parametrizani2 fit --smiles "CC(=O)Nc1ccccc1" \
    --dihedrals "0,1,3,4;1,3,4,5" --grid-step 24 --mode grid-random \
    --seed 20261124 --n-starts 8 --max-points 300 --n-min 100000 \
    --batch-size 8 --workers 9 --out work/item7/acetanilide24s8
```

### Why the other lever was not used

`--conformer-strategy warm` is **not** the alternative it looks like. It
*replaces* multi-start, and `conformers.py`'s own table measures it as a trap:
near-zero hysteresis while reproducibly on the wrong branch, with a
target-dependent offset (sd 0.538, max 1.720 on butanol) that the fitted
global constant therefore cannot absorb. The policy that scores **best** in
that table — warm start as an *extra* member, "warm + (a)x4", 0.000 kcal/mol
on `ring_mixed` — needs `make_generator(include_warm_start=True)`, and **the
CLI cannot ask for it on an acyclic molecule**: `include_warm_start="auto"`
resolves to `ctx.has_ring_torsion`, which is `False` for acetanilide
(measured), and no flag overrides it. That is an item-7-class gap: the best
conformer policy the project has measured is unreachable through the
documented interface for every molecule without a ring torsion.

### A prediction, recorded before the result

The five defective nodes of the 4-start grid, with the branch gap the
generator recorded at each **and at its mirror partner**:

| row | target (deg) | mirror excess | own gap | mirror partner's gap |
|---|---|---|---|---|
| 55 | −108, 60 | 1.0136 | 0.0 | **1.0136** |
| 64 | −84, −84 | 4.1264 | 0.0 | **4.1264** |
| 88 | −60, 132 | **9.7559** | 0.0 | **0.0** |
| 193 | 108, 132 | 0.6003 | 0.0 | 0.0 |
| 217 | 156, −12 | 0.0856 | 0.0 | 0.0 |

Two distinct failure modes, and the distinction predicts what more starts can
do:

* **rows 55 and 64 — recoverable.** The mirror partner's branch gap equals the
  mirror excess *exactly*, so a fresh embed at that target does reach the
  lower branch; 4 starts found it on one side of the mirror and not on the
  other. More starts should fix these.
* **rows 88, 193, 217 — blind.** Both members of the pair record a gap of
  0.0, i.e. all eight starts across the pair converged to the same branch.
  The lower branch is not in ETKDG-plus-restrained-MMFF's reach at those
  targets at all, so this is a basin-of-attraction problem rather than a
  sampling-density one and more starts of the same kind need not help.

This also explains why **nothing in the shipped diagnostics can find the
defect**: `branch_gap` is informative at the *good* member of a discordant
pair and identically zero at the *bad* one. Acting on `branch_gap` would
flag the node that is already right. Only the mirror test sees the node that
is wrong — and it needs no reference recomputation, which is the argument for
making it a shipped guard rather than a benchmark script.

The blind group carries **84.1% of the mirror variance** (row 88 alone is
84%). So, quantitatively:

* if `n_starts = 8` fixes only rows 55 and 64, the mirror RMS falls 1.0049 →
  **≈0.92 and still fails** the 0.178 limit;
* only fixing row 88 as well brings it near zero.

### The result: the prediction was wrong on all five nodes, inverted

| row | mirror excess, 4 starts | predicted | **measured at 8 starts** |
|---|---|---|---|
| 55 | 1.0136 | fixed | **still 1.0136** — unchanged to 4 decimals |
| 64 | 4.1264 | fixed | **still 4.1264** — unchanged to 4 decimals |
| 88 | 9.7559 | still bad | **fixed** |
| 193 | 0.6003 | still bad | **fixed** |
| 217 | 0.0856 | still bad | **fixed** |

Mirror RMS 1.0049 → **0.4006** (predicted ≈0.92), defective nodes 5 → **2**.

**The error in the reasoning, stated so it is not repeated: reachability is a
property of the target, and the mirror partner is a different target.** That a
fresh embed finds both branches at `−phi` says nothing about whether it can at
`+phi`. A gap of 0.0 at *both* members means "4 draws were not enough", which
is what row 88 proves — and rows 55 and 64 refute the converse: there 8 draws
are not enough either, and their energies are bit-identical to the 4-start
run, so the four extra draws all landed in the same basin. Those two are a
basin-of-attraction wall, not a sampling-density shortfall.

### What the grid gained

| | 24 deg, 4 starts | **24 deg, 8 starts** |
|---|---|---|
| wall time (9 workers) | 248 s | 545 s |
| mirror RMS (limit 0.178) | 1.0049 **FAIL** | **0.4006 FAIL**, below the 30 deg grid's 0.4805 |
| mirror max / defective nodes | 9.756 / 5 | **4.126 / 2** |
| GAFF2 baseline RMSE | 2.7501 | 2.6294 |
| `nominal` floor | **1.7352** | **1.5760** |
| consistent `shared` floor (ridge off) | **0.7979** | **0.5355** — the best on this molecule |
| …without the defective nodes | **0.5113 (−0.29)** | **0.5097 (−0.03)** |
| aliased content | 0.0000 | 0.0000 |

**The last row is the one that restores the grid's usefulness.** The 4-start
grid's floor was reference-limited, so it supported no absolute claim below
~1 kcal/mol. The 8-start grid's floor moves by 0.05 when its two bad nodes are
dropped — basis-limited, like the 30 deg grid — while being 0.20 kcal/mol
*lower* than the 30 deg floor in absolute terms. It is still not a clean grid.

### What the force field gained

48 replicas per leg, same protocol throughout:

| leg | cancel | max PK | ridge | maxF@node | sustained mean ± sd | ratio | outside band |
|---|---|---|---|---|---|---|---|
| GAFF2 | — | — | — | 0.128 | 289.1 ± 19.3 | 0.964 | 1/48 |
| raw, 30 deg | 11.7 | 68.1 | 0 | 14.43 | 332.5 ± 16.0 | 1.108 | 11/48 |
| raw, 24 deg / 4 | 18.4 | 143.4 | 0 | 16.87 | 372.7 ± 48.3 | 1.242 | 32/48 |
| raw, **24 deg / 8** | 17.5 | 139.8 | 0 | **2.474** | **310.1 ± 17.2** | **1.034** | — |
| ridge, 30 deg | 9.63 | 48.5 | 1e-5 | 15.15 | 322.1 ± 20.3 | 1.074 | 8/48 |
| ridge, 24 deg / 4 | 9.42 | 41.1 | 1e-4 | 16.19 | 309.9 ± 17.8 | 1.033 | 1/48 |
| **ridge, 24 deg / 8** | **4.06** | **15.0** | 1e-3 | **3.415** | **292.2 ± 13.1** | **0.974** | **0/48** |

Three firsts on this molecule:

1. **The cancellation ratio clears the threshold rather than dodging it.**
   `cancellation_warn` is 10, and every previous acetanilide export sat *just
   under* it after regularisation (9.63, 9.42). This one is 4.06, with
   `max |PK| = 15.0` against 48.5 and 41.1.
2. **The node force is in GAFF2's régime**, 3.4 kcal/mol/Å against 0.13,
   where both 4-start exports sat at ~16.
3. **The unregularised export is thermally faithful too** (1.034), for the
   first time on this molecule — and the ridged leg is now the *coldest* of
   the three and statistically indistinguishable from GAFF2.

## 12. The branch defect is exactly repairable, by reflection, for free

`benchmarks/ground_truth/mirror_repair.py`. For a molecule with no
stereocentre, negating one Cartesian component maps a conformer onto a
conformer of the **same** molecule, and:

* every dihedral changes sign, so a geometry relaxed at `+phi` becomes one at
  `−phi` with no optimization and no reference call;
* ANI-2x's atomic environment vectors are built from interatomic distances and
  angles, both reflection-invariant, so the energy is unchanged;
* the reflected geometry is already a stationary point of the constrained
  optimization at the mirrored target.

So the lower branch found at one member of a discordant pair transfers to the
other **by arithmetic**. Measured with ANI-2x single points on the
reflections:

| grid | discordant pairs | mirror RMS | excess removable | worst node |
|---|---|---|---|---|
| acetanilide, 30 deg | 2 / 70 | 0.4805 | 5.7439 | 3.1209 |
| acetanilide24, 24 deg / 4 | 5 / 112 | 1.0049 | 15.5818 | 9.7559 |
| acetanilide24s8, 24 deg / 8 | 2 / 112 | 0.4006 | 5.1400 | 4.1264 |
| glycol (passes the guard) | **0** / 860 | 0.0001 | 0.0000 | — |

The reflected dihedrals hit the defective node's target to **3.3e-06 deg**,
and the single point on the reflection equals the stored mirror energy to a
**constant** +0.0705 kcal/mol with a spread of **1e-06** across every node of
every grid. A constant offset is this script's unit constant against the
generator's and cancels in every relative energy, so the agreement *is* the
proof. glycol, which passes the guard, correctly has nothing to repair — the
control for a tool that must not "fix" good data.

**This is strictly better than more starts for the residual nodes**: rows 55
and 64 are exactly the two that 8 starts could not reach (545 s of compute),
and reflection fixes both at zero cost, because reachability at the *mirror*
target is precisely what it exploits.

**Two things it deliberately does not do.** `--apply` writes a new file beside
the grid and never over it, because a repaired grid is mirror-symmetric **by
construction** and the guard is then no longer an independent check on it — so
the pre-repair violation stays the only honest statement of reference quality,
and the caveat plus the warning that `geom_ref` no longer matches `e_ref` at a
repaired row go into the metadata. And it does not decide whether a repaired
grid should be used: that is the coordinator's call, and this makes the
repair, its cost and its caveat measurable so the call can be made on numbers.
**Nothing was applied.**

## 13. Revised verdict after the follow-up

> **The fix for acetanilide is both halves together: an alias-free step *and*
> enough starts.** Either alone leaves it broken. 30 deg with 4 starts is
> unfaithful (1.074 of target, 8/48 replicas out of band). 24 deg with 4
> starts fixes the shipped export (1.033) but makes the raw export *worse*
> (1.242) and doubles the grid's mirror violation. 24 deg with 8 starts gives
> **both** legs faithful (1.034 raw, 0.974 ridged; 1/48 and 0/48 out of
> band — **corrected**, audit M 5.2: this said 0/48 for both, but the raw
> leg has a replica at 356.01 K = 1.187 of target), a
> cancellation ratio of 4.06 that clears the warning threshold for the first
> time, node forces in GAFF2's régime, the lowest floor measured on this
> molecule (0.5807), and a mirror violation below the 30 deg grid's — though
> still above the guard's limit, which the reflection repair of §12 would
> close exactly and for free.

Cost of the whole recipe at d=2: **545 s at 9 workers**, against 452 s for the
original 30 deg / 4-start grid.

## 14. Closing the gaps: is the alias elsewhere, and is the repair worth adopting?

### Every committed export, audited for aliased content

| molecule | step | worst `PK*abs(sin PHASE)` over its legs | verdict |
|---|---|---|---|
| butane | 10 deg | **0.0000** | alias-free step |
| butanol | 15 deg | **0.0000** | alias-free step |
| ccssco | 20 deg | **0.0000** | alias-free step |
| glycol | 30 deg | 0.0012 (torque 0.007) | aliases `n = 6`, amplitude negligible |
| **acetanilide** | **30 deg** | **2.4543 (torque 14.73)** | **the only real case** |
| acetanilide24 / 24s8 | 24 deg | **0.0000** | alias-free step |

**The alias was confined to acetanilide**, and now to nothing. 10, 15 and 20
deg are all in DESIGN 3.9's clean list, so the three development molecules
never had the problem. glycol's step *does* alias `n = 6`, but its fit barely
uses that term, so the step costs it nothing measurable. acetanilide at 30 deg
was the only place an aliasing step met large `n = 6` amplitudes — which is
exactly why it was the only molecule whose MD failed. Pinned by
`test_the_alias_is_confined_to_acetanilide`, which recomputes it from the
committed frcmods.

### What the repair would buy the fit (in memory; nothing was written)

`mirror_repair.py --fit-effect`, all floors with the ridge off:

| grid | pairs | GAFF2 baseline | `shared` floor | `nominal` floor |
|---|---|---|---|---|
| acetanilide, 30 deg | 2 | 1.9104 → 1.8524 | 0.6591 → **0.6690** | 1.6125 → 1.5843 |
| acetanilide24, 24/4 | 5 | 2.7501 → **2.6166** | 0.7979 → **0.5195** | 1.7352 → 1.5636 |
| acetanilide24s8, 24/8 | 2 | 2.6294 → 2.6164 | 0.5355 → **0.5142** | 1.5760 → 1.5634 |

*(Re-measured at the corrected floor definition; both sides of every arrow are
floors. Published: `0.7806 → 0.8688`, `0.8484 → 0.5716`, `0.5807 → 0.5593` and
`1.6264 → 1.6011`, `1.7688 → 1.5713`, `1.5821 → 1.5710`.)*
| glycol (clean) | 0 | ±0.0000 | ±0.0000 | ±0.0000 |

Two readings, and the second is the uncomfortable one.

1. **The repair is a cheap substitute for doubling the starts.** Repairing the
   4-start grid puts its `shared` floor at 0.5716 and its GAFF2 baseline at
   2.6166 — within 0.05 kcal/mol of where the 8-start grid sits (0.5807,
   2.6294). A reflection recovers what 545 s of extra ANI optimizations
   bought. For any **achiral** molecule that is the better trade, and it is
   the recommendation this item ends on.
2. **Correcting the 30 deg reference makes its floor worse — but by +0.0099,
   not the +0.0882 published** (see the floor-definition banner at the top).
   As published, 0.7806 →
   **0.8688**. The two defective nodes sat where an additive basis wanted
   them, so the published 0.7806 was flattered by its own reference error —
   same direction as the node-dropping sensitivity (0.8235) and larger,
   because repairing uses the corrected value instead of discarding the node.
   It invalidates nothing; it bounds what 0.7806 means. GAFF2's baseline and
   the `nominal` floor both *improve* under the same correction, so the
   surface did become more self-consistent — it is the `shared` basis that
   loses its lucky nodes.

glycol is the control: a clean grid gets exactly zero change in all three
floors, so the tool cannot be "fixing" good data.

### What is still missing

* **No repaired grid has been adopted or run through MD.** The fit effect is
  measured; the force field that would come out of a repaired grid is not.
  That is one `--apply`, one export and one MD run away, and it is held back
  deliberately because adopting a symmetry-repaired grid spends the mirror
  guard (§12) and is the coordinator's decision.
* **d = 3 at 24 deg is untested.** `15^3 = 3,375` nodes at 8 starts is ~2.5 h
  at 9 workers on glycol, and glycol needs nothing fixed — but the project's
  d=3 evidence would be stronger for it.
* **The displaced amide minimum** (§7.5) is recorded and unexplained.
* **The best conformer policy is still CLI-unreachable** for acyclic
  molecules (§11), which is an interface gap rather than a measurement gap.

## 15. Audit response — what the independent audit broke, and what I did

Audit of `pre-audit-fixes@a9b9f7b`, branch `audit`, auditor M's scope covers
this fragment. **Verdict accepted in full.** Reproduction of everything below:
`python benchmarks/md_populations/md_extension.py --molecule <m> --replicas 12
--sweep-replicas 12 --out reports/data/item9d_md_<m>_eqsweep.json`.

### 15.1 Finding 18 — the blocking one. CONFIRMED, and it retracts my MD claims

The auditor measured the equilibration dependence with OpenMM `LangevinMiddle`
(BAOAB) — deliberately a different integrator — and wrote that *"a re-run of
§4.2 inside the project's own ASE harness would settle it beyond argument, and
I did not do that (the brief forbids using `benchmarks/**` as an
instrument)."*

**That re-run is now done, inside this project's harness.** acetanilide 30
deg, leg minus GAFF2 in K, 12 replicas paired on the replica seed, 10 ps
production, sweeping *only* the equilibration length:

| equilibration | ridged: auditor | ridged: project harness | raw: auditor | raw: project harness |
|---|---|---|---|---|
| **0.5 ps** (published) | **+38.1** | **+32.5 (t = +3.79)** | **+43.5** | **+40.8 (t = +7.04)** |
| 2 ps | +15.5 | +8.0 (+0.99) | +11.1 | +7.8 (+1.40) |
| **5 ps** | **+4.9** | **+7.5 (+0.94)** | **−0.3** | **+0.5 (+0.07)** |
| 10 ps | +2.7 | +4.7 (+0.54) | +5.9 | +8.5 (+1.14) |

Two independently written harnesses, two different integrators, agreement
within the replica spread at every point. **Finding 18 is confirmed beyond
argument.** Band exceedances over 12 replicas go 2/12 (ridged) and 3/12 (raw)
at 0.5 ps to **0/12 for both at 2 ps and 5 ps**.

**Withdrawn:** (1) "acetanilide FAILS the MD check, and the ridge does not fix
it"; (2) "24 deg flips the shipped export from unfaithful to faithful"; (3)
"it takes an alias-free step **and** enough starts" *as an MD result*. The
−12.2 K / `t = −3.37` paired arithmetic is exact and reproduces, but the
quantity it compares is start-geometry strain at the node geometry, which is
gone by 5 ps. There was no MD defect for 24 deg to fix.

**Fixed in code, so it cannot recur:** `stability.ladder_settings` had `0.5`
hardcoded. It is now a parameter threaded through `temperature_ladder`,
`sustained_replica`, `sustained_spread` and `run_molecule`, with
`DEFAULT_EQUILIBRATION_PS = 5.0` as the new default and
`PUBLISHED_EQUILIBRATION_PS = 0.5` kept as a named constant so every published
number stays reproducible by a one-line change. New `equilibration_sweep()`
and `--sweep-replicas N` make the dependence a first-class measurement rather
than something to rediscover. Every ladder and sustained result now records
its own `equilibration_ps`.

### 15.2 Four factual errors, corrected in place and marked

| audit | error | correction |
|---|---|---|
| M 5.2 | the summary box said **0/48 out of band for both legs** at 24/8 | the raw leg is **1/48** (one replica at 356.01 K = 1.187 of target). Corrected at §13 and in the §11 table |
| M 2.3c | §3's 30 deg column paired the **raw** export's sine content (2.4543) with the **ridged** export's node torque (14.38) | both legs now listed separately: raw 2.4543 / torque **14.73**, ridged 2.3967 / torque 14.38 |
| M 2.3d | "the 10-16 kcal/mol `n = 6` terms were **an artefact of the alias**" | does not generalise: at 24 deg with 8 starts the raw export puts **13.65** kcal/mol back into `n = 6` (max 4.58). The collapse to 1.27 was a property of that fit. What the step guarantees is that the amplitude is **identifiable**, not that it is small |
| M 2.3a | "all **16** committed frcmods" | 16 is the number of *fitted exports*; **27** `.frcmod` files are git-tracked. The auditor checked all 27 and the conclusion is unchanged |

### 15.3 Two claims weakened, not withdrawn

**"`PK*abs(sin PHASE)` is zero at every node, so neither fitted nor scored"**
is false at the 0.07 kcal/mol level, and the auditor's version is the sharper
one. The design matrix and the score both use the **achieved** relaxed angles,
which miss their node by up to 2.18 deg on acetanilide, so the sine half is
*weakly* constrained rather than unconstrained: evaluated over the real
achieved angles of the 144-node grid it carries **RMS 0.0745, range 0.3383
kcal/mol**, i.e. 9.5% of the 0.7806 floor. Tiny leverage against a 16 kcal/mol
amplitude is a better statement of the pathology than zero leverage. (§7a of
`validation.md` already says "no rank loss — the design matrix uses achieved
angles"; this fragment did not.)

**The 24/8 run is not the same controlled experiment as the 24/4 one.** The
bit-identical-GAFF2 argument of §1 covers 30 deg against 24 deg/4 starts, and
the auditor verified it is *exactly* true there (all 48 GAFF2 replica means
identical, Δ = 0.00 ± 0.00) — the test in this item asserts that pair only.
The 8-start grid has its own node-0 relaxed geometry, so its GAFF2 baseline
differs (2.6294 against 2.7501 RMSE, GAFF2 Δ = +1.09 ± 22.01 K, t = 0.34).
Small, but it is a different control and the fragment should not have implied
otherwise.

### 15.4 Finding 11 reproduced here, on a *committed* molecule

The auditor found that a `shared` export writes frcmod records for quartets
`mm` never zeroed, flattening guaiacol's benzene ring. **It reproduces on
acetanilide through the documented `fit` command**, and acetanilide is one of
this project's own grid molecules: `work/item7/acetanilide24s8/updated.frcmod`
carries explicit `0.0000` records for `ca-ca-ca-ca`, `ca-ca-ca-ha`,
`ha-ca-ca-ha` and `ha-ca-ca-ns` — **a flat benzene ring** — because the CLI
builds the MM engine with the whole `TorsionInventory` while `mm.py` zeroes
only the driven central type bonds.

**The MD legs of this item are not affected**, and now say so by test:
`forcefield._export` passes the consistent type-level instance list with
`zero_scope="central_bond"`, so no ring quartet appears in any of the six
committed acetanilide exports. Both halves are pinned —
`test_the_md_exports_do_not_zero_the_benzene_ring` and
`test_the_cli_export_does_zero_the_benzene_ring`.

### 15.5 What survives the audit, unchanged

Everything model-level, which is the part that never depended on MD:

* the **aliasing arithmetic** — the auditor re-derived the `n*h ≡ 0 (mod 180)`
  rule, measured design-matrix ranks against DESIGN 3.9's predicted column
  loss (**exact** at 15/20/24/30/36/40/45/60 deg, d=1 and d=2), and reproduced
  2.4543 / 14.7257 and the per-step table to the last digit;
* **"the alias was confined to acetanilide"** — confirmed across all 27
  tracked frcmods, not just the 16 I checked;
* the `n = 6` **collapse 16.5308 → 1.0376** — confirmed exactly;
* every **grid-quality** number: mirror violations 0.4873 / 1.0071 / 0.4015 by
  the auditor's own measure against my 0.4805 / 1.0049 / 0.4006 (they count
  non-self pairs), maxima and bad-pair counts **identical**;
* the **reflection repair**: "lands within 0.05 kcal/mol of the 8-start grid"
  confirmed (0.0091 / 0.0128 / 0.0108), "correcting the 30 deg reference makes
  its floor worse 0.7806 → 0.8688" confirmed exactly, glycol control 0.0000,
  and *nothing was applied* — verified independently;
* the committed `e_ref` surface itself, re-evaluated with TorchANI 2.8.0:
  **RMS 2.5e-07 kcal/mol** against the stored values;
* the paired statistics, recomputable from the committed per-replica data:
  −12.22 ± 25.11 K, `t = −3.370`, 8/48 → 1/48, 292.24 ± 13.14, `z = +1.57`.

The auditor's closing note on provenance — *"the fragments are unusually well
backed: every headline number I looked for is in `reports/data`"* — is the one
part of this item I would not change.

### 15.6 Not mine to fix

Flagged for the coordinator, outside this item's scope: the butane auto-ridge
row has no committed frcmod or JSON behind it (M 5.1); DESIGN §3.8a's
cancellation table disagrees with the committed data in six cells (M 3.1);
`cancellation_ratio` is not invariant under splitting an exported line in two,
so it is not a well-defined diagnostic (M 3.2) — which also means **the "4.06
clears the threshold" claim in §11 is a statement about a reparametrisable
quantity**, and should be read as such; and "thermostat-faithful" is only ever
evaluated at 300 K, which M 4.3 shows is the least sensitive place to look.

### 15.7 All three grids swept: there was never an MD defect on this molecule

The sweep run on every acetanilide grid, leg mean minus GAFF2 mean in K with
the paired `t`, 12 replicas, 10 ps production:

| grid | leg | eq 0.5 ps | eq 2 ps | eq 5 ps | eq 10 ps |
|---|---|---|---|---|---|
| 30 deg / 4 | raw | **+40.8 (+7.04)** | +7.8 (+1.40) | +0.5 (+0.07) | +8.5 (+1.14) |
| 30 deg / 4 | ridged | **+32.5 (+3.79)** | +8.0 (+0.99) | +7.5 (+0.94) | +4.7 (+0.54) |
| 24 deg / 4 | raw | **+88.9 (+6.79)** | +17.6 (+2.20) | +2.6 (+0.39) | +11.7 (+1.81) |
| 24 deg / 4 | ridged | **+19.4 (+2.88)** | +3.9 (+0.60) | −0.4 (−0.06) | +5.8 (+0.81) |
| 24 deg / 8 | raw | **+22.4 (+5.86)** | +2.8 (+0.59) | −2.1 (−0.45) | +7.6 (+1.84) |
| 24 deg / 8 | ridged | +1.7 (+0.23) | −0.2 (−0.04) | −2.1 (−0.37) | +1.5 (+0.29) |

Replicas outside the 15% band, 0.5 ps → 5 ps:

| grid | GAFF2 | raw | ridged |
|---|---|---|---|
| 30 deg / 4 | 1/12 → **0/12** | 3/12 → **0/12** | 2/12 → **0/12** |
| 24 deg / 4 | 1/12 → **0/12** | 10/12 → **0/12** | 0/12 → **0/12** |
| 24 deg / 8 | 0/12 → **0/12** | 1/12 → **0/12** | 0/12 → **0/12** |

**At 5 ps every leg of every grid is within −2.1 to +7.5 K of GAFF2, every
paired `|t| < 1`, and every leg has 0/12 replicas outside the band.** All six
acetanilide exports are thermally faithful. The molecule never had an MD
defect, so §13's "both halves of the fix are needed" has no MD content left.

**What the 0.5 ps protocol was actually measuring, and it is a real
quantity.** The artefact ranks exactly with the force the export exerts at the
stored node geometry — 24/4 raw pulls 16.87 kcal/mol/Å and shows +88.9 K;
30 deg ridged pulls 15.15 and shows +32.5; 24/8 ridged pulls 3.415 and shows
+1.7. So the measurement was a (noisy, 10 ps, 12-replica) proxy for **how far
the exported potential's minimum sits from the reference geometry it was
fitted at**. That is worth knowing and the node force measures it directly,
cheaply and without a thermostat. It is not thermal fidelity and must not be
reported as it. The ordering of exports this item found — 24/8 gentlest at the
node — survives as a statement about node forces; a test pins the ordering and
its mechanism.

### 15.8 Audit finding 2, and two of my own numbers that were wrong

**The reference noise floor was quoted on the wrong surface, and this item
inherited the error.** The published floors are RMSEs of `delta - correction`
where `delta = e_ref - e_mm` is the quantity the fit minimises; the noise
floor was quoted on `e_ref` alone. Reproduced independently (my measurement
against the auditor's, mirror-symmetry RMS in kcal/mol):

| surface | mine | auditor |
|---|---|---|
| `e_ref` | 0.1249 | 0.1248 |
| `e_mm` | 0.5436 | 0.5432 |
| **`delta` — what is fitted** | **0.5442** | **0.5439** |

So the **d=3 floor on the fitted quantity is 0.54, not 0.12** — 4.4x the
quoted figure, against a published d=3 floor of 1.5006. The cause is that
`e_mm` is a *separate* restrained GAFF2 minimisation making its own branch
choice: `driver.PointComputer` hands it `positions`, not `geom_ref`, and the
multi-start winner was chosen for lowest `e_ref`. It is not prunable — 276
entries above 0.05, 113 needed for 90% of the variance.

Measured across every grid (`reports/data/mirror_by_surface.json`):

| molecule | `e_ref` | `e_mm` | `delta` |
|---|---|---|---|
| butane | 0.0000 | 0.0002 | 0.0002 |
| butanol | 0.0076 | 0.0013 | 0.0078 |
| **ccssco** | 0.1249 | **0.5436** | **0.5442** |
| acetanilide | 0.4873 | 0.0006 | 0.4872 |
| acetanilide24 | 1.0071 | 0.0006 | 1.0071 |
| acetanilide24s8 | 0.4015 | 0.0055 | 0.4016 |
| **glycol** | 0.0001 | 0.0002 | **0.0002** |

**Two `NOISE_FLOORS` entries this item wrote were wrong, in opposite
directions**, and both are corrected:

* **ccssco** quoted 0.1248 — `e_ref`'s violation — where the fitted quantity
  is **0.5442**. It was 4.4x too small.
* **glycol** was given ccssco's 0.1248 *by analogy* ("the d=3 reference noise
  floor measured on ccssco"). Glycol's own surfaces are clean to 0.0002, so
  that penalised it by **600x**. The analogy was the error: the two d=3 grids
  differ by orders of magnitude in reference quality, and assigning them one
  shared number hid that.

The acetanilide rows are unaffected — their `e_mm` is mirror-clean, so `delta`
and `e_ref` agree to 1e-4, and every acetanilide number in this fragment
stands.

**A caveat now enforced in code.** The mirror test is a *detector*: a small
violation bounds one class of reference error (an inconsistent branch choice
between mirror-image targets) and says nothing about error that is itself
mirror-symmetric. So `do_not_resolve_below_kcal` is floored at 0.05 however
clean the mirror test comes back — glycol's 0.0002 must not become a
resolution claim. A test enforces that for every entry.

### 15.9 Audit finding 11, fix (A): the CLI now fits the set `mm.py` zeroes

Decided by the coordinator as **(A)** — fit the consistent type-level instance
list — rather than (B), narrowing the export. The reason given is the one
worth recording: (B) would have created `E_fit != E_exported`, a **fourth**
instance of the error this audit already found three times (`nominal`
converging while `shared` ships; `cv_rmse` scored without the ridge the fit
uses; index-level zeroing against a type-level design matrix). (A) instead
*reduces* the number of distinct configurations in the project, which is the
root cause behind several findings rather than a single bug.

**What the measurement established before the change was made:** the defect
has exactly one source. Undriven quartets — a frcmod record replacing a GAFF
torsion `mm.py` never removed — by candidate instance list:

| instance list | butanol | ccssco | acetanilide |
|---|---|---|---|
| grid-stored (`refit` from a grid) | none | none | none |
| consistent type-level (**the published floors**) | none | none | none |
| whole inventory (fresh `fit` runs) | 2 | 4 | **7, incl. 5 ring** |

So **no published floor moves** — they already used the consistent set — and
the defect fired only on a fresh `fit` run, because the driver stores the
whole inventory as the point's instance list (item 7 finding 10).

**The subtlety that caught the first attempt, and is worth more than the fix.**
`SamplePoint.angles_instances` is keyed by **position in the instance list**
(DESIGN 5.2), relative to the list the MM engine was built with. Truncating
the list alone makes the fit assign the wrong measured angle to each parameter
set — and `build_fit_data` **refused** the length mismatch rather than
guessing, which is how it was caught within a minute. `cli._points_rekeyed_to`
re-keys the columns and returns `None` rather than a partially-remapped point
when it cannot; the caller then keeps the stored list and the finding-11 guard
reports any unfaithful export. That refusal is the project's own machinery
working as designed, and it is the reason this fix is trustworthy.

#### Every CLI-produced number that moved

On the acetanilide 24 deg / 8-start store, which is a fresh `fit` run's own
store and therefore the case the defect affected:

| quantity | before | after |
|---|---|---|
| parameter sets fitted | 13 | **6** |
| undriven quartets (the guard) | **7**, 5 of them ring | **0** |
| ring quartets written as explicit zeros | `ca-ca-ca-ca`, `ca-ca-ca-ha`, `ha-ca-ca-ha`, `ha-ca-ca-ns`, `hc-c3-c-o` | **none** |
| training RMSE | 0.7281 | **1.1969** |
| CV RMSE | 0.8945 | 1.4720 |

**The RMSE gets worse, and that is the correct direction.** The old fit had
seven extra parameter sets whose GAFF energy was still in `E_MM`, so it was
fitting energy it had no business fitting and exporting a flat benzene ring to
do it. A worse score from a correctly specified model is the item 5 argument
exactly: specification, not score. The new 1.1969 also sits close to the
0.5807/1.2155 raw/ridged floors measured for this grid in §11, which is the
consistency one would want.

**Unchanged, verified:** `refit --ground-truth` gives butanol 0.2660 / 0.2832
and ccssco 1.6886 / 1.6990 exactly as before, so the quickstart block
corrected earlier in this session stands. A grid's own stored list is already
the consistent set, and where the inventory carries no topology the reduction
cannot run and the stored list is kept — with a note saying so.

**No published floor moves.** This is the distinction a reader has to be able
to see: the *floors* held because they already used this set; what changed is
*CLI output on fresh runs*, which was the thing that was wrong.

### 15.10 Where this project was harder on itself than the evidence required

The audit counted six claims it refuted **in the project's favour**. This
remediation found three more, and they belong next to the failures rather than
under them — a write-up that lists only what was too generous is itself not
calibrated.

1. **glycol's reference noise floor was 600x too conservative** (§15.8). It
   was given ccssco's 0.1248 by analogy; measured on glycol itself, all three
   surfaces are clean to 0.0002, which makes it the cleanest grid in the
   project rather than one of the two noisy `d = 3` ones.
2. **The published floors are *favourable* draws, not pessimistic ones**, on
   three of five molecules — butane, butanol and acetanilide sit at the
   12th-14th percentile of their own row-order distributions (lower is
   better), and only ccssco and glycol at the 76th-78th. The stored order was
   not chosen, so this is not cherry-picking; but the common assumption that
   an arbitrary convention must cost you is wrong here.
3. **Audit finding 1 does not reach the item 7/9c grids at all.** The
   geometry-inconsistent scoring target is a property of the three
   development sidecars, which record `started_from: geom_mm`; the item 7
   sidecars are identity copies, so their `e_mm` and `geom_mm` come from one
   minimisation. The floors on those grids are geometry-consistent by
   construction, which is why the auditor measured finding 1 on three
   molecules and not five.

Set against the three corrections this remediation made **against** the
project — the MD retraction of §15.1, ccssco's noise floor being 4.4x too
small (§15.8), and the four factual errors of §15.2 — the honest summary is
that the write-up's error was not a direction. It was precision.

### 15.11 Audit finding 20: the d=3 "ceiling" is a schedule, and the probe's limit

**The published claim.** *"At d=3 the `shared` fit never comes within 0.1 of
its own floor at any budget tested — best 1.6485 against 1.5006, up to
N = 480 … a ceiling, not a schedule. This is new and unexplained."*

**Measured** (`benchmarks/validation/d3_learning_curve.py`, 3 seeds per
budget, every subset fit scored on the **whole** 5,832-node grid because a
subset fit judged on its own subset flatters itself; ridge off, so the target
is the published floor itself):

| N | RMSE best | gap to floor | within 0.1 |
|---|---|---|---|
| 240 | 1.6794 | +0.1808 | no |
| 360 | 1.6066 | +0.1080 | no |
| 480 | 1.6086 | +0.1100 | no |
| **600** | 1.5725 | **+0.0740** | **yes** |
| 720 | 1.5544 | +0.0558 | yes |
| 1000 | 1.5344 | +0.0358 | yes |
| 2000 | 1.5117 | +0.0131 | yes |
| 4000 | 1.5010 | +0.0025 | yes |
| **5832** | 1.4986 | **+0.0000** | yes |

> **RE-MEASURED 2026-12-06 and two numbers moved against this finding.** The
> floor is now the basis minimum (**1.4986**, not 1.5006; DESIGN 3.2a) and
> this curve is like-for-like with the floor by design — that is what
> "ridge off, so the target is the published floor itself" means, and the same
> argument applies to the term search — so the subset fits are full-basis too.
> The crossing moved **480 -> 600** and the closure is **no longer strictly
> monotone** (+0.0020 at N = 480). Details in the two bullets below, which are
> rewritten.

**Verdict, one line: it is still a schedule, not a ceiling — the gap closes
from +0.1808 to exactly 0.0000 at the full grid, and the published probe
stopped at N = 480, which is 8% of this grid.**

Two halves, because only one of them is sampler-independent:

* **The closure to zero is a property of the fit.** At the full grid the
  subset fit *is* the floor, which it must be — the two are the same
  quantity. Nothing about the sampler can change that, and it is what refutes
  "a ceiling". It is not strictly monotone any more: one step rises, N = 480
  by +0.0020 over N = 360, which is 1.1% of the 0.1808 total closure and is
  draw noise in a best-of-3 statistic — but it is measured and stated rather
  than smoothed.
* **The budget at which 0.1 is first crossed depends on the draw, and it is
  no longer the probe's own stopping point.** It is **N = 600**, 10% of the
  grid; at N = 480 the gap is +0.1100. So **"never within 0.1 at any budget
  tested" IS literally true at the budget the probe stopped at**, where this
  document previously said it was not. The probe's 1.6485 at N = 480 is still
  beaten by a uniform draw (1.6086), so the probe was still pessimistic about
  its own stopping point — by 0.040 instead of 0.062, and no longer across the
  threshold.

The auditor's independent curve has the same shape (+0.134 → +0.002 across
480 → 5832 against my +0.1100 → +0.0000) and is now close to mine at N = 480
rather than 0.05 above it, which is the expected consequence of both curves
forcing the full basis.

**One thing worth taking the other way.** The full basis is a *worse
estimator* at small N — 51 columns on 480 points overfits where the greedy
subset did not — which is exactly why 480 moved. That is positive evidence for
keeping `term_search="greedy"` as the **production** default while the
benchmark floor forces the full basis, and it is why the floor change was
confined to `gtfit.FLOOR_SETTINGS_OVERRIDES`.

**Why this matters beyond the one claim:** a probe's stopping point was
reported as a property of the method. That is the same error as reading a
0.5 ps equilibration transient as a force-field defect (§15.1), and it is the
third time in this remediation that an instrument's limit was mistaken for a
result — the other being the row-order lottery (§15.9's cross-reference to the
floors). The fix in all three cases is the same: state where you stopped. This
measurement does, in its own output: `largest_budget_measured` is the whole
grid, so there is no budget left for the curve to hide behind.

---

## 16. Items 3 and 4 re-measured (audit findings 5, 6, 7, 8, 9)

Taken on at the coordinator's request. All five are measured with **the
project's own harness** (`benchmarks/validation/joint_vs_separate_relaxed.py`)
and its own committed relaxed scans, so nothing here depends on the auditor's
instruments. New data: `reports/data/item4r_fair_{butanol,ccssco}.json`.

### 16.1 The published cells are triply superseded, and the grid says so

Read straight out of `joint_vs_separate_fair_butanol.json`:

| field | published value | what it means |
|---|---|---|
| `grid.geometry_strategy` | `rdkit-sequential` | the **single-template** grid, superseded by the multi-start rebuild |
| `grid_n_starts` | **1** | the cost model of finding 7 — a joint point costed as one reference call |
| `e_mm_zeroing` | `atom_indices` | the index-level zeroing item 5 established as misspecified |

plus `ridge_auto` landing a day after the data was committed (finding 6). So
four configuration changes separate the published cells from today's shipped
behaviour, three of them visible in the data file itself.

### 16.2 Finding 5 — the "258 points" is a survivor median, and the project recorded the survivors

**No re-measurement needed: the failure count is in the project's own JSON**,
under an explicit field name, next to the median that was published without
it. From `reports/data/convergence_summary.json`:

| molecule | mode / sampler | published median | failed | the median rests on |
|---|---|---|---|---|
| butanol | nominal/grid-random | 34.0 | 0 | 20 of 20 |
| butanol | nominal/sobol | 26.0 | 0 | 20 of 20 |
| butanol | shared/grid-random | 73.0 | 0 | 20 of 20 |
| butanol | shared/sobol | 60.0 | 0 | 20 of 20 |
| ccssco | nominal/grid-random | 211.5 | 4 | 16 of 20 |
| ccssco | nominal/sobol | 145.5 | 0 | 20 of 20 |
| ccssco | shared/grid-random | 283.0 | **18** | **2 of 20** |
| **ccssco** | **shared/sobol** | **258.0** | **11** | **9 of 20** |

The published 258 is the median of the **9 runs that attained the target**;
11 never did. Worse, the companion cell publishes 283 from **2 surviving runs
of 20**. Every butanol cell is clean, which is why the defect is invisible
from the d=2 side — the same blind spot as finding 12's and G-4's.

`n_within_0.1_failed` should be printed beside every median it qualifies, or
the medians should be reported as censored.

### 16.3 Finding 6 — the ridge rescues the *separate* side, not the joint side

Separate-protocol RMSE, held out, `shared` mode, published (ridge off) against
the rerun (today's defaults):

| molecule | protocol | published | rerun | rescued by |
|---|---|---|---|---|
| butanol | fixed_slice | 2.3650 | **0.7103** | +1.655 |
| butanol | relaxed_multistart_4 | 1.3215 | 1.0415 | +0.280 |
| butanol | relaxed_in_basin_4 | 2.2624 | 1.0657 | +1.197 |
| butanol | relaxed_singlestart | 3.1718 | **0.7438** | +2.428 |
| butanol | relaxed_v1_warm_start_chain | 3.0645 | **0.7457** | +2.319 |
| ccssco | fixed_slice | 4.2344 | 3.2508 | +0.984 |
| ccssco | relaxed_multistart_4 | 2.6592 | 2.5387 | +0.121 |
| ccssco | relaxed_in_basin_4 | 5.4345 | 2.9967 | +2.438 |
| ccssco | relaxed_singlestart | 4.6093 | 4.7971 | −0.188 |
| **ccssco** | **relaxed_v1_warm_start_chain** | **10.7810** | **3.8786** | **+6.902** |

**"v1's chain is catastrophic (10.78)" becomes 3.88.** And the published
claim that *"in `shared` mode the separate approach breaks outright"* fails
outright itself: butanol's best separate protocol now reaches **0.7103
against a GAFF2 bar of 0.7615**, so it beats default GAFF2. The near-degenerate
1-D `shared` fits are exactly what the ridge exists to repair, so it helps the
side that has more of them — which is the separate side.

### 16.4 Findings 7 and 8 — six of twenty cells reverse sign

Head-to-head on the **primary** (equal-reference-calls) axis, held out,
published against the rerun:

| molecule | mode | protocol | pub gap | pub win | new gap | new win |
|---|---|---|---|---|---|---|
| butanol | nominal | fixed_slice | +0.1036 | 95% | +0.2167 | 100% |
| butanol | nominal | relaxed_multistart_4 | +0.1890 | 100% | +0.1287 | 100% |
| butanol | nominal | relaxed_in_basin_4 | +0.3069 | 100% | +0.2104 | 100% |
| butanol | nominal | relaxed_singlestart | +0.0197 | 75% | **−0.8925** | **8%** |
| butanol | nominal | relaxed_v1_warm_start_chain | +0.0195 | 75% | **−0.8922** | **8%** |
| butanol | shared | fixed_slice | +1.8347 | 100% | +0.2710 | 100% |
| butanol | shared | relaxed_multistart_4 | +0.9321 | 100% | +0.6346 | 100% |
| butanol | shared | relaxed_in_basin_4 | +1.8730 | 100% | +0.6588 | 100% |
| butanol | shared | relaxed_singlestart | +2.6257 | 100% | **−0.8063** | **24%** |
| butanol | shared | relaxed_v1_warm_start_chain | +2.5184 | 100% | **−0.8045** | **28%** |
| ccssco | nominal | fixed_slice | +0.7483 | 100% | +1.0413 | 100% |
| ccssco | nominal | relaxed_multistart_4 | +0.7020 | 100% | +0.1439 | 64% |
| ccssco | nominal | relaxed_in_basin_4 | +0.8797 | 100% | +0.4160 | 84% |
| ccssco | nominal | relaxed_singlestart | +0.9702 | 100% | +0.0050 | **52%** |
| ccssco | nominal | relaxed_v1_warm_start_chain | +0.8578 | 100% | **−0.1109** | **24%** |
| ccssco | shared | fixed_slice | +1.6636 | 100% | +0.8355 | 100% |
| ccssco | shared | relaxed_multistart_4 | +0.7345 | 100% | +0.0649 | 60% |
| ccssco | shared | relaxed_in_basin_4 | +3.5098 | 100% | +0.5230 | 88% |
| ccssco | shared | relaxed_singlestart | +2.0233 | 100% | +0.8133 | 80% |
| ccssco | shared | relaxed_v1_warm_start_chain | +8.1950 | 100% | **−0.1052** | **44%** |

**Six of twenty cells reverse sign** — every `relaxed_singlestart` and every
`relaxed_v1_warm_start_chain` cell on butanol, and both v1-chain cells on
ccssco. The published win rates were 100% in **17 of 20** where only **8 of
20** are now, and **four** cells land at 44-64%, which is a coin flip over 25
draws.

(I first wrote "five of twenty" here from reading my own printed table; the
test that derives the count from the data caught it. Noted because it is the
same class of error as the ones this section is about.)

**The mechanism of the reversals is the cost model, and it is arithmetic.** At
`grid_n_starts = 4` — the rebuilt grids' real value — one joint point costs
four reference calls, so against a *single-start* separate scan that spends 48
calls the joint side gets 12 points instead of 48. Twelve points cannot fit
these models. The published `grid_n_starts = 1` gave the joint side 48 and it
won. So the published "primary cost axis" verdict was a property of a cost
model that does not describe the grids it was run on.

**Where I do not reproduce the auditor**, stated plainly: they measured the
two ccssco `relaxed_multistart_4` cells reversing to −0.2223 and −0.3016; I
get **+0.1439 and +0.0649** — same side as published, but with win rates of
64% and 60% instead of 100%. The difference is traceable to which relaxed
scans are used (theirs were regenerated, mine are the project's committed
ones), which is **finding F4's point**: the separate side's uncertainty is the
dominant one and was never quoted. Both measurements support the auditor's
stated verdict — **"unresolved", not "joint wins"** — and neither supports
the published 100%.

### 16.5 Finding 9 — one mechanism, two symptoms, and it is the same one as finding 2

The claim is that ccssco's `E_MM` is computed from the winning start's own
geometry while the start was selected for lowest `E_ref`, so `E_MM` makes its
own branch choice. Measured across the **whole** grid with no chemistry — the
non-driven hydroxyl rotamer `(3,4,5,13)` must anti-mirror for an achiral
molecule:

| geometry | mirror pairs breaking it by >10 deg |
|---|---|
| `geom_mm` (where `E_MM` is minimised) | **250 of 5824 (4.3%)** |
| `geom_ref` (where `E_ref` is minimised) | 92 of 5824 (1.6%) |

**2.7x more often on the surface `E_MM` is minimised on**, which is the branch
choice being made independently. And this is **the same defect as audit
finding 2** (§15.8), seen from the other side: there, ccssco's `e_mm` violated
mirror symmetry by 0.5436 against `e_ref`'s 0.1249. One mechanism, two
symptoms, two auditors — and it affects every ccssco RMSE in the project, not
only §3.

I did not reproduce the auditor's "~40% of sampled nodes" tie-break frequency;
that needs their generator re-run on seeded nodes, and it measures how often
the tie-break is *arbitrary* rather than how often the consequence *shows*.
What is measured here is the consequence, grid-wide.

### 16.6 What this leaves

Nothing in §16 is a fix: these are re-measurements, and the sentences they
contradict are in `SUMMARY.md` §1/§2/§3 and the item 3 and item 4 fragments,
which the coordinator owns. The three statements that cannot survive as
written are:

1. **"`shared` mode dominates by +0.676 to +4.499"** — the rerun `shared`
   cells span **−0.81 to +0.84**.
2. **"in `shared` mode the separate approach breaks outright"** — butanol's
   best separate protocol reaches 0.7103 and beats GAFF2's 0.7615.
3. **"258 points to match the full-grid fit"** — a median over 9 of 20 runs,
   with the failure count already in the data.

And one recommendation: `n_within_0.1_failed` is computed and stored already.
Printing it beside its median would have prevented finding 5 entirely.

## 17. Two "should fix" items, and one of them breaks my own fix

### 17.1 M 5.6 — the 1 K check shows `DEFAULT_EQUILIBRATION_PS = 5.0` is not enough

The auditor's objection was that *"thermostat-faithful is only ever evaluated
at 300 K, which is the least sensitive place to look"*. Following it showed
**the fix I made for finding 18 is incomplete.**

acetanilide 30 deg at a **1 K** target, 12 replicas, against a ±15% band of
±0.15 K:

| equilibration | GAFF2 | raw export | ridged export | fitted legs out of band |
|---|---|---|---|---|
| 0.5 ps (published) | 0.94 K | **48.03 K** | **29.19 K** | 12/12 and 12/12 |
| 2 ps | 0.95 K | 11.52 K | 7.25 K | 12/12 and 12/12 |
| **5 ps (my default)** | 0.99 K | **1.51 K** | **1.31 K** | **12/12 and 12/12** |
| 10 ps | 1.00 K | 1.00 K | 0.98 K | **0/12 and 0/12** |

The 0.5 ps figures reproduce the auditor's (48.0 and 30.1) exactly. **At 5 ps
every fitted leg is still 12/12 outside the band**, because the band at a 1 K
target is ±0.15 K and the residual transient is ~0.3 K. It takes 10 ps.

**GAFF2 is inside the band at every length**, which isolates the mechanism:
it starts near its own minimum, the fitted exports do not. If GAFF2 were also
out, the effect would be the thermostat rather than the start geometry and the
diagnosis would be wrong.

**Fixed:** the default equilibration is now a **function of the target** —
`recommended_equilibration_ps(T)`, 5 ps at 100 K and above, 10 ps below —
rather than one constant. A 300 K run stays cheap; the 1/100/300 K ladder now
equilibrates its cold rung for twice as long, which is the rung M 5.6 says was
measuring the transient and calling it a result.

The physics is why a single constant was always going to be wrong: the
transient is a fixed amount of *energy*, so what matters is its size relative
to the target, and that grows without bound as the target falls.

### 17.2 M 5.1 — the butane auto-ridge row is reproducible, and now archived

The objection was that *"the butane auto-ridge row has no data behind it …
one third of the table that resolves the project's central tension is
unverifiable"*. **The row is verifiable** — it recomputes from the committed
grid in seconds — and five of its six numbers are exact:

| quantity | published | measured |
|---|---|---|
| GAFF2 baseline | 0.0693 | **0.0693** |
| `shared` + auto ridge | 0.0170 | **0.0170** |
| lambda selected | 1e-7 | **1e-7** |
| cancellation ratio | 9.39 | **9.39** |
| `max abs PK` | 10.96 | **10.96** |
| `shared` raw | 0.0092 @ 991x | **0.0092 @ 991x** |

So M 5.1 is a **provenance** gap, not a correctness one — the artefacts were
missing, not the result. Both are now committed:
`benchmarks/md_populations/exported/butane_fitted_ridge.frcmod` and
`reports/data/auto_ridge_table.json`, which archives every cell of the table
for all three molecules.

**But the `nominal` column is wrong for two of the three molecules**, which is
M 5.4 — and the auditor only reported it for butanol. Measured like-for-like
against the committed `nominal` export:

| molecule | published `nominal` | measured | consequence |
|---|---|---|---|
| butane | 0.0171 | **0.0267** | "ties on the third" becomes a win by 0.0097 |
| 1-butanol | 0.2997 | **0.3567** | the margin is 0.089, not 0.032 |
| ccssco | 1.7546 | 1.7546 | correct |

The published figures are the index-zeroing full-grid floors from item 5, not
the `nominal` export's score, so the column mixes configurations with its
neighbours. **Correcting it makes the project's own claim stronger**: *"it
dominates `nominal` on two of three molecules and ties on the third"* becomes
**dominates on all three** — a fourth case of the project being harder on
itself than the evidence required (§15.10).

### 17.3 E F4 — the separate side's error bar, measured, and §16's verdict made quantitative

Every joint-vs-separate win rate in the project compares **20 joint draws
against one separate realization**, so the joint side carries an error bar and
the separate side does not. The committed relaxed scans record every ETKDG
start, so the single-start separate protocol can be rebuilt from **each** start
and its spread measured with no new chemistry
(`benchmarks/validation/separate_side_spread.py`):

| molecule | mode | per-start RMSE (starts 0-3) | spread | sd |
|---|---|---|---|---|
| butanol | nominal | 0.592 / 0.452 / 0.745 / 0.592 | 0.2921 | 0.1193 |
| butanol | shared | 0.744 / 0.567 / 0.855 / 0.722 | 0.2881 | 0.1187 |
| ccssco | nominal | **3.906** / 2.153 / 2.161 / 2.210 | 1.7532 | 0.8662 |
| ccssco | shared | **4.797** / 2.210 / 2.223 / 2.233 | 2.5866 | 1.2875 |

**The separate side's uncertainty is 2.5x to 27x the uncertainty that was
quoted.** The published comparison reads its gaps against "a draw SD of 0.047
and a resampling jitter of 0.028", with a bootstrap SE of 0.0088 for the joint
median. Against the separate side's own sd:

| molecule | mode | protocol | gap | separate sd | gap / sd |
|---|---|---|---|---|---|
| butanol | nominal | relaxed_multistart_4 | +0.1287 | 0.1193 | 1.08 |
| butanol | shared | relaxed_multistart_4 | +0.6346 | 0.1187 | 5.35 |
| **ccssco** | **nominal** | **relaxed_multistart_4** | **+0.1439** | **0.8662** | **0.17** |
| **ccssco** | **shared** | **relaxed_multistart_4** | **+0.0649** | **1.2875** | **0.05** |

**This is what makes §16.4's "unresolved" quantitative rather than asserted.**
The two contested ccssco cells sit at **0.05 and 0.17 of the separate side's
own standard deviation** — far inside noise, whichever sign a given set of
scans happens to give. The butanol cells survive (1.08 and 5.35 sd), so the
verdict is not uniform: butanol's joint advantage is real, ccssco's is not
resolved.

**And a new, fixable problem the measurement exposed.** The harness's
`singlestart` variant selects by `rule="first"`, which is **start 0** — and on
ccssco start 0 is the **worst of the four** (3.906 against 2.153, 2.161,
2.210; rank 4 of 4). On butanol it is rank 3 of 4. So every published ccssco
`singlestart` comparison is against the worst of four equally legitimate
starts, by about 1.7 kcal/mol, which flatters the joint side. `rule="first"`
is an arbitrary choice presented as a protocol; the median or the best of the
four would both be defensible, and either would change the cell.

## 18. The two surviving mutants: both are a dropped periodic wrap

Auditor F mutated 13 functions; **3 survived the whole suite**. A mutation the
suite cannot see is a missing guard, which is why I treated the survivors as
findings rather than as trivia. M13 (`reference.energy_scale`) was closed
earlier in §15. The two left are the same bug in two places:

| mutant | function | mutation | caught by (before) |
|---|---|---|---|
| M11 | `conformers.angle_errors` | drops the periodic wrap | **0 tests** |
| M12 | `store.PointStore._target_key` | drops the wrap from the de-dup key | **0 tests** |

Both survivors being **periodic-wrap** bugs is worth stating on its own.
Periodicity is the central concept of a torsion package — it is what
`wrap_deg`, the alias analysis of §2 and the seam checks all exist for — and
the two places where an angle is *compared* or *bucketed* had no test on that
property.

I verified the survival claim rather than taking it: with each mutation
applied, the pre-existing suite reports **1058 passed, 2 skipped, 0 failed**.
Neither mutant is caught by anything that was already there.

### 18.1 M11 is a live bug; M12 is latent

They are **not** equally serious, and the difference only appeared when I went
to the call sites instead of trusting the symmetry of the table above.

**M11 is live and reachable.** Every grid in the project contains the `-180.0`
node — all producers step with the half-open `np.arange(-180.0, 180.0, step)`
(`conformer_bench/bench.py:56`, `ring.py:366`, `probes.py:239,423`) — while
the *achieved* angle is measured by `np.degrees(np.arctan2(...))`
(`topology.py:966`), whose range is `(-180, 180]`. A relaxed geometry a hair
on the plus side of that node therefore gives `achieved = +179.9`,
`target = -180.0`: a **0.1 deg** error with the wrap, **359.8** without.
`max_angle_error` feeds three acceptance gates —

- `conformers.py:1338` → `gen_target_not_reached`
- `reference.py:954` → `ref_target_not_reached`
- `mm.py:924` → `mm_target_not_reached`

— so the mutation throws away converged points at the seam as failed
optimizations: silent data loss on one node of every axis of every grid.

**Why it survived is the interesting part: there are two implementations.**
The benchmark twin in `benchmarks/conformer_bench/geometry.py` *is* pinned at
the seam (`tests/test_conformer_bench.py:72` asserts
`max_angle_error((179.0,), (-179.0,)) == 2.0`). The shipped one in
`parametrizani2/conformers.py` had nothing. **The suite tested the copy and
not the original.** That is a duplication problem presenting as a coverage
problem, and the new `test_the_shipped_function_matches_its_tested_benchmark_twin`
ties the two together so the tested copy cannot drift from the one that ships.

**M12 is latent, not live — and claiming otherwise was the easy mistake
here.** I had written up "the seam point is stored twice and `--resume`
recomputes it" before checking, and it is not true of anything the project
currently computes: `driver.compute_target_list` wraps `tt` before asking
`store.has_target` (`driver.py:480-482`), and the half-open `arange` never
emits `+180`, so no unwrapped target reaches the store. The guard is still
warranted — the contract it breaks is the one `wrap_deg` is *documented* by,
"the two names of the same grid node collapse onto one canonical value ...
what makes periodic de-duplication well defined" — but it is a contract guard,
not a bug fix, and §18 says so.

There is also a specific reason the *existing* wrapped-equivalence test could
not see M12. `tests/test_store.py:106` asserts
`has_target((-345.0, 330.0))` for a point stored at `(15.0, -30.0)`, which
looks like exactly this property; it passes under the mutant because `find`
wraps the **query** before it builds the key, so the query side is protected
twice over. The unprotected side is the **stored** key, built in `append`
(`store.py:578`) and rebuilt by `_load_points` (`store.py:421`) from
`point.target` as given. The seam is the only place where wrapping the query
is not enough: stored `+180` keys as `+180`, every lookup keys as `-180`.

### 18.2 Result

`tests/test_periodic_wrap_guards.py`, 10 tests. Re-applying each mutation:

| mutant | new tests failing | pre-existing suite |
|---|---|---|
| M11 | **5 of 10** | 1058 passed (blind) |
| M12 | **5 of 10** | 1058 passed (blind) |

Suite: **1068 passed, 2 skipped, 0 failed**. No source file changed — both
functions were already correct; what was missing was any statement that they
have to be.

**All three of auditor F's surviving mutants are now closed.**

## 19. M 3.1: DESIGN 3.8a's table has ten wrong cells, not six

The audit reports six wrong cells in DESIGN 3.8a. I re-measured the whole
table and the count is **ten** — and the audit checked four of the table's
**five** numeric columns, leaving `cond` out. Both of DESIGN's thresholds are
documented as "set from that table", so the table is load-bearing.

New module `benchmarks/validation/cancellation_table.py` measures every row
**three independent ways**, all of which agree on all six rows:

1. re-running the published recipe (`forcefield.reference_fit` for `shared`,
   `nominal_fit` for `nominal`) and reading `FitResult`;
2. parsing the **exported frcmod on disk** and recomputing `sum|PK|/IDIVF`
   and `max|PK|/IDIVF` as `fitting._cancellation_probe` defines them;
3. the committed `md_populations_*_forces.json`, which records `sum_abs_pk`,
   `energy_range_over_grid` and `cancellation_ratio` per variant.

So the replacements below are properties of the **shipped force fields**, not
of one re-run.

### 19.1 The measured table

| molecule | mode | cond | `sum|PK|/IDIVF` | `max|PK|` | corr. range | ratio |
|---|---|---|---|---|---|---|
| butane | `nominal` | 1.018 | 1.74 | 1.45 | 3.16 | 0.55 |
| butane | `shared` | 9.17e5 | 3114.86 | 1103.66 | 3.14 | 991 |
| 1-butanol | `nominal` | 1.034 | 4.26 | 1.54 | 6.56 | 0.65 |
| 1-butanol | `shared` | 5.29e4 | 7123.86 | 1632.96 | 6.83 | 1043 |
| ccssco | `nominal` | 1.059 | 11.24 | 2.58 | 15.04 | 0.75 |
| ccssco | `shared` | 1.76e2 | 291.74 | 75.46 | 15.99 | 18.2 |

### 19.2 The ten cells to change, for the coordinator

DESIGN.md is coordinator-owned, so this fragment does not edit it.

| row | column | DESIGN prints | should print |
|---|---|---|---|
| butane `nominal` | cond | 1.015 | **1.018** |
| butane `nominal` | `sum|PK|` | 1.70 | **1.74** |
| butane `nominal` | `max|PK|` | 1.50 | **1.45** |
| butane `nominal` | corr. range | 3.13 | **3.16** |
| butane `shared` | corr. range | 3.66 | **3.14** |
| 1-butanol `nominal` | `sum|PK|` | 4.45 | **4.26** |
| 1-butanol `nominal` | `max|PK|` | 1.51 | **1.54** |
| 1-butanol `nominal` | corr. range | 6.80 | **6.56** |
| 1-butanol `nominal` | ratio | 0.7 | **0.6** |
| 1-butanol `shared` | corr. range | 7.10 | **6.83** |

**The pattern is not random.** Both ccssco rows are correct in all five
columns, and the two `shared` rows are correct except their correction
ranges. What drifted is **the `nominal` rows and the `correction_range`
column** — consistent with those having been computed at a different time
from the `shared` amplitudes that sit beside them. Twenty of the thirty cells
are right.

### 19.3 Why my count differs from the audit's

My rule is deliberately **generous to the document**, so ten is a *lower
bound*: a cell is wrong only if it is neither the correctly **rounded** nor
the correctly **truncated** rendering of the measured value, judged at the
precision that cell itself prints. DESIGN mixes both conventions in one
column (it prints `0.5` for 0.5511 — truncated — but `991` for 990.98 —
rounded), so under this rule butane `nominal`'s `0.5` and 1-butanol
`shared`'s `1043` both pass.

Judging the ratio column at a fixed one decimal instead, as I did first,
convicts `1043` of being wrong about 1042.7285 and gives eleven. Per-cell
precision is the fair rule, and `test_the_rule_judges_each_cell_at_its_own_precision`
pins that.

### 19.4 Three things the re-measurement turned up that the audit did not

**(a) The `cond` column has a wrong cell too.** butane `nominal` is 1.0185,
printed as 1.015. `cond_warn = 1.0e3` is the other threshold said to be "set
from that table", so this column is not decoration.

**(b) `cond_warn` does not catch what `cancellation_warn` catches.** I
assumed the two thresholds separated `nominal` from `shared` the same way and
wrote a test asserting it; the test failed. ccssco's `shared` fit sits at
cond **175.9**, comfortably *under* `cond_warn = 1e3`, while its cancellation
ratio of 18.2 is caught. So the ill-conditioning threshold **misses one of
the three `shared` fits** the amplitude threshold catches — which is the
concrete justification for DESIGN's own claim that the cancellation ratio is
"the better-targeted diagnostic". It is now pinned rather than asserted.

**(c) A trap in the committed JSON that I walked into.** The ranges in
`md_populations_*_forces.json` are stored per atom type *and* as a
`__total__`. A recursive search for the first key named
`energy_range_over_grid` finds the per-type record: for butane that is
**2204.3770**, one type's own contribution, against a total of **3.1432** —
a factor of 700. My first version of the harness did exactly that and printed
2204.3770 as "the correction range also recorded as". The module now takes
explicit paths only, and `test_butanes_per_type_range_is_not_the_total` pins
the distinction so nobody repeats it.

### 19.5 Result

`tests/test_cancellation_table.py`, 20 tests, 0.05 s (they read the frcmods
and the committed JSONs; the six full-grid refits live in the module and run
on demand). Data: `reports/data/cancellation_table.json`.

The guard runs in the direction that survives the fix: **no cell that is
currently right may drift**, and **no new cell may start disagreeing**
(a subset check, not equality, so it stays green after the coordinator
corrects any subset of the ten rather than becoming a landmine).

The corrected numbers **do not move either threshold** — the healthiest fits
are still at 0.55-0.75 against `cancellation_warn = 10`, and the mildest
`shared` case is still 18.2. This is a documentation fix, not a
recalibration, and `test_the_thresholds_the_table_is_said_to_set_still_follow_from_it`
checks that.

Suite: **1088 passed, 2 skipped, 0 failed**.

## 20. A P2: the export is faithful to 1.3e-03, not 6e-05 — and the fix exists

`reports/SUMMARY.md:340` and `reports/validation.md:574,621,646,911` say the
frcmod export is faithful to **6e-05 kcal/mol, 800x inside the 0.05 target**.
Re-measured, **no shipped configuration reaches it.**

New module `benchmarks/validation/export_faithfulness.py` isolates exactly
the claimed quantity without needing `tleap` or OpenMM: the fitted series
over the whole grid, minus the same series read back from the written
frcmod, with the constant part removed (the export cannot represent the fit's
`c0` and is not meant to).

| configuration | `sum|PK|` | `max|PK|` | export error | margin |
|---|---|---|---|---|
| **1-butanol raw (reference config)** | 7123.86 | 1632.96 | **1.27e-03** | **39x** |
| 1-butanol + auto ridge (ships) | 32.86 | 4.14 | 6.87e-04 | 73x |
| 1-butanol `nominal` | 4.26 | 1.54 | 1.37e-04 | 366x |
| butane raw | 3114.86 | 1103.66 | **1.31e-03** | 38x |
| butane + auto ridge | 29.86 | 10.96 | 3.25e-04 | 154x |
| ccssco raw | 291.74 | 75.46 | 3.17e-04 | 158x |
| ccssco + auto ridge | 49.23 | 6.20 | 3.42e-04 | 146x |

The closest any configuration comes to 6e-05 is **1.37e-04** — `nominal`,
which is not the shipped mode — and that is still more than twice the claim.

**This reproduces audit A independently**, by a different instrument: the
audit built a prmtop with `tleap` and evaluated it in OpenMM, this evaluates
the written parameters directly. 1.27e-03 / 1.31e-03 / 3.17e-04 against the
audit's 1.27e-03 / 1.32e-03 / 3.1e-04, agreeing to ~1%. That agreement is
what justifies the audit's conclusion that the **whole** error is text
precision and nothing in the `tleap` path.

**For what should replace the sentence:** the export is faithful to
**1.3e-03 kcal/mol**, ~**39x** inside the 0.05 target. The conclusion ("the
export works") stands; only the number and the margin are wrong.

### 20.1 For the configuration that ships, the audit's mechanism is the wrong one

The audit attributes the error to phase rounding on a huge amplitude ("a
1e-4-deg phase rounding on a 1633 kcal/mol amplitude is already ~3e-3").
Splitting the two roundings shows that is true of the **raw** fits and false
of the **ridged** ones:

| configuration | `PK` rounding only | `PHASE` rounding only | both |
|---|---|---|---|
| 1-butanol raw | 3.17e-04 | **1.09e-03** | 1.27e-03 |
| butane raw | 1.75e-04 | **1.26e-03** | 1.31e-03 |
| **1-butanol + ridge (ships)** | **6.85e-04** | 5.27e-06 | 6.87e-04 |
| **butane + ridge** | **3.25e-04** | 5.38e-06 | 3.25e-04 |
| **ccssco + ridge** | **3.41e-04** | 1.27e-05 | 3.42e-04 |

Every ridged fit is dominated by **`PK`** rounding by two orders of
magnitude. Since `ridge_auto` is what production applies (DESIGN 3.8b),
**widening `PHASE` alone would leave the shipped path where it is**; widening
`PK` is what helps.

### 20.2 The error barely depends on the amplitude, which is why 6e-05 was never reachable

1-butanol + ridge has `max|PK| = 4.14` and a **larger** PK-rounding error
(6.85e-04) than 1-butanol raw at `max|PK| = 1632.96` (3.17e-04) — amplitudes
395x smaller, error twice as big. Rounding is **absolute**: each term
contributes up to half a quantum whatever its size, and in the raw fit the
large terms' roundings partly cancel. Every measured error sits within a
factor of 3 of `n_terms x 5e-5`.

So 6e-05 is not a property of the export *path* at all. At a 1e-4 quantum it
needs about **one term** — consistent with the audit's "a property of one
sparse small-amplitude fit", and it means no amount of better fitting would
have reached it.

### 20.3 The claim is achievable, and the project already wrote the code

`fitting.frcmod_dihe_lines` writes `{pk:>13.7f}` and `{phase:>13.6f}`, and
its docstring says why: "more digits than a hand-made frcmod so that a text
round trip costs ~1e-7 kcal/mol rather than ~1e-5". The path that writes the
shipped exports, `topology.format_dihe_line`, defaults to
`DEFAULT_PK_DECIMALS = DEFAULT_PHASE_DECIMALS = 4`.

Non-constant export error against PK decimals:

| configuration | 4 (ships) | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|
| 1-butanol raw | 1.27e-03 | 1.11e-03 | 1.38e-04 | **8.08e-06** | 5.37e-07 |
| 1-butanol + ridge | 6.87e-04 | 4.01e-05 | 2.66e-06 | **2.89e-07** | 3.32e-08 |
| butane raw | 1.31e-03 | 1.28e-03 | 7.66e-05 | **1.63e-05** | 6.80e-07 |
| butane + ridge | 3.25e-04 | 2.29e-05 | 2.76e-06 | **2.52e-07** | 9.13e-09 |
| ccssco raw | 3.17e-04 | 8.66e-05 | 6.96e-06 | **1.24e-06** | 1.53e-07 |
| ccssco + ridge | 3.42e-04 | 3.43e-05 | 4.54e-06 | **3.91e-07** | 4.22e-08 |

**At 7 decimals every configuration beats the published 6e-05**, the
reference config by 7x (8.08e-06), and the gain is ~160x. (4 to 5 decimals
barely moves the raw rows because their phase term dominates and the sweep
holds phase at `max(4, d-1)`.)

**And it is format-safe.** `_right_field` widens its column rather than
truncating, and its docstring anticipates exactly this case ("`IDIVF=4` next
to `PK=10.000000` at 6 decimals in 9 columns") because everything after the
11-character type field is free-format.
`test_a_wider_pk_field_still_round_trips` writes a real frcmod at 7 decimals
and reads it back to 5e-08, so the recommendation rests on a round trip and
not on reading the formatter.

**I did not make the change.** Raising `DEFAULT_PK_DECIMALS` alters the text
of every future export while the committed frcmods stay at 4 decimals, and
AMBER compatibility beyond our own parser wants a `tleap` round trip I cannot
run here. It is a one-line shipping decision for the coordinator, now with a
measured payoff attached.

### 20.4 Result

`tests/test_export_faithfulness.py`, 14 tests, 0.12 s. Data:
`reports/data/export_faithfulness.json`.

Suite: **1102 passed, 2 skipped, 0 failed**.

## 21. D 3: SUMMARY 2's provenance caveat misstates its own number

`reports/SUMMARY.md:217-220` qualifies the crossing-point row with:

> *measured on the **superseded** grids and with **reduced term sets** so
> that fits can start below `2*d*nmax`*

**Both halves are wrong**, and the committed data says so. (The "superseded
grids" part is fine.)

### 21.1 The headline numbers come from the full shipped term set

SUMMARY quotes median **12** (IQR 10-13, min 8) at d=1 and **14.5** (IQR
13-18, min 10) at d=2. Those are the **`gaff`** cells — periodicities
{1,2,3,4,6}, which is exactly `FitSettings().periodicities` — in
`reports/data/linearity_{butane,butanol}.json`:

| cell | median | IQR | min | n_runs |
|---|---|---|---|---|
| butane `gaff`/`nominal`/sobol | **12.0** | 10.0-13.25 | **8** | 20 |
| 1-butanol `gaff`/`nominal`/sobol | **14.5** | 13.0-18.0 | **10** | 20 |

The IQR *and* the min match, so this identifies the cell rather than
inferring it. **No reduced term set produced either headline number.**

### 21.2 What actually lets fits start below `2*d*nmax` is `n_min = 4`

The study set `n_min_used = 4` against a `published_n_min_2_d_nmax` of
**10 / 20 / 30** (= `2*d*nmax` with nmax = 5). Production's default is
`n_min = ceil(2.0 * n_free_params)` — about `4*d*nmax` — and `driver.py:2267`
calls `2*d*nmax` "the parameter count itself", i.e. the hard minimum.

So the study ran **2.5x to 7.5x below the hard minimum by explicit
override**, and fitting is possible at all only because
`term_search="greedy"` keeps a small subset: `driver.py:652` says
`n_free_params` "is the **full** basis size, not the size of the subset the
greedy search happens to keep". On 1-butanol `shared` the full basis is
**71 columns** and fitting it under 5-fold CV would need **89 points** —
against the 4 the study began at, a factor of 22.

**Nothing about the term set was reduced; the starting point count was
lowered.**

### 21.3 The caveat is also backwards about which way reduction moves it

`n123` = {1,2,3} is a genuinely reduced set, it is *not* what the headline
used, and where it differs it is mostly **lower**:

| | `gaff` (published) | `n123` (reduced) |
|---|---|---|
| d=2, `nominal`/sobol | 14.5 | **13.0** |
| d=3, `nominal`/sobol | 21.0 | **20.5** |

So reduced term sets were neither used nor needed to get below `2*d*nmax`.

### 21.4 Suggested replacement, measured

> *measured on the **superseded** grids, with `n_min = 4` — five times below
> the `2*d*nmax` hard minimum — so that fitting can begin before the
> parameter count is covered, which the greedy term search makes possible; it
> has not been redone on the rebuilt grids.*

(At d=2 specifically it is 20/4 = 5x; across the three it is 2.5x-7.5x.)

### 21.5 Two neighbouring findings the same table settles

**D 4 — the quoted d=2 median is the best of four cells, and the shipped
design mode is worse.** SUMMARY's table names no cell, so 14.5 reads as "the"
number:

| 1-butanol `gaff` | sobol | grid-random |
|---|---|---|
| `nominal` | **14.5** (quoted) | 17.0 |
| **`shared`** (shipped default) | **16.0** | 18.0 |

At the same sampler the shipped mode is 1.5 points worse. Worth noting the
d=1 row does **not** have this problem — three of its four cells give 12.0
and the fourth gives 13.0 — so the criticism applies to the d=2 cell, not to
the row as a whole.

**D 5 — "not yet re-measured" at d=3 is false.** `gaff`/`nominal`/sobol gives
median **21.0** (IQR 18.5-24.5, min 11, 20 runs, 0 never crossed) — the same
config, sampler and run count as the two cells that *are* published. With it,
the scaling statement has its third point: **12 / 14.5 / 21.0**, i.e. 1.21x
then 1.45x, against 2x for linear.

### 21.6 Result

`tests/test_crossing_point_provenance.py`, 13 tests, 0.27 s. No new
measurement was needed — the finding is entirely in committed data plus the
code's own defaults, which is why the caveat could have been checked at any
time.

Suite: **1115 passed, 2 skipped, 0 failed**.

## 22. H-5 to H-12: the CLI's own guidance was wrong in eight ways

Eight "should fix" items about the command line and the pages describing it.
Four needed code, four needed `docs/` pages (which this branch owns; the
`reports/` pages remain the coordinator's).

| | problem | fix |
|---|---|---|
| H-5 | the dry-run banner labelled thesis rules of thumb "hard minimum / beats GAFF / reliable" | banner relabelled, measured medians printed beside it |
| H-6a | `--reference bogus` passed `--dry-run`, failed only after antechamber + parmchk2 + tleap | `_early_backend_check` runs pre-chemistry |
| H-6b | `--dry-run` said nothing about a ring pair | already closed by `_early_ring_refusal` (audit G-6) |
| H-7 | `methods.md` claimed it "cannot drift", and `cond_warn` was `1e8` against `1000.0` | claim withdrawn, row corrected |
| H-8 | `ridge_auto` changes what ships and was in no `docs/` page | new "Regularisation and amplitude health" section |
| H-9 | quickstart promised GROMACS/OpenMM topologies the default does not write | tree corrected |
| H-10 | the `convergence` figure was unreachable from any documented command | producer named |
| H-11 | the figure table said `parameters`; the token is `params`, and `--which` was unvalidated | validation + alias, doc corrected |
| H-12 | three places named reference backends, all three disagreeing | `--help` generated from `SUPPORTED_BACKENDS` |

### 22.1 H-6a was the expensive one

`docs/quickstart.md` and `docs/installation.md` promise that "a configuration
error costs a **second** rather than an hour". `--reference` was a free string
with no argparse `choices`, so `--reference totally_bogus_backend --dry-run`
exited **0** with `stage reference ok`, and the real run exited 1 only after
antechamber, parmchk2 and tleap had all run.

`reference.normalize_backend` already raises with the supported list; nothing
called it early. `_early_backend_check` now does, beside
`_early_ring_refusal`. Verified end to end: exit 1, the message names the
offending string and all 14 supported backends, and neither antechamber nor
tleap appears in the output.

### 22.2 H-12: one source instead of three synchronised by hand

The three lists named three different sets — `fit --help` had 8,
`methods.md` named 4 the help lacked, and the runtime error revealed **14**
including `gfn2xtb` and `torchani`, which appeared in neither.

Rather than re-synchronise three hand-written lists, `--help` is now
**generated** from `reference.SUPPORTED_BACKENDS`, which removes a source.
`methods.md` is still prose, so `test_methods_md_lists_every_supported_backend`
pins it against the same dict — an unchecked list is how these drifted in the
first place. Same for the import-failure fallback string.

### 22.3 H-5: the banner contradicted the engine two lines below itself

It printed `2*d*nmax = 20 ... (hard minimum ...)` and then, in the same run,
`n_min (first fit) : 42` — the engine refusing to fit at the number just
labelled the hard minimum. And "`4*d*nmax` beats GAFF" prints 40 on a
molecule this project measured at a median of **14.5**.

The guidelines are now labelled "thesis rules of thumb, not measured here"
and followed by this project's own measurement at that `d`:

```
  guidelines 2*d*nmax = 10, 4*d*nmax = 20, 6*d*nmax = 30   (thesis rules of thumb, not measured here)
  measured   beat default GAFF2 at a median of 12 points at d=1 (reports/SUMMARY.md section 2)
```

The printed medians come from `MEASURED_CROSSING_MEDIAN = {1: 12.0, 2: 14.5,
3: 21.0}`, pinned by `test_the_printed_medians_are_the_measured_ones` against
the `gaff`/`nominal`/sobol cells of `reports/data/linearity_*.json` — the same
cells section 21 identifies — so the banner cannot become a fourth
independent set of numbers.

### 22.4 H-11: the doc's wrong token produced advice about a flag already supplied

`--which parameters` exited 1 with *"nothing to plot ... add
`--ground-truth`"* — while `--ground-truth` was supplied. The token is
`params`; the **file** it writes is `parameters.png`, which is how the page
went wrong. Now `--which` validates and names the real tokens, `parameters`
is accepted as an alias, and the page says `params`.
`test_the_figure_names_are_the_tokens_the_dispatch_tests` derives the token
set from the `wanted("...")` call sites, so the list cannot drift from the
dispatch.

### 22.5 H-8: documented, including the part that is not fixed

`ridge_auto` is **on**, changes the shipped parameters, and "ridge" appeared
nowhere in `docs/`. `docs/methods.md` now has a Regularisation section
covering `ridge`, `ridge_auto`, `ridge_ladder`, `cancellation_warn`,
`cancellation_severe`, `instance_keying_tol_deg`, `verify_instance_keying`,
`term_priority` and `v1_max_terms`, all with their real defaults.

It also states the part I did **not** fix: there is no `--ridge` or
`--ridge-auto` flag, so the log line's own advice ("set `ridge_auto=False` to
disable") is reachable only from the Python API. Adding CLI flags that change
the shipped fit is a decision for the coordinator, so the gap is recorded
rather than quietly closed, and `test_there_really_is_no_ridge_cli_flag` pins
the claim so the doc cannot go stale in the other direction.

### 22.6 My own test caught my own mistake

The new methods.md table used `sum|PK|/IDIVF` in a cell, and a pipe inside
backticks splits a Markdown cell — the table went 4 columns against 6.
`test_no_markdown_table_on_the_page_is_ragged`, which I added earlier in this
branch for exactly this bug, failed on it immediately. Fixed by following
limitations.md's house style, `sum(abs PK)/IDIVF`, which keeps pipes out of
table cells entirely.

### 22.7 Result

`tests/test_cli_backend_names.py`, 17 tests, 3.5 s (three of them drive the
real CLI as a subprocess).

Suite: **1132 passed, 2 skipped, 0 failed**.

**One more self-inflicted problem, caught by running the suite twice.** The
three subprocess tests drove `fit`, whose `--out` defaults to `./pani2_fit`,
so every suite run left a directory in the repo working tree. `_run` now
writes under a `TemporaryDirectory`. Worth recording because the failure mode
is a test that passes while dirtying the tree, which nothing would flag.
