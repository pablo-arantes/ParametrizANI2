# Item 9c — acetanilide at an alias-free 24 deg step: does it fix the MD?

> **Final verdict (sections 1-10 answer the question as asked, at the shipped
> `n_starts = 4`; sections 11-13 are a follow-up that changes the answer).**
>
> At `n_starts = 4`, **24 deg fixes the force field the package ships and
> nothing else**: the ridged export goes from unfaithful to faithful, the
> unregularised one gets worse, and the grid's own mirror violation doubles.
>
> With **`n_starts = 8` as well** — 545 s against 248 s — it fixes
> everything that was broken: both legs thermally faithful (1.034 and
> **0.974** of target over 48 replicas, 0/48 replicas out of band), the
> cancellation ratio down to **4.06** and under the warning threshold for the
> first time on this molecule, node forces in GAFF2's régime, the lowest
> floor ever measured on it (**0.5807**), and a mirror violation (0.4006)
> below the 30 deg grid's — though still above the guard's limit, which the
> reflection repair of §12 closes **exactly and at zero cost**.
>
> So: **the recipe is an alias-free step *plus* enough starts. Neither half
> alone is sufficient.**

**Verdict of the experiment as specified, stated first: yes for the force
field the package ships, no for the unregularised one, and the grid itself got
worse while that happened.**

* The **alias is gone, completely.** At 24 deg no periodicity of the `gaff`
  basis is aliased, the exported `PK |sin(PHASE)|` content that no node can
  constrain falls from **2.4543 to exactly 0.0000** kcal/mol, and the `n = 6`
  amplitudes collapse from **50.9 kcal/mol summed (max 15.5)** to **1.27 (max
  0.67)**. The 10-16 kcal/mol `n = 6` terms were an artefact of the alias:
  restore the sine column and least squares stops putting amplitude there.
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
| consistent `shared` floor, gaff basis (ridge off) | 0.7806 | 0.8484 |
| same, defective nodes dropped (ridge off) | 0.8235 (**+0.04**) | **0.5362 (−0.31)** |

Dropping 2 of 144 nodes moves the 30 deg floor by less than 0.06, which is
what licensed item 8's use of that grid. Dropping 5 of 225 moves this one by
**37%**. So **no absolute claim below ~1 kcal/mol is supportable on the 24 deg
grid**, and its floor (0.8484) should be read as "0.54 of basis error plus a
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
| **unconstrained `PK*abs(sin PHASE)`** | **2.4543** | **0.0000** |
| node torque from unscored content | 14.38 kcal/mol/rad | **0.00** |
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
| `shared` floor, ridge off | 0.7806 | 0.8484 | no |
| …without the defective nodes | 0.8235 | **0.5362** | **yes** |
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
   moves it by 37% against 5% at 30 deg, so the grid supports paired
   comparisons but no absolute claim below ~1 kcal/mol. Its `NOISE_FLOORS`
   entry says `do_not_resolve_below_kcal = 1.0`.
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

   **Resolved while this item was running** (coordinator, `d516b83`, merged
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
| `nominal` floor | 1.7688 | 1.5821 |
| consistent `shared` floor (ridge off) | 0.8484 | **0.5807** — the best on this molecule |
| …without the defective nodes | 0.5362 (**−0.31**) | 0.5325 (**−0.05**) |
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
> **both** legs faithful (1.034 raw, 0.974 ridged, 0/48 out of band), a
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
| acetanilide, 30 deg | 2 | 1.9104 → 1.8524 | 0.7806 → **0.8688** | 1.6264 → 1.6011 |
| acetanilide24, 24/4 | 5 | 2.7501 → **2.6166** | 0.8484 → **0.5716** | 1.7688 → 1.5713 |
| acetanilide24s8, 24/8 | 2 | 2.6294 → 2.6164 | 0.5807 → **0.5593** | 1.5821 → 1.5710 |
| glycol (clean) | 0 | ±0.0000 | ±0.0000 | ±0.0000 |

Two readings, and the second is the uncomfortable one.

1. **The repair is a cheap substitute for doubling the starts.** Repairing the
   4-start grid puts its `shared` floor at 0.5716 and its GAFF2 baseline at
   2.6166 — within 0.05 kcal/mol of where the 8-start grid sits (0.5807,
   2.6294). A reflection recovers what 545 s of extra ANI optimizations
   bought. For any **achiral** molecule that is the better trade, and it is
   the recommendation this item ends on.
2. **Correcting the 30 deg reference makes its floor worse**, 0.7806 →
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

