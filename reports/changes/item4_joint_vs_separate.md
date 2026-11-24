# Item 4 — was joint vs separate a fair comparison?

**Status of the numbers.** Measured against the **single-start** ground-truth
grids at `butanol 60e979bd4e3f4ff5…` (576 nodes) and
`ccssco e53cbd1c08bca89c…` (5,832 nodes), with the grids' **index-level**
`E_MM` (`e_mm`). Agent H is rebuilding the grids multi-start and adding a
type-level `E_MM`; every RMSE below must then be regenerated. Both the grid
root and the `E_MM` variant are single parameters (`--root`, `--e-mm-field`),
the grid SHA256 and `E_MM` field are stamped in each JSON, and a scan file
generated on one `E_MM` cannot be scored against the other — the comparison
raises rather than silently mixing force fields. Regeneration is the four
commands at the end.

**Env:** `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`
(Python 3.12.13, numpy 2.4.6, scipy 1.17.1, torch/torchani 2.8.0, OpenMM
8.5.1, RDKit 2025.09.5, AmberTools 24.8). Nothing installed. CPU only, ≤ 3
worker processes, fixed seeds throughout.

---

## 1. The headline, first

**The published "`d` separate 1-D scans" were fixed slices of the
`d`-dimensional grid with every other torsion pinned by `np.isclose`, not
relaxed 1-D scans. That is a strawman, because nobody fitting torsions one at
a time would hold the others at an arbitrary fixed value — v1 relaxes them.**

**The joint advantage does not evaporate against relaxed scans, but it
shrinks, and the shrinkage is large enough to change what the report may
claim:**

| scored held out, equal points | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
|---|---|---|---|---|
| joint minus **fixed-slice** separate (published comparator) | +0.104 | +1.835 | +0.748 | +1.664 |
| joint minus separate **at its best** (relaxed) | **+0.047** | +0.791 | **+0.142** | **+0.088** |
| joint win rate vs separate at its best | **80%** | 100% | **90%** | **75%** |
| published win rate | 95% | 100% | 100% | 100% |

So: the joint fit still wins every cell, on the mean and on the median, but
the margin against a *competently executed* separate fit is 0.05–0.14
kcal/mol in three of the four cells, and the win rate is 75–90% rather than
95–100%. The one cell where the advantage is large and unambiguous is
butanol `shared` (+0.79), which is an **identifiability** argument, not a
coupling one.

At **equal reference optimizations** rather than equal points, the joint fit
wins **100% of draws in all four cells** — see §6.

---

## 2. How the separate fits were actually built

`benchmarks/validation/joint_vs_separate.py`, `scan_indices`:

```python
for k in range(gt.d):
    if k == dim:
        continue
    keep &= np.isclose(target[:, k], slice_at[k], atol=1e-6)
```

Every dimension except the scanned one is **pinned** at the slice value for
the whole scan, so along the published "1-D scan" the other torsions do not
move at all. Asserted as a test
(`test_published_separate_scan_pins_every_other_torsion`: `np.ptp` of every
unscanned column is exactly `0.0`).

That is **not** v1. ParametrizANI v1
(`parametrizani/reference_energy.py::_apply_dihedral_constraint`) restrains
one torsion with `FixInternals` and its own docstring says *"the dihedral
must be kept fixed while **all other degrees of freedom are relaxed**"*; its
conformer generator (`parametrizani/conformer_gen.py`) walks the angles
sequentially on one conformer with `MMFFAddTorsionConstraint` on that torsion
only and `MMFFAddPositionConstraint(idx, 0.05, 200)` as a weak tether.

`reports/validation.md` §4 line ~424 states the construction accurately —
*"scan one torsion at a time with the others held fixed"* — but **labels it
"the v1 approach"**, which is a factual error about v1, and `SUMMARY.md`
line 18 carries the resulting number with no qualification at all.

## 3. Did the published comparison score on its own training points? Yes.

`_score` evaluates over `gt.mask()`, i.e. **every usable node**, which
contains each method's training nodes. The fixed-slice separate fit trains on
`d` whole lines of the evaluation surface:

| molecule | training nodes | usable nodes | fraction of the evaluation surface |
|---|---|---|---|
| butanol | 47 | 576 | **8.2%** |
| ccssco | 52 | 5,828 | 0.9% |

Excluding each method's own training nodes moves the numbers like this:

| | full surface (published) | own training nodes excluded | change |
|---|---|---|---|
| butanol `nominal`, separate fixed slice | 0.5593 | 0.5812 | **+0.022 worse** |
| butanol `shared`, separate fixed slice | 2.3212 | 2.3650 | +0.044 worse |
| ccssco `nominal`, separate fixed slice | 3.2571 | 3.2670 | +0.010 worse |
| butanol `nominal`, joint (median of 20) | 0.4701 | 0.4776 | +0.008 worse |
| ccssco `nominal`, joint (median of 20) | 2.5119 | 2.5187 | +0.007 worse |

**The contamination had been flattering the separate approach, not the joint
fit** — the opposite of what one would assume. It is small (≤ 0.044) and does
not change any verdict, but the published numbers are train-contaminated and
should be quoted as held-out. A relaxed scan's points are **not grid nodes at
all**, so for it the full-surface score already *is* a held-out score; a
fixed slice gets 8% of the evaluation surface as free training data.

## 4. Old → new

| report | quantity | old | new | reason |
|---|---|---|---|---|
| SUMMARY.md | butanol, "`d` separate 1-D scans, equal budget" | 0.559-0.597 | **0.525** (relaxed, held out; fixed slice 0.581) | the old row was a fixed slice scored on its own training lines |
| SUMMARY.md | ccssco, "`d` separate 1-D scans, equal budget" | 2.947-3.257 | **2.661** (relaxed, held out; fixed slice 3.267) | same |
| SUMMARY.md | butanol, joint at same budget | 0.470 | 0.470 full / **0.478** held out | unchanged; held-out value added |
| SUMMARY.md | ccssco, joint at same budget | 2.512 | 2.512 full / **2.519** held out | unchanged; held-out value added |
| SUMMARY.md | "joint wins in 95-100% of draws" | 95-100% | **75-100%** | measured against the separate approach at its best, held out |
| SUMMARY.md | "at `d=3` the separate fit (3.257) is worse than doing nothing (3.198)" | stated | **does not survive** | true of a fixed slice; a relaxed multi-start scan gives 2.661, which beats default GAFF2 |
| SUMMARY.md | "in `shared` mode the separate approach breaks outright" | stated | **survives on butanol only** | butanol 1.322 (worse than GAFF2's 0.754); ccssco 2.659 **beats** GAFF2's 3.198 and is 0.088 from the joint median |
| SUMMARY.md | "12% of butanol / 36% of ccssco slices fail to beat GAFF2" | 12% / 36% | 12% / 38% in `nominal`; **90% / 85% in `shared`** | reproduced for `nominal`; the sentence does not say which mode and `shared` is far worse |
| validation.md §4 | "'Separate' is the v1 approach: … others held fixed" | stated | **factually wrong about v1** | v1 relaxes the other torsions (quoted in §2) |
| validation.md §4 | scoring description "over every usable node" | stated | add: that includes each method's training nodes | §3 |
| validation.md §4 pt 1 | best slice 0.4729 "essentially ties" the joint median 0.4701 | stated | held out: best slice 0.4914 vs joint 0.4776 | re-measured without training contamination |

## 5. Every method, both scorings (kcal/mol RMSE vs ANI-2x, mean-centred)

| molecule | mode | method | points | reference calls | full surface | held out |
|---|---|---|---|---|---|---|
| `butanol` | `nominal` | separate, **fixed slice** (published) | 47 | 47 | 0.5593 | 0.5812 |
| `butanol` | `nominal` | separate, relaxed, 4 starts (lowest `E_ref`) | 48 | 192 | 0.6066 | 0.6066 |
| `butanol` | `nominal` | separate, relaxed, 4 starts (in-basin) | 48 | 192 | 0.7245 | 0.7245 |
| `butanol` | `nominal` | separate, relaxed, 1 start | 48 | 48 | 0.5251 | 0.5251 |
| `butanol` | `nominal` | separate, relaxed, **v1 warm-start chain** | 48 | 48 | 0.5249 | **0.5249** |
| `butanol` | `nominal` | joint, equal points (median of 20) | 47 | 188 | 0.4701 | **0.4776** |
| `butanol` | `nominal` | joint, equal reference calls (median of 20) | 188 | 752 | 0.4096 | 0.4287 |
| `butanol` | `nominal` | full-grid joint fit (floor) | 576 | — | 0.3951 | — |
| `butanol` | `nominal` | default GAFF2 | 0 | 0 | 0.7538 | — |
| `butanol` | `shared` | separate, fixed slice (published) | 47 | 47 | 2.3212 | 2.3650 |
| `butanol` | `shared` | separate, relaxed, 4 starts | 48 | 192 | 1.3215 | **1.3215** |
| `butanol` | `shared` | separate, relaxed, in-basin | 48 | 192 | 2.2624 | 2.2624 |
| `butanol` | `shared` | separate, relaxed, 1 start | 48 | 48 | 3.1718 | 3.1718 |
| `butanol` | `shared` | separate, relaxed, v1 chain | 48 | 48 | 3.0645 | 3.0645 |
| `butanol` | `shared` | joint, equal points (median of 20) | 47 | 188 | 0.5171 | **0.5303** |
| `butanol` | `shared` | joint, equal reference calls | 188 | 752 | 0.3760 | 0.3998 |
| `butanol` | `shared` | full-grid joint fit (floor) | 576 | — | 0.3254 | — |
| `ccssco` | `nominal` | separate, fixed slice (published) | 52 | 52 | 3.2571 | 3.2670 |
| `ccssco` | `nominal` | separate, relaxed, 4 starts | 54 | 216 | 2.6611 | **2.6611** |
| `ccssco` | `nominal` | separate, relaxed, in-basin | 54 | 216 | 2.8387 | 2.8387 |
| `ccssco` | `nominal` | separate, relaxed, 1 start | 54 | 54 | 3.4894 | 3.4894 |
| `ccssco` | `nominal` | separate, relaxed, v1 chain | 54 | 54 | 3.3770 | 3.3770 |
| `ccssco` | `nominal` | joint, equal points (median of 20) | 52 | 208 | 2.5119 | **2.5187** |
| `ccssco` | `nominal` | joint, equal reference calls | 208 | 832 | 1.9597 | 1.9635 |
| `ccssco` | `nominal` | full-grid joint fit (floor) | 5,828 | — | 1.8302 | — |
| `ccssco` | `nominal` | default GAFF2 | 0 | 0 | 3.1982 | — |
| `ccssco` | `shared` | separate, fixed slice (published) | 52 | 52 | 4.2220 | 4.2344 |
| `ccssco` | `shared` | separate, relaxed, 4 starts | 54 | 216 | 2.6592 | **2.6592** |
| `ccssco` | `shared` | separate, relaxed, in-basin | 54 | 216 | 5.4345 | 5.4345 |
| `ccssco` | `shared` | separate, relaxed, 1 start | 54 | 54 | 4.6093 | 4.6093 |
| `ccssco` | `shared` | separate, relaxed, v1 chain | 54 | 54 | 10.7810 | 10.7810 |
| `ccssco` | `shared` | joint, equal points (median of 20) | 52 | 208 | 2.5626 | **2.5708** |
| `ccssco` | `shared` | joint, equal reference calls | 208 | 832 | 1.9142 | 1.9182 |
| `ccssco` | `shared` | full-grid joint fit (floor) | 5,828 | — | 1.6217 | — |

Joint-draw distributions (held out, equal points, 20 seeds): butanol
`nominal` median 0.4776, SD 0.0564, best 0.398, worst 0.698; butanol `shared`
median 0.5303, SD 0.0523; ccssco `nominal` median 2.5187, SD 0.1453, worst
2.786; ccssco `shared` median 2.5708, SD 0.2478, worst 3.129. Every one of
the 80 draws beats default GAFF2 in every cell (that part of the published
claim survives intact).

Fixed-slice distribution over slice positions (400 positions, held out):

| molecule | mode | median | best | worst | beats default GAFF2 |
|---|---|---|---|---|---|
| butanol | `nominal` | 0.6111 | 0.4914 | 0.9687 | 88% |
| butanol | `shared` | 1.2716 | 0.5341 | 3.1152 | **10%** |
| ccssco | `nominal` | 2.9645 | 2.1300 | 5.0024 | 62% |
| ccssco | `shared` | 4.1361 | 2.1340 | 16.0811 | **15%** |

Figure: `reports/figures/joint_vs_separate_fair.png`.

## 6. Fairness choices, stated, and what changes under each

1. **Where the scans are taken.** Both the fixed slice and every relaxed
   variant go through the **global ANI-2x minimum** of the grid (butanol
   `[-180, -60]`, ccssco `[-60, -80, -60]`) — the separate approach's best
   shot, not an average slice. The full slice-position distribution is also
   reported (table above); the median slice is 0.04–0.17 worse than the
   minimum slice, so quoting the minimum slice is the generous choice.
2. **Equal point budget** (47 / 52 distinct points) is the published axis and
   is kept. It is only equal in *compute* when both sides use the same number
   of starts per point. On the **single-start** grids used here, the 4-start
   relaxed separate fit spends 192 / 216 reference optimizations against the
   joint fit's 47 / 52 — it is being given **4× the compute** and still
   loses. On the rebuilt multi-start grids the multiplier cancels and equal
   points becomes equal compute.
3. **Equal reference optimizations** is therefore reported as a second axis:
   188 / 208 joint points against the relaxed scans' 192 / 216 calls. Under
   that accounting the joint fit wins **100% of draws in all four cells**,
   with gaps of +0.10 to +0.92 kcal/mol.
4. **Scoring.** Both the full surface (reproducing the published numbers
   exactly) and with each method's own training nodes excluded. §3.
5. **Which `E_MM`.** Both sides use the grid's `E_MM` with all `d` central
   bonds zeroed, so the `d` fitted series are additively combinable. This is
   the published choice and remains the generous one for the separate
   approach (real v1 zeroes one bond at a time and its `d` profiles are not
   additively combinable at all). The relaxed scans were generated with
   `zeroing="atom_indices"` to match, verified by re-computing 12 grid nodes
   with the rebuilt topology: **`E_MM` reproduces the grid to 0.0011
   (butanol) / 0.0010 (ccssco) kcal/mol centred RMS**, `E_ref` to 0.0031 /
   0.0143, with identical atom types and torsion-instance lists. That is
   ~50× below the smallest effect reported here.
6. **Start selection on the relaxed scans** is a post-processing choice, and
   all four are reported because which one is "v1" is a judgement: lowest
   `E_ref` over 4 starts (what a multi-start grid means), in-basin (closest
   to the scan origin), single start, and v1's own sequential warm-start
   chain. The **best of the four** is the bar the joint fit has to clear, and
   it is chosen *on the test surface* — deliberately generous to the separate
   approach.
7. **Which parameter sets each scan may identify** uses the published
   `_key_partition` rule unchanged, so the only difference between the fixed
   and relaxed versions is the training geometries. On both molecules the
   partition is clean (no contested keys).

## 7. What got worse, or did not survive

* **My own "best shot" hypothesis was wrong.** I predicted the in-basin
  selection rule would win because it keeps the profile smooth. It was the
  **worst** relaxed variant in 3 of the 4 cells (0.7245, 2.2624, 2.8387,
  5.4345).
* **v1's own warm-start chain — the most faithful reproduction — is not
  uniformly the best separate method.** It wins butanol `nominal` (0.5249)
  and is catastrophic on ccssco `shared` (**10.78** kcal/mol, 3.4× default
  GAFF2), because a chain cannot leave the basin it starts in. Reported, not
  tuned away.
* **Multi-start *hurts* a relaxed scan in `nominal` mode on butanol** (0.6066
  with 4 starts vs 0.5251 with 1). Cause identified: selecting the lowest
  `E_ref` per point can put consecutive scan points in different basins of
  the *unrestrained* torsions — at `phi_0 = 30°` the free C-C-C-O torsion
  jumps from -77° to +64° — which puts a step in the profile the Fourier
  series must absorb. The warm-start chain has no such step (asserted as a
  test).
* **Held-out scoring made the separate side worse, not the joint side.** The
  contamination I was asked to look for was working in the separate
  approach's favour.
* **Two published claims do not survive**: "at `d = 3` the separate fit is
  worse than doing nothing" and "in `shared` mode the separate approach
  breaks outright" (the latter survives on butanol only). Both were true of
  a fixed slice and are false of a relaxed multi-start scan.
* **The joint win rate drops** from 95–100% to 75–100%, with the two weakest
  cells at 75% (ccssco `shared`) and 80% (butanol `nominal`).

## 8. Three candidate sources of the joint advantage, kept apart

The remaining gap at equal points (+0.05 to +0.14 in three of four cells) has
at least three possible causes and **this experiment separates none of them**:

**(a) the fixed-slice strawman** — now removed; it accounted for roughly half
the published butanol `nominal` gap (+0.104 → +0.047) and most of the ccssco
`nominal` gap (+0.748 → +0.142).

**(b) reference noise.** Agent H measures the single-start grids violating
`E(-phi) = E(phi)` by 0.797 kcal/mol RMS on butanol, producing spurious sine
content (`c3-c3-c3-oh` phases of 160.3/144.7/11.3/335.1° where the rebuilt
grid gives 180.00/180.01/360.00/359.99°). A joint fit has more free
coefficients spread over the whole torus and can soak up more of that
artefact than a 1-D fit confined to two lines can — so **part of the
remaining advantage may be the joint fit fitting noise the separate fit
cannot reach**. If the gap narrows further on the rebuilt grids, that is the
candidate explanation, and the direction is predicted in advance here.

**(c) genuine coupling** — the project's actual claim. Still unseparated from
mere torus coverage, exactly as `SUMMARY.md` limitation 7 already concedes.
The decisive experiment remains the one validation.md names and nobody has
run: a **joint fit restricted to the scan lines**. If that recovers most of
the joint advantage, the advantage is coverage; if it does not, it is
coupling.

## 9. Exact replacement wording

### `SUMMARY.md`, lines 10–30 — replace with

> **Fitting `d` torsions simultaneously on a sparse random sample of the
> `d`-dimensional surface works, and at equal cost it beats fitting them
> separately from 1-D scans — by a clear margin where the parameter sets are
> not separately identifiable, and by a narrow one where they are.**
>
> | | 1-butanol `d=2` (576 nodes) | CH3CH2SSCH2OH `d=3` (5,832 nodes) |
> |---|---|---|
> | default GAFF2 | 0.754 | 3.198 |
> | full-grid joint fit (the floor) | 0.325 | 1.622 |
> | `d` separate **relaxed** 1-D scans, best of four protocols | 0.525 | 2.661 |
> | `d` separate scans as **fixed slices** of the grid | 0.581 | 3.267 |
> | **joint, same point budget** (47 / 52 points) | **0.478** | **2.519** |
>
> All RMSEs are scored with each method's own training points excluded, in
> `nominal` design mode. The joint fit wins **80%** of 20 independent draws
> on butanol and **90%** on ccssco at equal points, and **100%** at equal
> reference optimizations. Every one of 80 joint draws beats default GAFF2.
>
> An earlier version of this comparison built the separate fits as **fixed
> slices** of the `d`-dimensional grid, with every other torsion pinned at an
> arbitrary angle. That is not what v1 does — v1 relaxes them — and it
> overstated the joint advantage by roughly a factor of two at `d = 2` and
> five at `d = 3`. Against relaxed scans the joint advantage at equal points
> is **+0.047 (butanol) and +0.142 (ccssco) kcal/mol**, and two earlier
> claims do not survive: a relaxed separate fit at `d = 3` is *not* worse
> than doing nothing (2.661 vs 3.198), and in `shared` mode it does not
> "break outright" on ccssco (2.659, which beats default GAFF2 and is 0.088
> from the joint median).
>
> Where the joint fit does win decisively is `shared` mode on butanol
> (0.530 vs 1.322, 100% of draws): a single 24-point 1-D scan cannot identify
> the 7 parameter sets riding on those central bonds. That is an
> **identifiability** argument, not a coupling one. The variance argument
> also survives: a fixed-slice separate fit's quality depends on where you
> slice, with **12% of butanol and 38% of ccssco slices failing to beat
> default GAFF2 in `nominal` mode and 90% / 85% failing in `shared` mode**,
> while all 80 joint draws beat it.

### `validation.md` §4, lines 424–428 — replace with

> "Separate" here means `d` independent 1-D fits added together. Two
> constructions are compared, because they give different answers and only
> one of them is what anyone actually does:
>
> * **fixed slice** — the set of grid nodes with the other `d-1` angles
>   pinned at a chosen value (`scan_indices`). Needs no new chemistry, and is
>   what an earlier version of this section called "the v1 approach". **That
>   label was wrong**: v1 restrains one torsion and relaxes everything else
>   (`parametrizani/reference_energy.py::_apply_dihedral_constraint`, whose
>   docstring says so), and nobody fitting torsions one at a time would hold
>   the others at an arbitrary fixed angle. A fixed slice is a strawman and
>   its numbers are reported as such.
> * **relaxed scan** — one torsion restrained, the rest of the molecule free,
>   new chemistry generated by `benchmarks/validation/relaxed_scans.py` under
>   four protocols (4-start lowest-`E_ref`, 4-start in-basin, single-start,
>   and v1's own sequential warm-start chain with its
>   `MMFFAddPositionConstraint(idx, 0.05, 200)` tethers). The **best of the
>   four**, chosen on the test surface, is the bar the joint fit must clear.

### `validation.md` §4, fairness choice 4 — replace with

> 4. **Two scorings, both reported**: `E_MM` + exported AMBER correction vs
>    ANI-2x over every usable node, mean-centred (what was published), and
>    the same with each method's **own training nodes excluded**. The second
>    matters because a fixed-slice scan trains on `d` whole lines of the
>    evaluation surface — 8.2% of the butanol grid — and excluding them makes
>    the separate fit 0.010-0.044 kcal/mol *worse*. The published numbers
>    were therefore train-contaminated **in the separate approach's favour**.
>    A relaxed scan's points are not grid nodes, so for it the two scorings
>    coincide.

### `validation.md` §4, verdict points 3 and 4 — replace with

> 3. **At `d = 3` the gain survives the fairness fix but shrinks by 5×:**
>    +0.748 against a fixed slice, **+0.142 against the best relaxed scan**,
>    with 90% of draws winning. The claim that "the separate fit at the
>    minimum slice is worse than default GAFF2" is **true only of a fixed
>    slice** (3.267 vs 3.198); a relaxed 4-start scan reaches 2.661 and beats
>    default GAFF2 comfortably. At equal *reference optimizations* (208
>    points) the joint fit reaches 1.964 and wins 100% of draws.
> 4. **In `shared` mode the separate approach loses badly on butanol and
>    narrowly on ccssco.** Butanol: 1.322 against a joint median of 0.530,
>    100% of draws, and the relaxed scan does not even beat default GAFF2
>    (0.754) — a single 24-point 1-D scan cannot determine the 7 parameter
>    sets on those two central bonds, which is an identifiability failure and
>    the strongest form of the project's argument. ccssco: 2.659 against
>    2.571, a gap of 0.088 and a 75% win rate, so "breaks outright" is too
>    strong there. v1's warm-start chain is the worst variant in this mode
>    (3.065 butanol, **10.781** ccssco), because a chain cannot leave its
>    starting basin.

## 10. Reproduce

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python

# (1) relaxed 1-D scans, 4 independent starts, all starts stored.
#     --root / --e-mm-field / --zeroing are the only knobs that select the
#     surface; omit --root for the committed grids.
$PY benchmarks/validation/relaxed_scans.py --molecule butanol \
      --n-starts 4 --workers 3 --check-nodes 12 \
      --check-json reports/data/relaxed_scans_check_butanol.json \
      --json reports/data/relaxed_scans_butanol.json
$PY benchmarks/validation/relaxed_scans.py --molecule ccssco \
      --n-starts 4 --workers 3 --check-nodes 12 \
      --check-json reports/data/relaxed_scans_check_ccssco.json \
      --json reports/data/relaxed_scans_ccssco.json

# (2) v1's own protocol: the sequential warm-start chain
$PY benchmarks/validation/relaxed_scans.py --molecule butanol --v1-chain \
      --workers 2 --skip-check \
      --json reports/data/relaxed_scans_v1chain_butanol.json
$PY benchmarks/validation/relaxed_scans.py --molecule ccssco --v1-chain \
      --workers 3 --skip-check \
      --json reports/data/relaxed_scans_v1chain_ccssco.json

# (3) the comparison (seeds 0..19 for the joint draws, 1234 for the slice sample)
$PY benchmarks/validation/joint_vs_separate_relaxed.py --molecule butanol \
      --scans reports/data/relaxed_scans_butanol.json \
      --v1-chain-scans reports/data/relaxed_scans_v1chain_butanol.json \
      --draws 20 --json reports/data/joint_vs_separate_fair_butanol.json
$PY benchmarks/validation/joint_vs_separate_relaxed.py --molecule ccssco \
      --scans reports/data/relaxed_scans_ccssco.json \
      --v1-chain-scans reports/data/relaxed_scans_v1chain_ccssco.json \
      --draws 20 --json reports/data/joint_vs_separate_fair_ccssco.json

# (4) figure and the tables in this fragment
$PY benchmarks/validation/figures_preaudit.py --only item4
$PY benchmarks/validation/preaudit_tables.py --item 4
```

For the rebuilt grids add `--root <dir>` to every command; for the type-level
`E_MM` add `--zeroing atom_types --e-mm-field e_mm_types` to (1) and (2) and
`--e-mm-field e_mm_types` to (3). A mismatched pair is refused, not silently
mixed.

Wall time: 47 s + 238 s (scans), 43 s + 110 s (chains), ~5 min + ~9 min (the
two comparisons, 400 slice positions each), ≤ 3 workers throughout.

**Raw data:** `reports/data/relaxed_scans_{butanol,ccssco}.json`,
`relaxed_scans_v1chain_{butanol,ccssco}.json`,
`relaxed_scans_check_{butanol,ccssco}.json`,
`joint_vs_separate_fair_{butanol,ccssco}.json`.
**Tests:** `tests/test_validation_relaxed_scans.py` (30 tests — the fixed
slice pins every other torsion, the relaxed scans do not, the training
overlap, the four selection rules, the chain's smoothness, the topology
match, the `E_MM` pairing guard). Full suite: **607 passed, 20 skipped**
(was 571 passed, 20 skipped); nothing weakened or deleted.
