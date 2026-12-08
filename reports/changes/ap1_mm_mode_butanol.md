# A-P1 on butanol: the strain costs far more, and two of butane's three findings do not survive

> ### Superseded denominators — read this first (added 2026-12-08)
>
> **§10 item 3's recommendation was accepted and carried out**, in
> `reports/changes/ap1_sidecar.md`: the type-level `E_MM` sidecar is now a
> single point at `geom_mm`, benchmark-scoped, with every dependent number
> re-derived. Consequences for this fragment:
>
> 1. **Every "x the floor" ratio below is against the superseded floor
>    0.208484**, now **0.20243576096284266** — so the ratios are ~3% low. The
>    measured quantities themselves are unaffected.
> 2. **Quantity (i) — the sidecar re-minimisation, 0.1261 sd — no longer
>    exists.** §5's predictions were confirmed exactly: floor 0.202436,
>    production fit 0.257946, conditioning untouched, the auto-ridge still
>    firing at 1e-4, `E_MM` exactly reproducible from committed files.
> 3. **This fragment cannot be regenerated** — a rerun would measure (i) as
>    zero. It is frozen as the measurement that justified the fix, with both
>    the pre-fix and post-fix floors pinned in
>    `tests/test_mm_mode_default_is_unchanged.py`.
> 4. **§4's exported-amplitude table moved**: on the corrected surface the
>    unregularised butanol export is max|PK| **951.30** / sum **3864.79** /
>    **559x** cancellation, against 1679 / 7300 / 1074x here. The conclusion is
>    unchanged — 559x is still 56x the `cancellation_warn` of 10, and
>    `single_point_at_reference` still does not reverse the verdict.
>
> **The recommendation stands unchanged**: `mm_mode` is still `"relaxed"`, and
> §6's branch-consistency defect (p95 0.5518, max 0.9965) remains **open and
> untouched** — the sidecar fix takes `geom_mm` as given.

> **This fragment measures. It decides nothing and it changes no default.**
> `MMSettings.mm_mode` is still `"relaxed"` (DESIGN 11.1, the owner's decision
> of 2026-11-23). No committed grid, sidecar or published `reports/data/` file
> was regenerated — **including `reports/data/mm_mode_butane.json`**, which was
> re-run and diffed rather than overwritten (§9). The only new files are
> `reports/data/mm_mode_butanol.json` and this fragment; the only edited files
> are the harness (now parameterised by molecule, not forked) and the test that
> pins it.
>
> **Butanol** (`d = 2`, 576 nodes, 15 deg step, 27 type-level zeroed terms).
> `reports/changes/ap1_mm_mode_butane.md` §10 listed what butane could not
> settle. Everything on that list is measured here except `d = 3`, and **two
> of butane's own findings reverse**.

## 0. The answer, in absolute kcal/mol

Butane's verdict was argued from ratios against a 0.0042 floor, with an
absolute gap of 0.0057 kcal/mol — "nearly free in absolute terms". On butanol
the same quantities are chemically decisive, and they point the **same way, much
harder**:

| | butane | **butanol** | x butanol's floor (0.208484) |
|---|---|---|---|
| target error removed by `single_point_at_reference` — sidecar re-minimisation (i), sd | 0.0502 | **0.1261** | **0.605x** |
| …total change to the target surface, (i)+(ii), sd | 0.1245 | **0.6420** | 3.08x |
| **MM strain added** — median above the MM minimum | 0.3264 | **1.2782** | **6.13x** |
| …p95 / max | 0.55 / 0.56 | **2.6134 / 4.5533** | 12.5x / 21.8x |
| …centred RMS (the part no fitted `c0` absorbs) | 0.0933 | **0.5622** | 2.70x |
| **fraction of the strain the exportable series can absorb** | **87%** | **45%** | — |
| effect on the floor | +0.0057 | **+0.1445** (0.208484 → **0.353017**) | 1.69x looser |
| effect on the production fit | +0.0152 | **+0.1107** (0.267741 → **0.378473**) | 1.41x worse |

**The strain costs more than the inconsistency, and on butanol it is not
close: 1.28 kcal/mol of strain added to remove 0.13 kcal/mol of
inconsistency.** The decision costs **0.1445 kcal/mol of floor** and
**0.1107 kcal/mol of shipped accuracy** — 25x and 7x butane's absolute gaps,
and now a quarter of the entire improvement the method delivers over GAFF2
on this grid (0.7615 → 0.2085, i.e. 0.553 kcal/mol).

Three butane findings, tested rather than assumed:

| butane said | butanol says |
|---|---|
| **1.** the auditor's 0.049 is the *sidecar's*, not `mm_mode`'s (`controlled_by_mm_mode: false`) | **confirmed**, and 0.1261 reproduces the auditor's 0.1260 exactly (§1) |
| **2.** `single_point_at_reference` is worse | **confirmed and strengthened** — 1.69x looser floor, and now worth 0.14 kcal/mol (§3) |
| **3.** fixing the sidecar instead is free and better | **partly confirmed**: floor 0.202436, tighter than published; but the auto-ridge still fires and the export is not improved (§5) |
| §2's **87% absorbable** | **overturned: 45%** (§2), and the residue is where the floor damage comes from |
| §6's **integrability reversal** (9.4x → 0.3x) | **overturned: 4.94x → 3.58x, with max&#124;PK&#124; getting *worse*** (§4). It does **not** reverse the verdict |
| §4's near-zero MM hysteresis (p95 0.0011) | **structural, as butane itself warned**: butanol p95 **0.5993** (2.87x the floor), all of it branch switching (§6) |

## 1. The auditor's butanol number, reproduced

| | definition | controlled by `mm_mode`? | sd | centred RMS | max centred | x floor (sd) |
|---|---|---|---|---|---|---|
| **(i)** | type-level sidecar `e_mm` − type-level single point at `geom_mm` | **no** | **0.1261** | 0.1260 | **0.7199** | 0.605 |
| **(ii)** | single point at `geom_ref` − same at `geom_mm` | **yes** | 0.5627 | 0.5622 | 3.0634 | 2.699 |
| (ii′) | same on the index-level system | yes | 0.5077 | 0.5072 | 2.6547 | 2.435 |
| (ii″) | single point at `geom_ref` − the published sidecar `e_mm`, i.e. (i)+(ii) | yes | 0.6420 | 0.6415 | 3.5993 | 3.080 |
| (iii) | index-level − type-level zeroing, both at `geom_mm` | no | 0.1027 | 0.1026 | 0.6153 | 0.492 |

`audit/findings_A.md` §4.3 butanol row reports sd **0.1260**, max dev
**0.719**. Measured here independently: sd **0.12608**, max absolute centred
deviation **0.71990**. That is +0.06% on the sd and +0.12% on the max
deviation. **The auditor's finding is exact on butanol, as it was on butane.**

Two things follow that the butane fragment also found, and they survive:

* **(i) is the benchmark sidecar's, not the shipped code path's.**
  `type_level_emm.py` re-minimises from `geom_mm` and does not ship the
  geometry it reaches; the design matrix measures angles on `geom_mm`.
  Production `mm.py` in `relaxed` mode measures `res.angles` on the geometry
  it minimised to. Re-running the sidecar's own minimisation from `geom_mm`
  reproduces the stored `e_mm` to **exactly 0.0 at all 576 nodes** (§6, row 3),
  so (i) is a deterministic re-minimisation displacement, not solver noise.
* **(i) is now *smaller* than the floor it is used to measure (0.605x).** On
  butane it was 11.97x. The auditor's own butanol framing — "0.126 against a
  0.2158 floor (58%)" — is what is reproduced; against the corrected basis
  minimum it is 60.5%. The quantity A-P1 is about is **real on both grids and
  worst on butanol in absolute terms**, but on butanol it is no longer larger
  than the floor.

Geometric cause, from the committed geometries: driven-angle shift p95 1.31 deg
/ max 1.88 deg (butane 0.40 / 0.47), torsion-instance shift p95 5.97 deg /
max 10.81 deg (butane 2.83 / 5.04), RMS Cartesian displacement 0.093 A mean /
0.356 A max (butane 0.028 / 0.042). Everything about the displacement is
3-8x butane's.

## 2. Overturned: only 45% of the strain is absorbable, not 87%

This is the finding butane said to go and get, and it came out against butane.

`E_MM` at `geom_ref` minus the restrained MM minimum, type-level zeroing, all
576 nodes usable, **nowhere below zero** (0/576), so this is strain and not a
convergence artefact:

| | median | p95 | max | min | mean | centred RMS |
|---|---|---|---|---|---|---|
| type-level | **1.2782** | 2.6134 | 4.5533 | 0.7081 | 1.4899 | **0.5622** |
| index-level | 1.2719 | 2.4545 | 4.1217 | 0.7073 | 1.4671 | 0.5072 |
| x the floor | 6.13 | 12.5 | 21.8 | 3.40 | 7.15 | 2.70 |

Projected on `{cos,sin}(n phi)`, `n = 1..6` — the same ladder `FitSettings`
offers the fit, and the same projection that produced butane's 87%:

| basis | columns | residual RMS | x floor | absorbed (RMS) | absorbed (variance) |
|---|---|---|---|---|---|
| **butane**, additive in its 1 driven angle | 13 | 0.0125 | 2.98 | **86.6%** | 98.2% |
| **butanol**, additive in both driven angles | 25 | **0.3112** | **1.49** | **44.6%** | 69.4% |
| butanol, with all cross terms (not exportable) | 169 | 0.1395 | 0.67 | 75.2% | 93.8% |

(Measured at the grid targets; at `angles_mm` 44.1% and at `angles_ref` 44.6%,
so the choice of angle source changes nothing. Butane's row is re-measured by
the same code, not quoted: it reproduces the fragment's 0.0125 residual.)

**An additive cosine series is the only functional form a frcmod can hold**, and
it can take less than half of butanol's strain. The 0.3112 unabsorbable residue
is **1.49x the published floor on its own** and predicts the floor damage
actually observed: `sqrt(0.353017² − 0.208484²) = 0.2849`, against a measured
residue of 0.3112. On butane the same check gave 0.0090 against 0.0125. The
mechanism is the same on both grids; only the magnitude of the unabsorbable part
differs, and it differs by 25x.

## 3. The fits

Basis minimum = `gtfit.FLOOR_SETTINGS_OVERRIDES` (`term_search="none"`,
`ridge_auto=False`, `ridge=0.0`), scored against ANI-2x with the **exported**
parameter sets on all 576 usable nodes, DESIGN 3.2a. "Production" is
`FitSettings()` as shipped — greedy term search, automatic ridge.

### `shared`, the consistent configuration (27 type-level instances, 71 columns)

| `E_MM` | geometry | floor | cond | rank | production | production cond | ridge |
|---|---|---|---|---|---|---|---|
| sidecar, re-minimised — **as published** | `geom_mm` | **0.208484** | 6.010e4 | 71/71 | **0.267741** | 5.291e4 | 1e-4 |
| single point at `geom_mm` — relaxed, reproducible (§5) | `geom_mm` | **0.202436** | 6.010e4 | 71/71 | 0.257946 | 3.252e4 | 1e-4 |
| single point at `geom_ref` — **`single_point_at_reference`** | `geom_ref` | **0.353017** | **1.978e4** | 71/71 | **0.378473** | **5.639e2** | 0 |

Both published anchors reproduce **bit-for-bit** through this harness: the floor
0.20848411962364335 at `cond` 60100.83852265595
(`reports/data/floor_definition.json`), and the production fit
0.2677413454061554 — the number attached to the shipped `fitted_ridge` force
field in `reports/data/item9b_md_butanol.json`. That is what makes the other
rows comparable.

### `nominal`, both `E_MM` surfaces

| `E_MM` | geometry | floor | cond | production |
|---|---|---|---|---|
| index-level, as published | `geom_mm` | **0.297873** | 1.036 | 0.299692 |
| index-level single point | `geom_mm` | 0.297873 | 1.036 | 0.299692 |
| index-level single point | `geom_ref` | **0.446707** | 1.000 | 0.446707 |
| type-level sidecar, as published | `geom_mm` | **0.355013** | 1.037 | 0.356656 |
| type-level single point | `geom_ref` | 0.453183 | 1.000 | 0.454244 |

**The floor gets looser in every mode**: `shared` 1.69x (+0.1445), `nominal`
index-level 1.50x (+0.1488). Against §5's relaxed-and-reproducible floor the
`shared` penalty is 1.74x.

**The fairness control, because part of the loosening is the geometry.**
`geom_ref` is a worse place to evaluate GAFF2: the unmodified GAFF2 single point
scores **0.774566** centred RMSE against ANI-2x at `geom_mm` and **1.193061** at
`geom_ref` (1.54x; on butane 0.0816 → 0.1043, 1.28x). Normalised by its own
baseline the improvement delivered is **3.72x** relaxed against **3.38x** at the
reference geometry. So relaxed still wins on the honest denominator, but by
1.10x rather than 1.69x — a weaker margin than butane's 1.9x. **Reported
because it is the one number in this fragment that argues the floor comparison
overstates the case.** It does not change the sign, and it does not touch the
0.1107 kcal/mol the *shipped* fit loses.

## 4. Overturned: the integrability argument does not reverse the verdict

Butane's §6 was the one result that could have overturned the recommendation:
`single_point_at_reference` exported a dramatically healthier field (cancellation
9.4x → 0.3x, max&#124;PK&#124; 10.96 → 0.56). **On butanol it does not
replicate.** Exported-amplitude health, `shared` mode (`cancellation_ratio` is
`fitting._cancellation_diagnostics`' own quantity, `sum|PK|/IDIVF` over the
correction's peak-to-peak range):

| `E_MM` | fit | sum&#124;PK&#124;/IDIVF | max&#124;PK&#124; | range | **cancellation** | ridge |
|---|---|---|---|---|---|---|
| sidecar at `geom_mm` — as published | basis minimum | 7300.20 | 1679.06 | 6.80 | **1074x** | 0 |
| single point at `geom_mm` | basis minimum | 7429.19 | 1703.20 | 6.90 | **1077x** | 0 |
| single point at `geom_ref` | basis minimum | 466.13 | 63.77 | 7.68 | **60.7x** | 0 |
| sidecar at `geom_mm` — as published | **production** | 32.86 | 4.14 | 6.65 | **4.94x** | 1e-4 |
| single point at `geom_mm` | **production** | 30.08 | 5.63 | 6.79 | **4.43x** | 1e-4 |
| single point at `geom_ref` | **production** | 27.13 | **5.79** | 7.59 | **3.58x** | 0 |

Why this reverses butane's reversal, in two steps:

1. **The 20 fs failure belongs to the *unregularised* export, and the
   production path no longer produces it.** `reports/data/item9b_md_butanol.json`
   runs three force fields on the production Langevin protocol: `gaff2` survives
   300 K, the unregularised `fitted` fit (RMSE 0.2158, cancellation 1043x,
   max&#124;PK&#124; 1633) **fails at 1 K**, and `fitted_ridge` — the field the
   package ships, RMSE 0.2677, which is the first production row above at 4.94x
   — **survives 300 K**, with max force 12.06 kcal/mol/A against the
   unregularised fit's 96.86. The automatic ridge (DESIGN 3.8a) already closed
   the integrability hole on the path a user travels.
2. **So the only thing `single_point_at_reference` can still buy is 4.94x →
   3.58x — and it buys that while making the largest exported amplitude
   *worse*** (max&#124;PK&#124; 4.14 → 5.79) and the correction range wider
   (6.65 → 7.59). For the basis minimum it is a real 17.7x improvement
   (1074x → 60.7x, max&#124;PK&#124; 1679 → 63.8), but 60.7x is still 6x above
   the project's `cancellation_warn = 10` and nowhere near butane's "clean,
   physically sized, plausibly integrable" 0.3x — and a basis-minimum fit must
   never be exported anyway (`gtfit.FLOOR_SETTINGS_OVERRIDES`' own docstring).

**Verdict on the integrability question, stated plainly: it does not reverse
the recommendation on butanol.** Butane's §6 rider was a `d = 1` artefact of a
grid whose production fit needed a 1e-7 ridge; butanol's production fit is
already integrable, so the axis on which `single_point_at_reference` won no
longer has anything at stake, and on the sub-axis that remains
(max&#124;PK&#124;) it loses.

## 5. The sidecar fix on butanol: still better, but not free and not a cure

Single-pointing the type-level system at `geom_mm` instead of re-minimising
there — the cheap fix butane recommended, scoped to the benchmark:

| | butane | butanol |
|---|---|---|
| floor | 0.003868 (**8% tighter**) | **0.202436** (**2.9% tighter**, −0.006048) |
| conditioning | unchanged, 4.339e6 | unchanged, 6.010e4 |
| production fit | 0.015394 (−0.001596) | **0.257946** (−0.009795) |
| auto-ridge | **stops firing** (1e-7 → 0) | **still fires** (1e-4 → 1e-4) |
| production cond | 9.169e5 → 1.165e3 | 5.291e4 → 3.252e4 |
| basis-minimum cancellation | 1594x → 163x | **1074x → 1077x (no change)** |
| `E_MM` exactly reproducible from committed files | yes | yes |

**Confirmed where it matters and contradicted where butane over-claimed.** The
floor is tighter, the shipped fit is better by 0.0098 kcal/mol, the conditioning
is not traded, and `E_MM` becomes exactly reproducible — which is the property
the auditor asked for. But butane's "auto-ridge stops firing" does **not**
generalise, and the fix does nothing at all for the exported amplitudes: the
collinearity that drives cancellation is a property of the `shared` design
matrix, not of which `E_MM` it is fitted to. **It remains out of scope here**
(it would regenerate a committed sidecar other published numbers depend on) and
is still worth doing, on strictly smaller grounds than butane claimed.

## 6. butanol's MM hysteresis: real, 500x butane's, and entirely branch switching

The third error term `mm.py`'s docstring flags. Butanol has one non-driven
rotamer (the hydroxyl `C-C-O-H`, atoms 2-3-4-14), so unlike butane it **can**
show the mechanism that produced the `d = 3` p95 of 2.70. Same type-level
restrained minimisation at every node from **six** committed starts — `geom_mm`
itself, `geom_ref`, and one grid step in each direction **along each driven
dihedral** (the 24x24 lattice's real neighbours, not flat index ±1): 6 x 576 =
3456 OpenMM minimisations, 307 s, **all 576 nodes converged from all 6 starts**.

| | median | p95 | max | x floor (p95) | butane (p95) |
|---|---|---|---|---|---|
| spread over the six starts | **0.0114** | **0.5993** | 1.0406 | **2.87** | 0.0011 |
| stored minus best branch found | 0.0006 | 0.5518 | 0.9965 | 2.65 | 0.0005 |
| sidecar `e_mm` minus a re-run from `geom_mm` | **0.0** | **0.0** | **0.0** | 0 | 0.0 |
| …spread where all starts kept one branch (278 nodes) | 0.0015 | 0.0073 | 0.1617 | 0.03 | — |
| …spread where starts reached different branches (298 nodes) | **0.2347** | **0.6663** | 1.0406 | **3.20** | — |

**Butane's 0.0011 was structural, exactly as butane's own §10 warned.** On
butanol the same measurement gives p95 **0.5993**, a factor of **552**, and the
last two rows say why: at the 278 nodes where every start kept the same
hydroxyl branch the spread is **0.0073 at p95 (0.035x the floor)** — butane's
answer, reproduced — and at the 298 nodes (52%) where the starts reached
different branches it is **0.6663 at p95**. The hysteresis *is* the branch
switching; there is no third cause.

**Does it dominate?** No, but it is no longer negligible, and it ranks second of
three:

| term | butanol | x floor | controlled by `mm_mode`? |
|---|---|---|---|
| MM strain added by `single_point_at_reference` (median) | **1.2782** | 6.13 | **yes** |
| **MM hysteresis** (spread, p95) | **0.5993** | 2.87 | no |
| sidecar re-minimisation (i), the auditor's A-P1 (sd) | 0.1261 | 0.605 | no |

It is 4.8x the error A-P1 is about and 2.9x the floor, but it is still below the
strain, so **it does not reorder the `mm_mode` question** — which is what butane
could not rule out. The `d = 3` p95 of 2.70 is 4.5x butanol's, consistent with
the same mechanism on a molecule with more soft non-driven coordinates; butanol
confirms the mechanism and the scaling without settling `d = 3`.

**One inconvenient by-product, which is nobody's finding so far and is not
`mm_mode`'s either.** `stored minus best branch` is p95 **0.5518** / max
**0.9965**: at the upper tail the *published* butanol `E_MM` sits up to
1 kcal/mol above a lower restrained minimum reachable at the same node from a
committed neighbour. The median is 0.0006, so most nodes are at their best
branch, but the grid's `E_MM` surface is **not branch-consistent across its
nodes**, and that error is 4.4x the sidecar artefact the audit raised as P1.
It belongs to the grid's geometry generation, not to `mm_mode`, and nothing in
this fragment addresses it.

## 7. The mechanism, joined up

The three new measurements are one story, and the per-node data closes it:

* 50 of 576 nodes (**8.7%**) have `geom_mm` and `geom_ref` on **different
  branches** of the hydroxyl rotamer (gap > 60 deg; median gap 12.3 deg,
  p95 91.5 deg, max 99.2 deg).
* The branch **switches between grid-adjacent nodes**: on `geom_mm`, 163 of 576
  adjacent pairs along the second dihedral and 56 along the first (max step
  138 deg); on `geom_ref`, 148 and 50. A quantity that jumps 138 deg between
  adjacent nodes is **not** a smooth function of the driven angles.
* The strain is **2x larger** on the mismatched nodes: median 2.5077 against
  1.2529, centred RMS 0.7124 against 0.3900.
* And those 8.7% of nodes carry **49.0%** of the unabsorbable residual's sum of
  squares (residual RMS 0.7395 on them against 0.2326 elsewhere, 3.2x).

That is butane's §10 prediction confirmed in its own terms — *"In 2 or 3
dimensions the non-driven relaxation can change branch between adjacent
nodes, and a branch-switching strain is **not** a smooth function of the
driven angles"*. It is why 87% became 45%, and 45% is why 0.0057 became
0.1445.

## 8. Published numbers: none moved

| report | quantity | old | new | reason |
|---|---|---|---|---|
| — | — | — | — | **nothing published was changed.** Every number here is new and lives in `reports/data/mm_mode_butanol.json`, reported beside the published value it compares against rather than replacing it. |

The published butanol floor is still 0.20848411962364335
(`reports/data/floor_definition.json`) and is reproduced bit-for-bit here; the
shipped production fit is still 0.2677413454061554 and is likewise reproduced;
`mm_mode` is still `"relaxed"`; the committed grids, sidecars and
`reports/data/` files are byte-identical.

### What got worse or did not survive (mandatory)

* **butane's 87% absorbable strain did not survive**: 45% on butanol (§2).
* **butane's integrability reversal did not survive**: 4.94x → 3.58x instead of
  9.4x → 0.3x, with max&#124;PK&#124; getting worse (§4).
* **butane's "the auto-ridge stops firing" did not survive** the sidecar fix:
  it still fires at 1e-4 on butanol, and the fix leaves the basis-minimum
  cancellation untouched at ~1075x (§5).
* **butane's near-zero MM hysteresis did not survive**: p95 0.0011 → 0.5993
  (§6).
* **The fairness control is weaker than butane's**: normalised by each
  geometry's own GAFF2 baseline, relaxed wins by 1.10x on butanol against 1.9x
  on butane (§3).
* **A new error term, larger than A-P1's, is uncovered and not fixed**: the
  committed butanol `E_MM` is up to 1 kcal/mol above the best reachable branch
  (§6).

## 9. The harness: parameterised, not forked — and butane re-run to prove it

`benchmarks/validation/mm_mode_butane.py` is now **one harness for both
molecules** (`--molecule`, a `MOLECULES` table of per-grid constants, and a
grid-adjacency helper that reduces to flat index ±1 at `d = 1`). It was not
copied: this project already carries six defects traceable to two
implementations of one quantity.

Butane was re-run through the parameterised harness and diffed against the
committed record **leaf by leaf** (1619 leaves):

| | result |
|---|---|
| leaves present in the committed record that **changed** | **1** — `mm_hysteresis/wall_time_s`, 10.089466 s → 9.574548 s |
| leaves present in the committed record that were **lost** | **0** |
| **every measured value** — all floors, all fits, all conditioning, all 36 hysteresis rows, the whole v1 regression | **identical, bit for bit** |
| leaves **added** (new metrics, all additive) | 88 — `cancellation_ratio` per fit (16), `strain_absorbability` (18), `nondriven_branches` (10, empty by construction on butane), `mm_hysteresis` grid/branch fields (44) |

The one difference is a wall-clock timing, not a measurement. Per the
instruction to diff rather than overwrite, **`reports/data/mm_mode_butane.json`
was left exactly as committed**; the re-run lives only in the diff above. Its
`strain_absorbability` section (86.6% absorbed, residual 0.0125) is what §2
quotes for butane, and it reproduces the butane fragment's own figure.

## 10. Recommendation

**Keep `mm_mode = "relaxed"`. Butanol does not weaken butane's conclusion — it
is the stronger case for it**, and both of butane's riders against it are now
measured and both fail.

1. **On accuracy the trade is 10:1 against `single_point_at_reference` and now
   costs real kilocalories.** It would add 1.2782 kcal/mol of median MM strain
   (0.5622 centred RMS) to remove 0.1261 sd of sidecar inconsistency, and it
   makes the floor 1.69x looser (+0.1445) and the shipped fit 1.41x worse
   (+0.1107). Less than half that strain is absorbable by an exportable series,
   against 87% on butane, because the non-driven rotamer switches branch
   between adjacent nodes.
2. **The integrability counter-argument is closed, not open.** The field that
   destroyed butanol in 20 fs was the unregularised export; the shipped
   `fitted_ridge` export already survives 300 K at 4.94x cancellation.
   `single_point_at_reference` would move that to 3.58x while raising
   max&#124;PK&#124; from 4.14 to 5.79. There is nothing material left to win.
3. **Fix the sidecar — yes, do it, on narrower grounds than butane claimed.**
   Single-pointing `type_level_emm.py` at `geom_mm` gives a floor of 0.202436
   (2.9% tighter than published), a production fit 0.0098 better, identical
   conditioning, and an `E_MM` exactly reproducible from committed files, which
   is what A-P1 actually asks for. It is strictly better than today's published
   configuration on **both** grids at no strain cost. But it is a *benchmark*
   change that regenerates a committed sidecar, it does not reduce the exported
   cancellation at all, and on butanol it does not stop the auto-ridge firing.
   It belongs in a separate, benchmark-scoped change with the dependent
   published numbers re-derived — not in this fragment and not in production.
4. **Two things this fragment opens and does not close**, both outside
   `mm_mode`: butanol's `E_MM` is not branch-consistent across its nodes (§6,
   p95 0.55 / max 1.00 kcal/mol above the best reachable branch), and the
   `d = 3` hysteresis of p95 2.70 is now a *confirmed mechanism* rather than a
   docstring claim — butanol gives 0.5993 with one soft coordinate, so a grid
   with several is expected to be worse, and `d = 3` still has not been
   measured.

## Reproduce

```bash
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/path/to/envs/parametrizani2/bin/python

# this fragment -> reports/data/mm_mode_butanol.json  (~5.5 min, 3456 minimisations)
$PY benchmarks/validation/mm_mode_butane.py --molecule butanol

# butane, unchanged entry point and unchanged output path (~11 s).
# Section 9 diffed it to a scratch path instead, so the committed record is
# never overwritten:
$PY benchmarks/validation/mm_mode_butane.py --out /tmp/rerun_butane.json

# the pins (11 butane + 11 butanol)
$PY -m pytest -q -p no:randomly tests/test_mm_mode_default_is_unchanged.py

# the whole suite
$PY -m pytest -q -p no:randomly
```

No seeds are consumed: every number is a deterministic single point or
minimisation from a committed geometry, the hysteresis starts are the committed
`geom_mm`/`geom_ref` stacks rather than fresh embeddings, and the two runs of
the butanol measurement agree on every non-timing leaf. CPU only; no ANI-2x, no
GPU, no AmberTools (the shipped prmtop and the cached
`benchmarks/ground_truth/work/butanol/topology.json` are used). Wall time:
single points and all 16 fits 10 s, hysteresis 307 s.

**Env.** macOS 14.5 arm64, Python 3.12.13, NumPy 2.4.6, OpenMM 8.5.1,
RDKit 2025.09.5, single-threaded BLAS.

**Suite.** 1217 passed, 3 skipped, 0 failed on `audit` before this work;
**1228 passed, 3 skipped, 0 failed** after (the 11 new butanol pins). No test
was weakened, skipped or deleted.

## Files

| file | what |
|---|---|
| `benchmarks/validation/mm_mode_butane.py` | edited — one harness, parameterised by molecule; new `strain_absorbability`, `nondriven_branches`, `grid_neighbours`; `cancellation_ratio` recorded per fit |
| `reports/data/mm_mode_butanol.json` | new — every number above, plus the full per-node tables |
| `reports/data/mm_mode_butane.json` | **unchanged** — re-run and diffed (§9), not regenerated |
| `tests/test_mm_mode_default_is_unchanged.py` | edited — 11 new pins: the butanol record, the harness's single entry point, and the three butane findings this fragment overturns, in the direction they came out |
| `reports/changes/ap1_mm_mode_butanol.md` | this fragment |
