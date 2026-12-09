# A-P1, fixed at its actual lever: the type-level `E_MM` sidecar

> **Benchmark-scoped. No production default changed.** `MMSettings.mm_mode` is
> still `"relaxed"` (DESIGN 11.1), `FitSettings()` is untouched, and
> `parametrizani2/` behaviour does not move — pinned by
> `tests/test_mm_mode_default_is_unchanged.py` and
> `tests/test_floor_is_the_basis_minimum.py::test_production_defaults_are_untouched_by_the_floor_definition`.
>
> **This is a different change from the 2026-12-06 floor redefinition** and the
> two must not be conflated. That one changed how a floor is *computed*
> (`term_search="none"`, the basis minimum). This one changes the `E_MM`
> surface the floor is computed *on*. Both tightened the floors, and every
> table below states which change a delta belongs to.

## 0. The defect, and the fix

`benchmarks/ground_truth/type_level_emm.py` produced the type-level `E_MM` by
**re-minimising** the type-level-zeroed system from `geom_mm` and **not
shipping the geometry it reached**, while every design matrix built on that
sidecar went on measuring its angles on `geom_mm`. `E_MM` and the angles
described two different geometries. That is audit finding A-P1. The superseded
script's own docstring called the displacement "second-order"; on butane it was
**twelve times the floor it was used to measure**.

The fix is one line of specification: **single-point the same zeroed system at
`geom_mm`**, the geometry the design matrix actually uses
(`--emm-at geom_mm`, now the default). `E_MM` and the angles then describe one
geometry, and the surface is exactly reproducible from committed files — which
is what A-P1 asked for.

**`mm_mode` was not the lever and did not move.** Production `mm.py` in
`relaxed` mode already measures `res.angles` on the geometry it minimised to,
so it never carried this defect. That was settled by measurement on two grids
(`reports/changes/ap1_mm_mode_butane.md`,
`reports/changes/ap1_mm_mode_butanol.md`): switching `mm_mode` would have added
1.28 kcal/mol of median MM strain on butanol to remove 0.13 of inconsistency.
Both fragments' §5 recommended exactly the change made here.

Measurement: `benchmarks/validation/ap1_sidecar.py` →
`reports/data/ap1_sidecar.json`.

## 1. The artefact, re-measured — and the auditor is reproduced on all three grids

`old_minus_new`: the superseded re-minimised `E_MM` minus a single point at
`geom_mm`, per node. This *is* A-P1's target error.

| grid | nodes | sd | centred RMS | max abs | auditor's sd (`audit/findings_A.md` §4.3) | x the pre-fix floor |
|---|---|---|---|---|---|---|
| butane | 36 | **0.050213** | 0.049511 | 0.149734 | 0.0494 | **11.97x** |
| butanol | 576 | **0.126084** | 0.125975 | 0.779375 | 0.1260 | 0.605x |
| ccssco | 5,832 | **0.000814** | 0.000814 | 0.034398 | 0.00082 | 0.00054x |

**The auditor's numbers are reproduced to +1.6%, +0.07% and +0.7%** — measured
independently, not rescaled. The geometric cause, i.e. how far the superseded
re-minimisation actually moved off `geom_mm`:

| grid | driven-angle shift (median / p95 / max, deg) | torsion-instance shift (max, deg) | RMS Cartesian (max, Å) |
|---|---|---|---|
| butane | 0.024 / 0.119 / 0.153 | 0.761 | 0.110 |
| butanol | 0.026 / 0.353 / 0.875 | 1.815 | 0.399 |
| ccssco | 0.0006 / 0.011 / 0.067 | 0.134 | 0.008 |

## 2. Reproducibility, checked **before** anything was replaced

The assignment asked whether the old stored `E_MM` was exactly reproducible
from committed files. It was, on all three grids and on every array — not just
`e_mm`:

| check | butane | butanol | ccssco |
|---|---|---|---|
| committed superseded sidecar vs a fresh 8-worker rerun of the superseded definition — `e_mm`, `e_mm_restraint`, `angles_mm`, `angles_instances_mm`, `ok` | **exactly 0.0 at every node** | **exactly 0.0 at every node** | **exactly 0.0 at every node** |
| the superseded minimisation run twice in one process | max \|Δ\| **0.0** | **0.0** | **0.0** |
| the committed **new** sidecar vs a fresh single point at `geom_mm` | **exactly 0.0 at 36/36** | **0.0 at 576/576** | **0.0 at 5832/5832** |

So the displacement was a real, deterministic re-minimisation, never solver
noise, and what is shipped now is provably the single-point surface. This
confirms `reports/changes/ap1_mm_mode_butanol.md` §6 row 3 (butanol, exactly
0.0 at all 576 nodes) and extends it to butane and ccssco.

The superseded surface is preserved per node in
`reports/data/ap1_sidecar.json` under `grids/<name>/preserved_e_mm`
(`old_reminimised` and `new_single_point_at_geom_mm`), so the two definitions
stay diffable now that the sidecar has been replaced.

## 3. Only three grids had the defect

Seven grids ship a type-level sidecar. The four `unseen` ones are **identity
copies** written by `benchmarks/unseen/export_grid.py`, because the shipped
`mm.py` already zeroes at the atom-type level, so their `E_MM` *is* the
type-level surface at the grid's own geometry. Asserted, not assumed
(`ap1_sidecar.py::identity_check`):

| grid | nodes | identity sidecar | max \|Δ `e_mm`\| vs the grid's own | affected by A-P1 |
|---|---|---|---|---|
| acetanilide | 144 | yes | **0** | no |
| acetanilide24 | 225 | yes | **0** | no |
| acetanilide24s8 | 225 | yes | **0** | no |
| glycol | 1,728 | yes | **0** | no |

Their floors are byte-identical before and after this change, and so is the
**index-level `nominal`** mode on all seven grids. Those are the controls.

## 4. The floors: old → new

`shared` is `gtfit.consistent_full_grid_fit`, the basis minimum (DESIGN 3.2a),
and the source of every headline floor. "Production" is `FitSettings()` as
shipped — greedy term search, automatic ridge.

### `shared` — the headline floors

| grid | floor before | **floor after** | Δ | production before | **after** | Δ |
|---|---|---|---|---|---|---|
| butane | 0.0041950298910432135 | **0.0038684826653928557** | **−0.000327** (7.8% tighter) | 0.016990 | **0.015394** | −0.001596 |
| butanol | 0.20848411962364335 | **0.20243576096284266** | **−0.006048** (2.9% tighter) | 0.267741 | **0.257946** | −0.009795 |
| ccssco | 1.4985531817592488 | **1.4985580594559842** | **+0.0000049** (*looser*) | 1.688574 | **1.688580** | +0.000006 |
| acetanilide | 0.6590750123917541 | 0.6590750123917541 | **0** | — | — | — |
| acetanilide24 | 0.7979058341486208 | 0.7979058341486208 | **0** | — | — | — |
| acetanilide24s8 | 0.5354520370889037 | 0.5354520370889037 | **0** | — | — | — |
| glycol | 0.5991252758152918 | 0.5991252758152918 | **0** | — | — | — |

**The four acceptance anchors are confirmed exactly**: butane
0.003868 / 0.015394 and butanol 0.202436 / 0.257946, reproduced by two
independent paths — the committed sidecar through
`gtfit.consistent_full_grid_fit`, and an in-process recomputation of both
surfaces in `ap1_sidecar.py`.

### `nominal` on the type-level surface — where the fix bites hardest

`nominal` reads the sidecar's own `angles_mm`, which under the superseded
definition were the *re-minimised* geometry's. So both the target and the
design matrix were off `geom_mm`, and correcting them moves this mode far more
than `shared`:

| grid | floor before | **after** | Δ | relative |
|---|---|---|---|---|
| butane | 0.02669162239939097 | **0.016951553544095062** | −0.009740 | **36.5% tighter** |
| butanol | 0.3550127950633313 | **0.31952033804193697** | −0.035492 | **10.0% tighter** |
| ccssco | 1.753609444333916 | **1.7536156165753718** | +0.0000062 | *looser* |

Index-level `nominal` is **unchanged on all seven grids** (butane 0.0170668,
butanol 0.2978733, ccssco 1.7536155, …), which is the control that confirms the
fix is confined to the type-level surface.

### Conditioning and the ridge

| grid / mode | `cond` before → after | ridge before → after |
|---|---|---|
| butane, production `shared` | 9.169e5 → **1.165e3** | 1e-7 → **0** |
| butanol, production `shared` | 5.291e4 → **3.252e4** | 1e-4 → 1e-4 |
| ccssco, production `shared` | 1.759e2 → 1.759e2 | 1e-3 → 1e-3 |

Both outcomes were predicted by the two `mm_mode` fragments' §5 — including
that butane's auto-ridge stops firing and butanol's does not.

## 5. ccssco barely moved, and it moved the wrong way

Required reporting: **ccssco is the grid where this fix did essentially
nothing, and what little it did was negative.** Its floor rose by
**+4.9e-6 kcal/mol** (relative 3.3e-6) and its `nominal` floor by +6.2e-6.

The reason is structural and worth recording: ccssco zeroes **7 torsions at the
type level and 7 at the index level — the same 7**. So at a common geometry the
type-level and index-level surfaces are *identical*, and after the fix the
ccssco type-level sidecar is an exact copy of the grid's own `e_mm`
(`index-minus-type` centred RMS 0.0000, max 0.0000, against 0.0008 / 0.0344
before). Its whole A-P1 artefact was re-minimisation displacement with no
type/index content at all, and the slightly lower pre-fix floor was that
displacement happening to fit marginally better — not information. The honest
surface is the one now shipped, and its floor is 5e-6 worse. At 4 decimal
places every published ccssco number is unchanged: floor **1.4986**, `nominal`
**1.7536**, d=3 learning-curve gap at N=480 **+0.1100**, first N within 0.1
**600**.

## 6. What got worse, and what did not survive

Stated plainly, as required.

1. **ccssco's floor got (negligibly) worse** — §5.
2. **The greedy value at the stored row order rose on butane and butanol.**
   0.00915 → 0.01539 and 0.21584 → 0.21823 (`floor_lottery.json`,
   `floor_definition.json`'s `greedy_stored_order`). The *bound* still holds
   everywhere — no row order, on any grid or mode, gets below the basis
   minimum — and the floor is still strictly below the greedy value it
   replaced, so finding 19a's invariant is intact.
3. **A published claim does not survive: "the greedy-minus-basis gap is an
   order of magnitude worse on the unseen molecules".** The gap roughly doubled
   on the development grids while the identity-sidecar grids did not move:

   | | butane | butanol | ccssco | acetanilide | glycol | min(unseen) / max(dev) |
   |---|---|---|---|---|---|---|
   | before | 0.0050 | 0.0074 | 0.0021 | 0.1215 | 0.0553 | **7.52x** |
   | after | **0.0115** | **0.0158** | 0.0021 | 0.1215 | 0.0553 | **3.50x** |

   The direction and the ranking survive; "an order of magnitude" does not, and
   the development gaps are no longer all below 0.01. Recorded in
   `tests/test_floor_is_not_a_floor.py::test_the_gap_is_still_worse_on_the_unseen_molecules_but_only_by_3x`,
   which now pins 3.5x and fails if it returns above 5x.
4. **A published claim loses its second witness: butane's `shared`-mode
   near-degeneracy is gone.** `reports/changes/item9_md_populations.md` argued
   that near-degeneracy "is a property of `shared` mode, not peculiar to
   1-butanol", with butane as the corroborating grid. After the fix butane's
   unregularised `shared` fit has `cond` **1.165e3** (was 9.169e5) and
   max\|PK\| **17.51** (was 1103.66), the auto-ridge no longer fires, and the
   unregularised and ridged fits **collapse onto the same number**
   (0.015394). Butane is no longer a near-degenerate case at all.
   **The claim still holds on butanol** — `cond` 3.252e4, max\|PK\| 951.30,
   cancellation 559x — and ccssco is unaffected, so the generalisation now
   rests on butanol and ccssco rather than on three grids.
   `tests/test_md_populations.py::test_shared_mode_degeneracy_is_not_butanol_specific`
   is rewritten to the measured numbers, as its own docstring required.
5. **`reports/data/shared_metric_*.json` was additionally stale** with respect
   to the 2026-12-06 floor change (its `floor_shared` still held the
   pre-2026-12-06 greedy value), so its re-run folds in both changes. §8
   decomposes them.

Nothing else regressed. The `d = 1` v1 regression is **exact** (§7).

## 7. The `d = 1` v1 regression: exact, and structurally independent

butane's `E_MM` changed, so this was the claim most at risk. Re-run and diffed
**leaf by leaf** against `reports/data/v1_regression.json`: **180 leaves, 0
changed, 0 lost, 0 added.** Worst \|delta\| over every comparison
**5.555555526726152e-07**, identical to the frozen record, against the 1e-6
requirement.

It is also independent *by construction*, which is the stronger statement: the
v1 data sets are v1's own `examples/qm.dat`, `mm.dat` and `ani.dat`,
`reference/rotprof_2D/ANI-2x_rotprof_8_9_10_15.dat`, and
`benchmarks/v1_baseline/{torchani_scan,mm_energies_zeroed}.dat`
(`v1_regression.py::load_cases`). **None of them reads the butane grid or any
type-level sidecar**, so no sidecar definition can reach them.

## 8. Everything re-derived, with the two changes separated

| artefact | quantity | pre-2026-12-06 | after the floor redefinition | **after this fix** | which change |
|---|---|---|---|---|---|
| `floor_definition.json` | butane `shared` | 0.0092 | 0.0042 | **0.0039** | both |
| | butanol `shared` | 0.2158 | 0.2085 | **0.2024** | both |
| | ccssco `shared` | 1.5006 | 1.4986 | **1.4986** | floor def only (this fix: +5e-6) |
| | butane type `nominal` | 0.0267 | 0.0267 | **0.0170** | **this fix** |
| | butanol type `nominal` | 0.3567 | 0.3550 | **0.3195** | both |
| | acetanilide / glycol / 24 / 24s8, all modes | — | changed | **unchanged** | floor def only |
| | index-level `nominal`, all 7 grids | — | changed | **unchanged** | floor def only |
| `floor_lottery.json` | butane `full_basis` | — | 0.004195 | **0.003868** | this fix |
| | butanol `full_basis` | — | 0.208484 | **0.202436** | this fix |
| | butane `published` (greedy) | — | 0.009153 | **0.015394** | this fix |
| | butanol `published` | — | 0.215840 | **0.218229** | this fix |
| | butanol `published_percentile` | — | 14.0 | **76.0** | this fix |
| `d3_learning_curve.json` | ccssco floor | 1.5006 | 1.4985532 | **1.4985581** | this fix: +5e-6 |
| | gap at N=480 | +0.0861 | +0.1100 | **+0.1100** | unchanged at 4 dp |
| | total closure | — | 0.1808 | **0.1809** | this fix (4th dp) |
| | first N within 0.1 | 480 | 600 | **600** | unchanged |
| improvement over GAFF2 | butane (`0.0693 − floor`) | 0.060 | 0.0651 | **0.0654** | this fix |
| | butanol (`0.7615 − floor`) | 0.546 | 0.5530 | **0.5591** | this fix |
| | ccssco (`2.6769 − floor`) | 1.176 | 1.1783 | **1.1783** | unchanged at 4 dp |
| | acetanilide, glycol | — | 1.2513 / 0.5644 | **unchanged** | floor def only |

GAFF2 baselines are **unchanged** (butane 0.0692576, butanol 0.7615270,
ccssco 2.6768905): `gaff2_baseline_rmse` reads `e_gaff2`, which the type-level
loader does not substitute.

### `shared_metric_*.json` — decomposed, because its committed file was doubly stale

Measured by running the harness's own functions under the **current** floor
definition against each sidecar in turn, so the columns isolate this fix
(`/tmp`-only decomposition; the committed file is the right-hand column):

| grid | quantity | committed (pre-2026-12-06) | superseded sidecar, current floor def | **single point at `geom_mm`** | attributable to this fix |
|---|---|---|---|---|---|
| butane | surrogate error RMS | 0.039 | 0.038 | **0.023** | −0.015 |
| | error max / x tolerance | 0.078 / 3x | 0.078 / 3x | **0.046 / 2x** | −0.032 |
| butanol | surrogate error RMS | 0.306 | 0.309 | **0.261** | −0.048 |
| | error max / x tolerance | 1.109 / 44x | 1.077 / 43x | **0.894 / 36x** | −0.183 |
| ccssco | surrogate error RMS | 0.936 | 0.940 | **0.940** | 0.000 |
| | error max / x tolerance | 5.641 / 226x | 5.765 / 231x | **5.764 / 231x** | −0.001 |

**The §6.1 verdict is unchanged**: the analytic surrogate still misses the
0.05 kcal/mol metric tolerance by 2x, 36x and 231x, so route (i) of DESIGN 5.2
is still not salvageable. The column-`R²` table is unchanged at published
precision (medians 1.0000 / 0.9993 / 1.0000; minima 0.9775 → 0.9771,
0.8256 → 0.8269, 0.9897 → 0.9897; two butanol columns below 0.90, as before).

One clean side effect worth recording: the **driven** instance columns' `R²`
is now **exactly 1.0** with residual **exactly 0.0**, where it used to be
0.99999952 with a residual of ~5e-4. Under the superseded sidecar the driven
angles came from the re-minimised geometry while the instance table was
measured on `geom_mm`, so a quantity that is mathematically a function of the
driven angles did not quite look like one. It does now.

### The MD/export cluster, re-derived as one unit

`cancellation_table.py` validates each cell three ways — a live refit, the
committed frcmod parsed off disk, and `md_populations_*_forces.json` — so these
move together or not at all. They moved.

| quantity | before | **after** |
|---|---|---|
| butane `shared`: `cond` / sum\|PK\| / max\|PK\| / ratio | 9.17e5 / 3114.86 / 1103.66 / **991x** | **1.17e3 / 26.29 / 17.51 / 8.33x** |
| butane `nominal`: `cond` / sum\|PK\| / max\|PK\| / ratio | 1.018 / 1.74 / 1.45 / 0.55 | **1.013 / 1.69 / 1.49 / 0.54** |
| 1-butanol `shared` | 5.29e4 / 7123.86 / 1632.96 / **1043x** | **3.25e4 / 3864.79 / 951.30 / 559x** |
| 1-butanol `nominal` | 1.034 / 4.26 / 1.54 / 0.65 | **1.033 / 4.28 / 1.53 / 0.65** |
| ccssco `shared` | 1.76e2 / 291.74 / 75.46 / 18.2x | **1.76e2 / 291.73 / 75.47 / 18.2x** |
| auto ridge, butane: lambda / ratio / max\|PK\| / fit | 1e-7 / 9.39 / 10.96 / 0.0170 | **0 (none) / 8.33 / 17.51 / 0.0154** |
| auto ridge, 1-butanol | 1e-4 / 4.94 / 4.14 / 0.2677 | **1e-4 / 4.43 / 5.63 / 0.2579** |
| export faithfulness, 1-butanol raw | 1.2693e-03 (39.4x inside 0.05) | **9.9571e-04 (50.2x inside)** |
| export faithfulness, 1-butanol + ridge | 6.8668e-04 | **3.2323e-04** |
| export faithfulness, 1-butanol `nominal` | 1.3661e-04 | **1.1381e-04** |
| export faithfulness, butane raw | 1.3087e-03 | **2.5692e-04** |
| export faithfulness, ccssco raw / + ridge | 3.1665e-04 / 3.4234e-04 | **3.2489e-04 / 3.8788e-04** |
| butane per-type vs total correction range | 2204.38 vs 3.14 (700x) | **35.01 vs 3.16 (11x)** |
| cells of the **original** DESIGN 3.8a table that disagree with the data | 10 of 30 | **21 of 30** |

Two further claims fell out of this, both reported in §6:

* **`butane + auto ridge` is no longer a *distinct* fit.** Its ridge is 0, so
  it is `reference_fit`, and `build_force_fields("butane")`'s default leg set
  emits two legs rather than three. `butane_fitted_ridge.frcmod` is
  nevertheless **re-exported and still committed** — audit M 5.1 asked for a
  committed artefact behind every cell of the auto-ridge table and the
  configuration is still offered (`legs=["fitted_ridge"]`) — and it is now
  byte-identical to `butane_fitted.frcmod`, which is the honest content.
  `reports/data/auto_ridge_table.json` was re-archived to match, with
  `ridge_used: 0` and `shared_ridged_rmse == shared_raw_rmse`.
* **The audit's "phase rounding dominates the raw fits" attribution did not
  survive**, because it was a consequence of the old amplitudes. On 1-butanol
  phase still leads but by **1.7x** rather than >3x; on **butane the
  attribution reverses outright** — PK rounding now dominates by 20x, since
  butane's amplitudes are GAFF-sized (max\|PK\| 17.51). The audit's
  *conclusion* — that the error is text precision — is unaffected and is now
  asserted directly, as `n_terms` x half a 1e-4 quantum on every configuration.
  The 1% agreement with the audit's independent prmtop measurement **cannot be
  re-checked**: the two instruments no longer see the same force field. ccssco,
  whose amplitudes barely moved, still agrees to 5% and that is what is pinned.

## 9. Pinned test values updated — every one

Each is a deliberate consequence of the sidecar definition changing. **No test
was weakened, skipped or deleted**; two were rewritten to assert a *stronger*
invariant than before.

| file | pin | old | **new** |
|---|---|---|---|
| `test_floor_is_not_a_floor.py` | `AUDITOR_FLOORS["butane"]` | (0.0092, 0.0042) | **(0.0154, 0.0039)** |
| | `AUDITOR_FLOORS["butanol"]` | (0.2158, 0.2085) | **(0.2182, 0.2024)** |
| | `AUDITOR_FLOORS["ccssco"]` | (1.5006, 1.4986) | (1.5006, 1.4986) *unchanged* |
| | development-gap bound | `< 0.01` | **`< 0.02`** |
| | unseen/development ratio | `> 5.0x` | **`> 3.0x` and `< 5.0x`** |
| | `test_finding_1_is_confined_to_the_development_grids` | asserted the defect was present | **renamed `..._is_fixed_on_every_grid_that_has_a_sidecar`; now asserts `emm_at == "geom_mm"`** |
| `test_floor_is_the_basis_minimum.py` | docstring floor table | 0.0042 / 0.2085 / 1.4986 + spreads | **0.0039 / 0.2024 / 1.4986** + new spreads |
| `test_mm_mode_default_is_unchanged.py` | butane floor cross-reference | current `floor_definition.json` | **pre-A-P1 0.0041950298910432135 *and* post-fix 0.0038684826653928557** |
| | butanol floor cross-reference | current `floor_definition.json` | **pre-A-P1 0.20848411962364335 *and* post-fix 0.20243576096284266** |
| `test_md_populations.py` | `REFERENCE_FIT_RMSE` (butanol) | 0.2158 | **0.2182** |
| | butanol `nominal_fit` RMSE | 0.3567 | **0.3220** |
| | butanol `max_abs_pk` (shared) | `> 1000` | **`> 900`** (measured 951.30) |
| | butanol `sum_abs_pk` (shared) | `> 5000` | **`> 3500`** (measured 3864.79) |
| | butane `shared` RMSE | 0.0092 | **0.0154** |
| | butane `nominal` RMSE | 0.0267 | **0.0173** |
| | butane `max_abs_pk` / `cond` | `> 500` / `> 1e4` | **rewritten: butane is no longer near-degenerate** (17.51 / 1.165e3) |

| `test_floor_lottery_result.py` | butane row (published / med / spread / sd / pctile / ridged−pub) | 0.0092 / 0.0186 / 0.0163 / 0.0047 / 14% / +0.0078 | **0.0154 / 0.0154 / 0.0066 / 0.0010 / 40% / 0.0000** |
| | butanol row | 0.2158 / 0.2251 / 0.0443 / 0.0072 / 14% / +0.0519 | **0.2182 / 0.2157 / 0.0245 / 0.0054 / 76% / +0.0397** |
| | ccssco percentile | 78% | **90%** |
| | `test_the_published_floors_are_favourable_draws_on_three_molecules` | asserted 3 of 5 favourable | **renamed `..._is_an_arbitrary_draw_not_a_favourable_one`; pins all five percentiles** |
| | `test_finding_21_holds_on_every_molecule` | asserted a ridge on all 5 | **renamed `..._wherever_a_ridge_engages`; butane asserted as an *equality*** |
| `test_validation_heldout.py` | `REFERENCE_FLOORS` | 0.0042 / 0.2085 / 1.4986 | **0.0039 / 0.2024 / 1.4986** |
| `test_cancellation_table.py` | `MEASURED`, all 6 fits x 5 columns | see §"MD/export cluster" | **re-measured** |
| | `KNOWN_WRONG` (cells of the original DESIGN 3.8a table) | 10 entries | **21 entries** |
| | butane per-type vs total range | 2204.3770, factor `> 500` | **35.0108, factor `> 10`** |
| | total correction range (butane `shared`) | 3.1432 | **3.1567** |
| | `min(shared ratio) > cancellation_warn` | asserted | **replaced: butane is now 8.33, below it; the threshold is asserted to separate the two populations** |
| `test_export_faithfulness.py` | `MEASURED`, all 7 configurations | 1.2693e-03 … | **9.9571e-04 …** |
| | best configuration | 1.3661e-04 | **1.1381e-04** |
| | `test_the_margin_is_about_39x_not_800x` | 39.4x | **renamed `..._50x_not_800x`; 50.2x** |
| | `test_phase_rounding_dominates_the_raw_fits` | phase `> 3x` PK on both raw fits | **renamed `..._attribution_of_the_raw_fits`; 1-butanol 1.7x, butane reverses to PK `> 10x`** |
| | `test_pk_rounding_dominates_every_ridged_fit` | 3 configurations | **2 — butane moved to the raw group, not skipped** |
| | 7-decimal sweep value | 8.08e-06 | **1.4443e-06** |
| | audit 1% cross-check | 4 configurations | **replaced: ccssco to 5% + a text-precision budget on all 7** |
| `test_docs_limitations.py` | frcmod amplitude table | 7123.86/1632.96, 3114.86/1103.66, 291.74/75.46, 4.26/1.54 | **3864.79/951.30, 26.29/17.51, 291.73/75.47, 4.28/1.53** |

`tests/test_d3_is_a_schedule.py`'s pinned ccssco floor (1.4986, `abs=5e-4`),
`tests/test_reference_noise_floor.py`'s `NOISE_FLOORS["ccssco"] = 0.5442` and
every acetanilide/glycol pin are **unchanged** and still pass.

## 10. Not regenerated, and why

| artefact | why not | where the current value is |
|---|---|---|
| `md_populations/run.py` → T300/T500 population runs | ANI-2x forces at 12.5 ms/eval, 18 replicas x 4 potentials x 30 ps = **hours**; **its outputs are not committed**, so no committed number is stale | the populations in `item9_md_populations.md` §5–6 were obtained with the pre-A-P1 export and are labelled there |
| `md_populations_*_stability.json`, `item9d_*`, `item9e_*` | Langevin ladders; the legs that matter are driven by the exported frcmods, which **were** re-exported, but the stability verdicts are qualitative (survives / fails at T) and none of them changed sign on inspection of the amplitudes | re-run with `stability.py --molecule <m>` if a quantitative ladder is needed |

> **Correction (2026-12-09).** The row above is wrong for butane.
> - "none of them changed sign on inspection of the amplitudes" was not a
>   measurement, and the amplitudes say the opposite. A-P1 cut butane's
>   exported `shared` max\|PK\| about **63x**, from **1103.66 to 17.51**, and the
>   cancellation ratio from 991x to 8.33x.
> - So the committed `md_populations_butane_stability.json` described an
>   export that no longer existed. Its unregularised `fitted` leg failed at
>   **every** target from 1 K up (3.0e9 K at a 1 K target), and its
>   minimisation broke a bond (max bond ratio 1.46).
> - The current butane `shared` export had **never** been run in MD.
>
> **What replaced the inspection** was an actual MD rerun, done in the
> branch-consistency regeneration:
> - `stability.py --molecule butane`, same ladder (1 to 300 K, 2 ps
>   production), with the corrected equilibration (5 ps at 100 K and above,
>   10 ps below; SUMMARY §-1).
> - It ran against the export of that regeneration (butane's grid is unchanged
>   by the branch fix; only the export decimals moved, 4 → 7/6).
> - Result: the `fitted` leg **survives every target, 1 to 300 K**, with mean
>   kinetic temperature 1.0 / 8.5 / 22.6 / 103.2 / 207.7 / 304.2 K, against
>   GAFF2's 0.8 / 8.4 / 25.6 / 120.5 / 172.3 / 298.8 K.
> - Its minimisation from a stored relaxed geometry converges in 8 steps
>   with every bond intact (max ratio 1.001).
> - So the verdict **did** change sign, from "fails at 1 K" to "integrable".
>
> The superseded record is kept as
> `reports/data/md_populations_butane_stability_preAP1.json`, which
> `benchmarks/validation/cancellation_invariance.py` reads for its
> `butane/raw_preAP1` row. The new record is
> `reports/data/md_populations_butane_stability.json`. Detail is in
> `reports/changes/branch_consistent_emm.md`.
>
> The butanol and ccssco stability records were re-run in the same pass.
> Their verdicts did not change sign: butanol's unregularised `fitted` still
> fails at every target, and ccssco's legs all survive. `item9d_*` and
> `item9e_*` are acetanilide, whose identity sidecar A-P1 did not touch, so
> for them the row was right.

> **The MD/export cluster WAS regenerated, and it had to be.** The first
> attempt at this change left it at the old definition on the argument that
> `cancellation_table.py` cross-checks three artefacts against each other and a
> partial move is worse than none. That turned out to be **not a stable
> state**: `tests/test_md_populations.py::_exported()` calls
> `build_force_fields("butanol")`, so *running the suite* re-exports butanol's
> frcmods from the live fit and breaks the three-way agreement by itself. The
> whole cluster — frcmods, `md_populations_*_forces.json`,
> `cancellation_table.json`, `export_faithfulness.json`, `item9b_md_*.json` —
> therefore moved together, and DESIGN 3.8a / 3.8b and `docs/limitations.md`
> were updated to match.
| `heldout_*.json`, `item8_defaults*.json` | unchanged precedent from the 2026-12-06 change: minutes each, and the only floor-dependent fields are `floor*` / `gap_at_stop` | `floor_definition.json`; the gap arithmetic is in `CHANGES_PRE_AUDIT.md` |
| `unseen_grid_checks.json` | not regenerable here — needs the item 7 `fit` stores, which are not committed; and its grids have identity sidecars, so nothing in it moves | unaffected |
| `mm_mode_{butane,butanol}.json` | **cannot be regenerated**: the quantity they measure (the re-minimisation displacement) no longer exists, so a rerun would report (i) = 0 and compare a surface with itself | kept as the measurement that justified this fix; both ends pinned in the test |
| `audit/findings_A.md`, `audit/*.py` | the auditor's filed record, not ours to rewrite | reproduced in §1 |

## 11. The branch-consistency defect: untouched, still open

`reports/changes/ap1_mm_mode_butanol.md` §6 uncovered something larger and
separate: butanol's committed `E_MM` is **not branch-consistent across its
nodes** — `stored − best branch found` p95 **0.5518**, max **0.9965**, i.e.
4.4x the artefact fixed here. **This change does not address it and does not
touch it.** It is a property of the grid's geometry generation (`geom_mm`
itself), not of where `E_MM` is evaluated, and single-pointing at `geom_mm`
takes the geometry as given. It remains open.

## Reproduce

```bash
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/path/to/envs/parametrizani2/bin/python

# the fix: regenerate all three sidecars (single points, ~3 s total)
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8

# the superseded surface, for the reproducibility check -- never overwrites a
# committed file (~50 s)
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8 \
    --emm-at reminimise --npz-dir /tmp/pre_ap1 --out /tmp/pre_ap1.json

# this fragment's measurement -> reports/data/ap1_sidecar.json (~13 min; the
# cost is re-minimising ccssco twice to prove the old surface was reproducible)
$PY benchmarks/validation/ap1_sidecar.py --molecule all

# the published floors, row-order invariance and conditioning (~12 min)
$PY benchmarks/validation/floor_definition.py --molecule all \
    --permutations 10 --seed 20261206
# the superseded quantity (~8 min)
$PY benchmarks/validation/floor_lottery.py --molecule all --permutations 50
# the d=3 learning curve against the new floor (~1 min)
$PY benchmarks/validation/d3_learning_curve.py
# the acetanilide floor sensitivities (unchanged; identity sidecars)
$PY benchmarks/validation/floor_dependents.py
# DESIGN 5.2's obstruction (item 2)
$PY benchmarks/validation/shared_metric.py --molecule butane  --no-cross \
    --n-train 24  --seeds 5 --json reports/data/shared_metric_butane.json
$PY benchmarks/validation/shared_metric.py --molecule butanol --no-cross \
    --n-train 200 --seeds 5 --json reports/data/shared_metric_butanol.json
$PY benchmarks/validation/shared_metric.py --molecule ccssco  --no-cross \
    --n-train 400 --seeds 5 --json reports/data/shared_metric_ccssco.json

# the MD/export cluster -- these move TOGETHER (cancellation_table.py
# cross-checks a live refit, the committed frcmod and *_forces.json)
for m in butane butanol ccssco; do
  $PY benchmarks/md_populations/forces.py --molecule $m
done
PYTHONPATH=$PWD $PY benchmarks/validation/cancellation_table.py
PYTHONPATH=$PWD $PY benchmarks/validation/export_faithfulness.py
for m in butanol ccssco; do
  PYTHONPATH=$PWD $PY benchmarks/md_populations/md_extension.py --molecule $m
done

# the d=1 v1 regression must stay exact (worst |delta| 5.556e-07 < 1e-6)
$PY benchmarks/validation/v1_regression.py --json /tmp/v1.json

$PY -m pytest -q -p no:randomly
```

No seeds are consumed by the sidecar itself: every value is a deterministic
single point at a committed geometry. CPU only, single-threaded BLAS, no
ANI-2x, no GPU, no AmberTools (the shipped prmtops are used).

**Env.** macOS 14.5 arm64, Python 3.12.13, NumPy 2.4.6, OpenMM 8.5.1,
RDKit 2025.09.5.

## Files

| file | what |
|---|---|
| `benchmarks/ground_truth/type_level_emm.py` | **the fix** — `--emm-at {geom_mm,reminimise}`, default `geom_mm`; new `single_point()`; `--npz-dir`; `emm_at` recorded in the sidecar metadata |
| `benchmarks/ground_truth/{butane,butanol,ccssco}_emm_typelevel.npz` | regenerated |
| `benchmarks/validation/ap1_sidecar.py` | new — the measurement, both surfaces in one process |
| `reports/data/ap1_sidecar.json` | new — every number above, plus the preserved per-node superseded surface |
| `reports/data/{floor_definition,floor_lottery,d3_learning_curve,shared_metric_*,ground_truth_type_level_emm}.json` | re-derived |
| `reports/data/{cancellation_table,export_faithfulness,md_populations_*_forces,item9b_md_*}.json` | re-derived (one cluster) |
| `benchmarks/md_populations/exported/{butane,butanol,ccssco}_*.frcmod` | re-exported |
| `benchmarks/validation/mm_mode_butane.py` | docstring only — the harness is frozen and says why |
| `reports/changes/ap1_sidecar.md` | this fragment |
