# Item 5 — ground-truth quality

**Verdict: the committed grids were not trustworthy, and they have been
rebuilt.** The error was not sampling noise. It was a *frozen hidden
coordinate*: a systematic, target-dependent bias of 0.47 (butanol `d=2`) and
2.14 (ccssco `d=3`) kcal/mol mean-centred RMS, both **larger than the
full-grid-fit floors those grids were used to measure**.

**This was a defect of the benchmark grid generator, not of
`parametrizani2`.** Neither ANI-2x nor any shipped module has this bug; see
section 2.

## Env and reproduction

Env: `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python` — the
dedicated clone described in `ENV.md`. **Nothing was installed into either
env.** CPU only, every worker `torch.set_num_threads(1)`, 10 workers, all
seeds fixed.

In order. Steps 1–3 measure the superseded grids and must run **before** the
rebuild; step 5 only works after `--promote` has moved the old grid into
`singlestart/`.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
GT=benchmarks/ground_truth

# 1. the topology and both instance lists (antechamber; ~1 min)
$PY $GT/ship_topology.py

# 2. the bias of the superseded grids: 10% of nodes, 3 independent starts.
#    ~9 min wall at 10 workers, dominated by ccssco.
$PY $GT/hysteresis.py --molecule all --workers 10        # seed 20261124
#    and the backend-free checks: indexing, periodicity, smoothness, mirror
$PY $GT/surface_checks.py --molecule ccssco --out /tmp/sc_ccssco_old.json

# 3. the rebuild, one molecule at a time (resumable). ~17 s / 6 min / 100 min.
for m in butane butanol ccssco; do
    $PY $GT/rebuild_multistart.py --molecule $m --workers 10
    $PY $GT/rebuild_multistart.py --molecule $m --promote
done

# 4. the type-level E_MM sidecars: OpenMM only, no ANI-2x, ~1 min total
$PY $GT/type_level_emm.py --molecule all --workers 8
$PY $GT/type_level_emm.py --molecule all --workers 8 --variant singlestart

# 5. metadata only, no compute
$PY $GT/add_instance_quartets.py --write

# 6. every check and every number, old against new
$PY $GT/surface_checks.py --figures
$PY $GT/emm_reproduction.py --molecule all
$PY $GT/compare_grids.py --figures

# 7. the residual on the REBUILT grids. --base-seed MUST differ from the 1000
#    the grids were built with, or this is a self-consistency check and not a
#    measurement.
$PY $GT/hysteresis.py --molecule all --workers 10 --base-seed 7000 --n-starts 3 \
    --out reports/data/hysteresis_rebuilt_grids.json

# 8. is n_starts=4 enough at d=3? base_seed 1000 makes these 8 starts a
#    SUPERSET of the grid's own 4, so the result is what more starts buy.
#    NOT COMMITTED: this run's output never existed in the repository, on any
#    branch (reports/SUMMARY.md, "Provenance"). The independent 8-start
#    ccssco check that does exist is the auditor's,
#    audit/data/C_c1_ccssco_s8.json (audit/findings_C.md).
$PY $GT/hysteresis.py --molecule ccssco --workers 10 --base-seed 1000 \
    --n-starts 8 --fraction 0.025 \
    --out reports/data/hysteresis_ccssco_8starts.json

$PY $GT/hysteresis.py --plot reports/data/hysteresis_ground_truth.json \
                             reports/data/hysteresis_rebuilt_grids.json
$PY -m pytest tests/ -q
```

Raw results, all under `reports/data/`: `hysteresis_ground_truth.json`
(superseded grids), `hysteresis_rebuilt_grids.json`,
`ground_truth_surface_checks.json`, `ground_truth_type_level_emm.json`,
`ground_truth_topology.json`, `ground_truth_rebuild.json`.

*Corrected 2026-12-11: this list also named `hysteresis_ccssco_8starts.json`,
`ground_truth_old_vs_new.json` and `ground_truth_emm_check.json`. None of the
three was ever committed, on any branch (`reports/SUMMARY.md`, "Provenance",
audit item 11). What exists in their place: the auditor's 8-start ccssco
check, `audit/data/C_c1_ccssco_s8.json`; the old-vs-new bias re-derived from
the committed single-start grids, `audit/data/C_c2b_oldgrids.json`
(`audit/findings_C.md`); and, for the current grids' mirror and branch
checks, `reports/data/mirror_by_surface.json` and
`branch_consistent_eref.json`.*
Figures, under `reports/figures/`: `ground_truth_hysteresis.png`,
`ground_truth_smoothness.png`, `ground_truth_single_vs_multistart.png`.

---

## 1. The hysteresis measurement

A seeded random 10% of each grid's own nodes (seed 20261124: 4 / 58 / 583
nodes), each recomputed from 3 genuinely different starting structures through
the **shipped** machinery — `conformers.make_generator` selecting on lowest
`E_ref` via `reference.ReferenceOptimizer.score` — not a reimplementation.

`stored_bias` = (committed grid `E_ref`) − (lowest `E_ref` over the 3 starts),
i.e. how far above the lowest reachable branch the committed value sits.

| grid | nodes | spread mean / med / p95 / max | `stored_bias` mean / med / p95 / max | **centred RMS** | on best branch |
|---|---|---|---|---|---|
| `butane` d=1 | 4/36 | 0.0000 / 0.0000 / 0.0000 / 0.0000005 | 0.0082 / 0.0091 / 0.0132 / 0.0132 | **0.0051** | 100% |
| `butanol` d=2 | 58/576 | 0.9610 / 0.8751 / 1.8479 / 2.3066 | 0.3916 / 0.1658 / 1.3102 / 1.5570 | **0.4720** | 48% |
| `ccssco` d=3 | 583/5832 | 3.0776 / 3.8921 / 5.6244 / 7.0668 | 2.9062 / 3.8335 / 5.5740 / 7.0161 | **2.1444** | 31% |

kcal/mol throughout. "On best branch" = `stored_bias <= 0.05`, the convergence
tolerance DESIGN 5 sets for the whole loop. **51.7%** of butanol nodes and
**68.6%** of ccssco nodes sit more than 0.05 *above* the lowest of just three
starts.

On ccssco, 1.4% of nodes come out *below* — the grid's own four starts found a
lower branch there than the three used to probe it, which is the expected
behaviour of a stochastic search and a useful sanity check that the probe is
not simply reproducing the grid. Those nodes count as on-best-branch.

**Not a numerical artefact.** Re-running the grid's *own* single-start recipe
here reproduces the stored values: `stored_minus_replica` centred RMS 0.0050
(butane), 0.0041 (butanol), 0.2107 (ccssco, median −0.023). So float32-vs-
float64 model weights and this machine account for about 0.005 kcal/mol, not
for the bias.

### Verdict, written out

An additive constant is not physics (DESIGN 3.3) and the fit carries a global
`c0`, so the part of a reference error that pollutes an RMSE is what survives
mean-centring. Comparing that with the numbers the whole validation rests on:

| grid | centred RMS of the reference error | GAFF2 baseline | full-grid floor `nominal` | `shared` |
|---|---|---|---|---|
| `butane` | 0.0051 | 0.0705 | 0.0166 | 0.0094 |
| `butanol` | **0.4720** | 0.7538 | 0.3938 / 0.3951 | **0.3254** |
| `ccssco` | **2.1444** | 3.1982 | 1.8302 | **1.6217** |

**Negligible: no, at `d=2` and `d=3`. Yes, at `d=1`.**

* `butanol`: 0.4720 is **larger than the floor it is used to measure**. Errors
  add in quadrature, so a measured floor of 0.325 against a reference carrying
  0.472 of target-dependent error bounds nothing at all —
  `sqrt(0.325² − 0.472²)` is imaginary. The reported floor is *smaller than
  the noise in the thing it was measured against*. The 0.470-vs-0.325
  joint-fit gap and the 0.559–0.597 separate-fit numbers all sit inside it.
* `ccssco`: 2.1444 against a 1.6217 floor and a 3.1982 GAFF2 baseline. Worse
  still, and it is two thirds of the entire quantity the fit is trying to
  remove.
* `butane`: 0.0051 against a 0.0166 floor. Small but not nothing — about 30%
  in quadrature. It is protocol noise, not branch structure: `d=1` has no
  non-driven rotamer to freeze and the spread over starts is 5e-7.

---

## 2. Why — and why `conformer_benchmark.md` did not predict it

`reports/conformer_benchmark.md` measured a single-start gap of **0.160**
kcal/mol on ccssco. The grids carry **2.91**, eighteen times more. The
benchmark was not wrong; it measured a different thing.

The benchmark's "(a) single start" takes a **fresh ETKDG embed at every
target**, which re-randomises the hidden coordinates.
`generate.RDKitGeometrySource` instead caches **one** ETKDGv3 seed-`0xF00D`
conformer and twists that same template to every node. `SetDihedralDeg`
rotates a branch rigidly about the central bond, so every torsion that is not
driven keeps the value that one embedding gave it — **for the entire grid**:

| grid | non-driven rotamer | value at *every* node |
|---|---|---|
| `butanol` | C-C-O-H `(2,3,4,14)` | −59.94 deg at all 576 |
| `ccssco` | S-C-O-H `(3,4,5,13)` | −175.83 deg at all 5,832 |

A `d`-dimensional relaxed scan is a *projection*: the non-driven coordinates
are supposed to be minimized out at every node. Pinning one puts the whole
surface on a single, usually non-optimal, branch. That is systematic and
target-dependent — precisely the shape `c0` cannot absorb — rather than noise
that averages out over a grid. It also explains why ccssco is hit hardest: its
frozen rotor (S-S-C-**O-H**) hangs directly off a driven torsion.

**The production package does not have this bug.**
`conformers.RDKitSequentialGenerator._embed` performs a fresh ETKDGv3
embedding per start (`params.randomSeed = DEFAULT_BASE_SEED + 97*k`) and *then*
applies `ROTAMER_PRESETS` to every non-driven rotamer, so the hidden
coordinate is varied twice over. Two different code paths; the defective one
was the benchmark's. This is why the finding changes what the grids mean
without changing anything about the package, ANI-2x, or DESIGN 4.1's decision.

**Fixed, not just documented.** `generate.generate()` now builds grids with
`MultiStartFactory`, which wires `conformers.make_generator` to
`reference.ReferenceOptimizer`. `RDKitGeometrySource` survives only to
reproduce the superseded grids (`--legacy-single-start`), with the defect in
the first line of its docstring and a warning on construction; deleting it
would make the committed grids irreproducible.

---

## 3. Periodicity, smoothness, and the symmetry that settles it

All from `surface_checks.py` — pure NumPy on the stored energies, no backend,
seconds to run.

**Indexing and periodicity: pass on every grid, old and new.** Each stores
exactly `n**d` distinct nodes, once each, rows in C order, max offset from a
node 0.0 deg, and nothing at `+180` (which would duplicate `−180` under
wrapping). The torus is closed by construction, so periodicity is a continuity
question, and the wrap seam is *smoother* than the interior on every grid:

| grid | `E_ref` NN diff, interior median / p95 / max | seam median / max | seam/bulk max |
|---|---|---|---|
| `butane` | 0.7432 / 1.0686 / 1.0922 | 0.2365 / 0.2365 | 0.22 |
| `butanol` (old) | 1.1035 / 2.0268 / 4.1099 | 0.5630 / 1.1147 | 0.27 |
| `ccssco` (old) | 1.2611 / 5.8552 / 14.2777 | 0.5855 / 8.2423 | 0.58 |

Largest interior step as a fraction of the surface's own range: 0.22 / 0.29 /
0.50. The `±180` region is the flat anti-periplanar part, which is why the
seam is the *quiet* part of the surface.

**Smoothness: passes, but the test has little power — stated as a limitation
rather than dressed up.** The isolated-node score `E_i − median(2d periodic
neighbours)` has an RMS of 0.18 / 0.51 / 1.34 kcal/mol on the three old grids,
driven by genuine curvature at 10–20 deg steps on surfaces spanning 5–29
kcal/mol, i.e. an order of magnitude above the bias it would need to detect.
The sign asymmetry that a one-sided branch error should produce is
inconclusive (skew +0.37 / +0.43 / −0.48; positive/negative p95 ratio 1.31 /
1.07 / 0.85). 369 ccssco nodes exceed 10% of the range, all curvature. **No
node could be convicted of being on a different branch from its neighbours by
this test**, which is exactly why the hysteresis protocol was needed.

### The mirror symmetry — the best evidence in this item, and free

All three molecules are achiral with no stereocentre, so reflecting *every*
driven dihedral maps the molecule to its mirror image: a different conformer
with **exactly** the same energy. So `E(−φ₁…−φ_d) = E(φ₁…φ_d)` must hold, and
on the grid the mirror of node `k` is node `(n−k) mod n`, making it a pure
array operation on the stored numbers. A frozen non-driven rotamer is *not*
reflected when the driven angles are, so the projection loses the symmetry.

| grid | `E_ref` mirror violation, RMS (max) — single-start | multi-start |
|---|---|---|
| `butane` | **0.0000** (0.0000) | **0.0000** (0.0000) |
| `butanol` | **0.7969** (2.2295) | **0.0075** (0.1277) |
| `ccssco` | **1.2745** (7.1614) | see section 6 |

A factor of **106** on butanol, on a symmetry that cannot be argued with,
needing no reference recomputation. Butane is *exactly* zero on both grids —
ANI-2x is exactly reflection-invariant and `SetDihedralDeg` produces exact
mirror images, so the optimizer follows bit-identical mirrored paths — which
both validates the estimator and confirms that `d=1` never had the defect.

**And it explains the fitted phases, which is a result in its own right.** A
mirror-symmetric surface has no sine content, so every fitted phase must come
out at exactly 0 or 180 deg. The full-grid `nominal` fit of `c3-c3-c3-oh`:

| `n` | phase, old grid | phase, rebuilt grid |
|---|---|---|
| 1 | 160.300 | **180.003** |
| 2 | 144.715 | **180.012** |
| 3 | 11.329 | **359.999** |
| 4 | 335.142 | **359.994** |

The old grid's phases are off by 11–35 deg. **The frozen rotamer was
manufacturing spurious sine components, and the asymmetric-phase freedom of
DESIGN 3.1 was partly fitting that artefact**; the clean grid recovers the
pure-cosine form the molecule's symmetry demands. `c3-c3-c3-c3` on butane,
which never had the defect, was already at 0/180 on both grids (359.97,
179.87, 360.00, 0.46, 0.06).

---

## 4. The noise-floor statement to quote

Paste this next to any RMSE table measured against these grids. The figure is
a property of **how the grids were generated**, not of ANI-2x and not of
`parametrizani2`.

> **Ground-truth noise floor.** The reference surfaces are relaxed ANI-2x
> scans built multi-start (`conformers.make_generator`, `n_starts = 4`,
> lowest `E_ref`), so the non-driven coordinates are minimized out at every
> node rather than frozen. The residual reference error, measured on a seeded
> 10% of each grid's own nodes against three *independent* fresh starts, is
> **RESIDUAL_BUTANE / RESIDUAL_BUTANOL / RESIDUAL_CCSSCO kcal/mol**
> (mean-centred RMS) for butane / 1-butanol / CH₃CH₂SSCH₂OH. Differences
> between fits smaller than that are not resolved.
>
> The grids committed before 2026-11-24 were built single-*template* and
> carried **0.005 / 0.472 / 2.144** instead — larger than the full-grid-fit
> floors they were used to measure — so every RMSE published against them is
> superseded. See `reports/changes/item5_ground_truth.md`.

*(The residual figures are filled in from section 6 once the rebuilt grids are
re-measured; the superseded figures are final.)*

---

## 5. Every number that moved

`benchmarks/validation/gtfit.full_grid_fit`, i.e. the same code that produced
`reports/validation.md`, default `FitSettings`. **The harness reproduces every
previously published number exactly, on the old grids, before anything is
changed** — which is what makes the rest of the table trustworthy:

| published | re-measured here |
|---|---|
| GAFF2 baseline butane 0.0705 | 0.0705 |
| GAFF2 baseline butanol 0.7538 | 0.7538 |
| GAFF2 baseline ccssco 3.1982 | 3.1982 |
| butanol floor `nominal` 0.3951 | 0.3951 (15 cols) |
| butanol floor `shared` 0.3254 | 0.3254 (37 cols) |
| ccssco floor `nominal` 1.8302 | 1.8302 (25 cols) |
| ccssco floor `shared` 1.6217 | 1.6217 (37 cols) |

### Headline

| report | quantity | old | new | reason |
|---|---|---|---|---|
| validation.md, SUMMARY.md | GAFF2 baseline, butane | 0.0705 | 0.0693 | reference and GAFF2 surfaces both rebuilt multi-start |
| validation.md, SUMMARY.md | GAFF2 baseline, butanol | 0.7538 | 0.7615 | ditto (slightly **worse** — see below) |
| validation.md, SUMMARY.md | GAFF2 baseline, ccssco | 3.1982 | *section 6* | |
| validation.md | full-grid floor, butane `nominal` | 0.0166 | **0.0171 (WORSE)** | protocol noise only; see below |
| validation.md | full-grid floor, butane `shared` | 0.0094 | 0.0054 | |
| validation.md, SUMMARY.md | full-grid floor, butanol `nominal` | 0.3951 | **0.2997** | −24%: 0.47 kcal/mol of unfittable reference error removed |
| validation.md, SUMMARY.md | full-grid floor, butanol `shared` | 0.3254 | **0.2253** | −31% |
| validation.md, SUMMARY.md | full-grid floor, ccssco | 1.8302 / 1.6217 | *section 6* | |

### Under the force field's own (atom-type) zeroing

The grids' `E_MM` zeroes by atom **index**; `mm.py` and `update_frcmod` zero by
atom **type** (DESIGN 6.1). Both are now shipped, so the floors are quotable
either way. The rebuild improves the floor by 16–31% under **every**
convention, so the headline does not depend on this choice:

| butanol floor | old | new | improvement |
|---|---|---|---|
| index zeroing, `nominal` | 0.3951 | 0.2997 | 24% |
| index zeroing, `shared` | 0.3254 | 0.2253 | 31% |
| type zeroing (production), `nominal` | 0.4238 | 0.3567 | 16% |
| type zeroing, index instance list, `shared` | 0.3647 | 0.2734 | 25% |
| **type zeroing + type instance list (consistent), `shared`** | 0.2971 | **0.2158** | **27%** |

> **Every number in this section is the superseded floor definition** — the
> greedy term search at the stored row order. The floor became the **basis
> minimum** on 2026-12-06 (DESIGN 3.2a), under which the reference
> configuration (last row) reads **0.2085** for butanol and the production
> `nominal` row reads **0.3550**. *(Both moved again on 2026-12-08 with the
> A-P1 sidecar fix, to **0.2024** and **0.3195** —
> `reports/changes/ap1_sidecar.md`.)* The *conclusion* of this section is about
> the grid rebuild and is unaffected: the improvement is 16-31% whichever
> definition both columns use, which is exactly the point being made.
> `CHANGES_PRE_AUDIT.md` §"Floor definition" has every floor old -> new.

**The rebuild improves the floor by 16–31% under every one of the five
conventions**, which is the point: the headline does not depend on the zeroing
question at all.

**The last row is the reference floor, and the reason is specification, not
score.** `E_MM` has the GAFF torsion energy of **27** butanol torsions removed,
because that is what `mm.py`'s default `zeroing="atom_types"` and
`update_frcmod` do. A `shared` design matrix built from the grid's stored
**18**-instance index-level list therefore has no column for nine of the
torsions whose energy was taken out, so the fit is asked to reproduce energy
for which it has no basis function — **a design matrix carrying 18 of them is
misspecified regardless of what number comes out.** That it also happens to
give the lowest floor of the five is a *consequence* of removing the
misspecification, not the reason for preferring it.

`gtfit.consistent_full_grid_fit(gt, sysinfo)` is that configuration, and it
refuses an index-level `E_MM` rather than silently producing the mirror-image
inconsistency. It attaches the geometries, so its own instance keying is
verified *geometrically* (item 6's check) instead of being taken on trust.

| butane floor | old | new |
|---|---|---|
| index zeroing, `nominal` | 0.0166 | 0.0171 |
| index zeroing, `shared` | 0.0094 | 0.0054 |
| type zeroing, `nominal` | 0.0257 | 0.0267 |
| type zeroing, index instance list, `shared` | 0.0135 | 0.0112 |
| type zeroing + type instance list, `shared` | 0.0183 | 0.0092 |

*(Same caveat: superseded definition. The reference configuration's butane
floor is **0.0039** at the basis minimum (0.0042 before the 2026-12-08
A-P1 sidecar fix), on 31 of 36 nodes' worth of columns —
see DESIGN 3.2a for why that makes it a weak though valid bound.)*

### Parameters of the full-grid fit

`nominal` mode, which is the interpretable one:

| grid | mode | terms old → new | max abs Δ`pk` | mean abs Δ`pk` |
|---|---|---|---|---|
| butane | `nominal` | 5 → 5 | 0.0016 | 0.0009 |
| butanol | `nominal` | 7 → 7 (1 dropped, 1 gained) | 0.1228 | 0.0721 |
| butane | `shared` | 7 → 10 | 68.16 | 32.33 |
| butanol | `shared` | 18 → 23 | 390.12 | 107.50 |

Butanol `nominal`, term by term:

| quartet | `n` | `pk` old → new | phase old → new |
|---|---|---|---|
| `c3-c3-c3-c3` | 1 | 0.1753 → 0.0911 | 183.375 → 179.856 |
| `c3-c3-c3-c3` | 2 | 0.0420 → *dropped* | 186.132 → — |
| `c3-c3-c3-c3` | 3 | 1.3855 → 1.3542 | 359.257 → 0.021 |
| `c3-c3-c3-oh` | 1 | 0.7436 → 0.8664 | 160.300 → 180.003 |
| `c3-c3-c3-oh` | 2 | 0.3548 → 0.3363 | 144.715 → 180.012 |
| `c3-c3-c3-oh` | 3 | 1.4427 → 1.5077 | 11.329 → 359.999 |
| `c3-c3-c3-oh` | 4 | 0.1132 → 0.2243 | 335.142 → 359.994 |
| `c3-c3-c3-oh` | 6 | *absent* → 0.0738 | — → 0.058 |

The `shared`-mode Δ`pk` of 68–390 kcal/mol look alarming and are **not**
interpretable as physics: in `shared` mode sibling columns on one central bond
are *determined* rather than free (DESIGN 3.4), the design matrix is
ill-conditioned (condition number 3.3e4 old, 4.5e4 new), and individual `pk`
values are large and nearly cancelling. The surface those parameters produce is
the quotable quantity, and it is in the floor table above.

### The difference map: a shift *and* structure

`old − new`, paired node by node, over the usable nodes of both:

| grid | surface | mean | centred RMS | p95 | max | basis-explainable fraction of the centred variance |
|---|---|---|---|---|---|---|
| butane | `e_ref` | +0.0055 | 0.0048 | 0.0134 | 0.0138 | 0.11 |
| butane | `delta` | +0.0056 | 0.0047 | 0.0134 | 0.0139 | 0.11 |
| butanol | `e_ref` | **+0.3251** | **0.4917** | 1.4379 | 2.2354 | **0.61** |
| butanol | `e_mm` | +0.0512 | 0.2694 | 0.5298 | 1.4817 | 0.21 |
| butanol | `e_gaff2` | +0.0546 | 0.2693 | 0.5337 | 1.4744 | 0.21 |
| butanol | `delta` | +0.2739 | 0.4794 | 1.4299 | 2.4086 | 0.56 |

**Not a smooth offset that `c0` absorbs.** On butanol the constant part is
+0.3251 and the target-dependent part is 0.4917 — *larger* than the offset. It
is also genuinely structured rather than high-frequency hash: 61% of its
centred variance is representable by the fit's own Fourier basis, which means
the old grid's fitted **parameters** were partly absorbing the artefact (hence
the 11–35 deg phase errors above), while the remaining 39% — residual RMS
0.3075 — could only ever appear as RMSE.

A quadrature sanity check: if that orthogonal part were the whole story,
`sqrt(0.3951² − 0.2997²) = 0.257` would be what the rebuild removed, against a
measured orthogonal residual of 0.3075. Same order, 20% apart, which is about
as well as this can be expected to close — `e_mm` changed too (centred RMS
0.2694), so the two quantities are not strictly the same decomposition. It is
a consistency check, not a derivation.

So the answer to "were the old numbers wrong or merely shifted" is **both, and
the wrongness dominates**: the parameters were wrong in an interpretable way
(phases), and the floors were inflated by the part the basis could not reach.

### Why so many magnitudes shrank

Five separate pre-audit re-measurements came out **smaller** than the
published figure, and they all have the same cause. It is worth naming,
because five numbers shrinking without an explanation looks like tuning.

| finding | published | re-measured on a clean reference | owner |
|---|---|---|---|
| the stopping rule at `d=2` | "never fires" | **fires at 240 points** — having missed a 0.05 tolerance by **0.0003** | items 1/2 |
| `corr_statistic` max vs median | a documented distinction (300-point cap vs 256) | **vanishes entirely** — same iteration, same RMSE | items 1/2 |
| instance keying, whole list permuted | 17.34 kcal/mol, invisible in training | **1.66**, and training rises 0.18 (67%) | limitation 5 |
| instance keying, non-driven only (item 6) | 24.20 kcal/mol (butanol) | **1.45** | item 6 |
| joint-vs-separate advantage | — | shrinks once the fixed-slice strawman is removed | Agent I |

**The mechanism is the same in every case.** The superseded reference carried
~0.47 (butanol) and ~2.14 (ccssco) kcal/mol of *target-dependent* structure
that the additive torsion basis **cannot represent** — section 3's mirror-
symmetry violation is that structure, seen directly. An unrepresentable
residual in the target gives a corrupted or over-flexible fit somewhere to
hide: it licenses large, nearly-cancelling coefficients that buy training
residual without describing physics, it leaves room for a wrong model to look
locally plausible, and it keeps the convergence statistics noisy. So a bad
reference did **not** merely add noise. It *systematically inflated every
damage magnitude and every method advantage* measured against it, in a
consistent direction.

That is the honest headline of this exercise, and it cuts against the project:
**the pre-audit work made the project's claims smaller, not larger, in almost
every case.** The bugs are real and the guards are still necessary — a 5x
worse fit from a silently mis-keyed instance list is still a bug worth a hard
error — but the *numbers* that made them dramatic were partly an artefact of
the thing they were measured against.

The corollary matters for anyone re-reading Phase 3: **a magnitude measured
against a contaminated reference is an upper bound on the real effect, not an
estimate of it.** Every such magnitude in `reports/` should be re-derived
against the rebuilt grids before it is quoted.

**Recorded in advance, before measuring:** the same mechanism predicts that
item 6's ccssco case (published 2.37 → 134.83 kcal/mol, `min_bad = 100.0`)
will drop by a comparable factor once ccssco is rebuilt, since ccssco's
unrepresentable residual is 4.5x butanol's. Section 6 reports what it actually
did.

### What got worse, or did not survive

Mandatory, and complete.

1. **butane's `nominal` full-grid floor got worse: 0.0166 → 0.0171.** It is
   protocol noise, not physics — butane has no non-driven rotamer, its spread
   over starts is 5e-7, its mirror symmetry was exactly 0 on both grids, and
   the measured float32-vs-float64 contribution is 0.005 centred RMS. The
   `shared` floor improved (0.0094 → 0.0054). Reported because it is worse.
2. **butanol's GAFF2 baseline got worse: 0.7538 → 0.7615.** Both the reference
   and the GAFF2 surface are rebuilt — the GAFF2 minimization starts from the
   new geometry too — so the baseline is a different (better-defined) number,
   not a degradation of the fit. It very slightly raises the bar a sparse fit
   has to clear.
3. **Defect B is now the largest known defect in the rebuilt grids, and the
   rebuild promoted it** (section 7). Index-level minus type-level zeroing on butanol is
   mean +0.1089 but **centred RMS 0.2147** (max 1.1749) on the relaxed
   surfaces — target-dependent, not the constant the methyl symmetry argument
   implies. Against the old 0.325 floor that was third-order; against the new
   0.2253 `shared` floor it is 95%. I deliberately did **not** change the
   zeroing during the rebuild (one variable at a time, so the old→new delta
   stays attributable) and shipped the type-level surface as a sidecar
   instead. It wants its own work item.
4. **The smoothness test has no power** at these grid steps (section 3). It
   passes on grids that are badly wrong.
5. **The non-driven-rotamer coverage guard is weaker than advertised.** It
   catches old butanol (93.8% of nodes in one basin) but **not** old ccssco
   (65.5%), the more biased grid, because ccssco's steep surface pushes the
   hydroxyl around during the reference relaxation. Pinned as a test
   (`test_rotamer_coverage_guard_power_is_limited`) so nobody mistakes it for
   sufficient. The mirror-symmetry guard catches both.
6. **`e_gaff2` is still not reproducible from the shipped files.** It comes
   from its own restrained minimization, which relaxes to its own geometry,
   and only `geom_ref` and `geom_mm` are stored. A single point of the default
   system at `geom_mm` differs by +0.1686 mean / 0.0962 centred RMS on
   butanol. Not a defect, a different quantity — but it means `e_gaff2` must
   be taken on trust. Documented in the README; regenerating it was judged not
   worth another pass.
7. **Two existing tests had to be re-measured** (section 9). Neither was
   weakened; both keep the old observation in the docstring.
8. **`n_starts = 4` is the shipped default, not a proof of sufficiency at
   `d = 3`.** Section 6 measures the residual rather than assuming it away.

---

## 6. The rebuilt grids: residual, and the `d=3` question

`n_starts = 4` reduces the bias; it does not axiomatically remove it. So the
same 10% protocol is re-run **on the rebuilt grids**, with `--base-seed 7000`
— different from the `1000` the grids were built with, so the three starts are
statistically independent of the four that produced the grid. This is a
measurement of the residual, not a self-consistency check.

| rebuilt grid | nodes | spread mean / med / p95 | `stored_bias` max abs | **centred RMS** | on best branch |
|---|---|---|---|---|---|
| `butane` d=1 | 4/36 | 0.0000 / 0.0000 / 0.0000 | < 1e-07 | **< 1e-07** | 100% |
| `butanol` d=2 | 58/576 | 0.9478 / 0.8751 / 1.7959 | **8.1e-08** | **< 1e-07** | 100% |
| `ccssco` d=3 | 583/5832 | *pending* | | | |

**The measurement has power — this is not a tautology.** On butanol the three
independent starts still span **0.95 kcal/mol on average** (p95 1.80, max
2.00), i.e. they genuinely land on different branches of the hidden hydroxyl
rotamer; 98.3% of nodes show a spread above 0.05. What changed is that the
*minimum* of those three now agrees with the stored grid value to at worst
**8.1e-08 kcal/mol**, at **100%** of nodes, against 48% before. The grid is on
the lowest branch everywhere the protocol can find one.

So at `d = 1` and `d = 2` the reference noise floor is **numerically zero**,
and the 0.2997 / 0.2253 butanol floors are now limited by the fit basis rather
than by the reference. Compare with the superseded grids' 0.0051 / 0.4720.

---

## 7. SUMMARY limitation 6, settled

**Defect A — the grids did not ship their topology. Fixed, and the 0.134
kcal/mol is explained.** `benchmarks/ground_truth/topology/` now carries each
grid's `prmtop`, `mol2` and `frcmod`; `ship_topology.py` verifies the GAFF2
atom types against the ones recorded inside the NPZ and refuses to ship a
mismatch. With it, `E_MM` is reproduced at the stored `geom_mm` to:

| grid | `E_MM` reproduction, mean / centred RMS / max abs |
|---|---|
| `butane` | +0.000000 / 3.7e-07 / 1e-06 |
| `butanol` | +0.000000 / 1.4e-06 / 9e-06 |

So the discrepancy was a missing-topology artefact. More precisely: single-
pointing with `mm.py`'s *type-level* default instead of the grid's index-level
zeroing gives −0.0494 mean / 0.1026 centred RMS / 0.6646 max on butanol, and
0.134 sits inside that distribution — whoever measured it used the production
zeroing against an index-level grid.

**Defect B — index-level instance list vs type-level zeroing. Quantified and
shipped both ways, not fixed.** Counts, from `topology/<name>_instances.json`:

| grid | index level | type level | extra | the extras |
|---|---|---|---|---|
| `butane` | 9 | 27 | 18 | `c3-c3-c3-hc`, `hc-c3-c3-hc` on non-driven C-C bonds |
| `butanol` | 18 | 27 | 9 | all methyl torsions on the non-driven terminal C-C bond |
| `ccssco` | 7 | 7 | 0 | — (the `c3-ss`/`ss-ss` central bonds are unique) |

The documented 18-vs-27 on butanol is reproduced exactly, and butane turns out
to be 9 vs 27. The "harmless by methyl symmetry" reading is true of the *mean*
only (+0.1089) and false of the structure (centred RMS 0.2147) — see "what got
worse" item 3 above. A type-level `E_MM` surface is shipped as a sidecar
(`<name>_emm_typelevel.npz`, `load_ground_truth(name, zeroing="type")`) so
every number is quotable both ways, and `compare_grids.py` additionally reports
the **fully consistent** `shared` fit, where the design matrix uses the
type-level instance list that matches the zeroing.

---

## 8. Instance keying: the files now say which quartet each column is

Added at the coordinator's request, on behalf of item 6, while the grids were
being regenerated — so it cost no compute at all; the quartets are a property
of the topology.

`angles_instances_mm` and `angles_instances_ref` are keyed by **position** in a
`TorsionInstance` list the file did not state per column: column `j` was
instance `meta["instance_keys"][j]` of `meta["instances"]`. The quartets were
*derivable*, but only through that indirection — which is the DESIGN 5.2
failure mode itself, and the reason item 6's non-driven-only permutation is
invisible.

Every grid and every type-level sidecar now carries:

| array / key | contents |
|---|---|
| `instance_quartets` | `(n_columns, 4)` int64, the `(i,j,k,l)` of each instance angle column, **in column order** |
| `meta["instance_level"]` | strictly `"atom_index"` or `"atom_types"` — machine-readable, never prose |
| `meta["n_instances"]`, `meta["instance_zeroing"]` | length and which zeroing convention the list belongs to |

`gt.instance_quartets()` and `gt.instance_column(quartet)` expose it;
`instance_column` matches up to reversal and raises rather than guessing.
`generate.export_grid` and `type_level_emm.py` write it for every new file, and
`add_instance_quartets.py` back-fills files already on disk, in place and
idempotently, refusing any file whose column count, quartet validity or
uniqueness does not check out. Counts: 9 (butane), 18 (butanol), 7 (ccssco).

**The test checks that the array is right, not that it is present.** Measuring
the quartet named in column `j` on the stored `geom_mm` must return the angle
stored in column `j`, to 0.5 deg, over a seeded sample of nodes. A permuted or
mislabelled list fails immediately, because the geometry cannot be permuted
along with the labels. That is the invariant item 6's bug actually violates,
and it is now enforced on every committed grid.

This does **not** fix the keying bug — re-keying `angles_instances` by quartet
is item 6's call — it removes the excuse for not fixing it, which was that the
change would require regenerating the NPZs.

One collision fixed on the way: `meta["instance_level"]` had been written as a
prose sentence, which would have made it unparseable. It is now the strict
token, with the prose in `instance_level_note`.

---

## 9. Tests

`tests/test_ground_truth_quality.py` is new: the mirror symmetry as the primary
guard (with a companion test asserting it **fails** on the superseded grids,
plus a unit test of the estimator on a synthetic surface), non-driven rotamer
coverage as a secondary guard with its limitation pinned, completeness and
periodicity per grid, the shipped prmtop's atom types against the NPZ's, both
instance lists' mutual consistency with butanol's 18/27/9 pinned, the recorded
geometry strategy, and a loader variant round-trip. Everything skips cleanly
without RDKit or without the `singlestart/` files.

Two existing tests are **re-measured, not weakened**; both keep the old
observation and the explanation in the docstring.

**`test_the_specified_max_criterion_rarely_certifies_on_real_data` →
`test_the_max_criterion_is_decided_at_the_third_decimal_place`.** Butanol,
seed 0:

| grid | statistic | converged | `n_ok` | grid RMSE | corr change, max over window |
|---|---|---|---|---|---|
| single-start | max | **False** (cap 300) | 300 | 0.4002 | 0.0497 |
| single-start | median | True | 256 | 0.4003 | 0.0563 |
| multi-start | max | **True** | 240 | **0.3129** | 0.0453 |
| multi-start | median | True | 240 | 0.3129 | 0.0397 |

The specified rule now certifies at `d=2`, at 240 points, and the max/median
distinction **disappears** (same iteration, same RMSE). But the old grid missed
a 0.05 tolerance by **0.0003**, so the honest conclusion is that the
criterion's `d=2` behaviour is decided at the third decimal place of a noisy
statistic and is **not robust** — not that the rule works now. A criterion that
flips on a reference-side change of 0.0003 kcal/mol is an argument for a
held-out stop regardless. The test asserts what holds either way: CV is never
the blocker, the window maximum is within a hair of the tolerance in both
directions, the surface is already at the floor, term-set switching is visible.

**`test_the_training_rmse_does_not_reveal_the_corruption`** (SUMMARY
limitation 5). Same seeded 120-point sample, same permuted instance list:

| grid | train, correct | train, permuted | Δtrain | full grid, correct | full grid, permuted | ratio |
|---|---|---|---|---|---|---|
| single-start | 0.2906 | 0.3040 | **+0.0135** | 0.3836 | **17.3436** | 45x |
| multi-start | 0.2734 | 0.4565 | **+0.1831** | 0.3259 | **1.6644** | 5.1x |

On a clean reference the keying bug raises the training RMSE by 0.18 (67%),
which *is* detectable, and the damage drops from 17.34 to 1.66 kcal/mol — the
old grid's 0.47 kcal/mol of unfittable structure gave the corrupted fit
somewhere to hide and licensed wild coefficients. **The guard is still
necessary** (5x worse true error, training RMSE rising by far less than the
damage it conceals), but limitation 5's "17 and 67 kcal/mol" and "no in-fit
diagnostic can see it" both need re-stating at the new magnitudes.

**Important caveat, and do not read the above as softening limitation 5.**
This test permutes the *whole* instance list, driven positions included, which
is what the shipped keying guard is built to catch. Item 6 measured the
residual case the guard does **not** catch — permuting only the **non-driven**
positions — and there the "invisible" claim survives in full even on a clean
reference: the training RMSE does not move at all (1.4475 → 1.4475) while the
true full-grid RMSE goes **2.37 → 134.83** kcal/mol on CH₃CH₂SSCH₂OH (0.38 →
24.20 on butanol). So the honest combined statement is: *cleaning the
reference made the fully-permuted case partly visible and much less damaging,
and did nothing at all for the non-driven-only case, which remains
catastrophic and completely silent.* Item 6 owns that; this item's
contribution to it is section 8.
