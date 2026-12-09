# Audit item 4: the cancellation ratio as a property of the force field

Audit item 4 (M-F2, "What I would not yet tell a referee"):

> Splitting each exported line into two lines that sum to it leaves the
> potential bit-identical to 7e-11 while driving the ratio from 4.83 to 4,835,
> clean to "NOT INTEGRABLE". It also moves with `n_starts` and with the
> geometry set, has a false negative on the project's own declared failure
> (acetanilide ridged, 9.63, no warning) and three false positives, and does
> not predict force magnitude (ccssco raw: 204 kcal/mol/Å at a ratio of 18.2).
> It separates non-integrable from fine, not faithful from unfaithful.

Branch from `audit` at `2992cff`. Measured at `9607891`. Data:
`reports/data/cancellation_invariance.json` (new file).

## In short

1. **The ratio is now a property of the potential.** Its numerator is now
   canonical: one phasor per torsion type and `|n|`, with IDIVF applied. Under
   the audit's split, the potential moves by at most 2.5e-11 and the ratio by
   less than 1e-9. **No shipped fit was ever gameable.** Every fit writes one
   term per (type, `|n|`), and every shipped `*_fitted*.frcmod` gives a
   canonical sum identical to its as-written sum. **No published or pinned
   ratio moved.**
2. **The audit's split, written to an frcmod, is a different force field.**
   tleap keeps the **first** DIHE record per (type, `|PN|`) and silently drops
   the rest, so the split file scales every amplitude by (1+s). The attack that
   does survive tleap is to append dead duplicate records. That attack is
   defeated, because the file witness now reads frcmods the way tleap does.
3. **The false negative exists only under the retracted 0.5 ps protocol.** At
   5 ps, acetanilide 30° ridged (9.63) is at 1.012 of target. The audit's
   "three false positives" become **four** under one consistent criterion. All
   four are unregularised fits that production never ships. At 5 ps no
   recorded export is unfaithful, so "faithful vs unfaithful" has no positive
   class to predict.
4. **No direct force diagnostic does better, and none was added to
   `FitResult`.** Across 16 exports with an MD record:
   - The ratio separates the 3 blow-ups from the 13 integrable exports with a
     30.4x gap.
   - The best force diagnostic manages 10.8x: the largest single-torsion torque
     divided by the reference surface's own torsional gradient.
   - Cartesian force magnitude does not separate them at all. Acetanilide's raw
     exports put about 500 kcal/mol/Å on an atom and integrate; glycol's raw
     export puts 133 and explodes.
   - The audit's observation is true. It is not a defect of the ratio, because
     force magnitude does not predict failure either.
5. **No default changed.** `cancellation_warn = 10` and
   `cancellation_severe = 100` are kept. Measured: the severe threshold
   classifies 16 of 16 exports correctly, and 100 sits within 2% of the gap's
   geometric mean.
6. **Two behaviour-visible changes, both text:**
   - the warn-tier message no longer claims "the gradients are not
     [accurate]; check forces";
   - the `types.py` docs of `sum_abs_pk`, `max_abs_pk`, `cancellation_ratio`,
     `cancellation_warn` and `cancellation_severe` now state what was
     measured.
7. **The d=1 v1 regression is still exact.** Worst |delta| is 5.556e-07
   (requirement 1e-6). All 180 output fields are identical to the committed
   `reports/data/v1_regression.json`.

No number in `reports/` changed, so `reports/CHANGES_PRE_AUDIT.md` has no
entry from this item.

---

## 1. Canonicalisation

### Definition

```
Z_(type, |n|) = sum over every term of that type and |n|:  (PK / IDIVF) * exp(i * PHASE)
sum_abs_pk    = sum |Z|            max_abs_pk = max |Z|
ratio         = sum_abs_pk / (peak-to-peak range of the correction over the sampled geometries)
```

- **Type** is the reversal-invariant quartet: `min(a-b-c-d, d-c-b-a)`.
- **n = 0** carries no shape and is skipped.
- **Single-term groups** return `abs(PK)/IDIVF` exactly, so every existing fit
  is bit-identical.
- **What it is:** `|Z|` is the Fourier amplitude of the type's additive
  potential at frequency `|n|`. It cannot move under any rewrite that leaves
  that potential unchanged: splits, negative PK with a 180° phase shift, IDIVF
  redistribution, the PN-sign continuation flag, or spelling the quartet in
  reverse.
- **Visibility:** the as-written sum is still returned
  (`sum_abs_pk_as_written`), so a rewrite stays visible.

### The audit's attack, in memory

The in-memory evaluation is additive, as the fit and the auditor both use it.
Shipped `butanol_fitted_ridge.frcmod`, 576 usable nodes:

| split factor s | potential shape deviation (kcal/mol) | ratio, canonical | ratio, as written |
|---|---|---|---|
| 0 (as shipped) | 0 | **4.4334** | 4.43 |
| 1 | 7.1e-14 | **4.4334** | 13.30 |
| 5 | 2.7e-13 | **4.4334** | 48.77 |
| 50 | 2.1e-12 | **4.4334** | 447.78 |
| 500 | 2.5e-11 | **4.4334** | 4,437.85 |

The audit read 4.83 → 4,835 on the same export before the A-P1 sidecar fix
(`2992cff`). A-P1 moved this export to 4.43.

### The audit's attack, through tleap

Measured with AmberTools tleap in the project env (Errors = 0, Warnings = 0 for
every case):

- **The rule:** DIHE records are keyed by (reversal-invariant type, `|PN|`).
  **The first record wins; later duplicates are silently ignored.** Distinct
  `|PN|` accumulate, both along a PN < 0 continuation chain and across
  separately terminated records.
- **Consequence:** a file is *not* an additive list of terms, and the audit's
  split written to an frcmod is not the same force field.

The table below was built by `update_frcmod` → tleap → OpenMM single points at
every usable `geom_mm`:

| frcmod | prmtop shape deviation vs shipped (kcal/mol) | records tleap ignored | witness `sum|Z|` (tleap-faithful) | as-written sum |
|---|---|---|---|---|
| shipped | 0 | 0 | 30.08 | 30.08 |
| split, s = 1 | **3.56** | 22 | 60.16 = 2.0x | 90.24 |
| split, s = 50 | **177.9** | 22 | 1,534 = 51x | 3,038 |
| split, s = 500 | **1,779** | 22 | 15,070 = 501x | 30,109 |
| shipped + 22 dead records (PK 999) | **0** (bit-identical prmtop) | 22 | **30.08** | 22,008 |

- **Split rows:** these are genuinely different force fields, and the witness
  reports exactly the amplitude tleap builds.
- **Dead-records row:** this is the one rewrite that preserves a tleap force
  field. The as-written sum would put it at a ratio of 3,244. The witness reads
  4.43.
- **The witness:** `benchmarks/validation/cancellation_table.pk_from_frcmod`
  now reads through `tleap_dihedral_series`, which keeps the first record per
  (type, `|PN|`), as tleap does.

### Coverage asked for in the brief

| case | in memory (`canonical_torsion_series`) | in a file (tleap-faithful witness) | test |
|---|---|---|---|
| PN-sign continuation lines | `|n|` used, so the sign flag is irrelevant | continuation lines accumulate by `|PN|` | `test_the_sign_of_pn_is_a_flag_not_a_periodicity`; `test_reverse_spelling_with_the_same_periodicity_is_ignored[pn_first]` |
| duplicate quartets spelt in reverse | one key for `a-b-c-d` and `d-c-b-a`, so they add | same `|n|`: second record ignored (parametrized over PN sign). New `|n|`: accumulates | `test_a_quartet_split_across_its_two_spellings_is_one_type`, `test_reverse_spelling_with_a_new_periodicity_accumulates`, `test_reverse_spelling_with_the_same_periodicity_is_ignored` |
| IDIVF splits | `PK/IDIVF` per term before the phasor sum | IDIVF applied per record | `test_idivf_redistribution_is_absorbed`, `test_idivf_is_applied_per_record` |
| negative PK | `-PK at δ` = `PK at δ+180` | same | `test_a_negative_pk_is_the_same_potential_as_a_shifted_phase` |
| a finished type gaining a new `|n|` later | adds | **extends** (does not replace) | `test_a_finished_type_with_a_new_periodicity_is_extended_not_replaced` |
| the tleap rule itself | n/a | built with real tleap, prmtop read with parmed | `test_tleap_keeps_the_first_record_per_type_and_periodicity` (`needs_ambertools`) |

### Was the ratio ever gamed in anything shipped? No.

- `fit_surface` writes exactly one term per (type, `|n|`), so canonical equals
  as-written bit-for-bit. Tested on a real fit.
- In every shipped `benchmarks/md_populations/exported/*_fitted*.frcmod`, tleap
  ignores 0 records, the canonical sum equals the as-written sum, and
  `read_frcmod`'s term count equals the record count. Tested.
- No pinned ratio in tests or `reports/` moved, so there is no old → new list.

### Mutation check

Restoring the as-written numerator makes 11 tests in
`tests/test_cancellation_invariance.py` fail. The tests bite.

---

## 2. Re-measurement: the false negative and the false positives

All the legs with an MD record were re-run under the current code. Ratios that
were recorded in an MD JSON reproduce to 1e-6.

**Finding 11's fix A did not touch these legs.** Fix A took acetanilide's
*whole-inventory* export from 13 quartets to 6. The MD benchmark fits were
always built on the consistent, zeroed-central-bond set, and the acetanilide
legs are 6-set fits.

Leg names:
- **raw** = `shared` with no ridge;
- **ridge** = production `shared` with `ridge_auto`;
- **acetanilide24 / 24s8** = the 24° grid at 4 / 8 starts.

| leg | ratio | tier | blew up | 0.5 ps excess over GAFF2 (K) | 5 ps excess (K) | 5 ps / target |
|---|---|---|---|---|---|---|
| butane raw, pre-A-P1 | 991.27 | severe | **yes** | - | - | - |
| butane raw, current | 8.33 | clean | *never run* | - | - | - |
| butane nominal | 0.54 | clean | no | - | - | - |
| butanol raw | 558.68 | severe | **yes** | - | - | - |
| butanol ridge | 4.43 | clean | no | - | - | - |
| butanol nominal | 0.65 | clean | no | - | - | - |
| ccssco raw | 18.24 | warn | no | +107.4 | -8.8 | 0.972 |
| ccssco ridge | 3.23 | clean | no | +10.0 | +1.4 | 1.006 |
| ccssco nominal | 0.75 | clean | no | - | - | - |
| glycol raw | 1067.99 | severe | **yes** | - | - | - |
| glycol ridge | 2.65 | clean | no | +0.4 | -0.8 | 1.013 |
| acetanilide 30° raw | 11.68 | warn | no | +40.8 | +0.5 | 0.989 |
| acetanilide 30° ridge | **9.63** | clean | no | +32.5 | +7.5 | 1.012 |
| acetanilide24 raw | 18.39 | warn | no | +88.9 | +2.6 | 0.996 |
| acetanilide24 ridge | 9.42 | clean | no | +19.4 | -0.4 | 0.986 |
| acetanilide24s8 raw | 17.53 | warn | no | +22.4 | -2.1 | 0.996 |
| acetanilide24s8 ridge | 4.06 | clean | no | +1.7 | -2.1 | 0.996 |

Sources:
- **Blow-up:** `item9b_md_{butanol,glycol,ccssco,acetanilide}.json`,
  `item9c_md_acetanilide24{,s8}.json` (verdict `integrable`),
  `md_populations_{butane,butanol,ccssco}_stability.json` (temperature
  ladders), and audit `M3g_butane.json`.
- **Excess:** paired 12-replica means.
  - acetanilide legs: the project's
    `item9d_md_acetanilide{30,24,24s8}_eqsweep.json`;
  - ccssco and glycol legs: the auditor's
    `audit/data/M3f_equilibration_ccssco_glycol.json` (those exports are
    unchanged by A-P1);
  - butanol and butane auditor runs are excluded, because A-P1 changed their
    exports.

**Classification, three ways:**

| criterion | TP | FP | FN | TN |
|---|---|---|---|---|
| blow-up vs `severe` (> 100) | **3** | **0** | **0** | 13 |
| the audit's reading: published 0.5 ps single-run verdict vs `warn` (> 10) | 3 (ccssco raw, acetanilide 30° raw, acetanilide24 raw) | 1 (acetanilide24s8 raw) | **1 (acetanilide 30° ridge, 9.63)** | 5 |
| unfaithful at 5 ps (outside ±15%) vs `warn` | 0 | **4** (ccssco raw, acetanilide 30° raw, acetanilide24 raw, acetanilide24s8 raw) | 0 | 5 |

### Does "acetanilide ridged, 9.63, no warning" still exist?

**The number does.** The ratio is 9.6258, unchanged, still below 10, and still
silent.

**The failure does not.** The failure it was matched against is a 0.5 ps
verdict (354.1 K single run, 1.16x GAFF2). SUMMARY §-1 retracts that verdict as
a start-geometry transient. At 5 ps this export reads 1.012 of target (+7.5 K
over GAFF2, paired, 12 replicas; the auditor's M3e gives +4.9 K, t = 0.94).

So under the project's current record it is a **true negative**. It is a false
negative only under the protocol the project has withdrawn.

### What are the three false positives now?

**Four.** The audit's table (`audit/findings_M.md` §3.3) judged:
- its false positives at 5 ps: ccssco raw, acetanilide 30° raw,
  acetanilide24s8 raw;
- its false negative at 0.5 ps.

Under one criterion, 5 ps, acetanilide24 raw (18.39) joins them: it is 0.996 of
target. Under the other, 0.5 ps, there is one false positive (acetanilide24s8
raw) and one false negative (acetanilide 30° ridge).

**All four warn-tier exports are unregularised fits.** `ridge_auto` takes every
one of them under 10 (ridged: 3.23, 9.63, 9.42, 4.06), so production ships
none of them.

**What this means for the warn tier:** it has no recorded MD failure in it. It
means what it says by construction, "these amplitudes are fixed by
cancellation" (see section 4). It is not an MD prediction.

### What does not survive the re-measurement: butane

**Butane's current `shared` export has never been run in MD.**

`md_populations_butane_stability.json` and the auditor's M3g (12/12 blow-ups)
are the **pre-A-P1** export: ratio 991, max|Z| 1104. That frcmod was replaced
at `1b82958`.

The current export:
- ratio **8.33**, max|Z| 17.5, ridge 0 (below `cancellation_warn`, so
  `ridge_auto` no longer fires);
- the largest torque relative to the reference gradient is 4.1. Every export
  at or below 18.4 integrated; the mildest blow-up is at 559.

Both numbers *predict* that it integrates. **Nothing has measured it.** The
measurement above reads the old frcmod from git for the pre-A-P1 leg.

---

## 3. Force magnitude: does a direct diagnostic predict the recorded failures better?

### What was computed

For every leg, on the exported series and the type-level instance list (every
torsion the frcmod reaches), at every usable stored geometry:

- **max single-torsion torque** = `max |dE_i/dφ_i| = |Σ n (PK/IDIVF) sin(nφ − δ)|`, in kcal/mol/rad.
- **torque / target gradient**: that torque divided by the largest
  `|∂(E_ref − E_MM)/∂θ|` along any driven angle on the grid. Periodic central
  differences, taken only where both neighbours are usable. This is the
  reference surface's own torsional gradient: the brief's suggested normaliser.
- **summed-correction gradient / target gradient**: the same finite
  difference, applied to the fitted correction itself. This is the brief's
  literal example.
- **Cartesian force of the correction**: `F = −Σ τ_i ∇φ_i` (Blondel–Karplus
  gradient). Reported two ways:
  - max over atoms, taken at its largest over all nodes;
  - the same at node 0, the MD start geometry.
- Two recorded diagnostics, for comparison:
  - the recorded total force at the MD start node;
  - the recorded max bond stretch under plain minimisation.

**Gradient check:** the analytic gradient agrees with finite differences of
`topology.measure_dihedrals` to ≤ 1.7e-10 on every molecule. A live test does
the same on random geometry.

| leg | ratio | max\|Z\| | max torque | torque / target grad | summed-corr. grad / target grad | max \|F\| any node | \|F\| at MD start | recorded node force | recorded bond strain |
|---|---|---|---|---|---|---|---|---|---|
| butane raw pre-A-P1 | 991.27 | 1103.7 | 1115.0 | 261.4 | 1.02 | 114.7 | 111.6 | 108.3 | 0.4600 |
| butane raw (current) | 8.33 | 17.5 | 17.5 | 4.10 | 1.03 | 17.6 | 17.5 | - | - |
| butane nominal | 0.54 | 1.5 | 4.6 | 1.07 | 1.03 | 5.8 | 0.0 | - | 0.0000 |
| butanol raw | 558.68 | 951.3 | 1096.8 | 158.8 | 0.83 | 223.2 | 17.4 | 15.5 | 0.1678 |
| butanol ridge | 4.43 | 5.6 | 20.9 | 3.02 | 0.78 | 44.6 | 22.0 | 14.4 | 0.0018 |
| butanol nominal | 0.65 | 1.5 | 5.4 | 0.79 | 0.72 | 12.1 | 0.0 | - | 0.0000 |
| ccssco raw | 18.24 | 75.5 | 109.2 | 6.53 | 0.79 | **205.2** | 93.9 | 65.0 | 0.0049 |
| ccssco ridge | 3.23 | 6.2 | 21.1 | 1.26 | 0.46 | 35.1 | 11.2 | 8.0 | 0.0007 |
| ccssco nominal | 0.75 | 2.6 | 8.2 | 0.49 | 0.45 | 10.3 | 0.1 | - | 0.0000 |
| glycol raw | 1067.99 | 3285.4 | 3271.5 | 632.7 | 0.83 | **132.7** | 93.8 | 63.1 | 0.1544 |
| glycol ridge | 2.65 | 12.6 | 11.3 | 2.18 | 0.72 | 23.3 | 14.3 | 9.8 | 0.0000 |
| acetanilide 30° raw | 11.68 | 68.1 | 120.5 | 6.71 | 0.95 | 242.8 | 18.3 | 14.4 | 0.0003 |
| acetanilide 30° ridge | 9.63 | 48.5 | 114.5 | 6.38 | 0.94 | 196.8 | 19.2 | 15.2 | 0.0010 |
| acetanilide24 raw | 18.39 | 143.4 | 277.3 | 14.75 | 0.92 | **514.1** | 21.4 | 16.9 | 0.0020 |
| acetanilide24 ridge | 9.42 | 41.1 | 135.2 | 7.19 | 0.86 | 285.3 | 20.5 | 16.2 | 0.0022 |
| acetanilide24s8 raw | 17.53 | 139.8 | 173.4 | 9.69 | 0.98 | **501.3** | 2.7 | 2.5 | 0.0007 |
| acetanilide24s8 ridge | 4.06 | 15.0 | 61.2 | 3.42 | 0.92 | 176.1 | 3.7 | 3.4 | 0.0009 |

Units:
- forces: kcal/mol/Å;
- torques: kcal/mol/rad;
- bond strain: max bond length ratio minus 1.

The audit's "ccssco raw: 204 kcal/mol/Å" reproduces here as 205.2.

### How each diagnostic predicts the two recorded outcomes

> **Re-measured 2026-12-09.** The grids were made branch-consistent and the
> exports moved to 7/6 decimals, and the tables in this section are the
> record from before that. The new values, old → new, are in
> `reports/changes/branch_consistent_emm.md` § "`cancellation_invariance.json`".
> The ratio's verdict holds, with a 37.0x gap and ρ 0.82. Two statements below
> do not:
>
> * The recorded bond strain no longer separates the blow-ups. Glycol's raw
>   0.1544 was 4-decimal rounding, and at 7/6 decimals it is 3.3e-5.
> * The recorded node force now separates them, by 1.06x.

The outcomes are:
- **blow-up:** 3 positive exports, 13 negative;
- **0.5 ps excess:** a start-geometry transient, 9 legs, Spearman ρ.

The blow-up "gap" is min(positives) / max(negatives). A value above 1 means
perfect separation.

| diagnostic | fit-time? | blow-up gap | separates? | ρ vs 0.5 ps excess |
|---|---|---|---|---|
| **cancellation ratio (canonical)** | yes | **30.4x** | **yes** | **0.92** |
| max\|Z\| | yes | 6.6x | yes | 0.82 |
| max single-torsion torque | yes | 4.0x | yes | 0.60 |
| torque / reference gradient | yes | 10.8x | yes | 0.62 |
| summed-correction gradient / reference gradient | yes | 0.80 | **no** | 0.40 |
| max Cartesian force, any node | yes | 0.22 | **no** | 0.65 |
| Cartesian force at the MD start node | yes | 0.19 | **no** | 0.68 |
| recorded total force at the MD start node | no (OpenMM, built topology) | 0.24 | **no** | 0.68 |
| recorded bond strain under minimisation | no (tleap + minimiser) | 31.4x | yes | 0.53 |

Across all 17 legs, Spearman(ratio, max Cartesian force) = 0.71.

### Verdict: no

No fit-time direct diagnostic predicts the recorded failures better than the
ratio, on either outcome. **Nothing was added to `FitResult`.**

**The force magnitudes, where they fail:**
- **Any sampled geometry:** not merely worse; they invert. Acetanilide's raw
  exports put 501–514 kcal/mol/Å on an atom and integrate. Glycol's raw export
  puts 133 and explodes.
- **The MD start:** butanol raw exerts 17.4 kcal/mol/Å, the same as the exports
  that integrate, and blows up.

**The audit's "does not predict force magnitude" is true.** It is not a defect,
because force magnitude does not predict the failure the ratio is for.

**The brief's literal example cannot see the defect.** The summed correction's
gradient along the driven angles is 0.45–1.03 of the reference's own on
**every** leg, blow-ups included. Cancellation is exactly what keeps that
quantity, and the forces at the sampled geometries, right. What kills a run is
the individual instance torques once the instances move independently, off the
sample. The per-instance torque does see this (10.8x), but less sharply than
the ratio.

**The only diagnostic that matches the ratio is not available to a fit.**
Recorded bond strain under plain minimisation separates the blow-ups with a
31.4x gap. It needs a built topology and a minimiser. It is the post-export
check the MD harness already records.

**Caveat:** three positives. These are separations on the record, not
calibrated rates, and the ranking between 30.4x and 10.8x is a ranking of
margins.

### A note on SUMMARY §-1's "ranks exactly with the node force"

The claim holds on the three legs it cites:
- acetanilide24 raw: 16.87 kcal/mol/Å → +88.9 K;
- acetanilide 30° ridged: 15.15 → +32.5 K;
- acetanilide24s8 ridged: 3.415 → +1.7 K.

**It does not hold on the nine legs with a paired 0.5 ps record:** node-force
ρ = 0.68 against the ratio's 0.92. Counter-examples:
- acetanilide24s8 raw exerts 2.47 kcal/mol/Å at the start and runs +22.4 K;
- acetanilide24 ridged exerts 16.19 and runs +19.4 K, below the 30° ridged leg
  (15.15 → +32.5 K).

For SUMMARY's owner. Not edited here.

---

## 4. What the measurement says about "moves with `n_starts` and with the geometry set"

**Both are true, and both are now documented rather than "fixed".**

**`n_starts`.** Acetanilide 24° ridged reads 9.42 at 4 starts and 4.06 at 8.
These are two different force fields: max|Z| is 41.1 vs 15.0. A diagnostic of
a force field *should* move when the force field moves. The fact that a
4-start and an 8-start fit can land 2.3x apart in amplitude is the warn-tier
message: above 10, the amplitudes are fixed by cancellation, not by the data.

**Geometry set.** The numerator is now a property of the potential. The
denominator is the correction's peak-to-peak range over the **sampled**
geometries, so the ratio describes the force field *on that sample*. This is
deliberate: the question it answers is how much cancellation reproduces *this*
surface. It is stated in the `FitResult.cancellation_ratio` doc.

**What it cannot see.** Auditor G found a ratio of 8.71 ("healthy") on a
guaiacol force field that puckers the benzene ring. The cause was a single
large, *uncancelled*, wrong-phase `ca-ca-ca-ca` term. A cancellation measure
cannot see that by construction. Finding 11 fix A closed it: the record is no
longer written. The ratio did not.

---

## 5. Code changes

| file | change |
|---|---|
| `parametrizani2/fitting.py` | **Committed in `9607891`:** `canonical_torsion_series` (public), `_canonical_type_key`, and `_canonical_amplitudes`, plus a canonical numerator in `_cancellation_diagnostics`, which also returns `sum_abs_pk_as_written`, `n_terms_as_written` and `n_canonical_terms`. **This commit:** docstring states the measured separation, and the warn-tier message is rewritten (below). |
| `parametrizani2/types.py` | Docs only: `FitResult.sum_abs_pk`, `max_abs_pk`, `cancellation_ratio`; `FitSettings.cancellation_warn`, `cancellation_severe`. No field added, no default changed. |
| `benchmarks/validation/cancellation_table.py` | **Committed in `9607891`:** `tleap_dihedral_series` and `TLEAP_RULE`; `pk_from_frcmod` reads files tleap's way and also returns `n_ignored_by_tleap`, `sum_abs_pk_as_written` and `n_canonical_terms`. |
| `benchmarks/validation/cancellation_invariance.py` | **New.** This measurement. |
| `tests/test_cancellation_invariance.py` | **New** (`9607891`), 40 tests. |
| `tests/test_cancellation_what_it_predicts.py` | **New**, 11 tests: 2 live (the gradient, including on random geometry), 9 record checks on `cancellation_invariance.json` that pin structure, not cells. |
| `reports/data/cancellation_invariance.json` | **New** data file. |

### Warn-tier message, old → new

**Old:**

> "… above cancellation_warn=10. The energies may be accurate while the
> gradients are not; check forces before using this force field for dynamics"

**New:**

> "… above cancellation_warn=10. Amplitudes this large are fixed by
> cancellation, not by the data: they move with n_starts and with the geometry
> set, so do not trust the series off the sampled geometries. This is not a
> predicted MD failure (every recorded export between 10 and 100 integrated
> and was thermally faithful), but nothing between 18.4 and 559 has been run;
> ridge_auto brings a fit under this threshold"

**Reason:** the measurement shows that checking forces does not discriminate,
and that the warn band holds no recorded failure. Tests assert only the
substrings `cancellation` and `NOT INTEGRABLE`, and both remain. The severe
message is unchanged.

### Defaults: none changed

- `cancellation_severe = 100`: classifies 16 of 16 correctly, with a 5.4x
  margin above the highest integrable export (18.39) and 5.6x below the
  mildest blow-up (558.68).
- `cancellation_warn = 10`:
  - there is no recorded failure on either side of it;
  - it is the target `ridge_auto` escalates to, so moving it would change every
    shipped `shared` fit;
  - the data give no reason to move it either way.

---

## 6. Proposed replacement for the DESIGN 3.8a danger box

*Replaces the box beginning `!!! danger "The audit refuted what this ratio
*means*, and 3.8a has not answered it"`. DESIGN.md is not edited here.*

```markdown
!!! note "What the ratio is, and what it predicts (audit item 4, re-measured 2026-12-09)"
    **It is a property of the potential.** The numerator is `sum |Z_n|` over
    one phasor per torsion type and `|n|`, `Z_n = sum (PK/IDIVF) e^{i PHASE}`
    (`fitting.canonical_torsion_series`). The audit's split (each line into
    two that sum to it) leaves the additive potential unchanged to 2.5e-11
    and now leaves the ratio unchanged to 1e-9 at s = 1, 5, 50 and 500. As
    written, the sum would have read 4.43 → 13.3 → 48.8 → 448 → 4,438 on the
    current 1-butanol ridge export; the audit's 4.83 → 4,835 predates A-P1.
    Every fit writes one term per (type, `|n|`), so **no shipped or published
    ratio moved, and none was ever gameable**.

    **Through tleap the split is not the same force field.** tleap keeps the
    *first* DIHE record per (type, `|PN|`) and silently drops later ones, and
    distinct `|PN|` accumulate. The split written to an frcmod therefore
    multiplies every amplitude by (1+s): the prmtop moves by 3.56 / 178 /
    1,779 kcal/mol at s = 1 / 50 / 500. The rewrite that *does* preserve a
    tleap force field is appending dead duplicate records. It leaves the
    prmtop bit-identical, and the file witness (`pk_from_frcmod`, which reads
    files tleap's way) stays at 4.43 where an as-written sum reads 3,244.

    **What it predicts.** Measured on 16 exports with an MD record
    (`reports/changes/cancellation_invariance.md`):

    * **Blow-up: yes.** The three exports that blew up sit at 559, 991 and
      1068; the thirteen that integrated sit at or below 18.4.
      `cancellation_severe = 100` separates them with no error and a 30x
      gap. Three positives make that a separation, not a rate.
    * **Thermal fidelity: not tested, because there is nothing to predict.**
      At the corrected 5 ps equilibration no recorded export is unfaithful.
      - The warn band (10-100) holds four exports at 11.7-18.4. All four are
        unregularised, never shipped (`ridge_auto` takes each under 10), and
        faithful at 5 ps.
      - The audit's false negative (acetanilide 30 deg ridged, 9.63) was the
        retracted 0.5 ps verdict; at 5 ps it is 1.012 of target.
      - The audit's three false positives are four under one consistent
        criterion.
    * **Force magnitude: no. Force magnitude does not predict failure either.**
      - ccssco raw does put 205 kcal/mol/A on an atom at a ratio of 18.2.
        Acetanilide's raw exports put about 500 and integrate; glycol's puts
        133 and explodes.
      - No fit-time force diagnostic separates the blow-ups as widely as the
        ratio does. The best, the largest single-torsion torque over the
        reference surface's own torsional gradient, reaches 10.8x against
        30.4x.
      - Cartesian forces, at any sampled geometry or at the MD start, do not
        separate them at all.
      - The summed correction's gradient along the driven angles is 0.45-1.03
        of the reference's own on every leg, blow-ups included: that is
        exactly what cancellation keeps right.
      - None of these was added to `FitResult`.

    **What it still depends on.**
    - The denominator is a range over the *sampled* geometries, so the ratio
      describes the force field on that sample.
    - It moves with `n_starts` when the fit does. At 24 deg, ridged, 4 starts
      give 9.42 and 8 starts give 4.06; max|Z| is 41.1 vs 15.0, so these are
      two different force fields.
    - It cannot see a single large *uncancelled* wrong-phase term. Auditor G
      found 8.71 on a guaiacol force field that puckers its ring; finding 11's
      fix A closed that, not this ratio.

    **How to read it.**
    - **Above `cancellation_severe`:** do not run dynamics. This is measured.
    - **Above `cancellation_warn`:** the amplitudes are fixed by cancellation,
      not by the data. This is true by construction, and it is not an MD
      prediction.
    - **Below both:** this says nothing about thermal fidelity.

    Audit item 4 is **answered**: the definition is fixed, and what the
    ratio predicts is measured and stated above.
```

**Smaller DESIGN 3.8a fixes for its owner:**
- The provenance paragraph names `fitting._cancellation_probe` (`DESIGN.md`
  around line 510). That function does not exist; it is
  `fitting._cancellation_diagnostics`.
- The threshold bullet's "better-targeted diagnostic because it speaks to the
  exported `PK` values" still stands. "Catching the mildest `shared` case
  (18.2)" is true of the number, but no MD failure stands behind that case.

## 7. Proposed replacement for docs/methods.md "Regularisation and amplitude health"

*Replaces the `cancellation_warn` and `cancellation_severe` rows and the
paragraph after the table. `docs/` is not edited here.*

```markdown
| `cancellation_warn` | `10.0` | warn when `cancellation_ratio` exceeds this. The ratio is the canonical `sum |Z_n|` (one phasor `sum PK/IDIVF e^{i PHASE}` per torsion type and `|n|`, so rewriting the same potential cannot move it) divided by the range of the correction over the sampled geometries. Also the level `ridge_auto` brings a `shared` fit under. It means "these amplitudes are fixed by cancellation, not by the data": they move with `n_starts` and the geometry set. **It is not an MD prediction**: every recorded export between 10 and 100 (four unregularised fits, 11.7-18.4) integrated and was thermally faithful. `nominal` fits sit at 0.54-0.75 |
| `cancellation_severe` | `100.0` | above this the warning says to assume the force field is **not integrable** and not to run dynamics with it. Measured on every export with an MD record: all three that blew up are above it (559, 991, 1068) and all thirteen that integrated are below it (at most 18.4) |
```

```markdown
**`ridge_auto` is not free**, and `docs/limitations.md` has the measured cost
per molecule. Read `cancellation_ratio` and `ridge_used` from `run.json`
before running dynamics: above `cancellation_severe`, don't. Below it the
ratio does not certify thermal fidelity or bound the forces, and no fit-time
force diagnostic tested does better (`reports/changes/cancellation_invariance.md`).
A short stability run is the check that does.
```

---

## 8. For other owners (found here, not fixed here)

1. **`parametrizani2/topology.py` (`read_frcmod`) disagrees with tleap.**
   - It sums a repeated `n` within a chain, where tleap keeps the first record.
   - It **replaces** a finished type that reappears, where tleap keeps the old
     record and extends it with any new `|n|`.
   - The `parameter_set_lines` warning "AMBER will sum them" is false: tleap
     silently drops them.
   - All three are latent, since no shipped file triggers them. Tests pin
     `n_ignored_by_tleap == 0` and canonical == as-written on every shipped
     frcmod, so a file that would trigger them fails a test.
2. **`reports/data/md_populations_butane_stability.json` is stale.**
   - It records the pre-A-P1 butane export.
   - `reports/changes/ap1_sidecar.md` says the stability verdicts did not
     change "on inspection of amplitudes". But butane's amplitudes fell 60x
     (max|Z| 1104 → 17.5), and the current export (8.33) has never been run.
3. **`reports/data/cancellation_table.json` is stale against the item9b JSONs
   that A-P1 updated.**
   - Re-running `cancellation_table.py` moves two "published" cells:
     - butanol `correction_range` read from `item9b_md_butanol.json`:
       6.8319 → 6.9177;
     - ccssco: 15.99177 → 15.99163.
   - Both `published_agrees` flags flip False → True, and the new witness keys
     are added.
   - No measured cell moves. It was not regenerated here, because the MM
     regeneration will rewrite it.
4. **`reports/item9c_acetanilide_24deg.md` around line 1624** also names
   `_cancellation_probe`.
5. **SUMMARY §-1 "ranks exactly with the node force"** holds on 3 legs, not on
   9 (section 3).
6. **SUMMARY §0, "the physically meaningful diagnostic … is the cancellation
   ratio":** replace with the severe-tier statement (section 6).

## 9. What got worse, or did not survive

- **The warn tier lost its MD story.** It was presented as a step toward
  "gradients wrong". On the record it predicts no MD outcome; it now claims
  only what is true by construction.
- **SUMMARY §-1's node-force ranking** does not generalise beyond its three
  legs.
- **No direct force diagnostic** earned a place in `FitResult`.
- **Butane's current shared export is untested in MD.** This was not found by
  this item, but it is confirmed here.

## 10. Reproduce

Env: `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`; CPU
only; no seeds consumed (everything here is deterministic). A re-run into a
scratch path is identical in all 654 fields.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# the measurement (~1 min; part "invariance" needs tleap + OpenMM)
PYTHONPATH=$PWD $PY benchmarks/validation/cancellation_invariance.py \
    --part all --out reports/data/cancellation_invariance.json

# the tests for this item
$PY -m pytest -q -p no:randomly tests/test_cancellation_invariance.py \
    tests/test_cancellation_what_it_predicts.py tests/test_cancellation_table.py

# the d=1 v1 regression: worst |delta| 5.556e-07 (< 1e-6), identical to
# reports/data/v1_regression.json in all 180 fields
$PY benchmarks/validation/v1_regression.py --json /tmp/v1.json

# full suite
$PY -m pytest -q -p no:randomly
```
