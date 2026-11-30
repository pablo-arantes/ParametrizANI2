# Auditor C — is the ANI-2x ground truth good enough to carry the reported RMSEs?

**Assignment.** C1 hysteresis measured from fresh independent starts; C2
periodicity, exact symmetries, smoothness and bookkeeping of every committed
grid; C3 how much of each reported RMSE could be ground-truth noise. Plus the
coordinator's addendum: re-derive the uncommitted old-vs-new numbers from the
superseded grids.

**Environment.** `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`
(NumPy 2.4.6, RDKit 2025.09.5, torch 2.8.0, TorchANI 2.8.0), cwd =
`/Users/pabloarantes/Downloads/ParametrizANI2`, `OMP_NUM_THREADS=2
MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2`, at most 2 worker processes, CPU only.
Nothing from `benchmarks/**` or `tests/**` was imported or executed; I read
those files to learn the protocol and re-implemented every measurement in
`audit/C_*.py`. The only project code used is `parametrizani2.conformers` and
`parametrizani2.reference`, through their public API, and only in C1.

**Seeds, all fixed and recorded.** node sample `20261130`; fresh-start ETKDG
base seed `20261130` (the grids used `1000`; the project's own hysteresis run
used `7000` — so my starts are independent of both). With `n_starts = 8` the
same base seed is reused, so the 8-start set is a strict superset of the
3-start set and the comparison is exact.

| what | script | data |
|---|---|---|
| C2 a/b/d/e: symmetry, torus, geometry, convergence | `audit/C_c2_surface.py` | `audit/data/C_c2_surface.json` |
| coordinator addendum: old-vs-new bias, frozen rotamer | `audit/C_c2b_oldgrids.py` | `audit/data/C_c2b_oldgrids.json` |
| C2 extension: phenyl flip, odd-harmonic test, `delta` surfaces | `audit/C_c2c_symmetry_extra.py` | `audit/data/C_c2c_symmetry_extra.json` |
| C2 c: second-difference smoothness, mirror concentration | `audit/C_c2d_smoothness.py` | `audit/data/C_c2d_smoothness.json` |
| mechanism of the ccssco `E_MM` mirror violation | `audit/C_c2e_emm_branch.py` | `audit/data/C_c2e_emm_branch.json` |
| phenyl flip net of its own slack | `audit/C_c2f_ringflip_rigorous.py` | `audit/data/C_c2f_ringflip.json` |
| per-node lower bounds on the reference error | `audit/C_c2g_error_bounds.py` | `audit/data/C_c2g_error_bounds.json` |
| C1 hysteresis | `audit/C_c1_hysteresis.py`, `C_c1_run_all.sh`, `C_c1_run_s8.sh`, `C_c1_table.py` | `audit/data/C_c1_*.json`, `C_c1_run*.log` |
| C3 assembly | `audit/C_c3_verdict.py` | `audit/data/C_c3_verdict.json` |

Reproduction, in order:

```bash
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
$PY audit/C_c2_surface.py && $PY audit/C_c2b_oldgrids.py
$PY audit/C_c2c_symmetry_extra.py && $PY audit/C_c2d_smoothness.py
$PY audit/C_c2e_emm_branch.py && $PY audit/C_c2f_ringflip_rigorous.py
$PY audit/C_c2g_error_bounds.py
zsh audit/C_c1_run_all.sh && zsh audit/C_c1_run_s8.sh
$PY audit/C_c1_table.py && $PY audit/C_c3_verdict.py
```

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "Residual reference error, measured on a seeded 10% of each grid against three *independent* fresh starts: **< 1e-07 kcal/mol for butane (d=1) and 1-butanol (d=2)**" | < 1e-07 | the quantity that is < 1e-07 is `stored − min(fresh starts)`, max **+1.6e-07** (butane), **+3.5e-08** (butanol). The *spread between those same three fresh starts* is **1.5e-04 RMS / 6.2e-04 max** (butane) and **1.02 RMS / 2.07 max** (butanol), with 97% of butanol nodes above 0.05 and 81% above 0.5 kcal/mol | **CONFIRMED BUT MISLEADING** — it is a one-sided determinism check, not a residual error |
| "measured on a seeded 10% of **each** grid" | each grid | `reports/data/hysteresis_rebuilt_grids.json` contains **butane (4 nodes) and butanol (58) only**; ccssco, acetanilide and glycol were never hysteresis-tested | **NOT REPRODUCED** (the word "each") |
| "mirror-symmetry violation of an achiral molecule **0.1248 kcal/mol RMS (max 4.055)**" (ccssco) | 0.1248 / 4.055 | **0.12483 / 4.0547** on `e_ref` | **CONFIRMED** |
| "so the d=3 floor is **~0.12 kcal/mol**" | ~0.12 | the fitted surface is `delta = E_ref − E_MM`; its mirror violation is **0.5439 RMS, max 4.776, 276 of 5832 entries above 0.05**, because `E_MM` violates it by **0.5432** | **NOT REPRODUCED** — the d=3 floor on the fitted quantity is **0.54**, 4.4x the quoted figure |
| "d=3 differences below that are not resolved" | below 0.12 | below **~0.27–0.38** (ccssco); glycol's d=3 grid is clean to 2e-04, so there is no single d=3 floor | **CONFIRMED BUT MISLEADING** |
| "`branch_gap` median 5e-09 but **max 7.08**" | 5e-09 / 7.08 | `meta_json` gives median 5.0059e-09, max 7.0818 over **5831 of 5832** nodes | **CONFIRMED** |
| "butanol mirror violation **0.0075** (was 0.797 — a 106x improvement)" | 0.0075 / 0.797 / 106x | **0.00753 / 0.79687 / 105.9x**; but **100% of the 0.0075 is one mirror pair** (0.00006 without it) | **CONFIRMED** |
| "butane bias 0.005" (single-template grid) | 0.005 | **0.00476** (my old-minus-new centred RMS); the project's own `stored_bias` centred RMS is 0.005109 | **CONFIRMED** |
| "butanol bias 0.472 / ccssco 2.144" | 0.472 / 2.144 | **0.4917 / 2.1562** (independent re-derivation from the committed `singlestart/` grids) | **CONFIRMED** |
| "butanol's C-C-C-O-H at **-59.94 deg** at every node; ccssco's S-C-O-H at **-175.83** at every node" | at every node | true of the generator's *input* geometry (code reading), **false of any committed artefact**: in the shipped old relaxed grids the rotamer is within 10 deg of the quoted value at **82%** (butanol) and **47%** (ccssco) of nodes, sd 42 / 145 deg | **CONFIRMED BUT MISLEADING** (not checkable from committed data) |
| "acetanilide (30 deg, 4 starts) **fails the mirror guard at 0.4805 RMS, limit 0.178, max 3.121, all of it from 2 of 144 nodes**" | 0.4805 / 3.121 / 2 nodes | mirror numbers **confirmed exactly** (0.48045 / 3.1209 / 2 pairs). But a *second* exact symmetry — the 180 deg phenyl flip — is violated by **1.049 RMS (max 5.477)** on `e_ref` and **1.059** on `delta`, net of its own slack **0.955 RMS**, at **19 nodes above 0.05 and 8 above 0.5**. Provable reference error from the two symmetries together: **0.7315 RMS, max 4.68, 6 nodes above 0.5** | **NOT REPRODUCED** ("all of it from 2 of 144 nodes") |
| "at 24 deg / 4 starts it gets **worse** (1.0049, 5 defective nodes)" | 1.0049 / 5 | mirror **1.00488 / 5 pairs confirmed**; but **84% of that RMS is one node** (0.4047 without it) and on the step-independent odd-harmonic measure the 24 deg and 30 deg grids are **indistinguishable** (0.5232 vs 0.5293 on `delta`) | **CONFIRMED BUT MISLEADING** — "worse" is one node out of 225 |
| "at 24 deg / 8 starts **0.4006** with 2 defective nodes" | 0.4006 / 2 | **0.40061 / 2 pairs confirmed**; 94% of it is one node (0.0956 without it); odd-harmonic content halves, 0.523 → 0.264 | **CONFIRMED** (and 8 starts helps more than the headline shows) |
| "`PK*|sin(PHASE)|` ... totals **2.45 kcal/mol** in acetanilide's exported model, 3x its floor" | 2.45 | **2.4543**, summed over the `n = 6` terms of the committed `acetanilide_fitted.frcmod`. The same export carries a further **6.509** of symmetry-forbidden sine content at `n = 1,2,3,4`, which *was* scored | **CONFIRMED** (and incomplete) |
| "glycol is the cleanest in the project at **0.0001 RMS**" | 0.0001 | mirror **0.000119**; and two further exact symmetries I added agree — molecular C2 (axis swap) **0.000085**, C2 x mirror **0.000105**; on `delta` 0.00023 | **CONFIRMED** |
| "ccssco usable nodes **5,832 / 5,832 (0 failures)**" | 5832/5832 | 5832 `ok`, no `reason` string, `ref_fmax_reached` max 0.00999978 (never above 0.01), `ref_steps` max 203 (cap 500), `ref_angle_error_deg` max 7.9e-08 | **CONFIRMED** |
| periodicity / torus completeness (`item5` §3: "pass on every grid") | pass | every grid: n^d distinct nodes, each once, rows in C order, max offset from a node **0.0 deg**, nothing at +180; seam first-difference RMS is **0.28–1.07x** the bulk, so the surfaces wrap | **CONFIRMED** |
| the rotamer-coverage guard added after the single-template bug | non-driven torsions vary | every instance column spans 337–360 deg with 15–36 occupied 10-deg bins; the non-driven rotamers vary (butanol 8 bins, modal 39%; ccssco 21 bins, modal 15%); `angles_instances_ref` reproduces from the stored geometries to **≤ 3.0e-05 deg** for every column of every grid, and `instance_quartets` equals `meta["instances"]` everywhere | **CONFIRMED** |
| reference floors quoted next to fit floors of **0.0092 / 0.2158 / 1.5006 / 0.7806 / 0.6545** | see §3 | ground-truth noise on the fitted surface: **1.4e-04 / 0.0055 / 0.38 / >=0.73 / 1.6e-04** → **2% / 3% / 26% / 94% / 0.02%** of the quoted floor | **NOT REPRODUCED** for ccssco and acetanilide |
| `reports/data/hysteresis_ccssco_8starts.json`, `ground_truth_old_vs_new.json`, `ground_truth_emm_check.json` (cited as "Raw results") | cited | **absent from every branch** (`git log --all --diff-filter=A` empty); re-derived independently here | **NOT CHECKABLE HERE** (as published); re-derived |
| 4-vs-8-start residual at d=3 "was NOT run" | not run | run here, see §4 | — |

---

## 2. Findings

### 2.1 The headline "< 1e-07 residual reference error" measures determinism, not accuracy — **should fix**

`benchmarks/ground_truth/hysteresis.py` defines four quantities per node. The
one that comes out at 1e-07 is `stored_bias = stored E_ref − min over the fresh
starts`. The quantity a reader of "residual reference error" would expect — the
disagreement *between* independent runs — is `spread = max − min over the
starts`, and it is four to seven orders of magnitude larger:

| grid | my `spread` (3 fresh starts) | my `stored_bias` | quoted |
|---|---|---|---|
| butane, 36/36 nodes | median 6.5e-08, RMS **1.47e-04**, max **6.2e-04** | max **+1.6e-07**, min −3.1e-06 | < 1e-07 |
| 1-butanol, 58/576 nodes | median **0.864**, RMS **1.023**, max **2.069**; 97% of nodes > 0.05, 81% > 0.5 | max **+3.5e-08**, min −1.77 | < 1e-07 (8.1e-08) |

The project's own committed numbers say the same thing
(`reports/data/hysteresis_rebuilt_grids.json`: butanol `spread` mean 0.948,
p95 1.796, `frac_above_0.5` 0.879, alongside `stored_bias` centred RMS
1.79e-08). So the published sentence selects the smallest of four measured
quantities and labels it "residual reference error".

What the 1e-07 does establish is worth stating positively: **when two
independent runs land on the same branch, they agree to ~1e-07 kcal/mol**, and
the committed grid is never *above* the best branch three fresh starts can
find. That is a real and useful fact. It is not a bound on the distance to the
true relaxed surface, because it cannot detect a branch that no start reaches —
and §2.5 exhibits exactly that case.

Two further structural problems with the check as published:

1. **It used fewer starts than the grids did** (3 vs 4), at a different seed.
   `stored_bias` can only be positive if three starts beat four, so the test is
   near-certain to return ~0 whatever the grid's true error. My own 3-start runs
   reproduce that: `stored_bias` is at or below zero at 100% of butane and
   butanol nodes. §2.9 runs it the other way round, with 8 starts.
2. **"a seeded 10% of each grid" is not what was done.** `hysteresis_rebuilt_grids.json`
   has exactly two grids, butane and butanol, and butane's 10% is **4 nodes**.
   ccssco, acetanilide, acetanilide24, acetanilide24s8 and glycol were never
   hysteresis-tested at all.

*Repro:* `$PY audit/C_c1_hysteresis.py --molecule butanol --fraction 0.10 --workers 2`
*Affects:* `SUMMARY.md` §4 block quote; `CHANGES_PRE_AUDIT.md` §2 rows
"reference noise floor, butane / butanol".

### 2.2 The d=3 noise floor is quoted on the wrong surface: 0.54, not 0.12 — **blocks publication**

The floors (`0.0092 / 0.2158 / 1.5006 / 0.7806 / 0.6545`) are mean-centred
RMSEs of `delta − correction`, where `delta = E_ref − E_MM`
(`benchmarks/validation/gtfit.full_grid_fit` → `rmse_against_reference(E_MM +
corr)`). The noise floor is quoted on `E_ref` alone. On ccssco those are not
the same number:

| ccssco surface | mirror-symmetry violation (RMS / max / entries > 0.05) |
|---|---|
| `E_ref` | **0.1248** / 4.055 / 90 |
| `E_MM` (index-level, the grid's own) | **0.5432** / 4.794 / 236 |
| `E_MM` (type-level sidecar, which the quoted floors use) | **0.5432** / 4.794 / 236 |
| **`delta` — the quantity actually fitted** | **0.5439** / 4.776 / **276** |

`E_MM` is a *separate* restrained GAFF2 minimization, started from the same
multi-start geometry (`driver.PointComputer.compute` passes `positions`, not
`geom_ref`, to `mm.minimize`) and the start was chosen for lowest `E_ref`, not
lowest `E_MM`. So it makes its own branch choice, and on ccssco it makes it
inconsistently. Mechanism, measured (`C_c2e_emm_branch.py`): ccssco's one
non-driven rotamer is the hydroxyl S-C-O-H `(3,4,5,13)`; measured on `geom_mm`
it fails `phi_rot(−phi) = −phi_rot(phi)` by more than 10 deg at **256 of 5832
nodes**, and

* where the rotamer *is* mirror-consistent, `E_MM`'s mirror violation is **0.0023** RMS;
* where it is not, it is **2.593** RMS.

`(3,4,5,13)` is **not** in `instance_quartets`, so no basis function depends on
it and the residual is irreducible. Provable lower bound on the `E_MM` error
(`C_c2g_error_bounds.py`, from the one-sidedness of a minimum): **0.3841 RMS,
max 4.795, 78 nodes above 0.5, 67 nodes above 2.0 kcal/mol**.

Unlike the `E_ref` violation (36% of whose variance is one mirror pair), this
one is **not** concentrated: 276 entries above 0.05, 113 entries needed for 90%
of the variance, and removing the worst three pairs moves it from 0.5439 to
0.5223. It cannot be pruned.

*Repro:* `$PY audit/C_c2c_symmetry_extra.py; $PY audit/C_c2e_emm_branch.py`
*Affects:* `SUMMARY.md` §4 ("the d=3 floor is ~0.12 kcal/mol"), §7 limitation 2,
and every d=3 difference in §3 below.

### 2.3 Acetanilide's floor bounds nothing: provable reference error >= 0.73 vs a 0.7806 floor — **blocks publication**

Acetanilide is `CC(=O)Nc1ccccc1` and the second driven torsion is
`C(=O)-N-C(ar)-C(ar)` = `(1,3,4,5)`. A 180 deg rotation of the
**monosubstituted** ring about the N-C(ar) bond is a graph automorphism: it
swaps the ortho carbons 5 and 9 (both appear in `instance_quartets`, and
`dihedral(1,3,4,9) − dihedral(1,3,4,5) = 180 deg` in the stored geometries, rms
deviation 2.55 deg). An ANI energy is invariant under relabelling identical
atoms, so

  **`E(phi_1, phi_2 + 180) = E(phi_1, phi_2)` exactly**,

a second exact symmetry, entirely independent of the mirror. At the 30 deg step
180 deg is six nodes, so the test is a pure array operation. Result:

| acetanilide 30 deg | mirror | **phenyl flip** | flip, net of slack |
|---|---|---|---|
| `E_ref` | 0.4805 RMS, max 3.121, **4 entries > 0.05** | **1.0492** RMS, max **5.477**, **62 entries > 0.05** | **0.9554** RMS, max 5.304, 19 nodes > 0.05, 8 > 0.5 |
| `delta` (type-level) | 0.4804 | **1.0585** | **0.9571**, 31 nodes > 0.05 |
| `E_MM` (control) | 0.0006 | 0.1308 | **0.0554**, max 0.241, **0 nodes > 0.5** |

The flip test is exact only up to the ring's own relaxed asymmetry, so
`C_c2f_ringflip_rigorous.py` subtracts a per-node slack
`|eps_i| x |dE/dphi_2|` and carries `E_MM` as a control (its ring is symmetric
by construction and its mirror violation is 6e-04, so its excess is the
method's own residual). The control's excess maxes out at 0.24; `E_ref`'s
reaches 5.30.

**Why the mirror test cannot see this.** The four worst flip-discordant nodes
are `(±120, ±120)` and `(±120, ∓60)`, and they come in *mirror pairs with
identical error*: `E(120,120) = E(−120,−120) = −276179.2884` and
`E(120,−60) = E(−120,60) = −276184.7654`. The mirror diff is zero; the flip
diff is **5.477 kcal/mol**. A branch failure that is itself mirror-symmetric —
which is the systematic case, since the mirror target is exactly as hard to
reach — is invisible to the project's only ground-truth guard.

**Nor can hysteresis see it.** My three fresh independent starts at `(120,120)`
all return `−276179.2884`, bit-identical to the committed value
(`stored_bias` 4.5e-08). Seven independent embeddings (the grid's 4 plus my 3)
land on the wrong branch at that node, while the `(120,−60)` node *proves* a
5.477 kcal/mol lower structure exists at the same energy.

**Provable lower bound on the acetanilide 30 deg reference error**
(`C_c2g_error_bounds.py`; for each symmetry pair the higher member is wrong by
at least the difference, slack subtracted):

| witness | error RMS over all 144 nodes | max | nodes > 0.5 |
|---|---|---|---|
| mirror only | 0.3397 | 3.121 | 2 |
| phenyl flip only | 0.6479 | 4.680 | 4 |
| **both together** | **0.7315** (centred 0.7139) | **4.680** | **6** |

against a quoted floor of **0.7806**. The worst nodes and their provable
minimum error: `(120,120)` and `(−120,−120)` **≥ 4.68**, `(90,0)` **≥ 3.38**,
`(−90,−180)` ≥ 3.12, `(−90,−90)` ≥ 2.62, `(90,−90)` ≥ 2.22.

This is the pre-audit failure mode recurring in a shipped grid: in
`CHANGES_PRE_AUDIT.md`'s own words about the superseded grids, *"the reference
carried more target-dependent error than the quantity it was measuring, so
those floors bounded nothing"*. At 94% of the floor, acetanilide's floor is in
the same position.

It also falsifies a published conclusion. `reports/changes/item9c_acetanilide_24deg.md`
tests whether the 30 deg floor is reference-limited by **dropping the 2
mirror-defective nodes** (0.7806 → 0.8235, "+0.04", concluded basis-limited).
That test is insensitive by construction to an error the mirror cannot see, and
cannot remove a 0.65 RMS contribution spread over 19 nodes.

*Repro:* `$PY audit/C_c2c_symmetry_extra.py; $PY audit/C_c2f_ringflip_rigorous.py; $PY audit/C_c2g_error_bounds.py`
*Affects:* `SUMMARY.md` §4 table (acetanilide floor 0.7806, improvement 1.130),
§7a ("all of it from 2 of 144 nodes"), `item9c` §"the 30 deg floor is
basis-limited".

### 2.4 The mirror RMS is one or two nodes, so every comparison built on it is a comparison of single nodes — **should fix**

`C_c2d_smoothness.py` decomposes each mirror RMS by node:

| grid | mirror RMS | without the worst pair | share of variance from that one pair | entries > 0.05 |
|---|---|---|---|---|
| butanol | 0.00753 | **0.00006** | **100%** | 2 |
| ccssco (`E_ref`) | 0.12483 | 0.09972 | 36% | 90 |
| ccssco (`delta`) | 0.54384 | 0.53660 | 1% | 276 |
| acetanilide 30 deg | 0.48045 | 0.30913 | 59% | 4 |
| acetanilide 24 deg, 4 starts | 1.00487 | **0.40467** | **84%** | 10 |
| acetanilide 24 deg, 8 starts | 0.40061 | **0.09557** | **94%** | 4 |
| glycol | 0.00012 | 0.00011 | 22% | 0 |

So "butanol satisfies mirror symmetry to 0.0075" is one node out of 576, and
the three acetanilide headline numbers (0.4805 / 1.0049 / 0.4006) are each
dominated by a single node out of 144/225. Differences between them are
differences of one node, not of grid quality. The step-independent
odd-harmonic form of the flip test, which is a whole-surface measure, says:

| acetanilide grid | mirror RMS | odd-harmonic RMS on `delta` | net of the `E_MM` control |
|---|---|---|---|
| 30 deg, 4 starts | 0.4805 | 0.5293 | **0.503** |
| 24 deg, 4 starts | **1.0049** | 0.5232 | **0.499** |
| 24 deg, 8 starts | 0.4006 | 0.2637 | **0.210** |

**The 24 deg and 30 deg grids are indistinguishable** (0.499 vs 0.503), and
what actually helps is 8 starts (a factor 2.4). The published reading — "at 24
deg it gets worse" — is an artefact of one node. (`item9c` itself notes that
the 24 deg grid's floor drops 0.31 when its defective nodes are dropped while
the 30 deg grid's rises 0.04; the odd-harmonic measure explains why that is
not evidence about the step.)

*Repro:* `$PY audit/C_c2d_smoothness.py; $PY audit/C_c2c_symmetry_extra.py`
*Affects:* `SUMMARY.md` §7a; `item9c` tables.

### 2.5 Smoothness has no diagnostic power at these steps; the symmetry tests are the only working instrument — **minor**

C2(c) as specified. First differences are a bad spike detector on a 20–30 deg
torsion grid: applying the project's 10%-of-range threshold
(`surface_checks.SPIKE_FRACTION`) to the maximum first difference flags **1949
of 5832** ccssco nodes and 287 of 576 butanol nodes, because real barriers are
that steep. (The project applies that threshold to a different statistic,
`E_i − median(neighbours)`, which is a better isolated-node detector; its
committed result is discussed below.) I used the periodic **second**
difference along each axis, scored against its own robust scale
(1.4826 x MAD), cut at z > 10:

| grid | nodes flagged on `E_ref` | nodes flagged on `delta` | mirror-violating nodes also flagged |
|---|---|---|---|
| butane / butanol / ccssco / glycol | 0 / 0 / **0** / 0 | 0 / 0 / 0 / 0 | 0 |
| acetanilide 30 / 24 / 24s8 | 5 / 19 / 16 | 0 / 1 / 0 | 1 / 4 / 2 |

ccssco has 90 mirror-violating entries (up to 4.05 kcal/mol) and **not one** is
visible as a curvature outlier; the two sets barely intersect on acetanilide
either. So node-to-node smoothness cannot be used as a ground-truth guard at
d=3, and the exact symmetries are the only instrument that works. The wrap
seam, separately, is clean on every grid: seam first-difference RMS is
0.28–1.07x the bulk value and the seam maximum is below the bulk maximum
everywhere, so the surfaces do wrap.

### 2.6 Everything in the convergence bookkeeping checks out — no finding

C2(e), all seven grids: `ok` true at every node, `reason` empty at every node,
`ref_fmax_reached` never above the 0.01 eV/A target (maximum 0.00999978, on ccssco),
`ref_steps` never at the 500 cap (maximum 203), `ref_angle_error_deg` at most
**7.9e-08 deg**. Torus complete, each node once, rows in C order, maximum
offset from a node **0.0 deg**, nothing stored at +180. C2(d): recomputing
every instance angle from the stored `geom_ref` reproduces
`angles_instances_ref` to **≤ 3.0e-05 deg** for every column of every grid (the
float32 geometries are the limiting precision), `instance_quartets` equals
`meta["instances"]` everywhere, every instance column spans 337–360 deg over
15–36 occupied 10-deg bins, and the non-driven rotamers vary across the grid.
**The single-template defect is definitively gone from the shipped grids.**

One unreported item, on the MM side: ccssco's `e_mm_restraint` reaches **4.24
kcal/mol** and exceeds the generator's own `penalty_warn_kcal = 0.5` at **459
of 5832 nodes** (glycol: 6 nodes, maximum 0.55; all others 0). That is a third
noise source on `delta` at d=3, separate from §2.2. **minor** —
*repro:* `$PY audit/C_c2_surface.py`, field `convergence.n_mm_restraint_above_0.5`.

### 2.7 `branch_gap` is not recoverable from the shipped artefacts — **should fix**

`SUMMARY.md` §7a says "nothing in the pipeline acts on `branch_gap`, which
flags them". It is worse than that: `gen_branch_gap` is computed per node
(`conformers.MultiStartGenerator.generate` → `driver.PointComputer.compute`)
but `generate.export_grid` writes **no per-node column** for it. The three
project grids ship only a 5-number summary in `meta["generation_stats"]`, and
the four unseen grids have **no `generation_stats` key at all** — nor is
per-node `branch_gap` anywhere in `reports/data/unseen_grid*.json`. So a
consumer of the committed grids cannot act on the diagnostic even if the
pipeline were changed to, and the claim "all of it from 2 of 144 nodes —
and nothing acts on `branch_gap`, which flags them" is not checkable from the
repository. (`item9c` separately shows `branch_gap` is 0 at the *defective*
member of a discordant pair, so it would not flag them anyway.)

Also: ccssco's `branch_gap` summary covers **5831** of 5832 nodes (`"n": 5831`),
and `generation_stats.n_ok` is 3352 — the count from the resumed half of the
run, not the grid. **minor.**

### 2.8 Coordinator addendum: the uncommitted old-vs-new numbers, re-derived

Confirmed absent on every branch (`git log --all --diff-filter=A -- reports/data/<f>.json`
empty): `hysteresis_ccssco_8starts.json`, `ground_truth_old_vs_new.json`,
`ground_truth_emm_check.json`. A referee cannot check the originals of §0 of
`CHANGES_PRE_AUDIT.md` — "the one finding that explains most of the others". It
is however independently reproducible from `benchmarks/ground_truth/singlestart/`,
and it reproduces.

**(1) The single-template bias.** My statistic is the mean-centred RMS of
`old e_ref − new e_ref`, node-aligned, both `ok`:

| molecule | reported | mine | old nodes on or below the new value |
|---|---|---|---|
| butane | 0.005 | **0.00476** | 11% |
| 1-butanol | 0.472 | **0.4917** | 3.8% |
| ccssco | 2.144 | **2.1562** | 28.6% |

The reported figures are the `stored_bias` centred RMS of the 10% hysteresis
sample on the old grids (`hysteresis_ground_truth.json`: 0.005109 / 0.471955 /
2.144423), a different estimator of the same thing; the two routes agree to
4%. **CONFIRMED.**

**(2) Mirror violations, old and new** (my own implementation):

| molecule | old reported | old mine | new reported | new mine | improvement |
|---|---|---|---|---|---|
| butane | — | **0.0** (exactly) | — | 7.7e-07 | — |
| 1-butanol | 0.797 | **0.79687** | 0.0075 | **0.00753** | **105.9x** (reported 106x) |
| ccssco | 1.2745 | **1.27447** | 0.1248 | **0.12483** | 10.2x |

All **CONFIRMED**. Note that the old butane grid satisfies mirror symmetry
*exactly*, to the last bit: twisting one template to `+phi` and `−phi` produces
exact mirror images. So the mirror test had **zero power** on butane, old or
new, and cannot be cited as evidence for the d=1 grid either way.

**(3) The frozen rotamer.** "−59.94 deg at all 576" / "−175.83 at all 5,832"
describes the generator's *input* geometry (`RDKitGeometrySource.geometry_at`
twisting a cached template), which no committed file contains. In the shipped
**relaxed** old grids the rotamer does move — the constrained optimization
relaxes it within its basin:

| molecule | quoted "every node" | old grid, relaxed | rebuilt grid, relaxed |
|---|---|---|---|
| butanol `(2,3,4,14)` | −59.94 | circular mean −65.9, R = 0.90, **82% within 10 deg of −59.94**, modal 10-deg bin 72%, sd 42 deg | circular mean 0.8, R = 0.44, 48% within 10 deg, modal bin 39% |
| ccssco `(3,4,5,13)` | −175.83 | circular mean −179.2, R = 0.47, **47% within 10 deg of −175.83**, modal bin 27% | circular mean −0.05, R = 0.65, **0.03%** within 10 deg, modal bin 15% |

The *mechanism* is clearly confirmed — the old grids are strongly clustered on
the quoted branch and the rebuilt ones are not — but the literal sentence "at
every node" is false of every committed artefact and cannot be verified from
one. **should fix** (wording); *repro:* `$PY audit/C_c2b_oldgrids.py`.

**Added to the coordinator's provenance list.** `reports/data/ground_truth_surface_checks.json`
— the only committed surface-check data for the three project grids — was
produced from the **superseded single-start grids** (`"strategy":
"rdkit-sequential"`, ccssco `n_usable: 5828`) and its `mirror_symmetry` field
is `null` for all three, i.e. the mirror test did not exist in the version that
wrote it. So the headline reference-quality numbers for the shipped grids —
butanol **0.0075** and ccssco **0.1248 / max 4.055** — have **no committed raw
data** either, on top of the three missing files. They do reproduce (§2.8(2)),
but only by re-derivation. The four unseen grids are better served:
`reports/data/unseen_grid_checks.json` carries per-pair mirror data, and its
`defective_nodes` entries match mine to every digit (acetanilide
`(−90,−180)` excess 3.1208524954272434, `(−90,−90)` 2.6230318705784157) — and
record `"branch_gap": null` at each, confirming §2.7. **should fix**
(provenance); *repro:* `git log --all --diff-filter=A -- reports/data/ground_truth_surface_checks.json`
and read its `strategy` field.

One pleasing cross-validation falls out of this: the project's mirror analysis
says acetanilide `(−90,−90)` is 2.6230318705784157 kcal/mol too high, and my
C1 run — three fresh independent ETKDG embeddings, no symmetry argument
anywhere — finds a structure at that same target **2.6230319004389457** lower
than the committed value: the two agree to **3e-08 kcal/mol**, because one of
my embeddings landed on the mirror image of the branch the `(90,90)` node
found. Two unrelated instruments agreeing to eight significant figures is good
evidence that both are measuring the real thing.

### 2.9 The symmetry violation leaks into the shipped force fields as spurious sine content — **should fix**

A symmetric reference has no sine content, so for an achiral molecule every
fitted `PHASE` must come out at 0 or 180 deg. `PK*(1 + cos(n*phi − PHASE))`
with a free `PHASE` *can* represent sine content, so an asymmetric reference
does not only inflate the residual — it licenses phases away from {0, 180}.
`CHANGES_PRE_AUDIT.md` §0 names this exact mechanism for the superseded butanol
grid ("the frozen rotamer was *manufacturing spurious sine content*").

Reading the **committed exported** force fields in
`benchmarks/md_populations/exported/` as data (no fit was re-run here) and
measuring each fitted term's distance from the nearest symmetry-allowed phase:

| molecule | shipped export | my ground-truth asymmetry on `delta` | max phase deviation from {0,180} | terms > 5 deg |
|---|---|---|---|---|
| acetanilide 30 deg | `acetanilide_fitted_ridge` | 0.73 | 10.2 deg | 1 / 16 |
| acetanilide 24 deg, 4 starts | `acetanilide24_fitted_ridge` | 0.71 | **89.5 deg** | 8 / 17 |
| ccssco | `ccssco_fitted_ridge` | 0.38 | 8.8 deg | 3 / 20 |
| acetanilide 24 deg, 8 starts | `acetanilide24s8_fitted_ridge` | 0.28 | 21.5 deg | 4 / 19 |
| 1-butanol | `butanol_fitted_ridge` | 0.0055 | 3.5 deg | 0 / 26 |
| glycol | `glycol_fitted_ridge` | 0.0002 | **0.80 deg** | 0 / 11 |
| butane | `butane_fitted_nominal` | 0.0001 | **0.15 deg** | 0 / 5 |

Spearman rho between my independently measured ground-truth asymmetry and the
maximum phase deviation is **0.82** over the seven grids. The two grids I
measure as clean produce phases within 0.8 deg of a symmetry-allowed value on
every term; the grids I measure as dirty do not. It is a rank correlation over
seven points, so it is corroboration rather than proof — but it is the
consequence the mechanism predicts, and it means the ground-truth defect is
*inside the shipped parameters*, not only in the quoted RMSE.
`acetanilide24_fitted_ridge`'s `ca-ca-ns-hn` n=4 term sits at a phase 89.5 deg
from the allowed set: a pure sine term on an achiral molecule.

**And the published aliased-sine number reproduces, but it is the smaller
half.** `SUMMARY.md` §7a says acetanilide's exported model carries
`PK*|sin(PHASE)|` of **2.45 kcal/mol** at the aliased `n = 6`, "zero at every
node, so neither fitted nor scored". Summing `PK*|sin(PHASE)|` over the `n = 6`
terms of the committed `acetanilide_fitted.frcmod` gives **2.4543** —
reproduced exactly. The same file carries a further **6.509 kcal/mol** of sine
content at `n = 1,2,3,4`, which is *not* aliased: it was fitted and scored, and
it is symmetry-forbidden for an achiral molecule, so it is the reference
asymmetry showing up in the parameters. Split per shipped export
(`audit/data/C_c2h_sine_split.json`):

| shipped export | `n = 6` (aliased, unscored) | `n != 6` (fitted, symmetry-forbidden) |
|---|---|---|
| `acetanilide24_fitted_ridge` | 0.135 | **11.050** |
| `acetanilide_fitted_ridge` | 2.397 | **4.576** |
| `acetanilide24s8_fitted_ridge` | 0.565 | 1.390 |
| `ccssco_fitted_ridge` | 0.015 | 0.587 |
| `butanol_fitted_ridge` | 0.000 | 0.372 |
| `glycol_fitted_ridge` | 0.000 | **0.040** |
| `butane_fitted_nominal` | 0.000 | **0.0006** |

**Fairness caveat.** Sine content has at least two causes. The *un-ridged*
`shared` exports carry enormous amounts of it with no reference asymmetry at
all — `butane_fitted.frcmod` reaches **1174.8** on a grid I measure as clean to
1.4e-04 — which is the 1043x-cancellation degeneracy the project already
documents, not a ground-truth problem. The table above is therefore restricted
to the exports that actually ship, where the degeneracy is regularised away and
what is left tracks the reference asymmetry.

*Repro:* `$PY audit/C_c2h_phase_leak.py`
*Affects:* `SUMMARY.md` §4 (the floors), §2 ridge table, and the claim that the
exported models are physically interpretable.

---

## 3. C3 — the verdict sentence: how much of each reported RMSE could be ground-truth noise

All quantities below are on **`delta = E_ref − E_MM`**, because that is what the
quoted floors are RMSEs of. "My noise" is the largest of three estimators I
measured: half the mirror RMS (the exactly irreducible antisymmetric component),
the mirror RMS over sqrt(2) (the error RMS if one member of each discordant
pair is correct), and the provable per-node lower bound from the one-sidedness
of a minimum combined with the exact symmetries. All are **lower** bounds or
lower-bound-like: errors shared by both members of every symmetry pair are
invisible to all three.

| molecule | d | reported floor | reported GAFF2 | reports' quoted reference floor | **my ground-truth noise on `delta`** | share of the floor | floor net of noise, in quadrature |
|---|---|---|---|---|---|---|---|
| butane | 1 | 0.0092 | 0.0693 | < 1e-07 | **0.00014** | 2% | 0.0092 |
| 1-butanol | 2 | 0.2158 | 0.7615 | < 1e-07 (8.1e-08) | **0.0055** | 3% | 0.2157 |
| CH3CH2SSCH2OH | 3 | 1.5006 | 2.6769 | 0.1248 | **0.38** (irreducible ≥ 0.27) | **26%** | 1.4505 |
| acetanilide (30 deg) | 2 | 0.7806 | 1.9104 | 0.4805 | **0.73** (provable lower bound) | **94%** | 0.27 |
| ethylene glycol | 3 | 0.6545 | 1.1635 | 0.0001 | **0.00016** | 0.02% | 0.6545 |

**In one sentence per molecule.**

* **butane (d=1)** — the reference is clean to 1.4e-04 kcal/mol, 1.5% of the
  0.0092 floor. Every butane number in the reports down to ~0.001 kcal/mol is
  resolved by its ground truth. (Caveat: the mirror test has *zero* power on
  butane — it is satisfied exactly, bit for bit, even by the defective
  single-template grid — so this rests on my hysteresis measurement, not on the
  symmetry guard.)
* **1-butanol (d=2)** — clean to 0.0055, 2.5% of the 0.2158 floor. Resolved
  down to ~0.01 kcal/mol. The one mirror-discordant pair carries 100% of the
  quoted 0.0075, so a single node is the whole story; it is still small.
* **CH3CH2SSCH2OH (d=3)** — **the noise floor is 0.38, not 0.12**, because the
  fitted quantity is `delta` and `E_MM` breaks mirror symmetry by 0.543 RMS at
  256 nodes where the restrained GAFF2 minimizer places the hydroxyl rotamer
  inconsistently. 26% of the 1.5006 floor's magnitude. **No ccssco difference
  below ~0.8 kcal/mol is resolved at the 2-sigma level.**
* **acetanilide (d=2, 30 deg)** — **the floor bounds nothing.** Provable
  reference error 0.7315 RMS against a 0.7806 floor (94%); six nodes are
  provably 0.5–4.7 kcal/mol too high, and the published "all of it from 2 of
  144 nodes" is an artefact of using the mirror as the only witness. The
  reported "improvement delivered 1.130" has an error bar of the same order as
  the floor it is measured from.
* **ethylene glycol (d=3)** — genuinely the cleanest in the project, confirmed
  by **three** independent exact symmetries (mirror 1.2e-04, molecular C2
  8.5e-05, C2 x mirror 1.1e-04). 0.02% of its 0.6545 floor. Every glycol
  number is resolved.

**So "the d=3 floor is ~0.12 kcal/mol" is doubly wrong**: it is 0.38 on ccssco
and 0.0002 on glycol. There is no `d`-dependent reference floor — the floor is
a property of the molecule's hidden-coordinate topology (ccssco has a
non-driven hydroxyl that both the ANI and the MM minimizer must place; glycol
has none), which is the same conclusion §7a already reached about `n_starts`
and then did not apply to the noise floor.

### 3.1 Which reported differences their own ground truth does not resolve

"Resolved" below means the difference exceeds **2x** my measured noise for that
molecule.

| reported difference | magnitude | my noise | ratio | verdict |
|---|---|---|---|---|
| ridge vs nominal, butane (0.0171 → 0.0170) | 0.0001 | 0.00014 | 0.7 | **NOT RESOLVED** |
| ridge vs nominal, 1-butanol (0.2997 → 0.2677) | 0.0320 | 0.0055 | 5.8 | RESOLVED |
| ridge vs nominal, ccssco (1.7546 → 1.6886) | 0.0660 | 0.38 | 0.17 | **NOT RESOLVED** |
| sobol vs grid-random at d=3, on ccssco | 0.05–0.10 | 0.38 | 0.13–0.26 | **NOT RESOLVED** |
| sobol vs grid-random at d=3, on glycol | 0.05–0.10 | 0.0002 | 308–616 | RESOLVED |
| held-out stop gap, d=3 `nominal` (+0.120) | 0.120 | 0.38 | 0.31 | **NOT RESOLVED** |
| held-out stop gap, d=3 `shared` (+0.274) | 0.274 | 0.38 | 0.71 | **NOT RESOLVED** |
| "d=3 `shared` cannot reach its floor" (1.6485 − 1.5006) | 0.1479 | 0.38 | 0.38 | **NOT RESOLVED** |
| held-out stop gap, d=2 `nominal` (+0.014) | 0.014 | 0.0055 | 2.6 | RESOLVED (marginally) |
| cost of the `nominal` stop at d=1 (+0.0407) | 0.0407 | 0.00014 | 283 | RESOLVED |
| `cv_tol` cost, glycol (+0.054) | 0.054 | 0.0002 | 333 | RESOLVED |
| `cv_tol` cost, acetanilide (+0.356) | 0.356 | 0.73 | 0.49 | **NOT RESOLVED** |
| acetanilide 24 deg vs 30 deg (mirror 1.0049 vs 0.4805) | 0.524 | 0.73 | 0.72 | **NOT RESOLVED** |

Commentary on the four that matter most:

1. **"The ridge dominates `nominal` on two of three molecules and ties on the
   third"** (`SUMMARY.md` §2). The butane "tie" (0.0001) and the ccssco
   "domination" (0.0660) are both inside the ground-truth noise. Only the
   1-butanol result (0.0320 against 0.0055) survives. The ridge's *physical*
   case — minimum-norm among equally good fits, cancellation ratio, MD
   stability — is untouched by this; it is the accuracy ranking that is not
   resolved.
2. **"At `d = 3` the sobol advantage (0.05-0.10) is below the 0.12 noise
   floor"** (§7 limitation 10). Correct in direction, understated in
   magnitude: on ccssco it is 4–8x below the real floor. But on **glycol** the
   same 0.05–0.10 advantage is 300x above that grid's noise and *is* resolved —
   so the caveat should be attached to ccssco, not to `d = 3`.
3. **"At d=3 the `shared` fit never comes within 0.1 kcal/mol of its own floor
   at any budget... this is new and unexplained"** and "arguably the most
   important open question" (§7 limitation 7, `CHANGES_PRE_AUDIT.md` §4). The
   gap is **0.1479 against a 0.38 noise floor**. A ceiling 0.15 above a floor
   whose own reference carries 0.38 of irreducible antisymmetric residual is not
   an anomaly requiring explanation; it is what an unfittable antisymmetric
   component looks like. This is a candidate *explanation* for the project's
   most prominent open question, and it is testable: the 0.1479 should shrink
   on a ccssco grid whose `E_MM` is recomputed from `geom_ref` (or whose
   hydroxyl rotamer is presolved mirror-consistently).
4. **"The stopping rule is SOLVED"** at d=3, 8/8, gap +0.120 / +0.274 (§7
   limitation 3). The report already says "the d=3 gap sits *at* the ~0.1248
   reference noise floor, so it is not resolved". With the floor at 0.38 both
   gaps are **3x and 1.4x below** it, so the d=3 arm of the stopping-rule result
   certifies nothing about accuracy — only that the criterion fires. The d=2
   arm (+0.014 against 0.0055) is resolved, and the d=1 arm is resolved.

**One difference that becomes *more* significant, not less.** The 4-vs-8-start
comparison on acetanilide at 24 deg: measured by the project as mirror RMS
1.0049 → 0.4006 (2.5x), but 84% and 94% of those two numbers are single nodes.
On measures that are not single-node-dominated it is a bigger effect: the
odd-harmonic content halves (0.523 → 0.264), the de-spiked mirror RMS falls 4.2x
(0.405 → 0.096), and my direct 3-fresh-start bound on the reference error falls
**9.7x** (0.655 → 0.068). **8 starts is the intervention that works**; the
24-vs-30 deg step comparison, which the item was about, is a null result.

### 3.2 The offending nodes, by name

Worst symmetry-discordant pairs per grid (target angles in degrees, energy
difference in kcal/mol), so the owner can go straight at them.

| grid | witness | worst pairs |
|---|---|---|
| butane | mirror | none above 3.1e-06 (`[130]` vs `[-130]`) |
| 1-butanol | mirror | **`[-30, 0]` vs `[30, 0]` = 0.1277**; next `[-15,-105]` vs `[15,105]` = 0.0011 |
| ccssco | mirror on `E_ref` | `[0, 60, -80]` vs `[0, -60, 80]` = **4.055**; `[-100, 40, -20]` vs `[100,-40,20]` = 3.188; `[-100, 20, 20]` vs `[100,-20,-20]` = 2.675 (45 pairs above 0.05) |
| ccssco | mirror on `E_MM` / `delta` | 138 pairs above 0.05, max 4.79; 67 nodes provably ≥ 2.0 too high; all at nodes where `geom_mm`'s hydroxyl `(3,4,5,13)` is mirror-inconsistent |
| acetanilide 30 deg | mirror | `[90,-180]` vs `[-90,-180]` = **3.121**; `[-90,-90]` vs `[90,90]` = 2.623 (the project's 2 defective nodes) |
| acetanilide 30 deg | **phenyl flip** | `[120,120]` vs `[120,-60]` = **5.477**; `[-120,-120]` vs `[-120,60]` = 5.477; `[90,0]` vs `[90,-180]` = 3.443; `[90,90]` vs `[90,-90]` = 2.589 — **none of these is a mirror pair, so the mirror guard misses all four** |
| acetanilide 24 deg, 4 starts | mirror | `[-60,132]` vs `[60,-132]` = **9.756**; `[84,84]` vs `[-84,-84]` = 4.126; `[-108,60]` vs `[108,-60]` = 1.014 |
| acetanilide 24 deg, 8 starts | mirror | `[84,84]` vs `[-84,-84]` = **4.126**; `[-108,60]` vs `[108,-60]` = 1.014 (the 9.756 pair is fixed) |
| glycol | mirror / C2 / C2 x mirror | max 0.0016 (`[-60,30,-60]` vs `[60,-30,60]`) — nothing above 0.05 on any of the three |


---

## 4. C1 — hysteresis, measured by me, in full

Node samples drawn with `numpy.random.default_rng(20261130).choice(n, k,
replace=False)`; three (or eight) fresh ETKDG starts per node at base seed
`20261130` through `conformers.make_generator`, scored by
`reference.ReferenceOptimizer.score` with each grid's own recorded protocol
(LBFGS for butane/butanol/ccssco, BFGS for the four unseen grids, `fmax = 0.01`
eV/A, 500 steps, float64, `angle_tol = 1` deg, `check_structure`). Atom order
verified against each grid's `meta["numbers"]` (identical for all seven).
2 workers, 1 thread each. **Actual sample sizes and percentages are in the
table — butane, acetanilide and acetanilide24 were done at 100%, butanol and
glycol at 10%, ccssco at 5% (292 nodes), and the 8-start bound at 5% / 1%.**

### C1 spread (max - min of E_ref over 3 fresh independent starts)

| grid | d | nodes sampled | % | spread median | spread RMS | spread max | frac > 0.05 | frac > 0.5 | frac > claimed floor |
|---|---|---|---|---|---|---|---|---|---|
| `butane` | 1 | 36 / 36 | 100.0% | 6.53e-08 | 0.000146735 | 0.000622571 | 0% | 0% | 36% (floor 1.00e-07) |
| `butanol` | 2 | 58 / 576 | 10.1% | 0.864209 | 1.0233 | 2.06857 | 97% | 81% | 97% (floor 1.00e-07) |
| `acetanilide` | 2 | 144 / 144 | 100.0% | 8.50e-08 | 1.36931 | 10.3245 | 3% | 3% | 3% (floor 0.4805) |
| `acetanilide24` | 2 | 225 / 225 | 100.0% | 5.87e-08 | 1.43706 | 11.3977 | 7% | 4% | 4% (floor 1.0049) |
| `glycol` | 3 | 173 / 1728 | 10.0% | 1.19e-09 | 0.000139129 | 0.000950712 | 0% | 0% | 9% (floor 0.0001) |
| `ccssco` | 3 | 292 / 5832 | 5.0% | 3.87885 | 3.59233 | 6.95379 | 70% | 69% | 70% (floor 0.1248) |
| `butanol` (8 starts) | 2 | 29 / 576 | 5.0% | 0.798612 | 0.892108 | 1.64449 | 100% | 79% | 100% (floor 1.00e-07) |
| `ccssco` (8 starts) | 3 | 58 / 5832 | 1.0% | 3.96983 | 3.79839 | 7.06677 | 79% | 78% | 79% (floor 0.1248) |

### C1 stored_bias (stored grid E_ref - min over my fresh starts; positive = the committed node is above a branch my starts found)

| grid | starts (mine vs grid) | median | max (+) | min (-) | **RMS of the positive part** | n with bias > +0.05 | n with bias > +1e-07 | frac on the best branch |
|---|---|---|---|---|---|---|---|---|
| `butane` | 3 vs 4 | -1.70e-08 | 1.61e-07 | -3.08e-06 | **3.95e-08** | 0 | 1 | 100.0% |
| `butanol` | 3 vs 4 | -3.26e-09 | 3.53e-08 | -1.77342 | **7.39e-09** | 0 | 0 | 100.0% |
| `acetanilide` | 3 vs 4 | 9.60e-10 | 2.62303 | -3.12085 | **0.218586** | 1 | 24 | 95.1% |
| `acetanilide24` | 3 vs 4 | -3.14e-09 | 9.75588 | -9.75588 | **0.655142** | 4 | 31 | 92.4% |
| `glycol` | 3 vs 4 | -2.91e-11 | 0.000347364 | -0.000780381 | **4.06e-05** | 0 | 6 | 96.5% |
| `ccssco` | 3 vs 4 | -6.40e-10 | 0.675911 | -0.00467733 | **0.0565788** | 5 | 37 | 89.0% |
| `butanol` | 8 vs 4 | 8.73e-11 | 1.77e-08 | -5.91e-08 | **5.36e-09** | 0 | 0 | 100.0% |
| `ccssco` | 8 vs 4 | 1.46e-09 | 0.00176514 | -0.00121415 | **0.00032754** | 0 | 11 | 84.5% |

### C1 worst nodes by spread

* `butane`: target [-170.0] spread 0.000622571 (stored_bias -2.51e-07); target [170.0] spread 0.000622515 (stored_bias -6.41e-08); target [110.0] spread 1.22e-06 (stored_bias -4.09e-08)
* `butanol`: target [120.0, -30.0] spread 2.06857 (stored_bias 1.71e-08); target [120.0, -45.0] spread 2.06422 (stored_bias -4.71e-09); target [135.0, 45.0] spread 1.83306 (stored_bias -6.43e-09)
* `acetanilide`: target [-60.0, 120.0] spread 10.3245 (stored_bias 8.77e-08); target [60.0, -120.0] spread 10.3245 (stored_bias -1.34e-07); target [-120.0, 60.0] spread 4.99653 (stored_bias 2.04e-08)
* `acetanilide24`: target [60.0, -108.0] spread 11.3977 (stored_bias -3.43e-09); target [-60.0, 108.0] spread 11.3977 (stored_bias 4.71e-09); target [-60.0, 132.0] spread 9.75588 (stored_bias 9.75588)
* `glycol`: target [150.0, 90.0, -180.0] spread 0.000950712 (stored_bias 7.28e-05); target [-30.0, 150.0, 30.0] spread 0.00067729 (stored_bias 3.78e-10); target [90.0, -60.0, -180.0] spread 0.00058497 (stored_bias 9.81e-05)
* `ccssco`: target [40.0, 0.0, -160.0] spread 6.95379 (stored_bias -3.74e-08); target [40.0, -40.0, 160.0] spread 6.90708 (stored_bias -6.98e-10); target [-20.0, -20.0, -160.0] spread 6.53701 (stored_bias 1.98e-09)
* `butanol`: target [135.0, 15.0] spread 1.64449 (stored_bias -5.91e-08); target [135.0, -60.0] spread 1.47563 (stored_bias -7.19e-09); target [165.0, -45.0] spread 1.4195 (stored_bias -9.60e-10)
* `ccssco`: target [20.0, 0.0, 160.0] spread 7.06677 (stored_bias -3.14e-09); target [-60.0, -40.0, 160.0] spread 5.49451 (stored_bias 0); target [-20.0, 100.0, 0.0] spread 5.37939 (stored_bias -1.28e-09)

### C1 worst nodes by stored_bias (the committed node above a better branch)

* `butane` (3 starts): target [100.0] bias 1.61e-07
* `butanol` (3 starts): none - no sampled node is more than 1e-07 above the best of my starts
* `acetanilide` (3 starts): target [-90.0, -90.0] bias 2.62303; target [60.0, -60.0] bias 0.00135826; target [60.0, 60.0] bias 8.78e-05
* `acetanilide24` (3 starts): target [-60.0, 132.0] bias 9.75588; target [-108.0, 60.0] bias 1.01364; target [108.0, 132.0] bias 0.600331
* `glycol` (3 starts): target [150.0, -180.0, -90.0] bias 0.000347364; target [-30.0, -60.0, 30.0] bias 0.000274455; target [30.0, 150.0, -120.0] bias 0.000269375
* `ccssco` (3 starts): target [-180.0, 160.0, 20.0] bias 0.675911; target [-60.0, -20.0, -100.0] bias 0.500031; target [120.0, 100.0, -140.0] bias 0.298096
* `butanol` (8 starts): none - no sampled node is more than 1e-07 above the best of my starts
* `ccssco` (8 starts): target [100.0, -80.0, -100.0] bias 0.00176514; target [60.0, 40.0, -120.0] bias 0.00137654; target [0.0, 120.0, -80.0] bias 0.000939774

### runtime

* `butane`: 36 nodes x 3 starts, 33 s wall at 2 workers, 62 CPU-s
* `butanol`: 58 nodes x 3 starts, 109 s wall at 2 workers, 212 CPU-s
* `acetanilide`: 144 nodes x 3 starts, 495 s wall at 2 workers, 985 CPU-s
* `acetanilide24`: 225 nodes x 3 starts, 565 s wall at 2 workers, 1126 CPU-s
* `glycol`: 173 nodes x 3 starts, 86 s wall at 2 workers, 170 CPU-s
* `ccssco`: 292 nodes x 3 starts, 518 s wall at 2 workers, 1034 CPU-s
* `butanol_s8`: 29 nodes x 8 starts, 58 s wall at 2 workers, 109 CPU-s
* `ccssco_s8`: 58 nodes x 8 starts, 226 s wall at 2 workers, 449 CPU-s

### 4.1 What C1 shows

1. **The 1e-07 claim survives in its one-sided form, on butane and 1-butanol,
   and I strengthened it.** No sampled butane or butanol node is above the best
   branch three fresh starts find by more than 1.6e-07. I then ran the check
   the way that can actually fail — **8 starts, twice the grid's 4** — on 5% of
   butanol: still nothing, maximum positive bias **1.8e-08**, RMS of the
   positive part **5.4e-09**. The 1-butanol d=2 grid really is at the best
   branch eight independent embeddings can reach. That bound did not exist
   before (the project's own run used 3 starts, fewer than the grid).
2. **The spread between those same starts is not a noise floor the reports
   acknowledge anywhere.** butanol 1.02 RMS / 2.07 max, ccssco **3.59 RMS /
   6.95 max** with 69% of nodes above 0.5 kcal/mol, acetanilide 1.37 RMS /
   **10.32 max**. A single start is worth nothing on these molecules; the whole
   accuracy of the ground truth rests on the min-over-starts selection
   succeeding, which is exactly what the symmetry tests probe.
3. **ccssco, d=3, the check the project says was never run.** At 3 fresh starts
   on 292 nodes (5%): **5 nodes are provably above a better branch by > 0.05,
   worst `[-180, 160, 20]` at +0.676**; 37 nodes above 1e-07; RMS of the
   positive part **0.0566**. So the d=3 `E_ref` surface carries at least 0.057
   RMS of directly measured error, independent of any symmetry argument;
   the mirror bound on the same surface is 0.088, and the two are partly
   overlapping lower bounds on the same error, so >= 0.088 is the defensible
   figure for `E_ref` alone (the `E_MM` side of `delta` adds 0.384 on top, §2.2). At 8 starts on 58 nodes (1%) the maximum
   positive bias is **0.0018** — but that sample is **underpowered**: 45 of
   5832 nodes are mirror-flagged as the high member of a discordant pair, so a
   58-node sample contains at least one with probability only ~0.36, and
   finding none is unsurprising. **The 4-vs-8-start check at d=3 therefore
   remains open at the tail; what I can state is that the *typical* ccssco node
   is within 0.002 of what 8 starts reach.**
4. **acetanilide, both steps, at 100% coverage.** 24 of 144 nodes (30 deg) and
   31 of 225 (24 deg) are above a better branch; RMS of the positive part
   **0.219** and **0.655**; worst **+2.623** and **+9.756**. On the 24 deg pair
   of grids (identical targets, so one run bounds both — `C_c1_cross24.py`):
   4 starts gives 0.655, 8 starts gives **0.068**, a **9.7x** reduction. This
   is the cleanest statement of what `n_starts` buys anywhere in or out of the
   reports, and it is much larger than the 2.5x the headline mirror RMS shows.
5. **One of the two "basin-of-attraction wall" nodes is not a wall.**
   `item9c` concludes of acetanilide24 rows 55 and 64 that "their energies are
   bit-identical to the 4-start run, so the four extra draws all landed in the
   same basin... a basin-of-attraction wall, not a sampling-density
   shortfall". Row 55 is target `(-108, 60)`: **three draws at base seed
   20261130 find the better branch there**, 1.0136 kcal/mol below both the
   4-start and the 8-start committed value. So row 55 was seed luck, not a
   wall. Row 64, `(-84,-84)`, resists all 11 independent draws (the grid's 8
   plus my 3) and the "wall" reading survives for it. **should fix** (the
   conclusion as stated); *repro:* `$PY audit/C_c1_cross24.py` and the
   `(-108,60)` row of `audit/data/C_c1_acetanilide24.json`.
6. **glycol is clean by this measure too**: maximum positive bias 3.5e-04, RMS
   of the positive part 4.1e-05, over 173 nodes — consistent with its three
   symmetry tests (1e-04).

### 4.2 The phenyl flip, demonstrated by construction rather than argued

To remove any doubt about §2.3 I took the committed relaxed geometry of
acetanilide at `(120, -60)`, applied the ring automorphism sigma — the
permutation was *derived from the geometry* by attaching each aromatic H to its
nearest ring carbon, giving `5<->9, 6<->8, 14<->18, 15<->17`, with 7 and 16 fixed — and relaxed the
relabelled structure under the grid's own constrained protocol at the target
sigma sends it to, `(120, 120)`:

| source | image target | committed `E_ref` at the image node | relaxed from sigma(x) | committed node is too high by | flip test predicted |
|---|---|---|---|---|---|
| `(120, -60)` | `(120, 120)` (image lands at 120.705, within the 1 deg input tolerance) | −276179.2884 | **−276184.7818** | **+5.4934** | +5.4770 |
| `(-120, 60)` | `(-120, -120)` | −276179.2884 | **−276184.7818** | **+5.4934** | +5.4770 |
| `(90, -180)` | `(90, 0)` | −276179.3614 | refused | — | +3.4426 |

So this is no longer an inference from a symmetry: a converged constrained
ANI-2x structure at exactly the committed target, under exactly the committed
protocol, sits **5.49 kcal/mol below the committed value** — on a node that
four grid starts, three of my fresh starts and the mirror guard all call fine.
(The third pair was refused because sigma's image lands 3.67 deg off the target
— the ring asymmetry `eps` — and `ReferenceOptimizer` caps the input offset at
1 deg. That is a protocol limit of my demonstration, not a defence of the node;
the flip bound for it stands at 3.44.)

*Repro:* `$PY audit/C_c2i_flip_demo.py` → `audit/data/C_c2i_flip_demo.json`

---

## 5. What I could not check here

* **The fit floors themselves** (0.0092 / 0.2158 / 1.5006 / 0.7806 / 0.6545)
  and the GAFF2 baselines. I did not re-run any fit — that is another
  auditor's instrument, and re-using the project's `gtfit` as my own was
  excluded. Every floor in this report is taken **as reported** and compared
  against noise I measured myself.
* **Whether the 1.6485 d=3 `shared` ceiling actually falls** when `E_MM` is
  recomputed mirror-consistently. §3.1(3) is a testable hypothesis, not a
  measurement: testing it needs a ccssco `E_MM` rebuild I was not asked for
  and did not run.
* **The tail of the ccssco 4-vs-8-start question.** My 8-start sample is 58
  nodes (1%); with 45 of 5832 nodes mirror-flagged, it had ~36% power to
  contain one. The *typical* node is bounded (≤0.0018); the tail is not.
* **The acetanilide `(90,0)` flip pair by construction** — refused because the
  automorphism's image lands 3.67 deg off target and `ReferenceOptimizer` caps
  the input offset at 1 deg. Its symmetry bound (3.44) stands.
* **The non-driven-rotamer "frozen at every node" claim at face value**: the
  generator's input geometries are not committed, so only the relaxed
  consequence is checkable (and it does support the mechanism).
* **Anything about MD, integrability, or the v1 AIMNet2 unit bug** — out of
  scope and untouched.
* **`float32` vs `float64`.** The hysteresis script's docstring says the grids
  used TorchANI's float32 default; `rebuild_multistart.py` and every
  `meta_json` say `float64`. Both are true of different generations of grid
  (the superseded ones vs the shipped ones), so the ~0.005 butane "protocol
  noise" attribution is coherent — but I did not re-measure the float32/float64
  difference and the two statements sit in the repository unreconciled.

---

## 6. Summary

1. The grids' **bookkeeping is clean**: torus complete, every node converged
   inside `fmax`/step caps, instance angles reproduce from the stored
   geometries to 3e-05 deg, non-driven rotamers vary. The single-template bug
   is gone, and the pre-audit numbers (0.005/0.472/2.144; 0.797→0.0075, 106x)
   all reproduce independently.
2. The headline **"< 1e-07 residual reference error" is a one-sided
   determinism check**, not an error bar: the spread between the same three
   fresh starts is 1.02 (butanol) and 3.59 (ccssco) kcal/mol RMS.
3. I ran the **8-start bound the project never ran**: butanol d=2 passes
   outright (≤1.8e-08 at twice the grid's starts); ccssco's typical node is
   within 0.002, but the 1% sample cannot see its 0.8% defective tail.
4. **The d=3 noise floor is on the wrong surface.** The fit targets
   `delta = E_ref − E_MM`, whose mirror violation is **0.544**, not 0.1248,
   because `E_MM` misplaces ccssco's hydroxyl rotamer at 256 of 5832 nodes.
   Call it **0.38**, not 0.12.
5. **Acetanilide's 0.7806 floor bounds nothing.** A second exact symmetry (the
   phenyl 180 deg flip) proves ≥0.73 RMS of reference error, and I
   *constructed* a structure 5.49 kcal/mol below a committed node that the
   mirror guard, four grid starts and three of mine all pass.
6. Every mirror RMS in the reports is **one or two nodes** (59–100% of the
   variance), so 24-vs-30 deg is a null result and the real lever is
   `n_starts`: 8 starts cuts my direct error bound 9.7x.
7. **Not resolved by their own ground truth**: ridge-vs-nominal at d=1 and
   d=3, sobol's 0.05–0.10 on ccssco, both d=3 stopping-rule gaps, the 0.148
   "most important open question" (which the `E_MM` asymmetry may explain), and
   the `cv_tol` acetanilide cost. Resolved: everything on butane, butanol and
   glycol.
8. The asymmetry **leaks into the shipped force fields** as phases up to 89.5
   deg from {0,180} and 11.0 kcal/mol of symmetry-forbidden sine content; the
   published 2.4543 aliased figure reproduces exactly and is the smaller half.
9. **Provenance**: three cited raw-data files were never committed, and the
   only committed surface-check JSON is from the superseded grids with
   `mirror_symmetry: null`, so no shipped-grid reference number has raw data
   behind it. All re-derived here.
10. Severities: **blocks publication** — §2.2 (d=3 floor on the wrong
    surface), §2.3 (acetanilide floor bounds nothing). **Should fix** — §2.1,
    §2.4, §2.7, §2.8(3), §2.9, §4.1(5), the provenance note. **Minor** — §2.5,
    §2.6's ccssco restraint energy, ccssco's `branch_gap` n=5831.
