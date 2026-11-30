# Auditor G — the whole pipeline on two molecules the project has never seen

*Authored by auditor G. Transcribed verbatim by the coordinator because the
subagent harness refused the agent's own file write. Scripts and raw numbers
were written by the agent itself: `audit/G_env.sh`, `G_run_pipeline.sh`,
`G_analyze.py`, `G_analyze_gua.sh`, `G_analyze_fe.sh`, `G_export_faith.py`,
`G_nominal_export.py`, `G_ridge_probe.py`, `G_ringcheck.py`,
`G_zero_scope_probe.py`; data `audit/data/G_summary.json` + 14 more
`G_*.json`; runs `audit/G_runs/` (9.1 MB).*

Environment: `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`,
`AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit`, `$AMBERHOME/bin` on
PATH, `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENMM_CPU_THREADS=2`, cwd = repo root,
`--workers 3` max. **The console script was not tested** (nothing was installed,
per the audit rules); every command used `python -m parametrizani2 …`. Auditor H
covers the console-script path.

---

## G1. The two molecules, and the grep evidence that they are unseen

| | molecule A | molecule B |
|---|---|---|
| name | **2-methoxyphenol (guaiacol)** | **2-fluoroethanol** |
| SMILES | `COc1ccccc1O` | `OCCF` |
| atoms / `d` | 17 / 2 | 9 / 2 |
| driven torsions (0-based) | `0,1,2,7` (C–O–c_ar–c_ar, methoxy twist), `2,7,8,16` (c_ar–c_ar–O–H, phenol twist) | `0,1,2,3` (O–C–C–F), `4,0,1,2` (H–O–C–C) |
| driven quartets | `c3-os-ca-ca`, `ca-ca-oh-ho` | `f-c3-c3-oh`, `c3-c3-oh-ho` |
| inventory (`shared`) | 31 instances, 11 quartets | 12 instances, 6 quartets |
| why | a real drug/natural-product fragment (the guaiacol unit of eugenol, vanillin, capsaicin); **`ca` in both driven quartets** — the type the project last broke on; two different heteroatoms (`os` ether, `oh` phenol) on one ring; a strong intramolecular OH···OMe H-bond makes the 2-D surface genuinely coupled; achiral, so the mirror guard applies | the **first fluorine in the project** (tests antechamber/GAFF2/ANI-2x/OpenMM on an unused element); the O–C–C–F *gauche* effect is a classic force-field failure mode; 9 atoms, cheap enough to be a true replicate; achiral |

```bash
grep -rniE "guaiacol|methoxyphenol|COc1ccccc1O|anisole|Oc1ccccc1OC" benchmarks reports tests docs DESIGN.md notebooks reference   # 0 hits
grep -rniE "fluoroethan|OCCF|FCCO"                                   benchmarks reports tests docs DESIGN.md notebooks reference   # 0 hits
```

(The `gauche` hits of the second pattern are the generic rotamer names in
`benchmarks/md_populations/*`; no fluorine-containing SMILES exists anywhere in
the repo.) The complete set of SMILES that *does* appear: `CCCC`, `CCCCO`,
`CCSSCO`, `OCCO`, `OCC1CCCCC1`, `CC(=O)Nc1ccccc1`, `CC(=O)OC`,
`CC(=O)Oc1ccccc1`, `C=CC(=O)OC`, `c1ccc(cc1)C(=O)O`, `c1ccc(cc1)Oc2ccccc2`,
`C[C@@H](O)CC`, `COc3ccc2c(=O)cc(c1ccccc1)oc2c3`.
`benchmarks/conformer_bench/systems.py` holds exactly four systems (`butanol`
`CCCCO`; `ssdisulfide` `CCSSCO`; `ring_mixed` and `ring_both`, both
`OCC1CCCCC1`); `reference/rotprof_2D/` is the v1 flavone, driving its
**biaryl** quartets `8-9-10-15`/`9-10-15-16`.

**One disclosure in the project's favour:** that v1 flavone contains an aryl
methyl ether, so guaiacol's first *functional group* is not new to the v1 code
under `reference/ParametrizANI_v1/`. v1 drives the biaryl torsion, not the
methoxy; `c3-os-ca-ca` and `ca-ca-oh-ho` are driven nowhere in the repo, and
guaiacol itself appears nowhere.

## G2. Budget actually spent

| run | command (beyond `--smiles/--dihedrals/--out`) | nodes | ANI-2x constrained opts | wall |
|---|---|---|---|---|
| `gua_default` | shipped defaults, `--workers 3` | 300 (hard cap) | 1,200 | 12 m 37 s |
| `gua_full` | `--resume --mode grid-random --n-min 576 --max-points 576 --no-plots` | +276 → **576 (whole 15 deg grid)** | +1,104 → 2,304 | +11 m 54 s |
| `fe_default` | shipped defaults | 188 (**converged**) | 752 | 1 m 51 s |
| `fe_full` | same resume | +388 → **576** | +1,552 → 2,304 | 3 m 54 s |
| `fe_60deg` | `--grid-step 60 --workers 1` | 36 (sampler drained) | 144 | 70 s |

**The 30 deg / 144-node budget the brief allowed was not used.** A guaiacol point
costs ~2.5 s with `--workers 3`, so both molecules were run on the **shipped
default 15 deg step** (576 nodes, alias-free with margin, 2,304 reference
optimizations each, `n_starts=4`, **zero failures on all 1,152 nodes**). That is
the harder test: it removes aliasing as an explanation for everything below, and
makes these grids the same size as the project's own `butanol` d=2 grid. 30 deg
was still exercised in `--dry-run` for the alias check, and 60 deg for real.
Wall times are on a machine with load average 16–43 (eight concurrent auditors),
so they are upper bounds.

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "`parametrizani2 fit` could not run at all … **15 manual fixes, 5 blocking**" (all claimed fixed) | could not run | ran end to end on 2 unseen molecules: `--dry-run` → fit → resume → `refit` (3 spellings) → exports (amber/gromacs/openmm) → figures, with **0 fixes to the package** | **CONFIRMED** (the repair is general) |
| "no stage factory existed (`cli.STAGE_MODULES` looked for names none of `conformers`/`reference`/`mm` defined, so all three reported MISSING)" | 3 × MISSING | `info` and `--dry-run`: `conformers ok via make_geometry_source`, `reference ok via make_reference_engine`, `mm ok via make_mm_engine` | **CONFIRMED fixed** |
| "**every parallel run died** on an unpicklable worker factory, including the quickstart's own `--workers 4` example" | 100 % death | `--workers 3` worked in 5 of 5 real runs (2,304+2,304+144 points, 0 worker failures) | **CONFIRMED fixed** (`--workers 4` untested: audit cap is 3) |
| "there was **no entry point**" | none | `pyproject.toml` declares `parametrizani2 = "parametrizani2.cli:main"`; `python -m parametrizani2` works | CONFIRMED declared / **NOT CHECKABLE HERE** (no install) |
| "three documented CLI spellings had no counterpart" | 3 dead | the spellings exercised all exist; but **two documented capabilities are still dead**: `plot --store` draws *nothing*, and `--which parameters` is a silent no-op (code checks `"params"`) | **NOT REPRODUCED as fixed** (new instances of the same defect) |
| "no documented way to **build a grid for a new molecule**" | missing | still missing: `ground-truth --generate` delegates to `benchmarks.ground_truth.generate` whose `--molecule` has `choices=sorted(GRIDS)+["all"]` = butane/butanol/ccssco | **CONFIRMED** |
| "the CLI's **ring refusal is dead code** (`in_ring` is never derived)" | dead | still dead. `fit --smiles "OC1CCCCC1" --dihedrals "1,2,3,4;2,3,4,5" --dry-run` → exit 0, no warning. `cli.py:1174` builds `DihedralSpec(indices=q, name=…)` (default `in_ring=False`) and `topology.resolve_dihedral_specs` propagates `spec.in_ring` unchanged; there is no `--in-ring` flag. The notebook's copy of the check is dead the same way | **CONFIRMED** |
| docs/limitations.md: "It is a refusal, and **the CLI, the Python API and the notebook all enforce it**" | enforced ×3 | **none of the three enforces it** | **NOT REPRODUCED** |
| "a 30 deg step aliases `n = 6`"; quickstart: `--dry-run` "checks the sampling grid for aliasing" | warns | at 30 deg: `grid 30 deg, 144 full-grid nodes (ALIASED) … sin(6*phi) is 0 at every node (phase of n=6 is lost) … coarsest alias-free step for this basis is 24.0 deg`. At 15 deg: `alias-free`. `coarsest_alias_free_step` = 24.0 (gaff) / 30.0 (hopkins) | **CONFIRMED** |
| "it bites the fit, not just the grid … `PK*\|sin(PHASE)\|` … totals 2.45 kcal/mol in acetanilide's exported model" | 2.45 | at **60 deg** on fluoroethanol the exported model carries **3.51 kcal/mol of n=6 amplitude** (cos(6φ)=1 at every node, i.e. pure constant) and **1.49 kcal/mol of `PK·\|sin PHASE\|`**; the run proceeds on a warning | **CONFIRMED and generalised** |
| "**`n_starts = 4` is not enough on a drug-like fragment**" (acetanilide mirror 0.4805 RMS, limit 0.178, max 3.121) | FAIL | guaiacol, 576 nodes, 4 starts: mirror **RMS 0.000243**, max **0.0034** over 286 pairs — **700× inside the 0.178 limit**. Fluoroethanol: RMS 5.45e-05, max 8.3e-04 | **NOT REPRODUCED** (acetanilide's failure is molecule/step-specific, not a property of drug-like fragments) |
| "nothing in the pipeline acts on `branch_gap`, which flags them" | nothing acts | confirmed: recorded only as `SamplePoint.meta['gen_branch_gap']`; grep finds no consumer in `parametrizani2/`. It *is* a faithful flag: guaiacol's worst mirror pair (0.0034) has `branch_gap = 0.0034018` at exactly that node | **CONFIRMED** |
| stopping rule "fires **14 of 20** at d=2 … stop-N 114–396" | 14/20 | fires on **1 of 2** d=2 molecules: fluoroethanol **converged at N = 188** ("the fitted correction changed by less than 0.05 kcal/mol on all 5184 grid nodes over the last 5 refits, and the CV RMSE has stopped improving"); guaiacol never fires and ends on the **hard cap at 300** (`converged: False`), with 26 term switches in 64 refits vs 2 in 36 | **CONFIRMED (partially)** |
| "at d=2 **6 of 8 runs stop exactly at `N_min`** (196)" | 6/8 at 196 | not applicable: the held-out rule is **opt-in and unreachable from the CLI** (`ActiveLoopSettings.heldout=None`; `grep heldout parametrizani2/cli.py` → 0 hits). The stop here came from the *specified* rule at N = 188 ≠ 196 | **NOT CHECKABLE HERE** (the claimed solution is not shipped) |
| "`cv_tol` stays at `1e-4` … `0.01` is worse on **held-out** nodes in **26 of 28 cells**" | 26/28 | scored on own full 576-node grids: `1e-4` beats `0.01` in **9 of 12 cells**, ties 2, loses 1; beats `0.05` in **12 of 12**. Largest gaps are big (guaiacol seed0 N=240: 0.6700 vs 1.3181) | **CONFIRMED** |
| `sobol` default: "better or equal in **all 42 cells**", "never resolvedly worse at any `N`" | 42/42 | 16 matched cells (2 molecules × 8 N): sobol better in 8, grid-random in 7, 1 tie. Sobol is clearly better in the **sparse** regime (fluoroethanol N ≤ 160: 5/5) and a coin flip above that. With 3+2 seeds small differences cannot be resolved, so this is **not** a refutation of the 10-seed study | **NOT REPRODUCED as stated** |
| "**The force-field export is faithful to 6e-05 kcal/mol** — 800x inside the 0.05 target … `E_fit` and the exported AMBER energy differ by a pure constant (1e-11)" | 6e-05 | OpenMM energy of the run's own `topology/amber/SYS.prmtop` vs `E_fit` at the 576 stored geometries, relative: **guaiacol 0.1801** (3.6× *outside* the 0.05 target, 3,000× the claim); **fluoroethanol 1.09e-04** | **CONFIRMED BUT MISLEADING** — true for the parameter round-trip and for molecules whose whole inventory is zeroed; false for the exported topology of anything larger |
| "The **type-level zeroing invariant** holds per torsion term on all three molecules" / DESIGN 6.1 "the fit is only correct if `mm.py` zeroes **exactly the same set** that `topology.py` zeroes in the frcmod" | holds | on guaiacol `mm` zeroes **2 quartets / 4 terms** while `update_frcmod` writes fitted DIHE records for **11 quartets** — and a frcmod record *replaces* the `gaff2.dat` value. The invariant's own stated failure mode ("E_MM is missing energy the force field still contains, or vice versa") occurs, and the runtime check passes | **NOT REPRODUCED** on a molecule with torsions off the driven bonds |
| §0 "RESOLVED … `shared` mode now ships with an automatically selected ridge penalty … this **costs almost no accuracy**"; "It **dominates `nominal` on two of three molecules and ties on the third**" | free; dominates | ridge costs **2.5× on guaiacol** (full-grid RMSE 0.5087 → **1.2502**) and **2.9× on fluoroethanol** (0.1296 → 0.3699); and at **3 of 6 budgets on guaiacol it fails outright** ("ridge_auto could not make this fit integrable: the cancellation ratio is 4035338 and no penalty on ridge_ladder brought it under 10") shipping max\|PK\| = 3.2e7 kcal/mol. `shared` **loses to `nominal` on guaiacol by 0.60 kcal/mol** (1.2587 vs 0.6628) | **NOT REPRODUCED** |
| "the exported force field … ridge-regularised export is stable" (MD, 4 molecules) | stable | guaiacol's exported topology **destroys the aromatic ring under plain minimisation**: ring torsions go to **56.97° out of plane** (RMS 36.3°) releasing **11.2 kcal/mol**, while default GAFF2 stays at **0.009°**. `ca-ca-ca-ca` is exported as `[n=1, PK 21.37, phase 270°] + [n=2, PK 8.77, phase 90°]` where GAFF2 has `[n=2, 3.625, 180°]`. Cancellation ratio after ridge = 8.71, i.e. **inside the "healthy" band**, so no diagnostic fires | **NOT REPRODUCED** |
| sampler guarantees: "reproducible", "batch-size independent", "without replacement", "draining a 24-node d=1 grid yields all 24 nodes exactly once and then raises" | all tested | all confirmed: batch-independence for 20 points as 5×4/2×10/1×20 in all three modes; seed 0 ≠ seed 1; d=1 24-node grid drains to 24 unique then `SamplerExhausted`; sobol drains the 576-node d=2 grid exactly (576 drawn, 1,168 duplicates counted, then raises) | **CONFIRMED** |
| "A run **resumes** from the table … **no reference calculation is ever repeated**" | never | resume added exactly 276 (guaiacol) and 388 (fluoroethanol) new points to stores of 300 and 188; nothing recomputed | **CONFIRMED** |
| quickstart: "`--dry-run` resolves every setting … so a configuration error costs a second rather than an hour" | 1 s | `--zero-scope exact` and `--position-constraints`, both documented as **refused**, pass `--dry-run` with `stage mm ok`; the refusal arrives only after antechamber/AM1-BCC in a real run | **CONFIRMED BUT MISLEADING** |
| quickstart §3 run layout: "`topology/` rebuilt AMBER / GROMACS / OpenMM topologies" | 3 formats | default `--formats` is `("amber",)`, so a default run writes only `topology/amber/`. All three work when asked (`refit --formats amber,gromacs,openmm` → `system.top/.gro`, `system.xml`) | **CONFIRMED BUT MISLEADING** |
| quickstart §5 "Try it without computing anything" (`ground-truth --list`, `refit/plot --ground-truth`) | works | works in a checkout only: `cmd_ground_truth`/`_load_ground_truth` import `benchmarks.ground_truth.loader`, and `pyproject.toml` packages `include = ["parametrizani2*"]` only. The CLI itself says "run from a repository checkout" | **CONFIRMED BUT MISLEADING** |
| quickstart §7 Python-API example | works | every name and signature in it matches (`ActiveLoop(d, fitter, computer_factory, sampler, store, settings)`, `make_fitter`, `prepare_molecule`, `update_frcmod`, `generate_all`, `build_fit_data`, `fit(data, settings, specs=…)`, `parameter_series`, `save_figure`) | **CONFIRMED** (not executed end to end: `my_factory` is the reader's) |
| thesis guidelines: "`4*d*nmax` **reliably beats default GAFF**"; "`2*d*nmax` hard minimum" | both | `4*d*nmax = 40`: guaiacol 1.43 < GAFF2 1.63 ✓, fluoroethanol 0.50 < 0.93 ✓. `2*d*nmax = 20`: fluoroethanol 0.89 < 0.93 ✓ but guaiacol **3.09 ≫ 1.63** ✗ | 4·d·nmax **CONFIRMED**; hard minimum **NOT REPRODUCED** on the drug-like fragment |
| row-order dependence (disclosed): "the same 576 butanol points reordered give floors spanning **0.0152** kcal/mol" | 0.0152 | the same 576 guaiacol points in 5 different orders give **1.2484 / 1.2502 / 1.2567 / 1.3072 / 1.6523** — a spread of **0.404 kcal/mol, 26× larger**; on fluoroethanol it also changes the *selected ridge* (1e-4 → 1e-3) and hence the RMSE (0.3029 → 0.3699) | **CONFIRMED, magnitude understated** |

## 2. Manual-fix log

**Fixes needed inside `parametrizani2/` to make the documented pipeline run on
two unseen molecules: ZERO.** `--dry-run`, the real fit, `--resume`, all three
documented `refit` spellings, the three export formats and both figures ran
unmodified. That is the direct answer to §7a, and it is a genuine pass. The
following are the workarounds still needed, in the auditor's own scratch space.

1. **No way to build a reference grid for a new molecule.** No error — an
   absence. `ground-truth --generate guaiacol` cannot work: `cmd_ground_truth`
   shells into `benchmarks.ground_truth.generate` whose argparse has
   `choices=sorted(GRIDS)+["all"]` (butane, butanol, ccssco), and `GRIDS` is a
   hard-coded dict in benchmark code. Workaround: drive the shipped CLI into
   draining its own grid —
   `python -m parametrizani2 fit --smiles "COc1ccccc1O" --dihedrals "0,1,2,7;2,7,8,16" --out audit/G_runs/gua_full --workers 3 --resume --mode grid-random --n-min 576 --max-points 576 --no-plots`.
   **Not blocking for fitting; blocking for scoring** — without it a referee
   cannot compute an RMSE against anything.
2. **No default-GAFF2 baseline anywhere in a user's run output.**
   `ground-truth --info` prints one, but only for the three shipped grids;
   `run.json` has none. Workaround: `audit/G_export_faith.py` — OpenMM single
   points on the run's own `prep/amber/SYS.prmtop` at the stored `geom_mm`,
   mean-centred, exactly the convention `ground-truth --info` states.
   **Blocking** for the project's headline claim ("beats default GAFF2") on any
   new molecule.
3. **`plot --store` produces no figure at all.** `python -m parametrizani2 plot
   --store audit/G_runs/gua_full/store --out figs` → `parametrizani2: nothing to
   plot. --which was ['all']; … a store alone has no full surface to draw -- add
   --ground-truth.` Same for `--which parameters|sampled|surfaces|surface3d`. In
   `cmd_plot` a `--store` contributes only the sampled-target overlay; every
   figure branch is inside `if gt is not None:`. Workaround: use the two figures
   `fit` writes. **Not blocking.**
4. **No mirror-symmetry or branch-gap diagnostic reaches the user.** The "new
   permanent guard" `E(-phi) = E(phi)` and the 0.178 limit live in
   `benchmarks/`+`tests/` only (`grep -rn "0\.178" parametrizani2/` → 0 hits).
   Workaround: `mirror_check()` in `audit/G_analyze.py`. **Not blocking**
   (diagnostic), but it is the guard that caught acetanilide, and a user's own
   run never runs it.
5. **`--dry-run` green-lights configurations the contract refuses.** `fit …
   --zero-scope exact --dry-run` → `stage mm ok`, exit 0. The real run stops only
   after the AM1-BCC charge step with `parametrizani2: MMConfigurationError:
   zero_scope='exact' has no implementation in mm.py; supported:
   ['atom_indices', 'atom_types', 'central_bond']…`. Same for
   `--position-constraints`. Workaround: run for real. **Not blocking.**
6. **`ConvergenceState.n_fits` is wrong after the 7th refit**, so the refit count
   could not be read from the log and `TERMS-SWITCHED` lines had to be counted
   instead. `driver.py:1538` sets `n_fits=len(self.corr_history)+1` while
   `corr_history` is capped at `keep = max(2, window+1) = 6`, so the log prints
   `fits=7` forever (`fits=7 N=68` … `fits=7 N=300`). **Not blocking.**
7. **The auditor's own error, recorded for honesty:** `store.points()` was
   written first; it is a property (`store.points`). The documented example
   (`quickstart.md:185`, `loop.points`) is correct — the auditor's mistake, not a
   defect.

## 3. The findings in prose

### 3.1 The §7a repair is general — this is the headline positive
On two molecules with no trace in the repository, the documented pipeline ran
unmodified from `--dry-run` through fit, resume, refit, export and figures. All
three chemistry stages resolve; `--workers 3` never failed in 4,752 reference
optimizations; resume recomputed nothing; the sampler's four documented
guarantees all hold; the alias warning fires at 30 and 60 deg and names both the
lost periodicity and the 24 deg floor; the `fe_60deg` run drained its 36-node
grid and stopped gracefully (`stop reason: sampler exhausted`) with a complete
export. Zero of 1,152 grid points failed, and achieved angles hit their targets
to 1e-8 deg. Whatever was broken in §7a is fixed, and not just for the molecules
it was fixed on.

### 3.2 Fluoroethanol is a clean success — and it is the control that localises everything else
576-node 15 deg grid, shipped defaults: default GAFF2 **0.9315** → `shared` fit
**0.3029** kcal/mol (3.1× better), export faithful to **1.09e-04**, exported
topology geometrically indistinguishable from GAFF2 (bonds 1.431/1.542/1.354 Å
vs 1.431/1.539/1.353), mirror RMS 5.5e-05, 2 term switches, and the shipped
stopping rule **converged at N = 188**. The convergence curve beats GAFF2 at the
hard minimum (N=20: 0.890) and comes within 0.1 of the full-grid floor at N=60 —
a 9.6× saving on 576 nodes. If the project had only ever been run on molecules
like this, every claim in `SUMMARY.md` would hold.

### 3.3 The aromatic molecule breaks the export, and the mechanism is structural
`shared` design mode fits — and `update_frcmod` writes a DIHE record for —
**every quartet in the torsion inventory**, while `mm.py` zeroes only
`TorsionInventory.zero_targets()`, i.e. quartets whose **central bond type** is
driven. A frcmod DIHE record *replaces* the `gaff2.dat` value, so any quartet in
the first set but not the second has its default GAFF2 torsion silently removed
from the exported force field although `E_MM` still contained it — DESIGN 6.1's
stated failure mode, verbatim. `audit/G_zero_scope_probe.py` counts that set for
seven molecules (`inventory → zero_targets → difference`):

| molecule | inventory quartets | zero_targets | **exported but never zeroed** |
|---|---|---|---|
| butane | 3 | 3 | **0** |
| 1-butanol | 9 | 7 | 2 (`c3-c3-oh-ho`, `h1-c3-oh-ho`) |
| ccssco | 9 | 5 | 4 |
| ethylene glycol | 5 | 5 | **0** |
| **acetanilide** | 13 | 6 | **7**, incl. `ca-ca-ca-ca` |
| **guaiacol (mine)** | 11 | 2 | **9**, incl. `ca-ca-ca-ca` |
| **2-fluoroethanol (mine)** | 6 | 6 | **0** |

On guaiacol every one of those 9 quartets has instance angles that are
**frozen** across all 576 sampled points (max circular sd: `ca-ca-ca-ca` 1.11°,
`ha-ca-ca-ha` 0.50°, `ha-ca-ca-oh` 1.46°, `ha-ca-ca-os` 1.62°, `oh-ca-ca-os`
3.95°, `ca-ca-ca-ha/oh/os` 1.3–1.9°) — unidentifiable columns, exported anyway.
The consequences, all measured at an alias-free 15 deg step with the shipped
auto-ridge engaged and every shipped diagnostic reporting healthy:

* the exported topology differs from its own fit by **0.1801 kcal/mol** (target
  0.05, claim 6e-05);
* the exported force field puckers the benzene ring to **56.97°** out of plane,
  releasing **11.2 kcal/mol**, under plain minimisation (`ca-ca-ca-ca` = n=1 PK
  21.37 phase 270° plus n=2 PK 8.77 phase 90°, where GAFF2 has n=2 PK 3.625
  phase 180°; a 90°/270° phase makes the planar ring a point of maximum torque);
* the exported model carries **32.5 kcal/mol of `PK·|sin PHASE|`** across 29
  terms, against 0.032 for fluoroethanol and exactly 0.000 for either molecule
  in `nominal` mode (GAFF2 phases are 0/180 by construction);
* the **cancellation ratio after the ridge is 8.71 — inside the healthy band**
  (`cancellation_warn = 10`), so the project's "physically meaningful
  diagnostic" passes on a force field that destroys the molecule. The 300-point
  run reproduces all of this (0.1840 / 70.5° / −109 kcal/mol).

Acetanilide has the same 7-quartet mismatch including `ca-ca-ca-ca`, so **the
project's own unseen molecule already carries this defect**, and it is arguably a
better explanation of its "runs ~16 % too hot" MD result than the 30 deg
aliasing the project settled on — the project's 24 deg rebuild removed the
aliasing and the molecule still ran hot.

### 3.4 Neither design mode exports faithfully on guaiacol
`nominal` fits the surface far better (0.6628 vs 1.2587) but its export is off by
**2.3502 kcal/mol** and scores **2.4193** against the reference — *worse than
doing nothing* (GAFF2 1.6293) — because the correction is fitted for one instance
and AMBER applies it to both instances of each driven quartet (`c3-os-ca-ca` and
`ca-ca-oh-ho` each have 2). The project documents that the export must come from
a `shared` fit, but `refit --design-mode nominal` writes a complete, physically
plausible-looking frcmod and a full AMBER/GROMACS/OpenMM topology with
**`"warnings": []`**. The same test on fluoroethanol, whose driven quartets have
one instance each, gives 5.3e-05 — the control again.

### 3.5 The automatic ridge — §0's "RESOLVED" — does not hold up
`audit/G_ridge_probe.py` fits the same sobol-ordered subsets with `ridge_auto` on
(shipped) and off:

| N | guaiacol auto (λ, full-grid RMSE) | guaiacol off | fluoroethanol auto | fluoroethanol off |
|---|---|---|---|---|
| 100 | **0 — failed**, 0.7636 | 0.7636 | 1e-4, 0.3887 | 0.2169 |
| 200 | 1e-2, 1.0634 | 0.6724 | 1e-4, 0.3037 | 0.1449 |
| 300 | 1e-1, 1.3586 | 0.6593 | 1e-4, 0.3020 | 0.1340 |
| 400 | **0 — failed**, 0.5244 | 0.5244 | 1e-4, 0.3029 | 0.1324 |
| 500 | **0 — failed**, 0.5447 | 0.5447 | 1e-4, 0.3040 | 0.1322 |
| 576 | 1e-1, **1.2502** | **0.5087** | 1e-3, **0.3699** | **0.1296** |

Where it engages it costs **2.3–2.9×** the accuracy, not "almost no accuracy".
Where it does not, it leaves exactly the §0 pathology in place: at N=400 the log
says `ridge_auto could not make this fit integrable: the cancellation ratio is
4035338 and no penalty on ridge_ladder brought it under 10` — **at INFO level** —
with `max|PK| = 31,878,690 kcal/mol` and the "NOT INTEGRABLE, do not run
dynamics" warning. The user is left choosing between an unusable force field and
one 2.5× less accurate, and `run.json` records only the warning text, not which
of the two happened. A second consequence: the shipped convergence curve is
**non-monotone** — every one of the 5 guaiacol curves is ~2.4× *worse* at N=576
than at N=400, purely because the ridge engages at the larger budget.

### 3.6 Convergence curves (own seeds, own grids, full-grid RMSE, kcal/mol)
Full-grid RMSE of a fit on the first *N* points of the shipped sampler,
evaluated on all 576 nodes; mean over 3 sobol seeds (0,1,2) ± sd, and over 2
grid-random seeds (0,1). Floors and baselines on the same grids.

| N | guaiacol sobol | guaiacol grid-random | fluoroethanol sobol | fluoroethanol grid-random |
|---|---|---|---|---|
| 20 | 3.0861 ± 0.6472 | 1.9575 | 0.8898 ± 0.0813 | 0.9676 |
| 40 | 1.4269 ± 0.3471 | 1.4091 | 0.5047 ± 0.0619 | 0.5542 |
| 60 | 1.0966 ± 0.0664 | 1.2844 | 0.3861 ± 0.0249 | 0.4312 |
| 100 | 1.0268 ± 0.1976 | 0.8946 | 0.3578 ± 0.0221 | 0.3896 |
| 160 | 0.8427 ± 0.2006 | 1.0787 | 0.3193 ± 0.0155 | 0.3256 |
| 240 | 0.8927 ± 0.3176 | 0.6276 | 0.3283 ± 0.0316 | 0.3110 |
| 400 | 0.5345 ± 0.0198 | 0.5462 | 0.3263 ± 0.0321 | 0.3263 |
| 576 | 1.2518 ± 0.0036 | 1.4798 | 0.3246 ± 0.0320 | 0.3026 |

**RMSE vs default GAFF2, on the auditor's own full 576-node reference grids**
(mean-centred, as `ground-truth --info` specifies):

| | guaiacol | 2-fluoroethanol |
|---|---|---|
| MM with driven torsions zeroed | 2.4747 | 1.4969 |
| **default GAFF2** | **1.6293** | **0.9315** |
| shipped default (`shared`, ridge 0.1 / 1e-4) | **1.2587** | **0.3029** |
| `nominal` | 0.6628 | 0.3872 |
| `shared`, ridge off | 0.5087 | 0.1296 |
| the **exported topology** vs the reference | 1.3219 | 0.3029 |
| E_ref span over the grid | 11.19 | 9.76 |

So the shipped configuration buys **23 %** over GAFF2 on the drug-like fragment
(and ships a broken ring) against **67 %** on the small one.

### 3.7 The default figure misreports the fit by 7.9×
`figures/surfaces.png` from a shipped-default run is titled `the 300 sampled
points (RMSE 1.335 kcal/mol, relative)` and its residual panel is titled
**`fit - reference   RMS 10.556 kcal/mol`**. 10.5564 reproduces exactly:
`cli.py:1726-1734` builds the plotted `e_fit` from `blocks[key] = angles[:,
cols]` over the **driven** specs only, so `amber_correction` sees 2 of the 11
`shared` parameter sets and one instance of each instead of two. Evaluated
correctly (`fitting.fitted_energies`, or `amber_correction` over all instance
blocks) the same fit gives 1.3353 = the reported `rmse_train`. The figure is also
unreadable at d=2 — 300 points drawn as ~1-pixel dots on a 4012-px canvas.

### 3.8 Two reported RMSEs that describe different models
`run.json` for `gua_full` carries `rmse_train = 1.2587` and `rmse_cv = 0.5626` —
CV *better* than training by 2.2×, which cannot happen for one model.
`fitting.cv_rmse` never passes `ridge` to `solve_lls`, so the CV number (and
therefore the greedy term search that selects the shipped model) is computed
**without** the ridge that the exported fit uses. Same inversion on `gua_default`
(1.3353 / 0.7370) and `fe_full` (0.3029 / 0.1414).

### 3.9 The documentation omits the project's own CRITICAL finding
`grep -rl` over `docs/` finds **zero** occurrences of `ridge`, `ridge_auto`,
`cancellation`, `integrable`, `sum_abs_pk`, `gradient`, `force`, `dynamics`,
`MD`. The automatic ridge is on by default in the shipping design mode and
materially changes every exported parameter; the cancellation ratio is what §0
calls "the physically meaningful diagnostic"; and `docs/quickstart.md` advertises
`methods.md` as "every knob and its default" while `docs/limitations.md` opens
with "Read this before you trust a number". A referee who reads only `docs/`
cannot learn that the shipped export's gradients were ever in question.

---

## 4. Problems, severity, minimal reproduction, claim affected

1. **`shared` exports quartets that `mm` never zeroed → unfaithful export and a
   destroyed aromatic ring.** **Blocks publication.**
   `python -m parametrizani2 fit --smiles "COc1ccccc1O" --dihedrals "0,1,2,7;2,7,8,16" --out R --workers 3`
   then `python audit/G_export_faith.py R out.json` and
   `python audit/G_ringcheck.py R ring.json` → `rmse_export_vs_fit 0.1801`, ring
   56.97° out of plane, ΔE −11.2 kcal/mol. Structural check with no chemistry:
   `python audit/G_zero_scope_probe.py p.json`.
   Claims: "the force-field export is faithful to 6e-05 kcal/mol"; "the
   type-level zeroing invariant holds per torsion term"; DESIGN 6.1; §0's
   "CONFIRMED IN MD".
2. **`ridge_auto` either fails or costs 2.3–2.9× the accuracy on unseen
   molecules.** **Blocks publication.**
   `python audit/G_ridge_probe.py audit/G_runs/gua_full out.json` (table in
   §3.5); the failure message needs `logging.basicConfig(level=INFO)` to be
   visible.
   Claim: §0 "RESOLVED … costs almost no accuracy"; "dominates `nominal` on two
   of three molecules".
3. **`docs/` never mention the ridge, the cancellation diagnostic, gradients or
   MD.** **Blocks publication** (documentation).
   `for w in ridge cancellation gradient dynamics integrable; do grep -rl "$w" docs/; done`
   → only `cond_warn` is documented.
   Claims: "every knob and its default"; `limitations.md`'s purpose.
4. **`nominal` exports a silently wrong force field (instance multiplicity).**
   **Should fix.**
   `python -m parametrizani2 refit --store audit/G_runs/gua_full/store --design-mode nominal --out N --no-plots`
   then `python audit/G_nominal_export.py audit/G_runs/gua_full N nominal o.json`
   → `rmse_export_vs_fit 2.3502`, `rmse_export_vs_ref 2.4193`, `warnings: []`.
   Claim: "nothing fails silently"; quickstart §7's note on why the export must
   be `shared`.
5. **The default `surfaces.png` reports RMS 10.556 for a fit whose RMSE is
   1.335.** **Should fix.** Any `fit` run on a molecule with more than the driven
   quartets in its inventory; `audit/data/G_figure_fit_bug.json`. Claim:
   quickstart §6.
6. **The ring refusal is dead code in all three places `docs/limitations.md`
   names.** **Should fix.**
   `python -m parametrizani2 fit --smiles "OC1CCCCC1" --dihedrals "1,2,3,4;2,3,4,5" --dry-run`
   → exit 0, silent.
   Claims: "the CLI, the Python API and the notebook all enforce it"; §5's "Two
   fitted torsions in one ring are refused".
7. **CV RMSE is computed without the ridge**, so `rmse_train`/`rmse_cv` describe
   different models and model selection optimises an estimator that is not
   shipped. **Should fix.** Any `shared` run where the ridge engages;
   `fitting.cv_rmse` passes no `ridge` to `solve_lls`. Claim: `run.json`
   "records `rmse_train_kcal_relative`, `rmse_cv_kcal_relative`".
8. **`plot --store` draws nothing; `--which parameters` is a silent no-op.**
   **Should fix.**
   `python -m parametrizani2 plot --store audit/G_runs/gua_full/store --which parameters --out figs`.
   `cmd_plot` tests `wanted("params")` and gates every figure on `gt is not
   None`; `--which` is unvalidated.
9. **No documented way to build a grid, and no GAFF2 baseline, for a new
   molecule.** **Should fix.** `python -m parametrizani2 ground-truth --generate
   guaiacol` cannot be reached. Claim: §7a's "no documented way to build a grid
   for a new molecule" (still open); every "beats default GAFF2" claim, for a
   referee's own molecule.
10. **Row order changes the answer by 0.40 kcal/mol on a drug-like molecule, and
    changes the selected ridge.** **Should fix.** The 576-point curves in §3.6 at
    N=576 (1.2484–1.6523) vs the store-ordered fit (1.2587). Claim: "the same 576
    butanol points reordered give floors spanning 0.0152".
11. **The held-out stopping rule — the one the reports call SOLVED — is
    unreachable from the CLI.** **Should fix.** `grep heldout
    parametrizani2/cli.py` → nothing; `ActiveLoopSettings.heldout = None`. Claim:
    limitation 3 in `SUMMARY.md`.
12. **`--dry-run` green-lights documented-refused configurations.** **Minor.**
    `fit … --zero-scope exact --dry-run` → `stage mm ok`.
13. **`ConvergenceState.n_fits` saturates at `window + 2`.** **Minor.** Any run
    past 7 refits prints `fits=7` forever; `driver.py:1538` vs the `corr_history`
    cap at `driver.py:1676`. No test pins the semantics
    (`tests/test_driver.py:227` only checks the key exists).
14. **`shared` design mode refits the whole molecule from a 2-torsion scan.**
    **Should fix (design).** On guaiacol 8 of 11 exported parameter sets have
    instance angles frozen to ≤ 4° circular sd over 576 points
    (`audit/data/G_instance_circsd_guaiacol.json`) and are still written with PK
    up to 21 kcal/mol. This is the root of items 1 and 2.

## 5. What could not be checked

* **The console script** `parametrizani2 …` — nothing was installed (audit rule);
  only `python -m parametrizani2` was exercised. Auditor H covers it.
* **`--workers 4`**, the quickstart's own example — the audit caps at 3. The
  picklability mechanism is identical, and 3 worked in 5 of 5 runs.
* **`d = 3`, `d = 1`, charged molecules, stereocentres, rings as driven
  torsions.** Both molecules are `d = 2`, neutral, achiral and acyclic in their
  driven bonds.
* **Any claim that needs `benchmarks/**` or `tests/**`** — forbidden to import or
  execute them, so `refit/plot --ground-truth`, `ground-truth --generate`, the
  convergence-study JSON that `plot --convergence` consumes, and every published
  number on butane/butanol/ccssco/acetanilide/glycol are untouched here.
  `ground-truth --list` and `--info butanol` were run once each to test the
  documented command surface; **no number from them is used as a measurement.**
* **MD stability of the exported force fields.** Energy minimisation was run, not
  dynamics. The 56.97° ring pucker and −11.2 kcal/mol are from
  `openmm.LocalEnergyMinimizer`, a weaker and cheaper probe than the project's
  Langevin harness.
* **Whether 1-butanol and ccssco are also unfaithful end-to-end** (the probe says
  they have 2 and 4 exported-but-never-zeroed quartets). Their export error was
  not measured, because that needs their grids.
* **Statistical resolution of the sobol-vs-grid-random default** — 3+2 seeds, not 10.
* **The shared machine ran out of disk at 11:02** (`cp: audit/G_runs/fe_full: No
  space left on device`), which killed the first fluoroethanol grid-completion
  attempt at 188 points; it was re-run when space returned, so `fe_full` is
  complete. Wall times were measured under load average 16–43 and are upper
  bounds, not benchmarks.

## 6. Summary

1. **The §7a repair is general: zero manual fixes to the package were needed** on
   two molecules the project has never seen; `--workers 3`, resume, refit, all
   three export formats and the figures all work.
2. 2-fluoroethanol (9 atoms) is a clean success: GAFF2 **0.9315 → 0.3029**,
   export faithful to **1.1e-04**, converged at **N = 188**, mirror RMS 5e-05.
3. Guaiacol (17 atoms, aromatic) is not: GAFF2 **1.6293 → 1.2587** (23 %), and
   `nominal`, which does not ship, reaches **0.6628**.
4. **The exported topology differs from its own fit by 0.1801 kcal/mol** (claim
   6e-05, target 0.05) and **puckers the benzene ring to 57°, releasing 11
   kcal/mol** under minimisation.
5. Cause, verified structurally on 7 molecules: `shared` exports every inventory
   quartet while `mm` zeroes only driven-central-bond quartets — 9 for guaiacol,
   **7 for the project's own acetanilide**, 0 for butane/glycol/fluoroethanol.
6. **§0's automatic ridge is not "almost free"**: it costs 2.5× on guaiacol and
   2.9× on fluoroethanol, and at 3 of 6 budgets it fails outright, shipping
   max|PK| = 3.2e7 kcal/mol.
7. Every shipped diagnostic reports healthy on the broken guaiacol export
   (cancellation 8.71 < 10, full rank); and `docs/` never mention the ridge, the
   cancellation ratio, gradients or MD at all.
8. `n_starts = 4` **is** enough on this drug-like fragment (mirror RMS 0.0002,
   700× inside the limit); the shipped stopping rule fires on 1 of 2 molecules;
   `cv_tol = 1e-4` is vindicated (9/12 vs 0.01, 12/12 vs 0.05); the alias warning
   works.
9. Still open from §7a: the ring refusal is dead code in the CLI, the API *and*
   the notebook, and there is still no way to build a grid or get a GAFF2
   baseline for a new molecule.
10. New: the default `surfaces.png` reports a residual RMS **7.9× larger** than
    the fit it illustrates (10.556 vs 1.335), `plot --store` draws nothing, CV
    RMSE is computed without the ridge, and row order moves the guaiacol answer
    by **0.40 kcal/mol** (26× the disclosed butanol figure).
