# Auditor H — does the documentation work?

*Authored by auditor H. Transcribed verbatim by the coordinator because the
subagent harness blocks subagent report files. Scripts and raw data were written
by the agent itself: `audit/H_run.sh` (every command, in order, re-runnable),
`audit/H_api_names.py`, `audit/data/H_doc_claims.json`,
`audit/data/H_api_names.json`.*

---

## Scope limits, up front

1. **A from-scratch dependency solve CANNOT be tested here.**
   `docs/installation.md` Step 1 (`conda install -c conda-forge ambertools openmm
   openmmforcefields rdkit parmed ase`) was **not run**: the machine had 6.3 GB
   free at the start and ~195 MB by the end (eight other auditors), and a fresh
   AmberTools + PyTorch + OpenMM solve would not fit. What was tested is the
   **install step** (`pip install -e .` plus the `[plots]`/`[test]` extras) into
   an env that already carries the documented dependencies. **No claim** is made
   about whether that conda line resolves.
2. **`mkdocs build` / `mkdocs serve` could not be run** — `mkdocs`,
   `mkdocs-material`, `mkdocstrings` are absent and installing was forbidden.
   `mkdocs.yml` nav and the `docs/api/` mkdocstrings refs were checked
   **statically** instead (both clean).
3. Env isolation verified: after `pip install -e .`, the shared `pani2-audit`
   env has **no** `parametrizani2` in `bin/` or `site-packages/`.

Setup: `conda create -n pani2-audit-h --clone pani2-audit`; two `git clone -b
audit` checkouts under `/tmp/pani2_h` (one installed, one **never** installed);
`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENMM_CPU_THREADS=1`;
`AMBERHOME=/…/envs/pani2-audit-h`; seeds fixed (`--seed 0`, `PYTHONHASHSEED=0`).

---

## 1. Step table (compact)

| doc + line | command as written | exit | matched doc? | user must guess |
|---|---|---|---|---|
| install:16 | `conda install -c conda-forge ambertools openmm … -y` | **not run** | — | — (no disk) |
| install:26 | `git clone https://github.com/…` | **not run** | — | cloned local `audit` instead |
| install:28 | `pip install -e .` | 0 | yes | nothing |
| install:31 | claim: console script installed | 0 | **yes** — `SUMMARY` §7a "no entry point" is **stale** | nothing |
| install:39/42/45/48 | `pip install torch torchani` / `mace-torch` / `conda install xtb-python` / clone AIMNet2 | **not run** | — | network + no disk |
| install:59 | `pip install -e ".[plots]"` | 0 | yes | nothing |
| install:60/111 | `pip install -e ".[test]"` | 0 | yes | nothing |
| install:61 | `pip install -e ".[docs]"` | **not run** | — | forbidden (mkdocs) |
| install:70, qs:10 | `parametrizani2 info` | 0 | **nearly** — doc omits the `platform` line and `pandas` row | nothing |
| install:75, meth:302 | `parametrizani2 info --defaults` | 0 | yes | nothing |
| meth:303 | `parametrizani2 info --defaults --json` | 0 | yes | nothing |
| install:112 | `pytest -q` | 0 | yes — **908 passed, 20 skipped**, 184 s | nothing |
| install:120 | `pytest -q -m "not slow"` | 0 | yes — **888 passed, 20 skipped, 20 deselected**, 139 s | nothing |
| install:137/138 | `mkdocs serve` / `mkdocs build` | **not run** | — | mkdocs absent |
| qs:18-22, idx:76, cli:14 | `fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol` | 0 | **NO** — 1136 s, **300 pts**, `hard cap on points reached`, **`converged: False`** | that it doesn't converge; `--max-points` (in no doc); that `topology/` holds **amber only** |
| qs:30, cli:15 | `fit … --dry-run` | 0 | **partly** — banner lines verbatim, but doc omits the `output` line + whole `dry run:` block; doc shows `run_butanol/settings.json` though the cmd has no `--out` | real default `--out` is `./pani2_fit` |
| qs:52 (tip) | `python -m parametrizani2 …`, bare never-installed checkout | 0 | **YES — verified for every command on the page** | nothing |
| qs:79-81 | `fit … --out run_butanol --resume` | 0 | **yes** — 12 s, 300→300 pts, identical `RMSE train 0.3791` | nothing |
| qs:88-89, cli:16 | `refit --store run_butanol/store --out refit_symmetric --phase-mode symmetric` | 0 | yes (35 params, train 0.2529) | nothing |
| qs:92 | `refit --store … --out refit_cheap --cv-tol 0.05` | 0 | yes (7 params, train 0.4521) | nothing |
| qs:95-96 | `refit --store … --out refit_full --term-search none` | 0 | yes (91 params, train 0.2344) | nothing |
| qs:105, cli:18 | `ground-truth --list` | **1** | **NO — fails, incl. from the repo root** | that the console script can't reach `benchmarks/`; `python -m` or `PYTHONPATH=.`; then: printed RMSEs ≠ doc's |
| cli:19 | `ground-truth --info butanol` | **1** / 0 via `-m` | values correct; doc never shows output | same workaround |
| qs:116, cli:17 | `refit --ground-truth butanol --out refit_gt` | **1** / 0 via `-m` | **NO** — every number wrong | workaround; 3 undocumented warnings |
| qs:117/140 | `plot --ground-truth butanol --out figs` | **1** / 0 via `-m` | yes once it runs | workaround |
| qs:141, cli:20 | `plot --ground-truth ccssco --out figs3 --slice-dim 2 --n-slices 5` | **1** / 0 via `-m` | yes (adds `slices`) | workaround |
| qs:142, cli:21 | `plot --convergence study.json --which convergence --out figs` | **1** | **NO** — `FileNotFoundError` | **where `study.json` comes from** — no documented command makes it |
| qs:151 | `--which parameters` (doc's figure name) | **1** | **NO** — real token is `params`; `--which` unvalidated, error then misleads | token ≠ doc's table name |
| samp:199 | `fit … --cv-tol 0.05` | — | equivalent to tested `refit --cv-tol 0.05`; not re-run as full fit (cost) | nothing |
| qs:156-199 | §7 Python block, verbatim | **1** | **NO** — `NameError: my_factory` (also `meta`) | `my_factory`, `meta` (contract *is* at `api/cli.md:78-99`) |
| idx:79-97 | quick-example Python block, verbatim | **1** | **NO** — `NameError: points` | `points`, `angles`, `e_ref/e_mm/e_fit` (block is openly elided) |
| samp:97-103 | `alias_report` snippet | 0 | **yes** — `clean False`, message names `n=6` + 24 deg floor | nothing |
| — | `mkdocs.yml` nav (static) | — | **clean** — all 19 targets exist, no page orphaned | — |
| — | `docs/api/*.md` `:::` refs (static) | — | **clean** — 9/9 import; but 3 of 12 pages have **no** block | that `conformers/mm/reference` are prose-only |
| — | all documented API names (`H_api_names.py`) | 0 | **clean — 24/24 resolve, every keyword exists** | — |

### Counts
**32 documented commands/blocks attempted → 9 failed or did not match the doc; 8
of those 9 also require guessing. 11 further commands could not be run here.**

---

## 2. Claims table — doc numbers vs current behaviour

| # | doc:line | doc says | current truth | verdict |
|---|---|---|---|---|
| C-1..3 | qs:110-112 | GAFF2 RMSE **0.0705 / 0.7538 / 3.1982** | **0.0693 / 0.7615 / 2.6769** (= `SUMMARY` §4) | **superseded** |
| C-4/5 | qs:133, samp:130 | baseline **0.7538** | 0.7615 | **superseded** |
| C-6..10 | qs:127-130 | 37 params / 37, 3.34e4 / 0.3254 / 0.3483 / −146583.3330 | **47 / 47, 4.496e4 / 0.2660 / 0.2485 / −146583.7268** | **wrong** |
| C-11 | qs:134 | `nominal` **0.3951** | **0.2997** | **wrong** |
| C-12 | qs:134 | `nominal` **15** params | **15** | current ✓ |
| C-13 | samp:129 | butanol full-grid floor **0.3938** | `SUMMARY` §4: **0.2158**; CLI shared refit prints 0.2660 | **superseded, 3-way inconsistent** |
| C-14 | samp:134, lim:48 | beats GAFF2 at **N=22** | `SUMMARY`:214 median **14.5** (IQR 13-18); old number **withdrawn as censored by `n_min`** | **superseded** |
| C-15 | idx:41, lim:50, samp:135 | 0.1 kcal/mol at median **N=34**, **17x** | `SUMMARY`:215 "match the full-grid fit: **60** (`shared`)", flagged superseded-grid | **superseded** |
| C-16 | samp:136, lim:51 | certify at median **N=234** | measured in `grid-random`; under the shipped `sobol` the default run **never certified inside the 300-pt cap** | **superseded / not reproducible as shipped** |
| C-17 | **meth:163** | `cond_warn` **1e8** | **1000.0** (`info --defaults`; runtime `exceeds cond_warn=1.0e+03`) | **wrong** |
| C-18 | idx:70, meth:49 | unexportable constant **3.5573** | corroborated by `reports/topology_export.md:388`, but **not reproducible from any documented command** (CLI prints −146647.95 / −146675.49) | **unverifiable as documented** |
| C-19 | idx:16-20 | 36/24, 1296/576, 46656/13824 | arithmetic correct | current ✓ |
| C-20 | samp:111-113, banner | 10/20/30, 20/40/60, 30/60/90 | banner matches at d=2 and d=3 | current ✓ *as arithmetic* (see H-5) |
| C-21 | samp:63, lim:63 | alias floor **24** (gaff) / **30** (hopkins) | 24.0 / 30.0 | current ✓ |
| C-22 | samp:78 | `1+5d` → rank **16** | 1+5·3=16 | current ✓ |
| C-23 | samp:210-218 | 8 convergence defaults | **all 8 match** | current ✓ |
| C-24 | methods, ~30 defaults | basis…zero_scope | **all correct** | current ✓ |
| C-25 | meth:237 | butanol zeroing hits **25 of 30** torsions | CLI prints "torsion instances 30" | consistent ✓ |
| C-26 | qs:68-71 | `run.json` keys `rmse_train_kcal_relative`, `rmse_cv_kcal_relative`, `fitted_constant_not_exportable`, rank, condition_number, warnings, terms | **all present by those names** | current ✓ |
| C-27 | install:115 | tests skip cleanly | 20 skipped, 0 failed | current ✓ |
| C-28 | lim:144, wn:30 | v1 reproduced to **5e-11** | needs the project's own v1 code — excluded by audit rules | **not checked** |

---

## 3. Problems by severity (with minimal reproductions)

### H-1 `blocks publication` — the installed console script cannot run **any** `--ground-truth` command, from any directory

```
$ cd /tmp/pani2_h/checkout          # a clean clone — the repository ROOT
$ parametrizani2 ground-truth --list ; echo $?
parametrizani2: benchmarks/ground_truth/ is not importable from here
  (No module named 'benchmarks'); run from a repository checkout.
1
```

The grids **do** ship (3.3 MB of `*_grid.npz` present in a clean clone). Cause: a
console script sets `sys.path[0]` to `bin/`, so cwd is never importable, while
`benchmarks/` is a repo dir, not installed. **The error message is misleading —
the auditor *was* in a repository checkout.** Affects `ground-truth --list`,
`ground-truth --info`, `refit --ground-truth`, `plot --ground-truth` — i.e. all
of quickstart §5 and §6, the "try it without computing anything" on-ramp.
Workarounds `python -m parametrizani2 …` and `PYTHONPATH=. parametrizani2 …`
both work and **neither is documented for this purpose**. Irony:
`quickstart.md:49-52` presents `python -m` as the fallback for the
*non-installed*; in fact it is the only spelling that works for a third of the
page, installed or not. **That tip-box claim itself is TRUE** — every quickstart
command was verified under `python -m` in a second, never-installed clone
(confirmed clean: `import parametrizani2` → `ModuleNotFoundError` before
install).

### H-2 `blocks publication` — every number in quickstart §5's output block is wrong

`python -m parametrizani2 refit --ground-truth butanol --out refit_gt`: params
37→**47**, rank/cond 37, 3.34e4→**47, 4.496e4**, train 0.3254→**0.2660**, CV
0.3483→**0.2485**, constant −146583.3330→**−146583.7268**, baseline
0.7538→**0.7615**. Only `points 576` and "18 instances" survive. The command
also emits **three warnings the doc never shows**, one alarming: *"shared-mode
instance keying is only PARTIALLY verified … on 1-butanol it takes the true
full-grid RMSE from 0.376 to **24.20 kcal/mol**"*, plus `cond 4.496e+04 exceeds
cond_warn=1.0e+03`, plus an automatic `ridge=0.0001`. A reader cannot
distinguish a correct run from a broken one.

### H-3 `blocks publication` — the three `ground-truth --list` RMSEs are stale in the docs

Doc `0.0705 / 0.7538 / 3.1982`; command `0.0693 / 0.7615 / 2.6769`; `SUMMARY` §4
agrees with the **command** and states the pre-2026-11-24 grids "carried 0.005 /
0.472 / 2.144 … Every RMSE published against them is superseded." **The doc is
stale; code and reports are current and agree.** Same stale `0.7538` also at
`quickstart.md:133` and `sampling.md:130`. Corroborated independently by
`ground-truth --info` on all three grids.

### H-4 `blocks publication` — the headline command does not converge, and no doc says so

```
stop reason : hard cap on points reached (max_points=300)
converged   : False
wall time   : 1135.6 s      points usable (ok) : 300
```

Exit 0, 19 min, every documented default. No page warns of this.
`sampling.md:136`'s median `N=234` was measured in **`grid-random`** (stated at
`sampling.md:129`) and the shipped default is **`sobol`** — under which this run
never certified. Compounding: **`--max-points`, the cap that stopped it, is
named in no document**, so a user reading `converged: False` has no documented
lever.

### H-5 `should fix` — the dry-run banner prints guidance the project's own results contradict, and that its own engine ignores

Banner (matches the doc verbatim): `2*d*nmax = 20, 4*d*nmax = 40, 6*d*nmax = 60
(hard minimum / beats GAFF / reliable)`.

* `2*d*nmax=20` as "hard minimum": `SUMMARY` §2 says at `N=2*d*nmax` the forced
  full basis is **rank-deficient in 100% of runs**, and the full basis is
  selectable only at `N ≥ 14/27/39` (`nominal`) and `39/89/64` (`shared`).
  **`shared` ships**, so d=2 needs `N ≥ 89`, not 20.
* **The code contradicts its own banner in the same run:** `n_min (first fit) :
  42` (`n_min_factor` 2.0 × 21 params). The engine won't fit at the 20 it just
  printed as the hard minimum.
* `4*d*nmax=40` as "beats GAFF": `SUMMARY`:214 measures median **14.5** on this
  very molecule — 2.8x below the printed bar — and §2 **withdraws** the old
  "linear in d, 20 at d=2" claim as censored.

### H-6 `should fix` — `--dry-run` catches neither configuration error it is advertised to catch

`quickstart.md:42-47` / `installation.md:103-106`: "a configuration error costs a
**second** rather than an hour."
(a) `--reference totally_bogus_backend --dry-run` → exit 0, prints `stage
reference ok`. Real run → exit 1 `ValueError: unsupported reference backend`, but
**only after antechamber + parmchk2 + tleap**. `--reference` is a free string
with no argparse `choices`.
(b) `fit --smiles "C1CCCCC1" --dihedrals "0,1,2,3;1,2,3,4" --dry-run` → exit 0,
no mention of the ring. Real run → exit 1 `RingPolicyError`, again after tleap.
**Cuts the other way for the coordinator:** the refusal **is alive**, so
`reports/SUMMARY.md` §7a's "**the CLI's ring refusal is dead code** (`in_ring` is
never derived)" is **stale/wrong** — `docs/limitations.md:8-11` is right and the
report is not.

### H-7 `should fix` — `methods.md` asserts it cannot drift from the code, and it has

`methods.md:3-6`: defaults "are read from the dataclasses that own them … so
`info --defaults` and `--help` **cannot drift from the code**." They are
hand-written Markdown, and `methods.md:163` gives `cond_warn` as **`1e8`**
against the real **`1000.0`** — five orders of magnitude on the knob that decides
whether an ill-conditioned fit is flagged. Nearly every `shared` fit run here
tripped 1e3 and would not have tripped 1e8. To the page's credit, ~30 other
defaults on it are all correct (C-24): this is one stale row plus an over-strong
meta-claim.

### H-8 `should fix` — `ridge_auto` changes the fit, is in no doc, and has no CLI flag

Every `shared` fit printed *"`ridge=0.0001` was selected automatically … Set
`ridge_auto=False` to disable"*. `FitSettings.ridge_auto=True`,
`ridge_ladder=(1e-8 … 1.0)` appear in `info --defaults`, but **"ridge" appears
nowhere in `docs/**` or `README.md`** — not in methods.md's "every scientific
knob". There is **no `--ridge`/`--ridge-auto` flag** on any subcommand, so the
message's own advice is unreachable from the CLI. Also undocumented:
`cancellation_warn` 10.0, `cancellation_severe` 100.0, `instance_keying_tol_deg`
1.0, `verify_instance_keying` raise, `term_priority`, `v1_max_terms`.

### H-9 `should fix` — quickstart §3's tree promises topologies the defaults don't write

`quickstart.md:63` says `topology/` holds "AMBER / GROMACS / OpenMM". Default
`--formats` is `['amber']` (confirmed in `settings.json`); after the headline run
`topology/` contains exactly `amber/`. GROMACS/OpenMM need `--formats
amber,gromacs,openmm`, never shown. Everything else in the tree is accurate and
`run.json` matches its documented keys exactly.

### H-10 `should fix` — `plot --convergence study.json` cannot be run from the docs

`study.json` is absent from a clean clone and **no documented command produces
it**; only `plot --help` names `benchmarks/preliminary_convergence.py --json`,
which no doc page mentions. So the `convergence` figure — the one
`quickstart.md:152` advertises as carrying the GAFF2 markers and the
`2/4/6*d*nmax` guidelines — is **unreachable from the documentation**.

### H-11 `should fix` — the figure table's names are not the `--which` tokens, and `--which` is unvalidated

`quickstart.md:151` says `parameters`; the token is `params`. `--which
parameters` → exit 1 with *"nothing to plot … add `--ground-truth`"* — advice to
add a flag that **was** supplied. No argparse `choices`, no "unknown figure"
error. `--which params` works and writes `parameters.png`, which is exactly how
the doc went wrong.

### H-12 `should fix` — reference-backend names disagree three ways

`methods.md:195-202` lists `ani2xr_snn, ani_mbis, wb97m_d3, b97_3c` (absent from
`--help`); `fit --help` lists `aimnet2` (absent from methods.md's value table);
the runtime error reveals 14 supported, including **`gfn2xtb` and `torchani`
which appear in neither**. Combined with H-6a (no validation until after prep), a
user who copies a name from methods.md pays for antechamber before finding out.

### H-13 `minor` — three "API Reference" pages have no generated API

`docs/api/conformers.md`, `mm.md`, `reference.md` have **no** `:::` block (the
other nine each have one, all importing cleanly). `index.md:118-120` and
`mkdocs.yml:53-55` list all three under API Reference, so a reader wanting
`make_geometry_source` / `make_reference_engine` / `make_mm_engine` signatures
gets prose only.

### H-14 `minor` — 40 CLI options appear in no document, in either spelling

**No documented option is missing from the CLI** (0 of 24 doc spellings absent
from `--help` — genuinely clean). The reverse: of 96 CLI options, **40 appear
nowhere in `docs/**`/`README.md` under flag *or* underscore name**. The ones that
bite: `--max-points` (stopped the headline run), `--overwrite` (mitigated — the
refusal message names both `--resume` and `--overwrite`), `--workers` (discussed
only as the Python field `n_workers`), and critically
**`--conv-tol`/`--conv-window`/`--conv-grid-step`/`--conv-cv-tol`/`--no-require-cv`/`--no-window-reset`**
— `sampling.md:210-218` documents these only as `tol_kcal`, `window`,
`grid_step_deg`, `cv_tol_kcal`, `require_cv`, `reset_window_on_term_switch`;
**none of the six names matches its flag**, so getting from that table to a
command line is pure guesswork. Also `--n-min`, `--n-min-factor`, `--sdf`,
`--npz`, `--net-charge`, `--mm-force-constant`, `--mm-tolerance`, `--opt-steps`,
`--idivf`, `--model-selection`, `--holdout-frac`, `--fit-seed`, `--grid-step`,
`--conformer-strategy`, `--warm-step`, `--warm-start-hint`, `--dpi`,
`--plot-format`, `--log-level`, `--export-prefix`, `--baseline-frcmod`,
`--charges-file`, `--limit`, `--gt-dry-run`.

### H-15 `minor` — `installation.md:80-101`'s "healthy output" omits the `platform` line and `pandas` row the command prints.

### H-16 `minor` — the sampling-default contradiction, resolved

**The code's default IS `sobol`**: `parametrizani2/sampling.py:365` (`mode: str =
"sobol"`), confirmed by `info --defaults` (`mode sobol`) and `fit --help`
("sobol (DEFAULT since pre-audit item 8)"). `FitSettings.cv_tol = 1.0e-4`
(`types.py:410`; `info --defaults` → `0.0001`).

* `docs/sampling.md:22` — says `sobol`. **Correct.**
* `reports/SUMMARY.md` §7 item 10 — says `sobol`. **Correct.**
* `reports/CHANGES_PRE_AUDIT.md:197` — "**NOT DONE** … so **the defaults are
  unchanged** … `grid-random` and `cv_tol=1e-4` still ship." **Half wrong:**
  `grid-random` does **not** ship; `cv_tol=1e-4` does.

So there is **no docs-vs-code problem** here; the only false statement is that
one report line — and it matters because it is the line a reader uses to decide
what shipped. Downstream science effect: `sampling.md`'s whole stopping table
(N = 22/34/234, C-14..16) was measured in `grid-random`, **no longer the
default**, so the page's most load-bearing table does not describe the shipped
configuration.

### H-17 `minor` — `limitations.md:36` vs the project's own §7a

The heading "**`n_starts` is validated at `d = 2`, not at `d = 3`**" and "Above
`d = 2` the default is a reasonable guess" are overtaken by `SUMMARY` §7a:
"**`n_starts = 4` is not enough on a drug-like fragment** … the acetanilide grid
**fails the mirror-symmetry guard at 0.4805 kcal/mol RMS** (limit 0.178, max
3.121)" — and **acetanilide is `d = 2`**. Not re-measured here; reported as doc
and report disagreeing, the report being newer.

---

## 4. The honest bottom line

A competent new user **can** get from a clean clone to a fitted force field for
their own molecule using only the docs — install works, `info` works, the
headline `fit` completes with exit 0 and writes `fitted.frcmod`,
`updated.frcmod`, a rebuilt AMBER topology, two figures and a `run.json` whose
keys are exactly what the quickstart promises, and `--resume` genuinely repeats
no chemistry. The Python API is accurate at the name level (24/24 identifiers and
every documented keyword exist), and the full suite passes (908 passed / 20
skipped). The pipeline is real and the docs are mostly honest about it. But the
user stops in four places, in order. **First**, at `quickstart.md` §5 — the
no-compute on-ramp — because every `--ground-truth` command fails with the
documented console script from every directory, and the fix is nowhere on the
page. **Second**, at that section's output block, where all six numbers differ
from what they see and three loud warnings appear that the doc never mentions, so
they cannot tell a good run from a broken one. **Third**, at the end of their own
19-minute headline fit, which reports `converged: False` / `hard cap on points
reached` — a cap whose flag is in no document. **Fourth**, at the `convergence`
figure and at any knob named only by its Python field (`tol_kcal`, `window`,
`cv_tol_kcal`), unreachable from a command line without reading `--help`. None of
the four is a science bug; all four are documentation not re-run after the
2026-11-24 grid rebuild and the `sobol` default change. Notably `--help` is in
better shape than the prose: current on `sobol`, current on `cv_tol`,
self-documenting on `--resume`/`--overwrite`.

---

## 5. What could not be checked

1. **A fresh dependency solve** (`installation.md` Step 1) — not testable here:
   6.3 GB free at start, ~195 MB by the end; AmberTools + PyTorch + OpenMM would
   not fit. The *install step* was tested, not the solve.
2. **`mkdocs build` / `mkdocs serve`** and `pip install -e ".[docs]"` —
   mkdocs/mkdocs-material/mkdocstrings absent, instructed not to install. Nav +
   `:::` refs checked statically instead (both clean).
3. **Optional backends** — `pip install mace-torch`, `conda install xtb-python`,
   `git clone AIMNet2` (network + no disk). So the `mace`/`xtb`/`aimnet2` paths
   are unexercised; only `ani2x` was actually run.
4. **`git clone` from GitHub** — used the local `audit` branch.
5. **The Colab notebook** (`quickstart.md:208-213`,
   `installation.md:123-127`) — not runnable here.
6. **The v1 `5e-11` regression** (`limitations.md:144`, `whats-new.md:30`) —
   needs the project's own v1 comparison code, excluded by the audit rules.
   (Auditor A checked the underlying claim independently.)
7. **`sampling.md:199`'s `fit --cv-tol 0.05`** as a *full* fit — not re-run
   (another ~19 min); the equivalent `refit --cv-tol 0.05` was run.
8. **The `3.5573` unexportable constant** — corroborated in
   `reports/topology_export.md:388` but **not reproducible from any documented
   command's output**; flagged unverifiable-as-documented rather than wrong.

**Methodological caveat the auditor owed the coordinator:** two early results in
the session were *false* failures — a zsh loop where unquoted `$flags` is not
word-split made three `refit --store` spellings and three `info`/`ground-truth`
invocations look broken. All six were re-run individually and **all pass**; the
table above reports the individual runs. `audit/H_run.sh` is `/bin/sh` with
literal flags to prevent a repeat. So: **all four documented `refit` spellings
exist and work**, `plot --ground-truth` works, and `reports/SUMMARY.md` §7a's
"three documented CLI spellings had no counterpart" is **stale**, as is its "no
entry point".

**Disk left behind: 0 bytes.** `/tmp/pani2_h` (70 MB: both clones, all run
outputs) deleted in full. Deliverables under `audit/` ~37 KB. The conda env
`pani2-audit-h` was deliberately **left in place** for the owner (hardlinked
clone, negligible disk).

---

## Summary

1. 32 documented commands/blocks run; **9 failed or didn't match the doc**; 11
   couldn't be run here (no disk for a conda solve; mkdocs absent by instruction).
2. **Blocks publication:** the installed console script cannot run *any*
   `--ground-truth` command, even from the repo root — a third of the quickstart.
   `python -m` is the only working spelling, documented for a different reason.
3. **Blocks publication:** every number in quickstart §5's output block is wrong
   (37→47 params, 0.3254→0.2660, 0.3483→0.2485, −146583.3330→−146583.7268) plus
   three undocumented warnings.
4. **Blocks publication:** `ground-truth --list` prints `0.0693 / 0.7615 /
   2.6769`; the doc prints `0.0705 / 0.7538 / 3.1982`. Docs stale; code and
   `SUMMARY` §4 agree.
5. **Blocks publication:** the headline `fit` does **not** converge — 300 pts,
   19 min, `hard cap`, `converged: False` — and `--max-points` is in no doc.
6. **Should fix:** the banner's `2*d*nmax` "hard minimum" is contradicted by
   `SUMMARY` §2 (full basis selectable only at N ≥ 89 in the shipped `shared`)
   and by the engine's own `n_min = 42`.
7. **Should fix:** `--dry-run` catches neither a typo'd `--reference` nor the ring
   refusal, both only after tleap — refuting "a configuration error costs a
   second". (The ring refusal **is** live, so `SUMMARY` §7a's "dead code" is
   stale.)
8. **Should fix:** `methods.md` claims its defaults "cannot drift from the code"
   and has — `cond_warn` `1e8` vs the real `1000.0`; and `ridge_auto`, which
   altered every fit run here, is in no doc and has no CLI flag.
9. The default **is** `sobol` with `cv_tol=1e-4`; docs, `--help` and `SUMMARY` §7
   agree. Only `CHANGES_PRE_AUDIT.md:197` is wrong — and it matters because
   `sampling.md`'s stopping numbers were all measured in the now-non-default
   `grid-random`.
10. Clean results worth recording: 24/24 documented API names and keywords
    resolve; `mkdocs.yml` nav and all 9 mkdocstrings refs valid; `run.json` keys
    match; `--resume` repeats no chemistry; ~30 of methods.md's defaults correct;
    `pytest -q` passes 908; the `python -m` tip-box claim is TRUE.
