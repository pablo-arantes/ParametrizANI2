## Finding G — the whole pipeline on two molecules the project has never seen

**This check produced the single most consequential finding of the audit, and
also the project's clearest pass.**

The molecules: **2-methoxyphenol (guaiacol)** `COc1ccccc1O` (17 atoms, d=2,
`ca` in both driven quartets, two heteroatoms on one ring) and
**2-fluoroethanol** `OCCF` (9 atoms, d=2, the **first fluorine in the project**).
Both verified absent from `benchmarks/`, `reports/`, `tests/`, `docs/`,
`DESIGN.md`, `notebooks/` and `reference/` by grep, with the repo's complete
SMILES inventory enumerated as evidence. G declined the brief's cheap 30-deg
budget and ran both on the **shipped 15-deg default** — 576 nodes, 2,304 ANI-2x
optimizations each, **zero failures in 1,152 nodes** — which removes aliasing as
an explanation for everything it found.

**The §7a repair is general, and that is a real pass.** Fixes needed inside
`parametrizani2/` to run the documented pipeline on two unseen molecules:
**zero**. `--dry-run`, fit, `--resume` (recomputed nothing), all three documented
`refit` spellings, all three export formats and both figures ran unmodified;
`--workers 3` never failed in 4,752 reference optimizations; the alias warning
fires at 30 and 60 deg naming both the lost periodicity and the 24-deg floor;
the sampler's four documented guarantees all hold. **Fluoroethanol is a clean
success**: GAFF2 0.9315 → **0.3029** (3.1x), export faithful to **1.09e-04**,
mirror RMS 5.5e-05, and the shipped stopping rule **converged at N = 188**.

**But guaiacol breaks the export, and the mechanism is structural.** `shared`
mode fits — and `update_frcmod` writes a DIHE record for — **every quartet in the
torsion inventory**, while `mm.py` zeroes only quartets whose **central bond
type** is driven. A frcmod record *replaces* the `gaff2.dat` value, so every
quartet in the first set but not the second has its default GAFF2 torsion
silently removed from the exported force field while `E_MM` still contained it —
**DESIGN 6.1's stated failure mode, verbatim**. Counted structurally, with no
chemistry, on seven molecules:

| molecule | inventory quartets | `zero_targets` | **exported but never zeroed** |
|---|---|---|---|
| butane / glycol / fluoroethanol | 3 / 5 / 6 | 3 / 5 / 6 | **0** |
| 1-butanol | 9 | 7 | 2 |
| ccssco | 9 | 5 | 4 |
| **acetanilide** (the project's own) | 13 | 6 | **7**, incl. `ca-ca-ca-ca` |
| **guaiacol** | 11 | 2 | **9**, incl. `ca-ca-ca-ca` |

On guaiacol all nine have instance angles **frozen** across the 576 sampled
points (circular sd 0.50–3.95 deg) — unidentifiable columns, exported anyway
with PK up to 21 kcal/mol. The consequences, at an alias-free step with the
shipped auto-ridge engaged and **every shipped diagnostic reporting healthy**:

* the exported topology differs from its own fit by **0.1801 kcal/mol** — 3.6x
  *outside* the 0.05 target and 3,000x the published 6e-05;
* the exported force field **puckers the benzene ring to 56.97 deg out of plane,
  releasing 11.2 kcal/mol**, under plain minimisation, where default GAFF2 stays
  at 0.009 deg. `ca-ca-ca-ca` is exported as n=1 PK 21.37 phase **270 deg** plus
  n=2 PK 8.77 phase **90 deg**, against GAFF2's n=2 PK 3.625 phase 180 — a phase
  that makes the planar ring a point of **maximum** torque;
* 32.5 kcal/mol of `PK*|sin PHASE|` across 29 terms (0.032 for fluoroethanol,
  exactly 0.000 for either molecule in `nominal`);
* **the cancellation ratio after the ridge is 8.71 — inside the "healthy" band**,
  so §0's "physically meaningful diagnostic" passes on a force field that
  destroys the molecule.

**Acetanilide carries the same 7-quartet mismatch including `ca-ca-ca-ca`**, so
the project's own unseen molecule already has this defect — and G argues it is a
better explanation of acetanilide's "runs ~16% too hot" than the 30-deg aliasing
the project settled on, since the 24-deg rebuild removed the aliasing and the
molecule still ran hot. (Auditor M then showed the "too hot" verdict is itself an
equilibration artefact, so this specific inference is now moot; the export defect
is not.)

**§0's automatic ridge does not hold up out of sample** (*blocks publication*).
Where it engages it costs **2.3–2.9x** the accuracy, not "almost no accuracy"
(guaiacol 0.5087 → 1.2502; fluoroethanol 0.1296 → 0.3699). Where it does not, it
leaves the §0 pathology in place: at 3 of 6 guaiacol budgets it reports
`ridge_auto could not make this fit integrable: the cancellation ratio is
4035338` — **at INFO level** — and ships `max|PK| = 31,878,690 kcal/mol`. The
user chooses between an unusable force field and one 2.5x less accurate, and
`run.json` does not record which happened. A side effect: the shipped convergence
curve is **non-monotone**, ~2.4x worse at N=576 than at N=400, purely because the
ridge engages at the larger budget. On guaiacol `shared` also **loses to
`nominal` by 0.60** (1.2587 vs 0.6628) — while `nominal`'s own export is off by
2.3502 and scores *worse than doing nothing*, with `"warnings": []`. So on this
molecule **neither design mode exports a usable force field**, and nothing says
so.

Net accuracy delivered: **23%** over GAFF2 on the drug-like fragment (shipping a
broken ring) against **67%** on the small one.

Further findings: the default `surfaces.png` reports a residual **RMS 10.556 for
a fit whose RMSE is 1.335** (7.9x), because `cli.py` builds the plotted `e_fit`
from the driven specs only — G reproduced 10.5564 exactly and showed the correct
evaluation gives 1.3353; `rmse_train` and `rmse_cv` describe **different models**
(CV better than training by 2.2x, because `fitting.cv_rmse` never passes `ridge`
to `solve_lls`, so model selection optimises an estimator that is not shipped);
**row order moves the guaiacol answer by 0.404 kcal/mol — 26x the disclosed
butanol figure** — and changes the selected ridge on fluoroethanol; the **ring
refusal is still dead code in all three places `docs/limitations.md` claims
enforce it**; `plot --store` draws nothing and `--which parameters` is a silent
no-op; the **held-out stopping rule the reports call SOLVED is unreachable from
the CLI** (`ActiveLoopSettings.heldout=None`, zero `heldout` hits in `cli.py`);
there is still no way to build a grid or obtain a GAFF2 baseline for a new
molecule, which is **blocking for the headline claim on anyone else's molecule**;
and `docs/` contains **zero** occurrences of `ridge`, `cancellation`,
`integrable`, `gradient`, `dynamics` or `MD`.

Confirmed in the project's favour: `n_starts = 4` **is** enough on this drug-like
fragment (mirror RMS 0.000243, **700x inside** the 0.178 limit), refuting
"`n_starts = 4` is not enough on a drug-like fragment" as a general statement;
`cv_tol = 1e-4` is vindicated (9/12 cells vs 0.01, 12/12 vs 0.05); `4*d*nmax`
reliably beats GAFF2 on both molecules; and `branch_gap` is a faithful flag even
though nothing consumes it.

## Finding H — does the documentation work?

**32 documented commands and code blocks were run; 9 failed or did not match the
doc, and 8 of those 9 also require the reader to guess something.** Eleven more
could not be run here (no disk for a fresh conda solve; mkdocs absent by
instruction) — H states both limits rather than estimating around them.

Four blocking defects, in the order a new user meets them:

1. **The installed console script cannot run any `--ground-truth` command, from
   any directory** — including the repository root, where the error message tells
   you to go. A console script puts `bin/` on `sys.path[0]`, so cwd is never
   importable and `benchmarks/` (a repo directory, not an installed package) is
   unreachable. That kills all of quickstart §5–§6, the project's
   "try it without computing anything" on-ramp. `python -m parametrizani2` and
   `PYTHONPATH=.` both work and neither is documented *for this purpose*.
2. **Every number in quickstart §5's output block is wrong**: 37 → **47**
   params, cond 3.34e4 → **4.496e4**, train 0.3254 → **0.2660**, CV 0.3483 →
   **0.2485**, constant −146583.3330 → **−146583.7268**, baseline 0.7538 →
   **0.7615**. Only `points 576` survives. The command also emits **three
   warnings the doc never shows**, one of which announces a 24.20 kcal/mol
   failure mode — so a reader cannot tell a correct run from a broken one.
3. **`ground-truth --list` prints `0.0693 / 0.7615 / 2.6769`; the doc prints
   `0.0705 / 0.7538 / 3.1982`.** Here the code and the reports are current and
   agree; only the docs are stale.
4. **The headline `fit` command does not converge**: 300 points, 19 minutes,
   `hard cap on points reached`, `converged: False`, exit 0 — on every documented
   default, with no page warning of it. And **`--max-points`, the cap that
   stopped it, is named in no document**, so the reader has no documented lever.

Also *should fix*: the `--dry-run` banner prints `2*d*nmax = 20 (hard minimum)`
which the project's own §2 contradicts (the full basis is selectable only at
N ≥ 89 in the shipped `shared` mode) **and which the engine itself ignores in the
same run** (`n_min (first fit): 42`); `--dry-run` catches **neither** of the two
configuration errors it advertises (a bogus `--reference` and the ring refusal
both pass, then fail only after antechamber and tleap, refuting "a configuration
error costs a second rather than an hour"); `methods.md` asserts its defaults
"**cannot drift from the code**" and gives `cond_warn` as `1e8` against the real
`1000.0`; **`ridge_auto` — which altered every `shared` fit H ran — appears
nowhere in `docs/`** and has no CLI flag, so the message's own advice ("set
`ridge_auto=False`") is unreachable; the figure table's name `parameters` is not
the `--which` token (`params`) and `--which` is unvalidated; reference-backend
names disagree three ways between `methods.md`, `--help` and the runtime; and
`plot --convergence study.json` cannot be run at all because **no documented
command produces `study.json`**.

**H also refuted three of the project's self-criticisms, in the project's
favour**: the console script **does** exist (`SUMMARY` §7a's "no entry point" is
stale), **all four documented `refit` spellings work** ("three documented CLI
spellings had no counterpart" is stale), and the **ring refusal is alive** at the
API level, so §7a's "dead code" is wrong as a blanket statement — though G then
showed it is indeed dead *from the CLI*, because `in_ring` is never derived
there, so `docs/limitations.md`'s "the CLI, the Python API and the notebook all
enforce it" remains false. H also disclosed, unprompted, that two of its own
early "failures" were a zsh quoting artefact in its own harness, re-ran all six
individually, and reported the corrected results — the kind of self-correction
the rest of this audit should be judged against.

Clean results worth recording: **24/24 documented API names and every documented
keyword resolve**; `mkdocs.yml`'s nav and all nine mkdocstrings references are
valid; `run.json`'s keys are exactly as promised; `--resume` genuinely repeats no
chemistry; ~30 of `methods.md`'s defaults are correct; and `--help` is in better
shape than the prose (current on `sobol`, current on `cv_tol`).

## Finding M — the §0 headline: ridge, MD stability, aliasing, populations

M calibrated its instrument before using it: its OpenMM BAOAB harness reproduces
the project's **recorded node forces to every printed digit** on all nine legs,
and at the project's own 0.5 ps equilibration its 12-replica means reproduce the
published 48-replica means. That calibration is what makes the following finding
a measurement rather than a disagreement.

**M1. The aliasing audit reproduces exactly, and the rule is right.** butane /
butanol / ccssco **exactly 0.0000**; glycol **0.0012** (torque 0.0070);
acetanilide 30 deg **2.4543, torque 14.7257** — the only real case. The general
rule (`n*h ≡ 0 mod 180`) was verified against *measured* design-matrix ranks at
15/20/24/30/36/40/45/60 deg in d=1 and d=2, and DESIGN 3.9's identifiable-
dimension column is correct at every step it lists. The `n=6` collapse
16.5308 → 1.0376 reproduces. **One sub-claim fails**: item9c §3's "the 10–16
kcal/mol `n=6` terms were an artefact of the alias" — the same alias-free 24 deg
step at **8 starts puts 13.65 kcal/mol back into `n=6`** (max 4.58), so the
amplitude is not an alias artefact. And "zero at every node, so neither fitted
nor scored" is misleading: because the design matrix uses *achieved* angles, that
content carries RMS **0.0745** and range **0.338** kcal/mol on the real grid,
9.5% of the floor it is compared to.

**M2. `cancellation_ratio` is not a well-defined property of the force field —
and this is the most important negative result in M's scope** (*should fix*).
Splitting each exported line into two lines that sum to it exactly leaves the
potential **bit-identical (≤7e-11 kcal/mol)** while driving the shipped butanol
ridge export from **clean (4.83) → warn (14.49) → SEVERE / "NOT INTEGRABLE"
(487.8) → 4,835**. It also moves with `n_starts` (9.42 at 4 starts vs 4.06 at 8,
crossing the threshold) and with the geometry set. Empirically it has **one false
negative — acetanilide ridged at 9.63, no warning, the project's own declared
failure — and three false positives** on faithful exports. So §0's "the
physically meaningful diagnostic is not the condition number at all but the
cancellation ratio" does not survive: it separates "non-integrable" from "fine",
not "faithful" from "unfaithful". Auditor G independently found the same
diagnostic reading 8.71, "healthy", on a force field that destroys a benzene
ring, and auditor A found force magnitude is not predicted by it either
(ccssco raw: 204 kcal/mol/Å at a ratio of 18.2).

**M3. Every "runs N% too hot" MD verdict is an artefact of the 0.5 ps
equilibration** (*blocks publication*). Sweeping only the equilibration length,
paired on the replica seed:

| leg (minus GAFF2, K) | 0.5 ps (the project's) | 2 ps | 5 ps | 10 ps |
|---|---|---|---|---|
| acetanilide 30 deg ridged | **+38.1 (t = +7.02)** | +15.5 | **+4.9 (t = +0.94)** | +2.7 |
| acetanilide 30 deg raw | +43.5 (+6.40) | +11.1 | −0.3 | +5.9 |
| acetanilide 24 deg / 8 starts ridged | +5.3 (+0.77) | +2.1 | +2.2 | +2.0 |
| ccssco raw | **402.6 K (1.34x target)** | 319.0 | **291.6 K (0.97x)** | 297.0 |

The cause is measured: the stored node geometry is **not a stationary point of
the exported potential** — which is the project's own §7 item 9 — so the run
releases that strain. At a 1 K target the successive 5 ps windows for acetanilide
30 deg ridged are **91.3, 1.6, 0.94, 1.11, 1.13, 1.03 K**, and **0.87 K from the
start if the geometry is minimised first**. GAFF2 is also unequilibrated at
0.5 ps but by only ~13 K against the fitted legs' 25–44 K, so **the protocol is
biased against the fitted exports**. Casualties: "acetanilide FAILS and the ridge
does not fix it"; "ccssco runs 42% too hot"; the −12.2 K / 8-of-48 → 1-of-48
improvement; and therefore **"RESOLVED by adding starts" and "it takes an
alias-free step *and* enough starts" as MD results**. The model-level half of the
alias story (M1) stands on its own. M also notes "at 1 K it runs at mean 5.9 K,
so its gradients are slightly rougher" is a start-geometry transient, not
roughness.

**M4. The catastrophic failure is real, and independently confirmed.** 12 of 12
replicas of the unregularised `shared` export blow past a 6000 K cap for
butanol, butane **and** glycol, at 1, 100 and 300 K, at both equilibration
lengths. 3.9299988e12 K at a 1 K target and a bond strained by 18.76% both
reproduce. So §0's central alarm is sound; it is the *repair's* MD vindication
that does not hold.

**M5. The population comparison reproduces — for a force field §0 forbids**
(*should fix*). GAFF2's **0.1718 bits / 0.4348 TV** reproduce **exactly** with
M's own binning, entropy and Boltzmann weights, and the ANI-2x reference surface
re-evaluates to **2.5e-7 kcal/mol RMS**. But §1a's 0.0226 bits belongs to the
**non-integrable** reference fit; the **shipped** ridge export gives **0.0345
bits / 0.1637 TV**, i.e. **5.0x** better than GAFF2, not 7.6x. §1a also states
**no temperature** (JSD(GAFF2) is 0.301 at 200 K and 0.075 at 500 K, so the
claim is temperature-dependent and the number is unanchored) and drops the source
fragment's own Jacobian/vibrational caveat.

**M6. Provenance.** DESIGN §3.8a's cancellation table has **six wrong cells**
(including the 7.10 that should be 6.83 — the coordinator's 11.3b, now confirmed
twice from committed JSON and from the frcmod). **The butane auto-ridge row
(0.0170 / λ 1e-7 / 9.39) has no committed frcmod and no committed JSON anywhere**
— one third of the table that resolves the project's central tension is
unverifiable. §0's ridge table mixes configurations (`nominal` butanol 0.2997 is
the index-zeroing floor while the committed `nominal` export scores 0.3567 on the
same nodes, so "dominates `nominal`" rests on a 0.032 margin between
differently-configured fits — auditor A reached the same conclusion from the
other side). item9c's summary box claims "0/48 out of band" for both 24/8 legs;
the `fitted` leg is **1/48**.

**And a correction in the project's favour**: every 48-replica statistic
recomputes **to the last digit** from the committed per-replica data, the mirror-
repair claims all reproduce exactly (including that the repair really was *not*
applied), and the settings blocks are identical across legs in every committed MD
JSON — so there is no confound there. M's verdict on the disclaimer is worth
quoting: **the fragments are better evidenced than their own "no hand-back
review" caveat suggests.** What they are not is correctly *interpreted*.
