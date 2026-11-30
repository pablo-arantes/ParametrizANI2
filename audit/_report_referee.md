## What I would not yet tell a referee

Ordered by how badly it would go if a referee found it first. Everything here is
measured; where an auditor could only bound or hypothesise, it says so.

**1. That the reported floors are floors.** Three independent lines land on the
same place. The "fully consistent `shared`" configuration pairs an `E_MM`
computed at a **re-minimised geometry the grids do not ship** with a design
matrix built on the geometry they do (A-P1): target error sd 0.049 / 0.126 /
0.0008, which for butane is **5.4x the 0.0092 floor it measures**. The
ground-truth noise on the *fitted* surface `delta = E_ref - E_MM` is **0.38 for
ccssco, not the published 0.1248**, and **>= 0.73 for acetanilide against a
0.7806 floor** — 94% (C-2.2, C-2.3), proved for acetanilide **by construction**:
one committed node is **5.4934 kcal/mol too high**, and both the mirror guard and
the hysteresis check are structurally blind to it. And §4's own sentence — "the
reference carried more target-dependent error than the quantity it was measuring,
so those floors bounded nothing" — applies again, to the grids that replaced the
ones it was written about. The project would have to either rebuild `E_MM`
mirror-consistently, or restate every floor with an error bar of its own
measurement.

**2. That the export is faithful to 6e-05 kcal/mol.** It is 1.3e-03 for the
reference configuration (A-P2, all of it 4-decimal `PK`/`PHASE` text), and on a
molecule with aromatic torsions off the driven bonds it is **0.1801 — outside the
0.05 target** (G). The mechanism is structural, not numerical: `shared` writes a
frcmod record for **every** inventory quartet while `mm.py` zeroes only
driven-central-bond quartets, and a frcmod record *replaces* the `gaff2.dat`
value. Counted with no chemistry at all: **9 such quartets for guaiacol, 7 for
the project's own acetanilide** (including `ca-ca-ca-ca`), 4 for ccssco, 2 for
butanol, 0 for butane/glycol/fluoroethanol. This is DESIGN 6.1's stated failure
mode occurring while DESIGN 6.1's runtime check passes.

**3. That the exported force field is usable.** The guaiacol export **puckers
benzene to 57 degrees and releases 11.2 kcal/mol under plain minimisation**,
where GAFF2 stays at 0.009 — because `ca-ca-ca-ca` is exported at phases of 90
and 270 degrees, which makes the planar ring a point of maximum torque. Every
shipped diagnostic reports healthy on it (cancellation 8.71, full rank).

**4. That the cancellation ratio is "the physically meaningful diagnostic".**
Splitting each exported line into two lines that sum to it leaves the potential
**bit-identical to 7e-11** while driving the ratio from 4.83 to **4,835**, clean
to "NOT INTEGRABLE" (M-F2). It also moves with `n_starts` and with the geometry
set, has a **false negative on the project's own declared failure** (acetanilide
ridged, 9.63, no warning) and three false positives, and does not predict force
magnitude (ccssco raw: 204 kcal/mol/Å at a ratio of 18.2). It separates
non-integrable from fine, not faithful from unfaithful.

**5. That the ridge resolved §0.** It reproduces exactly on the three
calibration molecules (A), and then: its **λ is selected by row order** — 2 of 10
permutations give butane no penalty at all, 4 of 10 acetanilide (A-P3), so the
published butane "tie with `nominal`" holds only at `random_state = 0`; it costs
**2.3–2.9x the accuracy** on two unseen molecules and **fails outright at 3 of 6
budgets** on one, shipping `max|PK| = 3.2e7` (G); and its MD vindication is an
equilibration artefact (below). The accuracy ranking it is sold on is also
unresolved: butane's 0.0001 and ccssco's 0.0660 are both inside the
ground-truth noise (C), and the `nominal` column of that table is
index-level zeroing while the `shared` column is type-level (A-P5, M-F4c), so
"dominates `nominal`" rests on a 0.032 margin between differently configured
fits.

**6. Any "runs N% too hot" MD verdict.** Every one is an artefact of the 0.5 ps
equilibration (M-F1). Paired on the replica seed, acetanilide 30 deg ridged goes
from **+38.1 K (t = +7.02)** at 0.5 ps to **+4.9 K (t = +0.94)** at 5 ps; ccssco
raw from **402.6 K** to **291.6 K, i.e. 0.97 of target**. The cause is measured:
the stored node geometry is not a stationary point of the exported potential —
the project's own §7 item 9 — and GAFF2 is unequilibrated by only ~13 K against
the fitted legs' 25–44 K, so **the protocol is biased against the fitted
exports**. This takes with it "acetanilide FAILS and the ridge does not fix it",
"ccssco runs 42% too hot", the −12.2 K / 8-of-48 → 1-of-48 improvement, and
therefore **"RESOLVED by adding starts"** and **"it takes an alias-free step *and*
enough starts"** as MD results. What survives, independently confirmed: the
unregularised export really does destroy the molecule (12/12 replicas, three
molecules, three temperatures), and the model-level aliasing story.

**7. "Points to beat GAFF2" and "points to match the full-grid fit", as
headlines.** The crossing is real and the fits are not saturated (D), but 14.5 is
the best of four cells and the shipped `shared` mode needs 16–18; the quoted min
of 10 is cell-selected where another published cell has 7; the §2 caveat
misdescribes its own number; "d=3 not yet re-measured" is false; **258 is a
survivor median** (11 of 20 runs never reached it, and 7 of 8 of the audit's own
seeds never do in 360 points); the saving range should be **7.9–40x**, not 17–40x;
and the ratio is an **oracle** quantity — the achievable budget gives 2.9x and
26x, not 39.7x and 277x. Worst of all, **the withdrawn "exactly linear in d"
claim is still published as confirmed** in `reports/validation.md` §3 and asserted
as fact in `docs/sampling.md` and `docs/limitations.md`, with no superseded-grid
banner on any `docs/` page.

**8. That the joint fit beats separate 1-D scans.** On the rebuilt grids with the
shipped fitter, at equal points, joint wins butanol by **more** than published
(+0.123 / +0.308, 100%) and **loses ccssco** (−0.222 / −0.302, 12% win rate) — and
at equal **reference optimizations**, the axis the method exists to save, it
**loses all four cells** (E-F2). Both `shared` numbers in §3 predate the shipped
ridge, and the ridge **rescues the separate side** (butanol fixed slice 2.365 →
0.644), which is what one should expect, since the degenerate 1-D fits are
exactly what it exists to fix. The separate side is quoted with no error bar and
owns the larger one; "best of four protocols" is test-set selection; and the
whole comparison is scored only on the joint method's native surface — on a
cross-surface held-out test it is a coin flip (44–56%).

**9. That the test suite guards the science.** 82% of deliberate bugs are caught
and the instance-keying guard genuinely still fires (F) — but a **27.2x
eV↔Hartree swap in `reference.energy_scale` survives all 928 tests**, which is
the same bug class the project reports as live in v1's AIMNet2 path; and **63
tests are self-referential pins** that read `reports/data/*.json` and assert the
published numbers against themselves, so `test_acetanilide_24deg.py` failed under
**0 of 17** mutants. Three published suite totals (874 / 906 / 571) are all
wrong; it is 926, and the "2 skipped" figure is only reachable in a tree
containing a gitignored directory the repository does not ship.

**10. That a referee can reproduce any of it on their own molecule.** There is
**no documented way to build a reference grid for a new molecule** and **no GAFF2
baseline anywhere in a user's run output** (G) — so the headline claim "beats
default GAFF2" is not checkable by a reader on anything but the three shipped
grids. And on those, the installed console script **cannot run a single
`--ground-truth` command from any directory** (H).

**11. Provenance.** Four cited evidence files do not exist in the repository:
`hysteresis_ccssco_8starts.json`, `ground_truth_old_vs_new.json` and
`ground_truth_emm_check.json` were never committed on any branch, while
`ground_truth_surface_checks.json` is present but is from the **superseded**
single-start grids with `mirror_symmetry: null`. Between them they are the raw
evidence for the single-template bias (0.005 / 0.472 / 2.144 — §0 of
`CHANGES_PRE_AUDIT.md`, "the one finding that explains most of the others"),
butanol's 0.0075 and ccssco's 0.1248 / 4.055. All of them **do** reproduce by
independent re-derivation, which the audit did — but a referee cannot check the
originals. Separately, **the butane auto-ridge row (0.0170 / λ 1e-7 / 9.39) has
no committed frcmod and no committed JSON at all**, so one third of the table
that resolves the project's central tension is unverifiable, and
`reports/data/linearity_ccssco.json` predates the report that cites it, leaving
item3's d=3 fold-sensitivity RMSEs unbacked.

**12. The internal contradictions a referee will find by reading alone.**
`CHANGES_PRE_AUDIT.md` §4 — the document SUMMARY points at as "the full old → new
accounting" — declares items 7, 8 and 9 **NOT DONE** and states the defaults
"are unchanged … `grid-random` … still ship", where the code ships `sobol`.
`DESIGN.md:376` prints a row whose own numbers do not multiply out (7.10 with a
ratio of 1043; it is 6.83), and five more cells in that table are wrong.
`SUMMARY.md` §7's limitation list is numbered 1,2,3,4,7,8,5,6,9,… §2's GAFF2 bars
are rebuilt-grid values while all of §3 is superseded, and §3's surviving verdict
"ccssco relaxed separate beats GAFF2" has a margin of 0.54 on the old bar and
0.018 on the current one — 7x below the project's own d=3 noise floor. `ENV.md`
still repeats, as a verified baseline, the "20 skips are backend-dependent tests
skipping cleanly" sentence that `CHANGES_PRE_AUDIT.md` §1 records as false.

**What I would tell a referee, without hedging.** The fitting engine is correct:
an independent re-implementation reproduces every coefficient bit-identically on
five molecules. The `d = 1` v1 regression is exact (0.0) against the frozen
baseline, the live installed v1 and a fresh re-derivation, on four data sets and
25 adversarial probes. The aliasing analysis is right, including the general rule
and the measured rank losses. The unregularised `shared` force field really is
catastrophic, and finding that was real work. The grid rebuild really did fix the
single-template defect, and the bias it removed re-derives to 0.0048 / 0.4917 /
2.1562. The §7a CLI repair is **general** — two unseen molecules ran end to end
with zero fixes to the package. `cv_tol = 1e-4` is vindicated out of sample. The
project's instinct to distrust its own numbers is sound and repeatedly correct;
what it has not done is apply that instinct to the instruments it measures with.
