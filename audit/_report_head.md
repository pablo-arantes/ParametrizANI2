# Independent audit of ParametrizANI2

**Auditor:** independent; wrote none of the code under test. **Brief:** try to
break the claims, not confirm them. **Date:** 2026-11-30. **Commit audited:**
`f6d4964` ("Record the upstream-reflection recommendation…", 2026-11-26), branch
`pre-audit-fixes`, working tree clean. All audit output is on branch `audit`,
under `audit/`. **Nothing under `parametrizani2/`, `tests/`, `benchmarks/`,
`reports/` or `docs/` was modified, and nothing was fixed.**

Ten auditors worked in parallel, each with its own instrument written from
scratch. No module under `benchmarks/**` or `tests/**` was imported, copied or
executed as a measuring device; they were read, closely, to establish **how**
each published number was produced — which is itself the finding in several
cases. Method, environment, seeds and reproduction: `audit/METHOD.md`. Per-check
detail: `audit/findings_{A..H,M,S}.md`. Every quantitative claim found in
`reports/SUMMARY.md`, `reports/validation.md` and
`reports/CHANGES_PRE_AUDIT.md`, with IDs: `audit/claims_inventory.md`. Raw
numbers: `audit/data/`.

## The verdict in one paragraph

**The science is largely sound and the write-up is not yet publishable.** The
fitting engine is correct — an independent NumPy re-implementation reproduces
every fitted coefficient **bit-identically** on five molecules, and the `d = 1`
regression against ParametrizANI v1 is **exact (0.0)** against the frozen
baseline, the live installed v1 and a fresh re-derivation, on four data sets and
25 adversarial probes. The aliasing analysis is right. The unregularised
`shared` force field really is catastrophic. The grid rebuild really did fix the
single-template defect. The CLI repair really is general: two molecules the
project has never seen ran end to end with **zero fixes**. But almost every
*instrument* the project measures itself with turns out to be weaker than the
measurements it certifies: the published floors are scored against an `E_MM` no
force field produces; the reference "noise floor" of `< 1e-07` is a
determinism check, and the real figure is **0.38 for ccssco and ≥ 0.73 for
acetanilide against a 0.7806 floor**; the cancellation ratio that §0 calls "the
physically meaningful diagnostic" can be driven from 4.83 to 4,835 by a
reparametrisation that leaves the potential bit-identical; every "runs N% too
hot" MD verdict is an artefact of a 0.5 ps equilibration; and the shipped
`shared` export silently deletes GAFF2 torsions it never zeroed, which destroys
a benzene ring on the first drug-like molecule anyone tried. Eleven published
differences sit inside their own ground-truth noise. One withdrawn claim is still
published as confirmed. Four cited evidence files are not in the repository.

**Counts.** Of the 150 claim verdicts in the table below: **66 CONFIRMED**,
**34 CONFIRMED BUT MISLEADING**, **39 NOT REPRODUCED**, **11 NOT CHECKABLE
HERE**. Six claims were refuted *in the project's favour* — it is harder on
itself than the evidence requires in at least six places.

**The eighteen findings that block publication**, by auditor, each with a minimal
reproduction in the corresponding `findings_*.md`:

| # | finding | by |
|---|---|---|
| 1 | the published floors are scored against an `E_MM` computed at a geometry the grids do not ship (5.4x the butane floor) | A |
| 2 | the d=3 reference noise floor is quoted on the wrong surface: 0.54, not 0.12 | C |
| 3 | acetanilide's 0.7806 floor bounds nothing — provable reference error >= 0.73, shown by construction | C |
| 4 | the withdrawn "exactly linear in `d`" claim is still published as confirmed in `validation.md` and `docs/` | D |
| 5 | "258 points to match the full-grid fit" is a survivor median (11 of 20 runs never reached it) | D |
| 6 | every `shared` number in §3 predates the shipped fitter, and the ridge rescues the *separate* side | E |
| 7 | the primary cost axis was computed at `n_starts = 1`; on the rebuilt grids it reverses all four cells | E |
| 8 | two headline joint-vs-separate cells reverse sign on the rebuilt grids at equal points | E |
| 9 | the rebuilt ccssco fit target is set by an arbitrary `E_ref` tie-break at ~40% of sampled nodes (1.273 centred RMS) | E |
| 10 | a 27.2x eV/Hartree swap in `reference.energy_scale` survives all 928 tests | F |
| 11 | `shared` exports frcmod records for quartets `mm` never zeroed — unfaithful export (0.1801) and a benzene ring puckered to 57 deg | G |
| 12 | `ridge_auto` either fails outright or costs 2.3-2.9x the accuracy on unseen molecules | G |
| 13 | `docs/` never mention the ridge, the cancellation diagnostic, gradients or MD at all | G |
| 14 | the installed console script cannot run any `--ground-truth` command from any directory | H |
| 15 | every number in quickstart §5's output block is wrong, plus three undocumented warnings | H |
| 16 | `ground-truth --list`'s three RMSEs are stale in the docs (code and reports are current) | H |
| 17 | the headline `fit` command does not converge, and `--max-points` is in no document | H |
| 18 | every "runs N% too hot" MD verdict is an artefact of the 0.5 ps equilibration | M |

Auditor B reports **no** blocking finding: the ten bookkeeping invariants hold,
several more strongly than claimed.
