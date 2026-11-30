
---

## Summary

1. **The engine is correct.** An independent re-implementation reproduces every
   coefficient bit-identically on five molecules; the `d = 1` v1 regression is
   exact (0.0) on four data sets and 25 adversarial probes. Publishable as
   claimed.
2. **The floors are not floors.** The "fully consistent" configuration scores
   against an `E_MM` computed at a geometry the grids do not ship — for butane
   that error is **5.4x the 0.0092 floor**, and the exported field reaches
   0.0501.
3. **The reference noise floor is wrong where it matters.** `< 1e-07` is a
   determinism check; the real noise on the fitted surface is **0.38 (ccssco)**
   and **≥ 0.73 (acetanilide, 94% of its floor)**, proved by construction — one
   committed node is 5.4934 kcal/mol too high.
4. **Eleven published differences are inside their own ground-truth noise**,
   including both d=3 stopping gaps, the ccssco ridge win, and the project's
   self-described "most important open question" — for which the audit supplies
   a testable candidate explanation.
5. **The export is not faithful on a molecule with torsions off the driven
   bonds.** `shared` writes frcmod records for every inventory quartet while
   `mm` zeroes only driven-central-bond ones: 9 for guaiacol, **7 for the
   project's own acetanilide**. Result: 0.1801 kcal/mol error and a benzene ring
   puckered to 57 degrees, with every shipped diagnostic reading healthy.
6. **The cancellation ratio is not a property of the force field.** An exact
   reparametrisation moves it 4.83 → 4,835 with the potential bit-identical to
   7e-11; it has a false negative on the project's own declared failure.
7. **Every "runs N% too hot" MD verdict is an equilibration artefact** (+38.1 K
   at 0.5 ps → +4.9 K at 5 ps), and the protocol is biased against the fitted
   exports. "RESOLVED by adding starts" does not survive as an MD result; the
   catastrophic failure of the raw export does (12/12 replicas).
8. **The ridge is not "almost free"**: 2.3–2.9x accuracy cost out of sample,
   outright failure at 3 of 6 budgets, and a λ chosen by **row order**.
9. **A 27.2x unit-conversion bug in `reference.energy_scale` survives all 928
   tests** — the same class the project reports as live in v1 — and 63 tests
   assert published numbers against themselves.
10. **The withdrawn "linear in d" claim is still published as confirmed** in
    `validation.md` §3 and asserted as fact in `docs/`; "258 points to match the
    full-grid fit" is a survivor median (11 of 20 never got there).
11. **Joint vs separate reverses on the rebuilt grids**: joint wins butanol by
    more than published and **loses ccssco**, and at equal reference
    optimizations it **loses all four cells**. The ridge rescues the separate
    side.
12. **Nobody can reproduce the headline on their own molecule**: no documented
    way to build a grid, no GAFF2 baseline in any run output, and the installed
    console script cannot run a single `--ground-truth` command.
13. **Four cited evidence files are absent or superseded**, including the only
    raw data for "the one finding that explains most of the others" and the
    butane row of the ridge table.
14. **Six claims are wrong in the project's favour** — the CLI entry point, the
    `refit` spellings, the API-level ring refusal, `n_starts = 4` on a drug-like
    fragment, the MD fragments' evidence quality, and the ten bookkeeping
    invariants, several of which hold more strongly than claimed.
15. **What to do first:** re-derive `E_MM` at the geometry the design matrix
    uses (fixes 2 and probably 4), zero what you export (fixes 5), re-run the MD
    legs with a 5 ps equilibration (fixes 7), key CV folds on point identity
    (fixes 8), and delete or re-measure the four stale sections in
    `validation.md` and `docs/` (fixes 10).
