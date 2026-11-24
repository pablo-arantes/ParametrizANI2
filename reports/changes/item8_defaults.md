# Item 8 — the two defaults, decided on the new evidence

*(Numbers filled in from `reports/data/item8_defaults.json` and
`reports/data/item8_defaults_row_order.json`; see "Reproduction".)*

## The decision rule, as given

* if `sobol` is **better or equal in every case**, it becomes the default and
  `grid-random` stays a documented option -- "the mode that reproduces
  Hopkins";
* if `cv_tol = 0.01` **holds on the unseen molecules**, it becomes the default;
* otherwise the shipped defaults stay (`grid-random`, `cv_tol = 1e-4`), and
  that is a legitimate outcome.

## Decisions

*(filled in below)*

## Method

Five molecules -- butane `d=1`, 1-butanol `d=2`, CH3CH2SSCH2OH `d=3`, plus the
item 7 unseen pair acetanilide `d=2` and ethylene glycol `d=3` -- two sampling
modes, three `cv_tol` values, both design modes, 10 seeds, and a nested ladder
of `N`.

What makes this different from `benchmarks/validation/convergence.py`:

1. **The floor is the fully consistent `shared` configuration**: the grid
   loaded with `zeroing="type"` and the instance list of every torsion on a
   driven central *type* bond, i.e. `gtfit.consistent_full_grid_fit` with
   `with_geometries=True`. The script re-derives the published reference
   floors before measuring anything and records whether they match. They do,
   to four decimals: butane **0.0092**, butanol **0.2158**, ccssco **1.5006**.
2. **Both an all-nodes and a held-out score** are reported at every `N`:
   `rmse_full` over every usable node (the published convention -- the
   training points are a subset of it) and `rmse_heldout` over the nodes not
   trained on.
3. **The aliased basis is handled explicitly.** The unseen grids are 30 deg,
   where `sin(6 phi) = 0` at every node (item 7), so each unseen molecule is
   run with the shipped `gaff` basis *and* with the alias-free subset
   `{1,2,3,4}`, and a conclusion must hold in both.

Resolution limits, applied throughout:

* **the d=3 noise floor is ~0.12 kcal/mol** (the ccssco grid's mirror-symmetry
  violation, 0.1248 RMS). No d=3 difference below that is called resolved.
* on acetanilide the equivalent figure is **0.48** (item 7), so no absolute
  d=2 claim about that molecule below ~0.5 is called resolved either. Both
  bound *absolute* statements; a difference between two methods on the *same*
  grid is paired, and its resolution is the seed-to-seed SD, which is reported
  with every comparison.

## Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python

# the main study: 5 molecules, 2 modes, 3 cv_tol, 2 design modes, 10 seeds
$PY benchmarks/validation/defaults_study.py --molecule all --seeds 10 \
    --workers 4 --both-bases

# the row-order sensitivity of the full-grid fit (item 7, finding 15)
$PY benchmarks/validation/defaults_study.py --molecule all --row-order \
    --shuffles 10

# figures, from the committed JSON only
$PY benchmarks/validation/figures_item8.py
```

Env: the dedicated `parametrizani2` clone of `ENV.md`; nothing installed. CPU
only, `OMP_NUM_THREADS=1`, at most 4 worker processes. Seeds: sampling seeds
`0..9`, fit `random_state = 0`, row-order shuffles seeded 20261124.
