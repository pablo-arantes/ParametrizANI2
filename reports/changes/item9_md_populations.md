# Item 9 — MD populations, 1-butanol, gas phase

**Lead finding, stated first because it is bad news: the force field the
project currently treats as its reference cannot run molecular dynamics at
all.** The consistent `shared` fit reaches a full-grid RMSE of **0.2158
kcal/mol** against ANI-2x where default GAFF2 reaches 0.7615, and that number
survives export (0.2381 on the rebuilt prmtop). But the exported force field
destroys 1-butanol within the first 20 fs of 300 K Langevin dynamics — and it
does so at a **1 K** target too, so this is not a thermostat or timestep
problem. It has **no population map**, and the item's primary comparison is
therefore impossible to make for the configuration it was supposed to be made
for.

**Second finding, which is the answer to the physics question the item
asks:** on a converged, sampling-error-free population comparison — exact
Boltzmann populations on the 576-node relaxed scan — **both fitted variants
beat GAFF2 by a wide margin**. So the fitted *surface* does reproduce ANI-2x's
conformer populations better than GAFF2 does. It is the *exported force field*
of the reference configuration that is unusable, not the fit's torsion
profile.

**Third finding: the MD at 300 K is not converged, and the fragment says so
rather than quoting its populations as if they were.** Numbers and evidence in
section 5.

<!-- PLACEHOLDER: numbers filled in after the production runs -->

## Env and reproduction

Env `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python` (the
dedicated clone in `ENV.md`). **Nothing installed into any env.** CPU only,
`torch.set_num_threads(1)` in every worker, 3 workers, every seed fixed.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
MD=benchmarks/md_populations

# 1. fit the rebuilt butanol grid in the reference configuration and export it
#    through update_frcmod + generate_amber; verifies the round trip and
#    re-scores the rebuilt prmtop at all 576 stored geometries. ~2 min.
$PY $MD/forcefield.py --molecule butanol \
      --json reports/data/md_populations_butanol_forcefields.json

# 2. the mechanism: forces at the geometries the fit was trained on. ~1 min.
$PY $MD/forces.py --molecule butanol

# 3. the two stability probes (minimization, temperature ladder). ~1 min.
$PY $MD/stability.py --molecule butanol

# 4. the production runs: 18 replicas x 4 potentials per temperature.
#    ~2 h and ~1 h wall at 3 workers, ANI-2x being the whole cost.
$PY $MD/run.py --temperature 300 --production-ps 30 --equilibration-ps 5 \
      --velocity-seeds 2 --workers 3
$PY $MD/run.py --temperature 500 --production-ps 15 --equilibration-ps 5 \
      --velocity-seeds 2 --workers 3

# 5. analysis and figures
$PY $MD/analyze.py --tag T300
$PY $MD/analyze.py --tag T500
$PY $MD/figures.py --tags T300 T500

$PY -m pytest -q
```

Everything is seeded: ETKDG start seeds `1700 + k` for rotamer start `k`,
Langevin seed `20251124 + 1000 * replica`, and the two fits are deterministic
(`FitSettings.random_state = 0`).
