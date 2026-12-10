# Environment

## Dedicated project env (canonical from 2026-11-24)

```
conda create -y -n parametrizani2 --clone parametrizani_package
PANI2_PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
```

Cloned rather than solved from scratch so it is bit-identical to the env every
number in `reports/` was measured in. Python 3.12.13, AmberTools 24.8, OpenMM
8.5.1, RDKit 2025.09.5, ParmEd 4.3.1, ASE 3.28.0, CPU PyTorch 2.8.0,
TorchANI 2.8.0, mace-torch 0.3.16, xtb 6.7.1, NumPy 2.4.6, SciPy 1.17.1.

**Nothing may be installed into the shared `parametrizani_package` env.**

### Verified equivalent

The full suite gives the **same result in both envs**, which is the point of
cloning: a number that changes later is a real effect, not a changed
dependency.

| env | result |
|---|---|
| shared `parametrizani_package` | 571 passed, 20 skipped (31 s) |
| dedicated `parametrizani2` | **571 passed, 20 skipped** (69 s) |

```bash
/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python -m pytest -q
```

The 20 skips are the backend-dependent tests skipping cleanly, as required.

> **Correction, 2026-12-10 (audit item 12).** That sentence was false. All 20
> skips had one cause: `cached_only()` validated absolute paths under a
> gitignored `work/`, so 14 tests of the DESIGN 6.1 zeroing invariant and six
> others never ran on a clean checkout (`reports/CHANGES_PRE_AUDIT.md` §1).
> Fixed; they run now. The totals in the table above are the record of
> 2026-11-24 and are not maintained: count the suite yourself
> (`python -m pytest -q -p no:randomly`, or `--collect-only -q`) or read the
> CI run (`.github/workflows/ci.yml`). What the suite guards is in
> `docs/testing.md`.

## What this project added to the SHARED env, and how to remove it

These were installed into `parametrizani_package` during development. They are
all pip packages; none replaced or downgraded an existing package. **Listed for
the owner to remove; not removed here.**

| package | version | why it was added | added by |
|---|---|---|---|
| `pytest` | 9.2.0 | the test suite | coordinator, Phase 0 |
| `pytest-xdist` | 3.8.0 | parallel test runs | coordinator, Phase 0 |
| `pypdf` | 7.1.1 | extracting text from the thesis PDF | coordinator, Phase 0 |
| `geometric` | 1.1.1 | TorsionDrive benchmark (d) in the conformer study | Phase 1, Agent A |
| `torsiondrive` | 1.2.0 | TorsionDrive benchmark (d) | Phase 1, Agent A |

Exact removal command:

```bash
/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/pip uninstall -y \
    torsiondrive geometric pypdf pytest-xdist pytest
```

To remove only what is not needed for ParametrizANI2's own test suite (i.e.
keep pytest):

```bash
/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/pip uninstall -y \
    torsiondrive geometric pypdf
```

Note `geometric` and `torsiondrive` are required only to reproduce benchmark
(d) of `reports/conformer_benchmark.md`; they are not imported by
`parametrizani2` itself. `pypdf` is not used by the package at all.
