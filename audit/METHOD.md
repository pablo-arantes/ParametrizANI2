# Audit method, environment and reproduction

**Auditor:** independent, wrote none of the code under test. Brief: try to break
the claims, not confirm them. Read-only on `parametrizani2/`, `tests/`,
`benchmarks/`, `reports/`, `docs/`; all audit output under `audit/`, on branch
`audit`. Nothing was fixed.

**Repository state audited:** commit `a9b9f7b1741995791d4a9ee6b644345243c2a4e5`
("Record the upstream-reflection recommendation, with a correction to its
claim", 2026-11-26), branch `pre-audit-fixes`, working tree clean. Branch
`audit` was created from it and holds only `audit/`.

## Environment

A **dedicated** env was created for the audit, by cloning the project's own
documented env so that any number that moves is a real effect and not
dependency drift (this is the method `ENV.md` itself prescribes). Nothing was
installed into any pre-existing env.

```bash
/Users/pabloarantes/miniforge3/bin/conda create -y -n pani2-audit --clone parametrizani2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
```

```
python 3.12.13 | numpy 2.4.6 | scipy 1.17.1 | rdkit 2025.09.5
parmed 4.3.1 | ase 3.28.0 | torch 2.8.0 (CPU) | torchani 2.8.0 | openmm 8.5.1
AmberTools 24.8 (tleap/antechamber/parmchk2 in $CONDA_PREFIX/bin)
macOS-14.5-arm64, 11 cores, 18 GiB RAM
```

`parametrizani2` is **not** installed in that env on purpose: it imports from
the repository root via `cwd`, so no editable-install meta-path finder could
shadow the code under test. Auditor H made its own clone of the env
(`pani2-audit-h`) and its own clean `git clone` outside the repository, because
the documented install (`pip install -e .`) had to be exercised somewhere that
could not affect the other auditors.

### Two environment limits, stated rather than worked around

1. **Disk.** The volume was at **99% full (7.4-7.9 GiB free)** for the whole
   audit. The env clone is hardlinked, so it cost almost nothing, but a
   from-scratch dependency solve of AmberTools + PyTorch + OpenMM would not
   fit. So `docs/installation.md` was tested as an *install step into a
   prepared env*, not as a fresh solve. That is stated as NOT CHECKABLE HERE
   rather than estimated.
2. **CPU.** 11 cores, shared by ten concurrent auditors. Every reference-energy
   job was run with `OMP_NUM_THREADS <= 2` and small worker pools. Where a
   check's full protocol did not fit the budget (48-replica MD ensembles, 5% of
   the 5,832-node d=3 grid at three starts), the auditor reports the sample
   size it actually ran and marks the remainder unverified.

## Rules the auditors worked under

* Measurement code written from scratch. Nothing under `benchmarks/**` or
  `tests/**` was imported, copied or executed as an instrument; those files
  were read, extensively, to establish **how** each published number was
  produced - which is itself a finding in several cases.
* Only the package's public API (`parametrizani2.*`); for the export check,
  OpenMM/ParmEd directly from the prmtop, with no package involvement at all.
* Fixed, recorded seeds. Every script, seed and command line is in `audit/`.
* No writes to `parametrizani2/`, `tests/`, `benchmarks/`, `reports/`, `docs/`.
  The mutation study (F) worked on copies **outside** the repository.
* Nothing was committed to an existing branch and nothing was pushed.

## Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
cd /Users/pabloarantes/Downloads/ParametrizANI2   # branch audit
$PY audit/<script>.py                              # each script prints its own seeds
```
Per-check commands are at the end of each `audit/findings_*.md`.
