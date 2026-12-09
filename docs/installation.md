# Installation

## Requirements

* Python 3.10 to 3.12 (3.12 is what the project is developed on)
* conda, mamba or micromamba, for AmberTools, OpenMM and RDKit, which are not
  on PyPI

The core of the package -- `types`, `basis`, `fitting`, `sampling`, `driver`,
`store`, `plots`, `cli` -- needs only **NumPy and SciPy**. Everything that
touches a molecule needs the chemistry stack.

!!! warning "The repository is not published yet"
    The URL below is where the project will live. Until the owner publishes
    it, `git clone` fails; a local copy of the repository works the same way
    from step 2 on.

## Step 1: the repository and its environment

The environment is defined in **one** place, `environment.yml` at the root of
the repository. This page does not repeat its package list.

```bash
git clone https://github.com/pablo-arantes/ParametrizANI2.git
cd ParametrizANI2
conda env create -f environment.yml      # or: mamba / micromamba env create -f environment.yml
conda activate parametrizani2
```

It carries AmberTools (`antechamber`, `parmchk2`, `sqm`, `tleap`), OpenMM,
RDKit, ParmEd, ASE and **ANI-2x** (TorchANI), the default reference backend.
The header of `environment.yml` records the versions the project was
developed and tested on.

## Step 2: ParametrizANI2

```bash
pip install -e ".[plots,test]"
```

The `parametrizani2` console script is installed with it. Run
`parametrizani2 info` to confirm that all three AmberTools executables and all
three chemistry stages are found.

An **editable** install (`-e`) is what lets the `--ground-truth` commands
find the benchmark grids from any directory: they live in the repository's
`benchmarks/` tree, which is not part of the package. A non-editable install
(`pip install .`, or a wheel) runs everything else, and finds the grids when
`PYTHONPATH` points at the checkout -- see
[the quickstart](quickstart.md#5-try-it-without-computing-anything).

## Step 3: other reference potentials (optional)

`environment.yml` deliberately carries only ANI-2x. The other backends are
installed on top of it:

```bash
# MACE-OFF (optional)
pip install mace-torch

# GFN2-xTB (optional, conda only)
conda install -c conda-forge xtb-python -y

# AIMNet2 (optional) -- torch.jit models from the cloned repository
git clone https://github.com/pablo-arantes/AIMNet2.git
```

!!! note "AIMNet2 uses the older torch.jit interface"
    As in v1, the original AIMNet2 implementation with `torch.jit.load()`
    models (`.jpt` files) from the cloned repository is what is supported. Do
    **not** `pip install aimnet2` -- that is a newer, incompatible package.

## Optional extras

```bash
pip install -e ".[plots]"   # matplotlib, pandas -- the figures
pip install -e ".[test]"    # pytest, pytest-xdist
pip install -e ".[docs]"    # mkdocs, mkdocs-material, mkdocstrings
```

The optional-dependency groups declared in `pyproject.toml` are `chem`, `ml`,
`plots`, `docs` and `test`.

## Check the installation

```bash
parametrizani2 info
```

This prints the version of every component, where `antechamber`, `parmchk2` and
`tleap` were found, and which of the three chemistry stages
(`conformers`, `reference`, `mm`) can be used. `parametrizani2 info --defaults`
adds every scientific default and the DESIGN section it comes from.

A healthy output looks like:

```
parametrizani2 0.1.0.dev0
  python     3.12.13  (/path/to/env/bin/python)
  packages
    numpy        2.4.6
    scipy        1.17.1
    matplotlib   3.10.9
    rdkit        2025.09.5
    openmm       8.5.1
    parmed       4.3.1
    ase          3.28.0
    torch        2.8.0
    torchani     2.8.0
  AmberTools
    antechamber  /path/to/env/bin/antechamber
    parmchk2     /path/to/env/bin/parmchk2
    tleap        /path/to/env/bin/tleap
  chemistry stages (needed by `fit` only)
    conformers   ok    via make_geometry_source()
    reference    ok    via make_reference_engine()
    mm           ok    via make_mm_engine()
```

If a stage reports `NOT AVAILABLE`, `parametrizani2 fit` will refuse and say
exactly what it looked for, but `fit --dry-run`, `refit`, `plot`,
`ground-truth` and `info` keep working -- none of them computes new chemistry.
See [the CLI reference](api/cli.md) for the contract those modules must satisfy.

## Running the tests

```bash
pip install -e ".[test]"
pytest -q
```

Tests skip cleanly when a backend is missing; the markers are `slow`,
`needs_rdkit`, `needs_openmm`, `needs_ambertools` and `needs_ml`. To skip the
long ones:

```bash
pytest -q -m "not slow"
```

## Google Colab

No local installation needed -- open the
[notebook](https://colab.research.google.com/github/pablo-arantes/ParametrizANI2/blob/main/notebooks/ParametrizANI2.ipynb)
and run the two install cells. They build a conda environment with condacolab
(Pixi-based) on Python 3.12, where the whole stack resolves on conda-forge for
linux-64.

## Building these docs

`mkdocs` is not a runtime dependency:

```bash
pip install -r docs/requirements.txt
mkdocs serve             # http://127.0.0.1:8000
mkdocs build --strict    # what CI runs: any warning fails the build
```

`tests/test_docs_build.py` runs the same strict build when the docs
dependencies are installed and skips cleanly when they are not; its
standard-library half checks every docstring for the pattern that broke the
build before (prose straight after a numpy `Parameters` section, which the
parser reads as more parameters) and runs everywhere.
