"""``environment.yml`` is the one definition of the environment.

``docs/installation.md`` used to spell out its own ``conda install`` line, so
the environment was defined twice and the two could drift. The page now
points at ``environment.yml``; these tests keep it that way:

* the required steps of the page install no conda package by name except
  through ``environment.yml``;
* every conda package the page names *anywhere* is either in
  ``environment.yml`` or is one of the optional reference backends the page
  installs on top of it, in a section that says "optional";
* the page and the file agree on the install commands.
"""

from __future__ import annotations

import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = os.path.join(REPO, "environment.yml")
INSTALL = os.path.join(REPO, "docs", "installation.md")

#: conda packages the page may install on top of environment.yml, because
#: environment.yml deliberately carries only the default ANI-2x backend
OPTIONAL_BACKENDS = {"xtb-python"}


def _read(path):
    if not os.path.isfile(path):
        pytest.skip(f"{os.path.relpath(path, REPO)} is not in this checkout")
    with open(path) as fh:
        return fh.read()


def _env_packages():
    """Package names from environment.yml, conda and pip sections alike.

    A deliberately small parser (no PyYAML dependency): every ``- spec`` list
    item, with the version constraint stripped.
    """
    names = set()
    text = _read(ENV)
    assert "dependencies:" in text
    for line in text.split("dependencies:", 1)[1].splitlines():
        m = re.match(r"^\s*-\s+([A-Za-z0-9_.\-]+)", line)
        if m and m.group(1) not in ("pip:",):
            names.add(m.group(1).lower())
    names.discard("pip")
    return names


def _sections(text):
    """``[(heading, body)]`` split on level-2 headings."""
    parts = re.split(r"^## ", text, flags=re.M)
    out = []
    for part in parts[1:]:
        heading, _, body = part.partition("\n")
        out.append((heading.strip(), body))
    return out


def _conda_installs(body):
    """Package names of every ``conda install`` command in ``body``."""
    joined = body.replace("\\\n", " ")
    names = []
    for m in re.finditer(r"conda install([^\n`]*)", joined):
        for tok in m.group(1).split():
            if tok.startswith("-") or tok in ("conda-forge",):
                continue
            names.append(tok.lower())
    return names


def test_environment_yml_carries_the_chemistry_stack():
    pkgs = _env_packages()
    for name in ("ambertools", "openmm", "rdkit", "parmed", "numpy", "scipy",
                 "torchani", "ase"):
        assert name in pkgs, name


def test_the_required_steps_install_the_environment_from_the_file():
    text = _read(INSTALL)
    assert "conda env create -f environment.yml" in text
    assert 'pip install -e ".[plots,test]"' in text
    for heading, body in _sections(text):
        if "optional" in heading.lower():
            continue
        assert not _conda_installs(body), (
            f"section {heading!r} installs conda packages by name; the "
            "environment is defined in environment.yml"
        )


def test_every_conda_package_the_page_names_is_in_environment_yml():
    text = _read(INSTALL)
    pkgs = _env_packages()
    named = _conda_installs(text)
    assert named, "the page should still show the optional xtb install"
    for name in named:
        assert name in pkgs or name in OPTIONAL_BACKENDS, (
            f"docs/installation.md installs {name!r} with conda, and it is "
            "not in environment.yml"
        )
    # and an optional backend really is presented as optional
    for heading, body in _sections(text):
        for name in _conda_installs(body):
            if name in OPTIONAL_BACKENDS:
                assert "optional" in heading.lower(), (name, heading)


def test_the_file_and_the_page_give_the_same_commands():
    env = _read(ENV)
    assert "conda env create -f environment.yml" in env
    assert 'pip install -e ".[plots,test]"' in env
