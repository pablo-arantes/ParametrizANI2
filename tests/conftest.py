"""Shared fixtures: reference data files and the legacy fitters.

The ``reference/rotprof_2D`` data is committed with the repository.  The v1
examples (``reference/ParametrizANI_v1``) are gitignored, so they are looked
for in a few plausible places and the tests that need them skip when they are
absent.  Set ``PANI2_V1_DIR`` to point somewhere else.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
REF_2D_DIR = REPO / "reference" / "rotprof_2D"


def _find_v1_dir() -> Optional[Path]:
    env = os.environ.get("PANI2_V1_DIR")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(REPO / "reference" / "ParametrizANI_v1")
    # worktree layout: <project>/.claude/worktrees/<name>
    for up in (2, 3):
        if len(REPO.parents) > up:
            candidates.append(REPO.parents[up] / "reference" / "ParametrizANI_v1")
    for c in candidates:
        if (c / "examples" / "qm.dat").is_file():
            return c
    return None


V1_DIR = _find_v1_dir()


# --------------------------------------------------------------------------
# reference data
# --------------------------------------------------------------------------


def _load_surface(ref_name: str, mm_name: str, d: int):
    ref = np.loadtxt(REF_2D_DIR / ref_name)
    mm = np.loadtxt(REF_2D_DIR / mm_name)
    assert ref.shape == mm.shape
    assert np.allclose(ref[:, :d], mm[:, :d]), "ref and mm grids differ"
    return ref[:, :d], ref[:, d], mm[:, d]


@pytest.fixture(scope="session")
def surface_2d():
    """``(phis (n,2), e_ref, e_mm)`` from ``ref_2d.dat`` / ``mm_2d.dat``."""
    if not (REF_2D_DIR / "ref_2d.dat").is_file():
        pytest.skip("reference/rotprof_2D/ref_2d.dat not available")
    return _load_surface("ref_2d.dat", "mm_2d.dat", 2)


@pytest.fixture(scope="session")
def surface_3d():
    """``(phis (n,3), e_ref, e_mm)`` from ``ref_3d.dat`` / ``mm_3d.dat``."""
    if not (REF_2D_DIR / "ref_3d.dat").is_file():
        pytest.skip("reference/rotprof_2D/ref_3d.dat not available")
    return _load_surface("ref_3d.dat", "mm_3d.dat", 3)


@pytest.fixture(scope="session")
def ani_profile_1d():
    """``(angles, energies)`` of the real 1-D ANI-2x profile (25 points)."""
    path = REF_2D_DIR / "ANI-2x_rotprof_8_9_10_15.dat"
    if not path.is_file():
        pytest.skip("ANI-2x_rotprof_8_9_10_15.dat not available")
    raw = np.loadtxt(path)
    return raw[:, 0], raw[:, 1]


@pytest.fixture(scope="session")
def v1_examples():
    """v1's ``examples/`` profiles: ``qm``, ``mm`` and ``ani``."""
    if V1_DIR is None:
        pytest.skip("ParametrizANI v1 examples not found (set PANI2_V1_DIR)")
    ex = V1_DIR / "examples"
    qm = np.loadtxt(ex / "qm.dat")
    mm = np.loadtxt(ex / "mm.dat")
    ani = np.loadtxt(ex / "ani.dat")
    return {
        "qm_angles": qm[:, 0],
        "qm_energies": qm[:, 1],
        "mm_angles": mm[:, 0],
        "mm_energies": mm[:, 1],
        "ani_energies": ani.ravel(),
    }


# --------------------------------------------------------------------------
# the legacy code under comparison
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rotprof_legacy():
    """``rotprof.py`` loaded from file (not via sys.path) for comparison."""
    path = REF_2D_DIR / "rotprof.py"
    if not path.is_file():
        pytest.skip("reference/rotprof_2D/rotprof.py not available")
    spec = importlib.util.spec_from_file_location("_rotprof_legacy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def v1_optimizer_cls():
    """``DihedralOptimizer`` from the installed ParametrizANI v1 package."""
    try:
        from parametrizani.dihedral_optimizer import DihedralOptimizer
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"ParametrizANI v1 is not importable: {exc}")
    return DihedralOptimizer


# --------------------------------------------------------------------------
# helpers shared by several test modules
# --------------------------------------------------------------------------


def synthetic_surface(
    phis: np.ndarray,
    truth: dict,
    constant: float,
    keys,
) -> np.ndarray:
    """Exact additive torsion surface for ground-truth recovery tests.

    ``truth`` is ``{key: {periodicity: (a, b)}}`` and the surface is
    ``constant + sum_q sum_n a cos(n phi_q) + b sin(n phi_q)``.
    """
    phis = np.asarray(phis, dtype=float)
    if phis.ndim == 1:
        phis = phis[:, None]
    e = np.full(phis.shape[0], float(constant))
    for i, key in enumerate(keys):
        for n, (a, b) in truth[key].items():
            e += a * np.cos(np.radians(n * phis[:, i]))
            e += b * np.sin(np.radians(n * phis[:, i]))
    return e


def parse_frcmod_dihe(text: str):
    """Parse the ``DIHE`` block of a frcmod into ``(types, idivf, pk, phase, pn)``."""
    out = []
    in_dihe = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped in ("MASS", "BOND", "ANGLE", "IMPROPER", "NONBON"):
            in_dihe = False
            continue
        if stripped == "DIHE":
            in_dihe = True
            continue
        if not in_dihe or not stripped:
            continue
        types = line[:11]
        rest = line[11:].split()
        idivf, pk, phase, pn = int(rest[0]), float(rest[1]), float(rest[2]), float(rest[3])
        out.append((types.replace(" ", ""), idivf, pk, phase, pn))
    return out
