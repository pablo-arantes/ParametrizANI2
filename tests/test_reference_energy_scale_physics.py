"""Audit item 9(a): `energy_scale` checked against physics, not against itself.

`tests/test_reference_units.py` closed audit finding 10 (a 27.2x eV<->Hartree
swap in `reference.ReferenceSettings.energy_scale` survived all 928 tests) by
pinning the two constants to CODATA literals typed into the test, the dispatch,
and both call sites through an injected constant-energy calculator. Two things
were still missing, and this file adds them:

1. **An independent source for the constant.** The literals in
   `test_reference_units.py` were typed by the same project that typed the
   module's. Here the expected scale is *computed* from `scipy.constants`
   (and, where available, `ase.units`), so a coordinated wrong edit of both
   files would still fail.
2. **A computed relative energy with a known physical value.** Nothing in the
   suite ran the real default backend and asked whether the number it returns
   is the right size. Ethane's H-C-C-H rotational barrier is the textbook case:
   the experimental gas-phase barrier is about 2.9-3.0 kcal/mol (~12 kJ/mol),
   and ANI-2x through this package's own `ReferenceOptimizer.run` gives 3.04.
   Under the auditor's swap the same calculation returns ~82.6 kcal/mol, so
   the window below cannot pass with either unit error.

The mutation proof (the swap applied to a temporary copy of the package, under
which this file fails) is recorded in `docs/testing.md`.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _have(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


HAVE_ML = _have("torch") and _have("torchani") and _have("ase")

# --------------------------------------------------------------------------
# 1. the constant, from an independent library
# --------------------------------------------------------------------------


def _ev_to_kcal_from_scipy() -> float:
    from scipy import constants as c

    # 1 eV per particle = e * N_A J/mol; thermochemical calorie = 4.184 J
    return c.e * c.N_A / (1000.0 * c.calorie)


def _hartree_to_kcal_from_scipy() -> float:
    from scipy import constants as c

    hartree_ev = c.physical_constants["Hartree energy in eV"][0]
    return hartree_ev * _ev_to_kcal_from_scipy()


def test_the_default_scale_is_scipys_electronvolt_in_kcal_per_mol():
    """The shipped default unit converts with the value scipy computes.

    The expected number is derived at run time from `scipy.constants`
    (elementary charge, Avogadro constant, thermochemical calorie), not typed
    in, so it is independent of both `reference.py` and
    `test_reference_units.py`.
    """
    from parametrizani2.reference import ReferenceSettings

    expected = _ev_to_kcal_from_scipy()
    assert 23.0 < expected < 23.1  # sanity on the derivation itself
    got = ReferenceSettings().energy_scale()
    assert got == pytest.approx(expected, rel=1e-9), (
        f"default energy_scale {got!r} is not 1 eV in kcal/mol ({expected!r}); "
        f"a ratio of {got / expected:.4g} is the size of the unit error"
    )


def test_the_hartree_scale_is_scipys_hartree_in_kcal_per_mol():
    """`energy_unit="hartree"` converts with scipy's Hartree energy.

    And the two scales are not interchangeable: the auditor's swap makes the
    eV scale equal to this one, which the previous test forbids.
    """
    from parametrizani2.reference import ReferenceSettings

    expected = _hartree_to_kcal_from_scipy()
    assert 627.0 < expected < 628.0
    for unit in ("hartree", "au", "ha"):
        got = ReferenceSettings(energy_unit=unit).energy_scale()
        assert got == pytest.approx(expected, rel=1e-9), unit
    from scipy import constants as c

    assert ReferenceSettings().energy_scale() == pytest.approx(
        expected / c.physical_constants["Hartree energy in eV"][0], rel=1e-9
    )


@pytest.mark.skipif(not _have("ase"), reason="ase not available")
def test_the_scale_agrees_with_ase_units():
    """A second independent source: ASE's own unit system.

    ASE defaults to CODATA 2014, which differs from scipy's CODATA 2018/2022
    eV->kcal/mol by 8e-9 relative, so the tolerance here is 1e-7. A unit swap
    is a factor of 27.2, eight orders of magnitude outside it.
    """
    from ase import units

    from parametrizani2.reference import ReferenceSettings

    ev_to_kcal = units.mol / units.kcal
    hartree_to_kcal = units.Hartree * units.mol / units.kcal
    assert ReferenceSettings().energy_scale() == pytest.approx(ev_to_kcal, rel=1e-7)
    assert ReferenceSettings(energy_unit="hartree").energy_scale() == pytest.approx(
        hartree_to_kcal, rel=1e-7
    )


# --------------------------------------------------------------------------
# 2. a relative energy with a known physical value, through the real backend
# --------------------------------------------------------------------------

#: ethane, staggered: C0, C1, three H on C0, three H on C1 (C-C 1.53 A,
#: C-H 1.09 A, H-C-C 111 deg). Built analytically, so no RDKit embedding seed
#: enters the test.
_CC = 1.53
_CH = 1.09
_HCC = np.deg2rad(111.0)
#: the driven quartet H(C0) - C0 - C1 - H(C1)
QUARTET = (2, 0, 1, 5)
NUMBERS = [6, 6, 1, 1, 1, 1, 1, 1]
#: experimental gas-phase barrier ~2.9-3.0 kcal/mol; the window is wide
#: enough for any reasonable potential and excludes a 27.2x error either way
#: (0.11 or 82.6 kcal/mol for this molecule)
BARRIER_WINDOW_KCAL = (2.0, 4.0)


def _staggered_ethane() -> np.ndarray:
    x = _CH * np.cos(np.pi - _HCC)  # outward offset along the C-C axis
    r = _CH * np.sin(np.pi - _HCC)
    pos = [[-_CC / 2, 0.0, 0.0], [_CC / 2, 0.0, 0.0]]
    for k in range(3):
        t = np.deg2rad(120.0 * k)
        pos.append([-_CC / 2 - x, r * np.cos(t), r * np.sin(t)])
    for k in range(3):
        t = np.deg2rad(120.0 * k + 60.0)
        pos.append([_CC / 2 + x, r * np.cos(t), r * np.sin(t)])
    return np.array(pos, dtype=float)


def _rotate_far_methyl(positions: np.ndarray, target_deg: float) -> np.ndarray:
    """Put the driven H-C-C-H dihedral exactly on target by a rigid rotation."""
    from parametrizani2.topology import measure_dihedrals

    P = positions.copy()
    current = float(measure_dihedrals(P, [QUARTET])[0])
    delta = np.deg2rad(target_deg - current)
    axis = P[1] - P[0]
    axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(delta) * K + (1 - np.cos(delta)) * K @ K
    for i in (5, 6, 7):
        P[i] = P[1] + R @ (P[i] - P[1])
    got = float(measure_dihedrals(P, [QUARTET])[0])
    err = (got - target_deg + 180.0) % 360.0 - 180.0
    assert abs(err) < 1e-6, (got, target_deg)
    return P


@pytest.mark.needs_ml
@pytest.mark.skipif(not HAVE_ML, reason="torch/torchani/ase not available")
def test_ani2x_gives_ethanes_rotational_barrier_in_kcal_per_mol():
    """The default backend's relative energy is the right *size*.

    Constrained ANI-2x optimizations (the package's own `ReferenceOptimizer`,
    default settings: ANI-2x, CPU, float64, BFGS, `FixInternals`) at the
    staggered (60 deg) and eclipsed (0 deg) H-C-C-H dihedral. Their difference
    is ethane's torsional barrier, experimentally about 2.9-3.0 kcal/mol in the
    gas phase; ANI-2x gives 3.04. Every reference energy in the package passes
    through `energy_scale` at `reference.py`'s `run`, so a unit error shows up
    here as a barrier of ~82.6 (eV read as Hartree) or ~0.11 (the reverse).

    The 3-fold symmetry is checked as well (120 vs 180 deg gives the same
    barrier), so a wrong *geometry* cannot masquerade as a right unit.
    """
    from parametrizani2.reference import (
        HARTREE_TO_KCAL,
        EV_TO_KCAL,
        ReferenceOptimizer,
        ReferenceSettings,
    )

    opt = ReferenceOptimizer(
        numbers=NUMBERS,
        dihedrals=[QUARTET],
        settings=ReferenceSettings(check_structure=False),
    )
    start = _staggered_ethane()
    results = {}
    for target in (60.0, 0.0, 180.0, 120.0):
        res = opt.run([target], _rotate_far_methyl(start, target))
        assert res.ok, (target, res.reason)
        results[target] = res

    barrier = results[0.0].e_ref - results[60.0].e_ref
    lo, hi = BARRIER_WINDOW_KCAL
    assert lo < barrier < hi, (
        f"ANI-2x ethane barrier is {barrier:.4f} kcal/mol, outside "
        f"[{lo}, {hi}]; the experimental value is ~2.9-3.0. A ratio of "
        f"{barrier / 3.0:.3g} to it is the size of the unit error"
    )
    other = results[120.0].e_ref - results[180.0].e_ref
    assert other == pytest.approx(barrier, abs=1e-3)

    # The conversion is applied, not a no-op that happens to land in the
    # window: the same model declared in Hartree scales the same barrier by
    # exactly Hartree/eV.
    as_hartree = ReferenceOptimizer(
        numbers=NUMBERS,
        dihedrals=[QUARTET],
        settings=ReferenceSettings(
            check_structure=False,
            energy_unit="hartree",
            calculator_factory=lambda: opt.calc,
        ),
    )
    barrier_h = as_hartree.energy(results[0.0].positions) - as_hartree.energy(
        results[60.0].positions
    )
    assert barrier_h / barrier == pytest.approx(
        HARTREE_TO_KCAL / EV_TO_KCAL, rel=1e-6
    )
