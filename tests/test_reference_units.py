"""Audit finding 10: the one unit conversion in the package was pinned by nothing.

`reference.ReferenceSettings.energy_scale` turns a backend's native energy
into kcal/mol, and it is the **only** unit conversion in `parametrizani2`.
The auditor mutated it to swap eV and Hartree -- a **27.2x** error on every
reference energy the package computes, applied at both call sites
(`reference.py:716` and `:781`) -- and **not one of 928 tests failed**.

That is the exact failure class `reference.py`'s own module docstring warns
about: v1 "treats an ASE energy as Hartree" and its energies came out "62
kcal/mol too high".  The project inherited the warning and not a guard.

Why nothing caught it: `energy_scale` is named in no test and no benchmark;
only 5 of 928 tests are marked `needs_ml`; the one that runs a real ANI-2x
optimization asserts `math.isfinite(res.e_ref)` and nothing about its
magnitude; and `fmax` is left in the calculator's native units, so the
convergence guard is blind to it as well.  The committed grids carry stored
energies and would not change -- the bug would corrupt **new runs on new
molecules**, which is the project's own stated next step.

These tests close that hole three ways: the constants themselves, the
dispatch, and -- the one that actually catches a swap at a *call site* -- an
end-to-end energy through `ReferenceOptimizer` with an injected calculator of
known output, which needs no ML potential at all.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: CODATA-2018 derived, independent of the values the package defines:
#: 1 eV = 96.48533212331 kJ/mol = 23.060547830619026 kcal/mol (4.184 kJ/kcal)
EV_TO_KCAL_EXPECTED = 23.060547830619026
#: 1 Hartree = 27.211386245988 eV, so 627.5094740631 kcal/mol
HARTREE_TO_KCAL_EXPECTED = 627.5094740631
#: the ratio the auditor's mutation introduces
SWAP_FACTOR = HARTREE_TO_KCAL_EXPECTED / EV_TO_KCAL_EXPECTED  # ~27.21


def test_the_two_conversion_constants_are_right():
    """Pinned against values derived independently of the module.

    A mutation of either constant is a silent error on every reference energy,
    so they are checked against the CODATA chain rather than against
    themselves: 1 eV = 96.48533212331 kJ/mol / 4.184, and 1 Hartree =
    27.211386245988 eV.
    """
    from parametrizani2.reference import EV_TO_KCAL, HARTREE_TO_KCAL

    assert EV_TO_KCAL == pytest.approx(EV_TO_KCAL_EXPECTED, rel=1e-12)
    assert HARTREE_TO_KCAL == pytest.approx(HARTREE_TO_KCAL_EXPECTED, rel=1e-12)
    # the derivation, so a coordinated edit of both still fails
    assert EV_TO_KCAL == pytest.approx(96.48533212331 / 4.184, rel=1e-10)
    assert HARTREE_TO_KCAL == pytest.approx(
        27.211386245988 * EV_TO_KCAL, rel=1e-10
    )
    # and they are not interchangeable: 27.2x apart
    assert HARTREE_TO_KCAL / EV_TO_KCAL == pytest.approx(27.211386, rel=1e-6)


def test_energy_scale_dispatches_every_spelling_to_the_right_constant():
    """The dispatch itself, including the spellings the dataclass accepts.

    This is the mutation the auditor applied: return `HARTREE_TO_KCAL` for eV
    and vice versa.  Asserting the *numbers* rather than "it returns
    something" is what makes it fail.
    """
    from parametrizani2.reference import (
        EV_TO_KCAL,
        HARTREE_TO_KCAL,
        ReferenceSettings,
    )

    for unit in ("eV", "ev", "electronvolt", "ELECTRONVOLT"):
        assert ReferenceSettings(energy_unit=unit).energy_scale() == EV_TO_KCAL
    for unit in ("hartree", "Hartree", "au", "AU", "ha"):
        assert (
            ReferenceSettings(energy_unit=unit).energy_scale() == HARTREE_TO_KCAL
        )
    for unit in ("kcal", "kcal/mol", "kcal_per_mol"):
        assert ReferenceSettings(energy_unit=unit).energy_scale() == 1.0
    # an unknown unit is refused, never silently defaulted
    with pytest.raises(ValueError, match="unknown energy_unit"):
        ReferenceSettings(energy_unit="joule").energy_scale()


def test_the_default_backend_is_declared_in_electronvolts():
    """ASE calculators report eV, so the shipped default must say eV.

    If the default ever changes to Hartree without the backend changing, every
    reference energy is 27.2x too large and the previous test would still pass.
    """
    from parametrizani2.reference import EV_TO_KCAL, ReferenceSettings

    settings = ReferenceSettings()
    assert str(settings.energy_unit).lower() in ("ev", "electronvolt")
    assert settings.energy_scale() == EV_TO_KCAL


def _constant_energy_calculator(energy_ev: float):
    """An ASE calculator returning a fixed energy in eV and zero forces.

    Deliberately not an ML potential: the point of finding 10 is that the
    magnitude check must not depend on `needs_ml`, since only 5 of 928 tests
    are marked that way and the suite has to guard this on every machine.
    """
    from ase.calculators.calculator import Calculator, all_changes

    class _Constant(Calculator):
        implemented_properties = ["energy", "forces", "free_energy"]

        def calculate(self, atoms=None, properties=("energy",),
                      system_changes=None):
            super().calculate(
                atoms, list(properties), system_changes or all_changes
            )
            self.results["energy"] = float(energy_ev)
            self.results["free_energy"] = float(energy_ev)
            self.results["forces"] = np.zeros((len(self.atoms), 3))

    return _Constant


def test_a_single_point_energy_comes_back_in_kcal_per_mol():
    """**The test that catches a swap at the call site.**

    `ReferenceOptimizer.energy` multiplies by `energy_scale()`
    (`reference.py:716`).  Injecting a calculator whose energy is known
    exactly turns the conversion into an assertion on a number: -1.0 eV must
    come back as -23.0605 kcal/mol, and would come back as -627.51 under the
    auditor's mutation.
    """
    pytest.importorskip("ase")
    from parametrizani2.reference import (
        EV_TO_KCAL,
        ReferenceOptimizer,
        ReferenceSettings,
    )

    numbers = [6, 6, 1, 1]
    # a genuine, non-collinear H-C-C-H fragment: the dihedral 2-0-1-3 has to
    # be defined for `run` to accept a target at all
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0],
         [-0.5, 1.0, 0.0], [2.0, -0.5, 0.8]]
    )
    for energy_ev in (-1.0, 0.5, -123.456):
        opt = ReferenceOptimizer(
            numbers=numbers,
            dihedrals=[(2, 0, 1, 3)],
            settings=ReferenceSettings(
                calculator_factory=_constant_energy_calculator(energy_ev),
                check_structure=False,
            ),
        )
        got = opt.energy(positions)
        assert got == pytest.approx(energy_ev * EV_TO_KCAL, rel=1e-12)
        # explicitly: the Hartree constant would be 27.2x out
        assert abs(got - energy_ev * EV_TO_KCAL * SWAP_FACTOR) > 1e-6 or (
            energy_ev == 0.0
        )


def test_an_optimized_reference_energy_is_in_kcal_per_mol_too():
    """The second call site (`reference.py:781`), through the real `run` path.

    `ReferenceOptimizer.run` reads `energy_scale()` once and applies it to the
    optimized energy, so a swap there is invisible to the single-point test
    above.  Zero forces mean the geometry is already converged, which keeps
    this a unit assertion rather than an optimizer test.
    """
    pytest.importorskip("ase")
    from parametrizani2.reference import (
        EV_TO_KCAL,
        ReferenceOptimizer,
        ReferenceSettings,
    )

    energy_ev = -7.25
    numbers = [6, 6, 1, 1]
    # a genuine, non-collinear H-C-C-H fragment: the dihedral 2-0-1-3 has to
    # be defined for `run` to accept a target at all
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0],
         [-0.5, 1.0, 0.0], [2.0, -0.5, 0.8]]
    )
    opt = ReferenceOptimizer(
        numbers=numbers,
        dihedrals=[(2, 0, 1, 3)],
        settings=ReferenceSettings(
            calculator_factory=_constant_energy_calculator(energy_ev),
            check_structure=False,
            angle_tol_deg=180.0,
        ),
    )
    from parametrizani2.topology import measure_dihedrals

    target = [float(measure_dihedrals(positions, [(2, 0, 1, 3)])[0])]
    res = opt.run(target, positions)
    assert np.isfinite(res.e_ref)
    assert res.e_ref == pytest.approx(energy_ev * EV_TO_KCAL, rel=1e-9), (
        "an optimized reference energy is not in kcal/mol; a 27.2x error here "
        "corrupts every new grid while leaving the committed ones untouched"
    )


def test_a_hartree_backend_would_be_scaled_differently():
    """The conversion is actually applied, not a no-op that happens to agree.

    Declaring the *same* calculator as Hartree must change the reported energy
    by exactly the Hartree/eV ratio.  Without this, `energy_scale` returning a
    constant 1.0 would pass every other test here.
    """
    pytest.importorskip("ase")
    from parametrizani2.reference import ReferenceOptimizer, ReferenceSettings

    numbers = [6, 6, 1, 1]
    # a genuine, non-collinear H-C-C-H fragment: the dihedral 2-0-1-3 has to
    # be defined for `run` to accept a target at all
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0],
         [-0.5, 1.0, 0.0], [2.0, -0.5, 0.8]]
    )
    energies = {}
    for unit in ("eV", "hartree", "kcal/mol"):
        opt = ReferenceOptimizer(
            numbers=numbers,
            dihedrals=[(2, 0, 1, 3)],
            settings=ReferenceSettings(
                calculator_factory=_constant_energy_calculator(-1.0),
                check_structure=False,
                energy_unit=unit,
            ),
        )
        energies[unit] = opt.energy(positions)
    assert energies["kcal/mol"] == pytest.approx(-1.0, rel=1e-12)
    assert energies["hartree"] / energies["eV"] == pytest.approx(
        SWAP_FACTOR, rel=1e-9
    )
    assert energies["eV"] == pytest.approx(-EV_TO_KCAL_EXPECTED, rel=1e-12)
