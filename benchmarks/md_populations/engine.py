#!/usr/bin/env python
"""One integrator, three potentials: the MD driver for pre-audit item 9.

Why everything goes through ASE
-------------------------------

The requirement is "same temperature, timestep, integrator and seed across
all three".  OpenMM's ``LangevinMiddleIntegrator`` and ASE's ``Langevin`` are
*different* integrators with different splittings and different random-number
streams, so running the MM legs in OpenMM and the ANI-2x leg in ASE would
confound the potential with the propagator.  Instead there is exactly one
propagator -- ``ase.md.langevin.Langevin`` -- and the MM legs reach it through
:class:`OpenMMCalculator`, a thin ASE calculator that asks an OpenMM
``Context`` for the energy and forces at a given geometry.  The only thing
that differs between the three legs is the potential energy function.

Nonbonded settings, stated explicitly (this is a **gas-phase** calculation)
--------------------------------------------------------------------------

* ``AmberPrmtopFile.createSystem(constraints=None, rigidWater=False,
  removeCMMotion=False)`` on a topology built **without a box**
  (``generate_amber``'s default), so OpenMM's ``NonbondedForce`` uses
  ``NoCutoff``: every pair interacts, no cutoff, no switching function, no
  reaction field, no PME.  Verified at run time, not assumed -- see
  :func:`describe_nonbonded`.
* no constraints at all, so the X-H bonds stay flexible.  That matters twice:
  it is what makes the MM surface comparable with the reference surface
  (DESIGN.md 6), and it is what sets the timestep.
* 1-4 scaling is whatever the prmtop carries (GAFF2: ``SCEE = 1.2``,
  ``SCNB = 2.0``), identical in both MM legs because both come from the same
  mol2 and the same AM1-BCC charges.
* ``removeCMMotion=False``; ASE's ``Langevin`` is given ``fixcm=True``, so
  centre-of-mass drift is handled once, in the integrator, for all three legs.

ANI-2x is built by :func:`parametrizani2.reference.make_calculator`, i.e. the
same factory the ground-truth grids used, in float64 and with
``torch.set_num_threads(1)`` so that a replica is one core.

Timestep
--------

1 fs with no constraints on C-H/O-H is at the edge of what is acceptable.
:func:`energy_drift` measures it instead of asserting it: a short NVE
(Velocity-Verlet) run at the chosen timestep, reporting the total-energy drift
per picosecond per atom.  The number is recorded next to every trajectory.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: kcal/mol per eV
EV_TO_KCAL = 23.060547830618307

__all__ = [
    "MDSettings",
    "Trajectory",
    "OpenMMCalculator",
    "make_potential",
    "describe_nonbonded",
    "rotamer_start",
    "run_replica",
    "energy_drift",
]


# ==========================================================================
# settings
# ==========================================================================


@dataclass(frozen=True)
class MDSettings:
    """Every knob of the MD, identical for all three potentials."""

    temperature_K: float = 300.0
    #: fs
    timestep_fs: float = 1.0
    #: Langevin friction in ps^-1 (converted to ASE units at use)
    friction_per_ps: float = 1.0
    #: ps of trajectory kept per replica
    production_ps: float = 100.0
    #: ps discarded before the production block
    equilibration_ps: float = 5.0
    #: fs between recorded frames
    sample_interval_fs: float = 20.0
    #: base RNG seed; replica ``r`` uses ``seed + 1000 * r``
    seed: int = 20251124
    dtype: str = "float64"
    #: abort a replica once the instantaneous kinetic temperature exceeds
    #: this many times the target.  A potential that cannot be integrated is
    #: a *result*; this makes it a loud one instead of 100 ps of noise.
    abort_temperature_factor: float = 20.0

    @property
    def n_production_steps(self) -> int:
        return int(round(self.production_ps * 1000.0 / self.timestep_fs))

    @property
    def n_equilibration_steps(self) -> int:
        return int(round(self.equilibration_ps * 1000.0 / self.timestep_fs))

    @property
    def sample_every(self) -> int:
        return max(1, int(round(self.sample_interval_fs / self.timestep_fs)))

    def as_kwargs(self) -> Dict[str, Any]:
        """The constructor arguments, so a worker process can rebuild this."""
        from dataclasses import asdict

        return asdict(self)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "temperature_K": self.temperature_K,
            "timestep_fs": self.timestep_fs,
            "friction_per_ps": self.friction_per_ps,
            "production_ps": self.production_ps,
            "equilibration_ps": self.equilibration_ps,
            "sample_interval_fs": self.sample_interval_fs,
            "seed": self.seed,
            "dtype": self.dtype,
            "abort_temperature_factor": self.abort_temperature_factor,
            "integrator": (
                "ase.md.langevin.Langevin, fixcm=False (ASE 3.28 deprecates "
                "fixcm=True because it does not sample the correct NVT "
                "distribution for small systems; measured here as a 15% "
                "overshoot of the target temperature on 15 atoms). The "
                "centre of mass is left free: a dihedral is invariant under "
                "translation, so COM drift cannot touch the observable."
            ),
            "dof": "3N = 45 (no constraints, no COM removal)",
            "n_production_steps": self.n_production_steps,
            "n_equilibration_steps": self.n_equilibration_steps,
        }


@dataclass
class Trajectory:
    """One replica: the recorded torsion angles and the run's diagnostics."""

    potential: str
    replica: int
    start_label: str
    seed: int
    #: ``(n_frames, d)`` degrees, wrapped into [-180, 180)
    angles: np.ndarray
    #: ``(n_frames,)`` instantaneous kinetic temperature, K
    temperature: np.ndarray
    #: ``(n_frames,)`` potential energy, kcal/mol (absolute, potential-specific)
    potential_energy: np.ndarray
    ok: bool = True
    reason: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)


# ==========================================================================
# the OpenMM-backed ASE calculator
# ==========================================================================


class OpenMMCalculator:
    """ASE calculator over an OpenMM ``System`` built from an AMBER prmtop.

    Implements only what ``ase.md`` asks of a calculator
    (``get_potential_energy``, ``get_forces``, ``get_stress`` refused), which
    keeps it short enough to audit.  Energies come back in **eV** and forces
    in **eV/A**, because that is what every ASE calculator reports and what
    ``Langevin`` assumes.

    No cutoff, no constraints, no box: see the module docstring.
    """

    implemented_properties = ("energy", "free_energy", "forces")

    def __init__(self, prmtop_file: str, platform: str = "Reference"):
        from openmm import Context, VerletIntegrator, unit
        from openmm.app import AmberPrmtopFile
        import openmm

        self.prmtop_file = os.path.abspath(prmtop_file)
        self._prmtop = AmberPrmtopFile(self.prmtop_file)
        self._system = self._prmtop.createSystem(
            constraints=None, rigidWater=False, removeCMMotion=False
        )
        if self._system.usesPeriodicBoundaryConditions():
            raise ValueError(
                f"{prmtop_file!r} is periodic; item 9 is a gas-phase calculation"
            )
        # the integrator is never stepped: the Context exists only to evaluate
        # the potential at a geometry handed to it by ASE.
        self._integrator = VerletIntegrator(1.0 * unit.femtosecond)
        self._platform = openmm.Platform.getPlatformByName(platform)
        self._context = Context(self._system, self._integrator, self._platform)
        self._unit = unit
        self.results: Dict[str, Any] = {}
        self.atoms = None
        self._nonbonded = describe_nonbonded(self._system)

    # -- the small part of the ASE calculator protocol ``ase.md`` uses ----

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self._evaluate(atoms)
        return self.results["energy"]

    def get_forces(self, atoms=None):
        self._evaluate(atoms)
        return self.results["forces"]

    def get_property(self, name, atoms=None, allow_calculation=True):
        if name in ("energy", "free_energy"):
            return self.get_potential_energy(atoms)
        if name == "forces":
            return self.get_forces(atoms)
        raise NotImplementedError(f"OpenMMCalculator cannot compute {name!r}")

    def get_stress(self, atoms=None):  # pragma: no cover - never asked for
        raise NotImplementedError("gas phase: no stress")

    def calculation_required(self, atoms, quantities) -> bool:
        return not self._cached(atoms)

    # -- internals -------------------------------------------------------

    def _cached(self, atoms) -> bool:
        pos = np.asarray(atoms.get_positions(), dtype=float)
        last = self.results.get("positions")
        return last is not None and last.shape == pos.shape and np.array_equal(last, pos)

    def _evaluate(self, atoms) -> None:
        if atoms is None:
            atoms = self.atoms
        if atoms is None:
            raise ValueError("OpenMMCalculator needs an Atoms object")
        if self._cached(atoms):
            return
        pos = np.asarray(atoms.get_positions(), dtype=float)
        unit = self._unit
        self._context.setPositions(pos * 0.1)  # A -> nm
        state = self._context.getState(getEnergy=True, getForces=True)
        energy_kj = state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        forces_kj_nm = np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            ),
            dtype=float,
        )
        # kJ/mol -> eV ;  kJ/mol/nm -> eV/A
        kj_to_ev = 1.0 / (96.48533212331001)
        self.results = {
            "positions": pos.copy(),
            "energy": float(energy_kj * kj_to_ev),
            "free_energy": float(energy_kj * kj_to_ev),
            "forces": forces_kj_nm * (kj_to_ev * 0.1),
        }

    @property
    def nonbonded(self) -> Dict[str, Any]:
        return dict(self._nonbonded)


def describe_nonbonded(system) -> Dict[str, Any]:
    """The nonbonded settings of an OpenMM ``System``, read back out of it.

    Stated rather than assumed: the report has to name the nonbonded method,
    and reading it off the built ``System`` is the only way to be sure the
    prmtop did not quietly bring a box with it.
    """
    import openmm

    out: Dict[str, Any] = {"periodic": bool(system.usesPeriodicBoundaryConditions())}
    methods = {
        openmm.NonbondedForce.NoCutoff: "NoCutoff",
        openmm.NonbondedForce.CutoffNonPeriodic: "CutoffNonPeriodic",
        openmm.NonbondedForce.CutoffPeriodic: "CutoffPeriodic",
        openmm.NonbondedForce.Ewald: "Ewald",
        openmm.NonbondedForce.PME: "PME",
        openmm.NonbondedForce.LJPME: "LJPME",
    }
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if isinstance(force, openmm.NonbondedForce):
            out["nonbonded_method"] = methods.get(
                force.getNonbondedMethod(), str(force.getNonbondedMethod())
            )
            out["cutoff_nm"] = float(
                force.getCutoffDistance().value_in_unit(openmm.unit.nanometer)
            )
            out["uses_switching"] = bool(force.getUseSwitchingFunction())
            out["n_exceptions"] = int(force.getNumExceptions())
        out.setdefault("forces", []).append(type(force).__name__)
    out["n_constraints"] = int(system.getNumConstraints())
    return out


# ==========================================================================
# potentials
# ==========================================================================


def make_potential(
    kind: str,
    *,
    prmtop: Optional[str] = None,
    dtype: str = "float64",
    n_threads: int = 1,
) -> Tuple[Any, Dict[str, Any]]:
    """``(ase calculator, description)`` for ``'ani2x'`` or an AMBER prmtop."""
    if kind == "ani2x":
        from parametrizani2.reference import make_calculator

        calc, energy_unit = make_calculator(
            "ani2x", dtype=dtype, device="cpu", n_threads=n_threads
        )
        import torchani

        return calc, {
            "potential": "ANI-2x",
            "backend": f"torchani {torchani.__version__} (CPU, {dtype})",
            "energy_unit": energy_unit,
            "nonbonded": "n/a (neural network potential, no explicit nonbonded terms)",
        }
    if prmtop is None:
        raise ValueError(f"potential {kind!r} needs a prmtop")
    calc = OpenMMCalculator(prmtop)
    return calc, {
        "potential": kind,
        "backend": "OpenMM (Reference platform) through an ASE calculator",
        "prmtop": calc.prmtop_file,
        "energy_unit": "eV",
        "nonbonded": calc.nonbonded,
    }


# ==========================================================================
# starting structures
# ==========================================================================

#: the three staggered wells of a C-C torsion, by name
ROTAMER_ANGLES = {"anti": 180.0, "gauche+": 60.0, "gauche-": -60.0}
_WELL_NAMES = ("anti", "gauche+", "gauche-")

#: the nine rotamer combinations of the two **driven** torsions, each paired
#: with a hydroxyl (C-C-O-H) preset so that the nine starts also cover the
#: non-driven rotamer three times each.  That rotamer is the hidden variable
#: behind defect 1 in ``reports/CHANGES_PRE_AUDIT.md`` -- starting every
#: replica at the same O-H orientation would be the MD version of the same
#: mistake.
ROTAMER_STARTS: Tuple[Tuple[str, Tuple[float, float], float], ...] = tuple(
    (
        f"{a}/{b}",
        (ROTAMER_ANGLES[a], ROTAMER_ANGLES[b]),
        ROTAMER_ANGLES[_WELL_NAMES[(i * 3 + j) % 3]],
    )
    for i, a in enumerate(_WELL_NAMES)
    for j, b in enumerate(_WELL_NAMES)
)


def molecule_context(sysinfo):
    """The grid's own :class:`~parametrizani2.conformers.MoleculeContext`."""
    from parametrizani2.conformers import MoleculeContext

    return MoleculeContext(
        molblock=sysinfo.info["molblock"],
        dihedrals=tuple(tuple(int(i) for i in q) for q in sysinfo.dihedrals),
        names=tuple(str(x) for x in sysinfo.labels),
    )


def rotamer_start(
    sysinfo,
    target_deg: Sequence[float],
    *,
    seed: int = 0,
    rotamer_presets: Sequence[float] = (),
):
    """A geometry with the driven torsions set to ``target_deg``.

    Uses the package's own conformer machinery
    (:class:`parametrizani2.conformers.RDKitSequentialGenerator`) so that the
    starting structures are generated the same way the rebuilt ground-truth
    grid's were -- a fresh ETKDGv3 embedding per start **and** the non-driven
    rotamers preset, which is the fix recorded as defect 1 in
    ``reports/CHANGES_PRE_AUDIT.md``.

    Returns ``(positions, info)``; ``info`` carries the achieved angles so a
    start that missed its target cannot be used silently.
    """
    from parametrizani2.conformers import (
        RDKitSequentialGenerator,
        StartSpec,
        nondriven_rotamer_torsions,
    )

    ctx = molecule_context(sysinfo)
    rotamers = nondriven_rotamer_torsions(ctx)
    presets = tuple(float(x) for x in rotamer_presets)[: len(rotamers)]
    gen = RDKitSequentialGenerator(
        ctx,
        StartSpec(index=0, seed=int(seed), presets=presets),
        rotamers=rotamers,
    )
    res = gen.generate([float(x) for x in target_deg])
    if not res.ok or res.positions is None:
        raise RuntimeError(
            f"could not build a start at {list(target_deg)}: {res.reason}"
        )
    return np.asarray(res.positions, dtype=float), {
        "target_deg": [float(x) for x in target_deg],
        "achieved_deg": [float(x) for x in res.angles],
        "max_angle_error_deg": float(res.max_err),
        "rotamer_quartets": [[int(i) for i in q] for q in rotamers],
        "rotamer_presets_deg": [float(x) for x in presets],
        "start_label": res.start_label,
    }


# ==========================================================================
# the integrator
# ==========================================================================


def _ase_atoms(numbers: Sequence[int], positions: np.ndarray, calc):
    from ase import Atoms

    atoms = Atoms(numbers=[int(z) for z in numbers], positions=np.asarray(positions, float))
    atoms.calc = calc
    if isinstance(calc, OpenMMCalculator):
        calc.atoms = atoms
    return atoms


def _friction_ase(friction_per_ps: float) -> float:
    """ps^-1 -> ASE inverse-time units (1 ASE time unit = 10.18 fs)."""
    from ase import units

    return float(friction_per_ps) * 1e-3 * (1.0 / units.fs)


def run_replica(
    calc,
    numbers: Sequence[int],
    start_positions: np.ndarray,
    quartets: Sequence[Sequence[int]],
    settings: MDSettings,
    *,
    potential: str = "",
    replica: int = 0,
    start_label: str = "",
    seed: Optional[int] = None,
) -> Trajectory:
    """One Langevin replica; records the driven torsions every ``sample_every`` steps.

    Failure is reported, never hidden: a non-finite energy or geometry stops
    the replica and comes back as ``ok=False`` with the step it died at.  A
    potential that cannot be integrated at the agreed timestep is a *result*,
    not something to work around by changing the timestep for that leg only.
    """
    from ase import units
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

    from parametrizani2.topology import measure_dihedrals

    seed = int(settings.seed + 1000 * replica if seed is None else seed)
    atoms = _ase_atoms(numbers, start_positions, calc)
    rng = np.random.RandomState(seed)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=settings.temperature_K, rng=rng
    )
    # No Stationary()/ZeroRotation() and fixcm=False: with 15 atoms ASE's
    # fixcm=True overshoots the target temperature by 15% (measured), which
    # is the deprecation warning ASE 3.28 emits.  A dihedral is invariant
    # under rigid translation and rotation, so leaving both free costs the
    # observable nothing and makes 3N the correct dof count.
    dyn = Langevin(
        atoms,
        timestep=settings.timestep_fs * units.fs,
        temperature_K=settings.temperature_K,
        friction=_friction_ase(settings.friction_per_ps),
        fixcm=False,
        rng=rng,
        logfile=None,
    )
    t_abort = settings.temperature_K * settings.abort_temperature_factor

    quarts = [tuple(int(i) for i in q) for q in quartets]
    angles: List[np.ndarray] = []
    temps: List[float] = []
    epots: List[float] = []
    ok, reason = True, ""

    def record() -> bool:
        pos = atoms.get_positions()
        if not np.all(np.isfinite(pos)):
            return False
        try:
            epot = float(atoms.get_potential_energy()) * EV_TO_KCAL
        except Exception as exc:  # noqa: BLE001
            epots.append(float("nan"))
            raise RuntimeError(f"potential evaluation failed: {exc}") from exc
        if not np.isfinite(epot):
            return False
        temperature = float(atoms.get_temperature())
        angles.append(np.asarray(measure_dihedrals(pos, quarts), dtype=float))
        temps.append(temperature)
        epots.append(epot)
        if temperature > t_abort:
            raise RuntimeError(
                f"kinetic temperature {temperature:.3g} K exceeds "
                f"{settings.abort_temperature_factor:g}x the target "
                f"({settings.temperature_K:g} K): this potential cannot be "
                "integrated at the agreed timestep"
            )
        return True

    n_eq = settings.n_equilibration_steps
    n_prod = settings.n_production_steps
    every = settings.sample_every
    try:
        if n_eq:
            dyn.run(n_eq)
            if not np.all(np.isfinite(atoms.get_positions())):
                raise RuntimeError("geometry went non-finite during equilibration")
        done = 0
        if not record():
            raise RuntimeError("non-finite state at the start of production")
        while done < n_prod:
            chunk = min(every, n_prod - done)
            dyn.run(chunk)
            done += chunk
            if not record():
                raise RuntimeError(f"non-finite state at production step {done}")
    except Exception as exc:  # noqa: BLE001
        ok = False
        reason = str(exc)

    arr = (
        np.asarray(angles, dtype=float)
        if angles
        else np.zeros((0, len(quarts)), dtype=float)
    )
    return Trajectory(
        potential=potential,
        replica=replica,
        start_label=start_label,
        seed=seed,
        angles=arr,
        temperature=np.asarray(temps, dtype=float),
        potential_energy=np.asarray(epots, dtype=float),
        ok=ok,
        reason=reason,
        diagnostics={
            "n_frames": int(arr.shape[0]),
            "n_steps_completed": int(len(angles) * every) if angles else 0,
            "mean_temperature_K": float(np.mean(temps)) if temps else float("nan"),
            "sd_temperature_K": float(np.std(temps)) if temps else float("nan"),
        },
    )


def energy_drift(
    calc,
    numbers: Sequence[int],
    positions: np.ndarray,
    *,
    timestep_fs: float = 1.0,
    n_steps: int = 2000,
    temperature_K: float = 300.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """NVE total-energy drift at ``timestep_fs``, in kcal/mol/ps/atom.

    The honest way to justify a timestep for a system with no constraints:
    integrate the *same* potential without a thermostat and look at what the
    total energy does.  A Langevin thermostat hides integration error by
    construction, so this has to be measured separately.
    """
    from ase import units
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    from ase.md.verlet import VelocityVerlet

    atoms = _ase_atoms(numbers, positions, calc)
    rng = np.random.RandomState(int(seed))
    MaxwellBoltzmannDistribution(atoms, temperature_K=temperature_K, rng=rng)
    dyn = VelocityVerlet(atoms, timestep=timestep_fs * units.fs, logfile=None)
    etot: List[float] = []
    n_chunks = 40
    chunk = max(1, n_steps // n_chunks)
    etot.append(
        float(atoms.get_potential_energy() + atoms.get_kinetic_energy()) * EV_TO_KCAL
    )
    for _ in range(n_chunks):
        dyn.run(chunk)
        e = float(atoms.get_potential_energy() + atoms.get_kinetic_energy())
        if not np.isfinite(e):
            break
        etot.append(e * EV_TO_KCAL)
    arr = np.asarray(etot, dtype=float)
    ps = (len(arr) - 1) * chunk * timestep_fs / 1000.0
    natoms = len(numbers)
    slope = float(np.polyfit(np.arange(arr.size), arr, 1)[0]) if arr.size > 2 else float("nan")
    return {
        "timestep_fs": float(timestep_fs),
        "n_steps": int((len(arr) - 1) * chunk),
        "ps": float(ps),
        "etot_range_kcal": float(np.max(arr) - np.min(arr)) if arr.size else float("nan"),
        "etot_sd_kcal": float(np.std(arr)) if arr.size else float("nan"),
        "drift_kcal_per_ps_per_atom": float(
            slope * (arr.size - 1) / ps / natoms
        ) if ps > 0 and arr.size > 2 else float("nan"),
        "finite": bool(np.all(np.isfinite(arr))) and len(arr) == n_chunks + 1,
    }
