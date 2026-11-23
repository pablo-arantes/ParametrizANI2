#!/usr/bin/env python
"""
Generate the ParametrizANI2 ground-truth full dihedral grids.

These are the reference surfaces Phase 3 scores every sparse fit against:
for every node of a full ``d``-dimensional grid we compute

1. ``E_ref``  -- a constrained ANI-2x optimization with ASE ``FixInternals``
   holding **all** ``d`` dihedrals (``fmax = 0.01`` eV/A, ``steps = 500``);
2. ``E_MM``   -- an OpenMM restrained minimization with every torsion sharing
   a driven central bond zeroed, restraint energy removed (DESIGN section 6);
3. ``E_GAFF2``-- the same restrained minimization with the torsions left at
   their default GAFF2 values, which gives Phase 3 the "GAFF2 baseline RMSE".

The grids are produced with ``parametrizani2.driver.compute_target_list`` --
the same code path the active loop uses -- so they double as an integration
test of the driver, the store and the resume logic.

Everything is resumable: each point is appended to a
:class:`parametrizani2.store.PointStore` as soon as it is computed, and
re-running the script skips what is already there.

Usage
-----
    python benchmarks/ground_truth/generate.py --molecule butane
    python benchmarks/ground_truth/generate.py --molecule all --workers 8

Run ``--molecule <name> --dry-run`` to see the point count and the estimated
wall time without computing anything.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os

import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2.driver import (  # noqa: E402
    MMOutcome,
    PointComputer,
    ReferenceOutcome,
    compute_target_list,
)
from parametrizani2.sampling import full_grid  # noqa: E402
from parametrizani2.store import PointStore  # noqa: E402
from parametrizani2.types import DihedralSpec, wrap_deg  # noqa: E402

logger = logging.getLogger("ground_truth")

HARTREE_TO_KCAL = 627.5094740631
KJ_TO_KCAL = 1.0 / 4.184


# ==========================================================================
# the three grids
# ==========================================================================


@dataclass(frozen=True)
class GridSpec:
    """One ground-truth grid: molecule, driven dihedrals, grid step."""

    name: str
    smiles: str
    #: 0-based atom index quartets, in the atom order of
    #: ``Chem.AddHs(Chem.MolFromSmiles(smiles))``
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    labels: Tuple[str, ...]
    step_deg: float
    note: str = ""

    @property
    def d(self) -> int:
        return len(self.dihedrals)

    @property
    def n_points(self) -> int:
        return int(round(360.0 / self.step_deg)) ** self.d


GRIDS: Dict[str, GridSpec] = {
    # d = 1, 36 points.  The thesis's 1D test case.
    "butane": GridSpec(
        name="butane",
        smiles="CCCC",
        dihedrals=((0, 1, 2, 3),),
        labels=("C-C-C-C",),
        step_deg=10.0,
    ),
    # d = 2, 576 points.  The thesis's 2D headline system.
    "butanol": GridSpec(
        name="butanol",
        smiles="CCCCO",
        dihedrals=((0, 1, 2, 3), (1, 2, 3, 4)),
        labels=("C-C-C-C", "C-C-C-O"),
        step_deg=15.0,
    ),
    # d = 3, 5,832 points -- exactly the thesis's 18x18x18 grid.
    "ccssco": GridSpec(
        name="ccssco",
        smiles="CCSSCO",
        dihedrals=((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)),
        labels=("C-C-S-S", "C-S-S-C", "S-S-C-O"),
        step_deg=20.0,
        note="CH3CH2SSCH2OH; the thesis's 3D case, same 18 nodes per dimension",
    ),
}


# ==========================================================================
# topology: SMILES -> mol2 (AM1-BCC) -> frcmod -> prmtop
# ==========================================================================


def _amber_env() -> Dict[str, str]:
    """PATH with the conda env's bin dir, where antechamber/tleap live."""
    env = dict(os.environ)
    bindir = os.path.dirname(os.path.abspath(sys.executable))
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    env.setdefault("AMBERHOME", os.path.dirname(bindir))
    return env


def _run(cmd: Sequence[str], cwd: str, label: str) -> subprocess.CompletedProcess:
    res = subprocess.run(
        list(cmd), cwd=cwd, env=_amber_env(), capture_output=True, text=True
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {res.returncode})\n"
            f"cmd: {' '.join(cmd)}\nstdout:\n{res.stdout[-3000:]}\n"
            f"stderr:\n{res.stderr[-3000:]}"
        )
    return res


def build_topology(spec: GridSpec, work_dir: str, force: bool = False) -> Dict[str, Any]:
    """Build the GAFF2 topology for ``spec`` and verify the atom order.

    Returns a dict with ``prmtop``, ``mol2``, ``frcmod``, ``molblock``,
    ``numbers`` (atomic numbers), ``atom_types`` (GAFF2 types, prmtop order)
    and ``natoms``.

    The RDKit atom order **must** survive into the prmtop, otherwise the
    dihedral indices mean different things on the two sides.  antechamber
    preserves MDL order; this is verified element-by-element and raises
    rather than quietly producing a wrong surface.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    os.makedirs(work_dir, exist_ok=True)
    cached = os.path.join(work_dir, "topology.json")
    if os.path.exists(cached) and not force:
        with open(cached) as fh:
            info = json.load(fh)
        if all(os.path.exists(info[k]) for k in ("prmtop", "mol2")):
            logger.info("reusing cached topology in %s", work_dir)
            info["numbers"] = list(info["numbers"])
            return info

    mol = Chem.MolFromSmiles(spec.smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {spec.smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xF00D
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"ETKDG embedding failed for {spec.name}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)

    mol_path = os.path.join(work_dir, f"{spec.name}.mol")
    Chem.MolToMolFile(mol, mol_path)

    mol2 = os.path.join(work_dir, f"{spec.name}.mol2")
    _run(
        [
            "antechamber", "-i", os.path.basename(mol_path), "-fi", "mdl",
            "-o", os.path.basename(mol2), "-fo", "mol2",
            "-c", "bcc", "-s", "2", "-at", "gaff2", "-pf", "y", "-nc", "0",
        ],
        work_dir, "antechamber",
    )
    frcmod = os.path.join(work_dir, f"{spec.name}.frcmod")
    _run(
        ["parmchk2", "-i", os.path.basename(mol2), "-f", "mol2",
         "-o", os.path.basename(frcmod), "-s", "gaff2"],
        work_dir, "parmchk2",
    )

    prmtop = os.path.join(work_dir, f"{spec.name}.prmtop")
    inpcrd = os.path.join(work_dir, f"{spec.name}.inpcrd")
    tleap_in = os.path.join(work_dir, "tleap.in")
    with open(tleap_in, "w") as fh:
        fh.write(
            "source leaprc.gaff2\n"
            f"LIG = loadmol2 {os.path.basename(mol2)}\n"
            f"loadamberparams {os.path.basename(frcmod)}\n"
            "check LIG\n"
            f"saveamberparm LIG {os.path.basename(prmtop)} {os.path.basename(inpcrd)}\n"
            f"savepdb LIG {spec.name}_gaff.pdb\n"
            "quit\n"
        )
    _run(["tleap", "-f", "tleap.in"], work_dir, "tleap")
    if not os.path.exists(prmtop) or os.path.getsize(prmtop) == 0:
        raise RuntimeError(f"tleap produced no prmtop for {spec.name}")

    # --- verify the atom order survived -------------------------------
    rdkit_numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    atom_types, mol2_elements = _parse_mol2_atoms(mol2)
    if len(atom_types) != len(rdkit_numbers):
        raise RuntimeError(
            f"{spec.name}: mol2 has {len(atom_types)} atoms, RDKit has "
            f"{len(rdkit_numbers)}"
        )
    want = [_element(z).upper() for z in rdkit_numbers]
    if mol2_elements != want:
        raise RuntimeError(
            f"{spec.name}: antechamber reordered the atoms.\n"
            f"  RDKit : {want}\n"
            f"  mol2  : {mol2_elements}\n"
            "Dihedral indices would be wrong; refusing to continue."
        )
    prm_numbers = _prmtop_atomic_numbers(prmtop)
    if prm_numbers != rdkit_numbers:
        raise RuntimeError(
            f"{spec.name}: prmtop atom order differs from RDKit.\n"
            f"  RDKit : {rdkit_numbers}\n  prmtop: {prm_numbers}"
        )

    info = {
        "prmtop": prmtop,
        "inpcrd": inpcrd,
        "mol2": mol2,
        "frcmod": frcmod,
        "molblock": Chem.MolToMolBlock(mol),
        "numbers": rdkit_numbers,
        "atom_types": atom_types,
        "natoms": len(rdkit_numbers),
    }
    with open(cached, "w") as fh:
        json.dump(info, fh, indent=2)
    return info


def _element(z: int) -> str:
    from rdkit.Chem import GetPeriodicTable

    return GetPeriodicTable().GetElementSymbol(int(z))


def _parse_mol2_atoms(path: str) -> Tuple[List[str], List[str]]:
    """Return ``(gaff_atom_types, element_symbols_upper)`` in mol2 order.

    The element comes from the atom *name* column (``C1``, ``H12``, ``CL3``),
    not from the GAFF type column, because GAFF types like ``c3``/``hc`` do
    not spell the element.
    """
    import re

    types: List[str] = []
    elements: List[str] = []
    in_atoms = False
    with open(path) as fh:
        for line in fh:
            if line.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                continue
            if line.startswith("@<TRIPOS>"):
                in_atoms = False
                continue
            if in_atoms and line.strip():
                parts = line.split()
                types.append(parts[5])
                match = re.match(r"[A-Za-z]+", parts[1])
                elements.append((match.group(0) if match else "?").upper())
    return types, elements


def _prmtop_atomic_numbers(path: str) -> List[int]:
    """Read ATOMIC_NUMBER (or derive it from the masses) from a prmtop."""
    sections: Dict[str, List[str]] = {}
    current = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("%FLAG"):
                current = line.split()[1]
                sections[current] = []
            elif line.startswith("%"):
                continue
            elif current:
                sections[current].append(line.rstrip("\n"))
    if "ATOMIC_NUMBER" in sections:
        vals: List[int] = []
        for line in sections["ATOMIC_NUMBER"]:
            vals.extend(int(x) for x in line.split())
        return vals
    masses: List[float] = []
    for line in sections.get("MASS", []):
        masses.extend(float(x) for x in line.split())
    table = {1.008: 1, 12.01: 6, 14.01: 7, 16.0: 8, 32.06: 16, 19.0: 9, 35.45: 17}
    out = []
    for m in masses:
        best = min(table, key=lambda k: abs(k - m))
        out.append(table[best])
    return out


def torsion_instances(
    molblock: str, dihedrals: Sequence[Sequence[int]]
) -> List[Tuple[int, int, int, int]]:
    """Every torsion quartet sharing a central bond with a driven dihedral.

    These are the instances whose angles are measured and stored at every
    grid node, so that Phase 2/3 can build the ``shared`` design matrix
    (DESIGN section 3.4) from the stored table without recomputing anything.
    """
    from rdkit import Chem

    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    out: List[Tuple[int, int, int, int]] = []
    seen = set()
    for quad in dihedrals:
        j, k = int(quad[1]), int(quad[2])
        aj, ak = mol.GetAtomWithIdx(j), mol.GetAtomWithIdx(k)
        for ni in aj.GetNeighbors():
            if ni.GetIdx() == k:
                continue
            for nl in ak.GetNeighbors():
                if nl.GetIdx() == j:
                    continue
                quartet = (ni.GetIdx(), j, k, nl.GetIdx())
                key = min(quartet, tuple(reversed(quartet)))
                if key in seen:
                    continue
                seen.add(key)
                out.append(tuple(int(x) for x in quartet))
    return out


# ==========================================================================
# engines
# ==========================================================================


@dataclass
class RDKitGeometrySource:
    """Strategy (a) of DESIGN section 4: set each dihedral, then restrained MMFF.

    A cached ETKDG+MMFF conformer is twisted to the target with
    ``SetDihedralDeg`` for each driven dihedral in turn, then MMFF-minimized
    with ``MMFFAddTorsionConstraint`` holding all ``d`` torsions.  The
    achieved angles are verified; a deviation above ``tol_deg`` is a failure,
    not a silently mislabelled point.

    Agent A is benchmarking the alternatives (warm start, multi-start); this
    class is the simple one, good enough to produce a dense grid where every
    node is reached from the same starting structure (so there is no
    path-dependence/hysteresis across the grid).
    """

    molblock: str
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    tol_deg: float = 1.0
    force_constant: float = 1.0e4
    max_iters: int = 1000
    name: str = "rdkit-sequential"
    _mol: Any = field(default=None, repr=False, compare=False)

    def _template(self):
        if self._mol is None:
            from rdkit import Chem

            self._mol = Chem.MolFromMolBlock(self.molblock, removeHs=False)
            if self._mol is None:
                raise RuntimeError("could not rebuild the molecule from its molblock")
        return self._mol

    def geometry_at(self, target, hint=None) -> np.ndarray:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms

        mol = Chem.Mol(self._template())
        conf = mol.GetConformer()
        for quad, ang in zip(self.dihedrals, target):
            rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in quad], float(ang))

        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is None:
            raise RuntimeError("MMFF typing failed")
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        for quad, ang in zip(self.dihedrals, target):
            ff.MMFFAddTorsionConstraint(
                *[int(i) for i in quad], False, float(ang), float(ang),
                float(self.force_constant),
            )
        ff.Minimize(maxIts=int(self.max_iters))

        achieved = np.array(
            [
                rdMolTransforms.GetDihedralDeg(conf, *[int(i) for i in q])
                for q in self.dihedrals
            ]
        )
        err = np.max(np.abs(wrap_deg(achieved - np.asarray(target, dtype=float))))
        if err > self.tol_deg:
            raise RuntimeError(
                f"MMFF torsion restraints held only to {err:.2f} deg "
                f"(tolerance {self.tol_deg} deg)"
            )
        return np.asarray(conf.GetPositions(), dtype=float)


@dataclass
class AniReferenceEngine:
    """ANI-2x constrained optimization holding all ``d`` dihedrals.

    Generalizes v1's ``_apply_dihedral_constraint`` from one dihedral to
    ``d``: a single ASE ``FixInternals(dihedrals_deg=[...])`` carrying every
    driven torsion, then LBFGS to ``fmax`` (eV/A).  Non-convergence within
    ``steps`` is a recorded failure.
    """

    numbers: Tuple[int, ...]
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    instances: Tuple[Tuple[int, int, int, int], ...] = ()
    fmax: float = 0.01
    steps: int = 500
    model: str = "ANI2x"
    angle_tol_deg: float = 1.0
    name: str = "ani2x"
    _calc: Any = field(default=None, repr=False, compare=False)

    def _calculator(self):
        if self._calc is None:
            import torch
            import torchani

            torch.set_num_threads(1)
            self._calc = getattr(torchani.models, self.model)().ase()
        return self._calc

    def optimize(self, target, positions: np.ndarray) -> ReferenceOutcome:
        from ase import Atoms
        from ase.constraints import FixInternals
        from ase.optimize import LBFGS

        atoms = Atoms(
            numbers=list(self.numbers), positions=np.asarray(positions, dtype=float)
        )
        atoms.calc = self._calculator()
        constraint = FixInternals(
            dihedrals_deg=[
                [float(ang), [int(i) for i in quad]]
                for quad, ang in zip(self.dihedrals, target)
            ]
        )
        atoms.set_constraint(constraint)
        opt = LBFGS(atoms, logfile=None)
        converged = bool(opt.run(fmax=self.fmax, steps=self.steps))
        e_ev = float(atoms.get_potential_energy())
        achieved = tuple(
            float(wrap_deg(atoms.get_dihedral(*[int(i) for i in q])))
            for q in self.dihedrals
        )
        err = float(
            np.max(np.abs(wrap_deg(np.asarray(achieved) - np.asarray(target, float))))
        )
        inst = [
            float(wrap_deg(atoms.get_dihedral(*[int(i) for i in q])))
            for q in self.instances
        ]
        meta = {
            "steps": int(opt.get_number_of_steps()),
            "fmax_reached": float(
                np.max(np.linalg.norm(atoms.get_forces(), axis=1))
            ),
            "angle_error_deg": err,
            "instance_angles": inst,
            "backend": self.model,
        }
        if not converged:
            return ReferenceOutcome(
                ok=False,
                e_ref=e_ev * 23.060547830619026,  # eV -> kcal/mol, kept for the record
                positions=atoms.get_positions(),
                angles=achieved,
                reason=f"LBFGS did not reach fmax={self.fmax} in {self.steps} steps",
                meta=meta,
            )
        if err > self.angle_tol_deg:
            return ReferenceOutcome(
                ok=False,
                e_ref=e_ev * 23.060547830619026,
                positions=atoms.get_positions(),
                angles=achieved,
                reason=f"constraint drifted {err:.2f} deg from the target",
                meta=meta,
            )
        return ReferenceOutcome(
            ok=True,
            e_ref=e_ev * 23.060547830619026,
            positions=atoms.get_positions(),
            angles=achieved,
            meta=meta,
        )


@dataclass
class OpenMMEngine:
    """Restrained GAFF2 minimization, torsions zeroed, restraint removed.

    Generalizes v1's ``minimize_scan``.  Two systems are built once per
    worker and reused:

    ``zeroed``
        every torsion sharing a driven central bond has ``k = 0``, matching
        what the frcmod modification will do -- this is ``E_MM``;
    ``default``
        untouched GAFF2 -- this is the **GAFF2 baseline** surface Phase 3
        needs to quote the RMSE the fit has to beat.

    Both carry ``CustomTorsionForce`` restraints
    ``k*(1 - cos(theta - theta0))`` on all ``d`` driven torsions, in their
    own force group, and the restraint energy is **subtracted** from the
    reported energy (DESIGN section 6 fix 1); the penalty is kept as a
    diagnostic.  ``constraints=None`` (DESIGN section 6 fix 2), so X-H bonds
    are flexible on both sides.

    Acceptance
    ----------
    A restrained minimum does not sit exactly on the requested angle: with
    ``k = 1000`` kJ/mol the MM forces on a strained point can pull it a few
    degrees away.  That is **not** a failure, because the fit measures the
    angle where ``E_MM`` actually is (``angle_source="mm"``, DESIGN section
    3.4).  So the acceptance test is stated in **degrees**:
    ``angle_error_deg > angle_tol_deg`` (default 10, half of the coarsest
    ground-truth grid step) means the point has effectively slid towards a
    neighbouring node and is no longer the surface at this node -- that is a
    recorded failure.  The restraint penalty is a pure diagnostic;
    ``penalty_warn_kcal`` only sets a flag in ``meta``.
    """

    prmtop_path: str
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    instances: Tuple[Tuple[int, int, int, int], ...] = ()
    force_constant_kj: float = 1000.0
    tolerance_kj_nm: float = 0.001
    max_iterations: int = 1_000_000
    restraint_group: int = 31
    angle_tol_deg: float = 10.0
    penalty_warn_kcal: float = 0.5
    name: str = "openmm-gaff2"
    _sims: Any = field(default=None, repr=False, compare=False)

    def _build(self):
        if self._sims is not None:
            return self._sims
        import openmm as mm
        from openmm import unit
        from openmm.app import AmberPrmtopFile

        prmtop = AmberPrmtopFile(self.prmtop_path)
        sims = {}
        for mode in ("zeroed", "default"):
            system = prmtop.createSystem(constraints=None, removeCMMotion=False)
            for force in system.getForces():
                force.setForceGroup(0)
            if mode == "zeroed":
                central = set()
                for quad in self.dihedrals:
                    central.add((int(quad[1]), int(quad[2])))
                    central.add((int(quad[2]), int(quad[1])))
                n_zeroed = 0
                for force in system.getForces():
                    if not isinstance(force, mm.PeriodicTorsionForce):
                        continue
                    for j in range(force.getNumTorsions()):
                        p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(j)
                        if (p2, p3) in central:
                            force.setTorsionParameters(j, p1, p2, p3, p4, 1, 0.0, 0.0)
                            n_zeroed += 1
                sims["n_zeroed"] = n_zeroed
            # theta0 is a per-torsion parameter so one force covers all d
            # restraints and can be retargeted per grid node in place.
            restraint = mm.CustomTorsionForce("k*(1-cos(theta-theta0))")
            restraint.addGlobalParameter("k", self.force_constant_kj)
            restraint.addPerTorsionParameter("theta0")
            for quad in self.dihedrals:
                restraint.addTorsion(*[int(i) for i in quad], [0.0])
            restraint.setForceGroup(self.restraint_group)
            system.addForce(restraint)
            integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
            simulation = mm.app.Simulation(prmtop.topology, system, integrator)
            sims[mode] = (simulation, restraint, system)
        self._sims = sims
        return sims

    def _minimize(self, mode: str, target, positions: np.ndarray):
        import openmm as mm
        from openmm import unit

        sims = self._build()
        simulation, restraint, _system = sims[mode]
        for i, quad in enumerate(self.dihedrals):
            restraint.setTorsionParameters(
                i, *[int(a) for a in quad], [float(math.radians(float(target[i])))]
            )
        restraint.updateParametersInContext(simulation.context)
        simulation.context.setPositions(
            np.asarray(positions, dtype=float) * 0.1 * unit.nanometer
        )
        simulation.minimizeEnergy(
            tolerance=self.tolerance_kj_nm
            * unit.kilojoule_per_mole
            / unit.nanometer,
            maxIterations=self.max_iterations,
        )
        state = simulation.context.getState(getEnergy=True, getPositions=True)
        total = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        pen_state = simulation.context.getState(
            getEnergy=True, groups={self.restraint_group}
        )
        penalty = pen_state.getPotentialEnergy().value_in_unit(
            unit.kilocalorie_per_mole
        )
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        return float(total - penalty), float(penalty), np.asarray(pos, dtype=float)

    def minimize(self, target, positions: np.ndarray) -> MMOutcome:
        from ase import Atoms

        e_mm, pen, pos = self._minimize("zeroed", target, positions)
        e_gaff, pen_gaff, pos_gaff = self._minimize("default", target, positions)

        numbers = [1] * len(pos)  # only geometry matters for angles
        atoms = Atoms(numbers=numbers, positions=pos)
        achieved = tuple(
            float(wrap_deg(atoms.get_dihedral(*[int(i) for i in q])))
            for q in self.dihedrals
        )
        inst = {
            i: float(wrap_deg(atoms.get_dihedral(*[int(a) for a in q])))
            for i, q in enumerate(self.instances)
        }
        err = float(
            np.max(np.abs(wrap_deg(np.asarray(achieved) - np.asarray(target, float))))
        )
        atoms_g = Atoms(numbers=numbers, positions=pos_gaff)
        achieved_gaff = tuple(
            float(wrap_deg(atoms_g.get_dihedral(*[int(i) for i in q])))
            for q in self.dihedrals
        )
        err_gaff = float(
            np.max(
                np.abs(
                    wrap_deg(np.asarray(achieved_gaff) - np.asarray(target, float))
                )
            )
        )
        meta = {
            "e_gaff2": e_gaff,
            "e_gaff2_restraint": pen_gaff,
            "angles_gaff2": list(achieved_gaff),
            "angle_error_deg": err,
            "angle_error_gaff2_deg": err_gaff,
            "penalty_flagged": bool(abs(pen) > self.penalty_warn_kcal),
            "n_zeroed_torsions": int(self._build().get("n_zeroed", 0)),
            "backend": "gaff2/openmm",
        }
        reason = ""
        ok = True
        if not np.isfinite(e_mm) or not np.isfinite(e_gaff):
            ok, reason = False, "non-finite MM energy"
        elif err > self.angle_tol_deg:
            ok, reason = False, (
                f"restrained minimum sits {err:.2f} deg from the target "
                f"(tolerance {self.angle_tol_deg} deg); the point was not reached"
            )
        return MMOutcome(
            ok=ok,
            e_mm=e_mm,
            e_restraint=pen,
            positions=pos,
            angles=achieved,
            angles_instances=inst,
            reason=reason,
            meta=meta,
        )


@dataclass
class GroundTruthFactory:
    """Picklable factory: one :class:`PointComputer` per worker process."""

    molblock: str
    numbers: Tuple[int, ...]
    prmtop_path: str
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    instances: Tuple[Tuple[int, int, int, int], ...]
    fmax: float = 0.01
    steps: int = 500

    def __call__(self) -> PointComputer:
        geometry = RDKitGeometrySource(self.molblock, self.dihedrals)
        reference = AniReferenceEngine(
            numbers=self.numbers,
            dihedrals=self.dihedrals,
            instances=self.instances,
            fmax=self.fmax,
            steps=self.steps,
        )
        mm_engine = OpenMMEngine(
            prmtop_path=self.prmtop_path,
            dihedrals=self.dihedrals,
            instances=self.instances,
        )
        return PointComputer(geometry, reference, mm_engine, strategy="rdkit-sequential")


# ==========================================================================
# export
# ==========================================================================


def export_grid(store: PointStore, spec: GridSpec, out_dir: str) -> Dict[str, str]:
    """Write the committed, self-describing NPZ pair for one grid."""
    pts = store.points
    n = len(pts)
    d = spec.d
    inst_keys = sorted(
        {int(k) for p in pts if p.angles_instances for k in p.angles_instances}
    )

    def vec(getter, width):
        out = np.full((n, width), np.nan, dtype=float)
        for i, p in enumerate(pts):
            v = getter(p)
            if v is None:
                continue
            arr = np.atleast_1d(np.asarray(v, dtype=float))
            if arr.size == width:
                out[i] = arr
        return out

    def scal(getter):
        out = np.full(n, np.nan, dtype=float)
        for i, p in enumerate(pts):
            v = getter(p)
            if v is not None:
                try:
                    out[i] = float(v)
                except (TypeError, ValueError):
                    pass
        return out

    arrays = {
        "target": vec(lambda p: p.target, d),
        "e_ref": scal(lambda p: p.e_ref),
        "e_mm": scal(lambda p: p.e_mm),
        "e_mm_restraint": scal(lambda p: p.e_mm_restraint),
        "e_gaff2": scal(lambda p: (p.meta or {}).get("mm_e_gaff2")),
        "e_gaff2_restraint": scal(
            lambda p: (p.meta or {}).get("mm_e_gaff2_restraint")
        ),
        "angles_ref": vec(lambda p: p.angles_ref, d),
        "angles_mm": vec(lambda p: p.angles_mm, d),
        "angles_gaff2": vec(lambda p: (p.meta or {}).get("mm_angles_gaff2"), d),
        "angles_instances_mm": vec(
            lambda p: (
                None
                if not p.angles_instances
                else [p.angles_instances.get(k, np.nan) for k in inst_keys]
            ),
            max(len(inst_keys), 1),
        ),
        "angles_instances_ref": vec(
            lambda p: (p.meta or {}).get("ref_instance_angles"),
            max(len(inst_keys), 1),
        ),
        "ref_steps": scal(lambda p: (p.meta or {}).get("ref_steps")),
        "ref_fmax_reached": scal(lambda p: (p.meta or {}).get("ref_fmax_reached")),
        "ref_angle_error_deg": scal(lambda p: (p.meta or {}).get("ref_angle_error_deg")),
        "mm_angle_error_deg": scal(lambda p: (p.meta or {}).get("mm_angle_error_deg")),
        "gaff2_angle_error_deg": scal(
            lambda p: (p.meta or {}).get("mm_angle_error_gaff2_deg")
        ),
        "ok": np.array([bool(p.ok) for p in pts], dtype=bool),
        "reason": np.array([p.reason for p in pts], dtype=object),
        "wall_time": scal(lambda p: p.wall_time),
        "point_id": np.array([p.point_id for p in pts], dtype=np.int64),
    }
    meta = dict(store.meta)
    meta["instance_keys"] = inst_keys
    arrays["meta_json"] = np.array(json.dumps(meta), dtype=object)

    os.makedirs(out_dir, exist_ok=True)
    table = os.path.join(out_dir, f"{spec.name}_grid.npz")
    np.savez_compressed(table, **arrays)

    na = int(store.natoms or 0)
    geoms = None
    if na:
        gref = np.full((n, na, 3), np.nan, dtype=np.float32)
        gmm = np.full((n, na, 3), np.nan, dtype=np.float32)
        for i, p in enumerate(pts):
            if p.geom_ref is not None:
                gref[i] = np.asarray(p.geom_ref, dtype=np.float32)
            if p.geom_mm is not None:
                gmm[i] = np.asarray(p.geom_mm, dtype=np.float32)
        geoms = os.path.join(out_dir, f"{spec.name}_geoms.npz")
        np.savez_compressed(
            geoms,
            geom_ref=gref,
            geom_mm=gmm,
            point_id=arrays["point_id"],
            numbers=np.array(meta.get("numbers", []), dtype=np.int64),
            meta_json=arrays["meta_json"],
        )
    return {"table": table, "geometries": geoms}


# ==========================================================================
# driver
# ==========================================================================


def generate(
    spec: GridSpec,
    out_dir: str,
    work_root: str,
    workers: int = 8,
    dry_run: bool = False,
    limit: Optional[int] = None,
    rebuild_topology: bool = False,
) -> Dict[str, Any]:
    """Produce (or resume) one ground-truth grid and export it."""
    work_dir = os.path.join(work_root, spec.name)
    os.makedirs(work_dir, exist_ok=True)
    topo = build_topology(spec, work_dir, force=rebuild_topology)
    instances = torsion_instances(topo["molblock"], spec.dihedrals)
    targets = full_grid(spec.d, spec.step_deg)
    if limit:
        targets = targets[: int(limit)]

    logger.info(
        "%s: d=%d, step=%.0f deg, %d grid points, %d atoms, %d torsion instances",
        spec.name, spec.d, spec.step_deg, len(targets), topo["natoms"], len(instances),
    )
    if dry_run:
        return {"spec": spec.name, "n_points": len(targets), "dry_run": True}

    specs = [
        DihedralSpec(
            indices=tuple(int(i) for i in quad),
            atom_types=tuple(topo["atom_types"][int(i)] for i in quad),
            name=label,
        )
        for quad, label in zip(spec.dihedrals, spec.labels)
    ]
    meta = {
        "molecule": spec.name,
        "smiles": spec.smiles,
        "d": spec.d,
        "grid_step_deg": spec.step_deg,
        "n_grid_points": int(round(360.0 / spec.step_deg)) ** spec.d,
        "dihedrals": [list(map(int, q)) for q in spec.dihedrals],
        "dihedral_labels": list(spec.labels),
        "quartet_keys": [s.quartet_key for s in specs],
        "atom_types": topo["atom_types"],
        "numbers": topo["numbers"],
        "natoms": topo["natoms"],
        "instances": [list(map(int, q)) for q in instances],
        "reference": {
            "backend": "torchani ANI-2x (CPU)",
            "constraint": "ase.constraints.FixInternals, all d dihedrals",
            "optimizer": "ase.optimize.LBFGS",
            "fmax_eV_per_A": 0.01,
            "max_steps": 500,
            "angle_tol_deg": 1.0,
        },
        "mm": {
            "force_field": "gaff2 (antechamber AM1-BCC + parmchk2 + tleap)",
            "constraints": None,
            "nonbonded": "NoCutoff (gas phase)",
            "restraint": "CustomTorsionForce k*(1-cos(theta-theta0)), k=1000 kJ/mol",
            "restraint_energy": "removed from e_mm; kept as e_mm_restraint",
            "zeroed": "all torsions sharing a driven central bond",
            "tolerance_kJ_per_mol_nm": 0.001,
            "gaff2_baseline": "same minimization with torsions NOT zeroed (e_gaff2)",
            "accept_angle_tol_deg": 10.0,
            "accept_note": "a point is rejected when the restrained minimum sits "
                           "more than accept_angle_tol_deg from the requested "
                           "angle; the restraint penalty is only a diagnostic, "
                           "because the fit uses the achieved MM angle",
            "penalty_warn_kcal": 0.5,
        },
        "geometry": {
            "strategy": "rdkit-sequential",
            "detail": "ETKDGv3 seed 0xF00D + MMFF94 template, SetDihedralDeg per "
                      "dihedral, MMFF minimization with MMFFAddTorsionConstraint "
                      "on all d torsions, achieved angles verified to 1.0 deg",
        },
        "note": spec.note,
    }

    store_dir = os.path.join(work_dir, "store")
    store = PointStore.open_or_create(
        store_dir, meta=meta, natoms=topo["natoms"], check_compatible=True
    )
    # on a resume the compatibility keys have just been verified identical,
    # so refreshing the descriptive keys is safe and keeps the committed
    # documentation in step with the code that produced the points
    store.update_meta(meta)
    factory = GroundTruthFactory(
        molblock=topo["molblock"],
        numbers=tuple(int(z) for z in topo["numbers"]),
        prmtop_path=topo["prmtop"],
        dihedrals=tuple(tuple(int(i) for i in q) for q in spec.dihedrals),
        instances=tuple(tuple(int(i) for i in q) for q in instances),
    )
    t0 = time.time()
    stats = compute_target_list(
        targets,
        computer_factory=factory,
        computer=None if workers > 1 else factory(),
        store=store,
        n_workers=int(workers),
        batch_size=max(8, int(workers) * 4),
        progress_every=max(20, int(workers) * 8),
    )
    stats["wall_time_total"] = time.time() - t0
    stats["molecule"] = spec.name
    stats["n_in_store"] = len(store)
    stats["n_ok_in_store"] = len(store.ok_points())
    stats["n_failed_in_store"] = len(store.failed_points())
    stats["failure_summary"] = store.failure_summary()
    stats["total_point_cpu_seconds"] = float(
        sum(p.wall_time for p in store.points)
    )
    # the stats must be in meta *before* the export, so the committed NPZ
    # carries the generation log of the grid it actually contains
    store.update_meta({"generation_stats": stats})
    paths = export_grid(store, spec, out_dir)
    stats["exported"] = paths
    stats["sizes"] = {
        k: (os.path.getsize(v) if v and os.path.exists(v) else None)
        for k, v in paths.items()
    }
    store.update_meta({"export": {"paths": paths, "sizes": stats["sizes"]}})
    store.close()
    logger.info("%s: %s", spec.name, json.dumps(stats, indent=2, default=str))
    return stats


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--molecule", default="all",
        choices=sorted(GRIDS) + ["all"],
        help="which grid to generate (default: all)",
    )
    ap.add_argument("--workers", type=int, default=8,
                    help="worker processes, each single-threaded (default 8)")
    ap.add_argument("--out-dir", default=HERE)
    ap.add_argument("--work-root", default=os.path.join(HERE, "work"))
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N grid nodes (smoke test)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rebuild-topology", action="store_true")
    ap.add_argument("--log", default="INFO")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    names = sorted(GRIDS) if args.molecule == "all" else [args.molecule]
    # cheapest first, so a failure shows up fast
    names.sort(key=lambda n: GRIDS[n].n_points)
    all_stats = []
    for name in names:
        all_stats.append(
            generate(
                GRIDS[name],
                out_dir=args.out_dir,
                work_root=args.work_root,
                workers=args.workers,
                dry_run=args.dry_run,
                limit=args.limit,
                rebuild_topology=args.rebuild_topology,
            )
        )
    print(json.dumps(all_stats, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
