"""The benchmark systems, their driven torsions, and their AMBER topology.

Atom-index consistency is the thing that matters most here: the *same* 0-based
indices must address the same atoms in the RDKit molecule, in the ASE/ANI
geometry and in the OpenMM system built from the prmtop.  We therefore build
the prmtop *from the RDKit molecule* (``MolToMolFile`` -> ``antechamber -fi
mdl`` -> ``parmchk2`` -> ``tleap``) and assert element-by-element that the order
survived.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2.types import DihedralSpec

__all__ = ["BenchSystem", "SYSTEMS", "get_system", "build_topology", "amber_bin_dir"]


# --------------------------------------------------------------------------
# system definitions
# --------------------------------------------------------------------------


@dataclass
class BenchSystem:
    """One benchmark molecule plus the torsions we drive on it."""

    name: str
    smiles: str
    # 0-based atom index quartets in the AddHs() molecule built from `smiles`.
    # Heavy atoms keep their SMILES order under Chem.AddHs, which is what makes
    # these literals stable.
    dihedral_indices: Tuple[Tuple[int, int, int, int], ...] = ()
    dihedral_names: Tuple[str, ...] = ()
    note: str = ""
    # multi-start rotamer presets: extra torsions (indices) that are set to
    # these values to create genuinely different starting structures
    rotamer_torsions: Tuple[Tuple[int, int, int, int], ...] = ()
    rotamer_values: Tuple[Tuple[float, ...], ...] = ()

    @property
    def d(self) -> int:
        return len(self.dihedral_indices)

    def mol(self, embed_seed: Optional[int] = 0xC0FFEE, mmff: bool = True):
        """Build the RDKit molecule with explicit Hs, optionally embedded."""
        from rdkit import Chem
        from rdkit.Chem import AllChem

        m = Chem.MolFromSmiles(self.smiles)
        if m is None:
            raise ValueError(f"bad SMILES for {self.name}: {self.smiles}")
        m = Chem.AddHs(m)
        if embed_seed is not None:
            ps = AllChem.ETKDGv3()
            ps.randomSeed = int(embed_seed)
            if AllChem.EmbedMolecule(m, ps) != 0:
                raise RuntimeError(f"ETKDG embedding failed for {self.name}")
            if mmff:
                AllChem.MMFFOptimizeMolecule(m, maxIters=2000)
        return m

    def specs(self) -> List[DihedralSpec]:
        from rdkit import Chem

        m = self.mol(embed_seed=None, mmff=False)
        ri = m.GetRingInfo()
        out = []
        for k, idx in enumerate(self.dihedral_indices):
            bond = m.GetBondBetweenAtoms(int(idx[1]), int(idx[2]))
            if bond is None:
                raise ValueError(f"{self.name}: no bond {idx[1]}-{idx[2]}")
            in_ring = bool(bond.IsInRing())
            name = self.dihedral_names[k] if k < len(self.dihedral_names) else f"t{k}"
            out.append(DihedralSpec(indices=tuple(int(i) for i in idx), in_ring=in_ring, name=name))
        return out


# 1-butanol  CCCCO : C0 C1 C2 C3 O4
_BUTANOL = BenchSystem(
    name="butanol",
    smiles="CCCCO",
    dihedral_indices=((0, 1, 2, 3), (1, 2, 3, 4)),
    dihedral_names=("C-C-C-C", "C-C-C-O"),
    note="thesis 2D headline system",
    # the O-H rotamer is the extra degree of freedom that is NOT driven
    rotamer_torsions=((2, 3, 4, 14),),
    rotamer_values=((60.0,), (180.0,), (-60.0,), (0.0,)),
)

# CH3CH2-S-S-CH2-OH  CCSSCO : C0 C1 S2 S3 C4 O5
_DISULFIDE = BenchSystem(
    name="ssdisulfide",
    smiles="CCSSCO",
    dihedral_indices=((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)),
    dihedral_names=("C-C-S-S", "C-S-S-C", "S-S-C-O"),
    note="thesis 3D system",
    rotamer_torsions=((3, 4, 5, 13),),
    rotamer_values=((60.0,), (180.0,), (-60.0,), (0.0,)),
)

# cyclohexylmethanol  OCC1CCCCC1 : O0 C1 C2(ring) C3 C4 C5 C6 C7(ring)
#   exocyclic driven torsion  O0-C1-C2-C3   (central bond C1-C2, acyclic)
#   endocyclic driven torsion C1-C2-C3-C4   (central bond C2-C3, IN RING)
_RING_MIXED = BenchSystem(
    name="ring_mixed",
    smiles="OCC1CCCCC1",
    dihedral_indices=((0, 1, 2, 3), (1, 2, 3, 4)),
    dihedral_names=("O-C-C-C(exo)", "C-C-C-C(endo)"),
    note="one exocyclic + one endocyclic torsion; tests v1's ring path for d>1",
    rotamer_torsions=((2, 1, 0, 8),),   # C-C-O-H hydroxyl rotamer
    rotamer_values=((60.0,), (180.0,), (-60.0,), (0.0,)),
)

# two *adjacent* endocyclic torsions in the SAME cyclohexane ring.
#   C2-C3-C4-C5 and C3-C4-C5-C6
_RING_BOTH = BenchSystem(
    name="ring_both",
    smiles="OCC1CCCCC1",
    dihedral_indices=((2, 3, 4, 5), (3, 4, 5, 6)),
    dihedral_names=("C-C-C-C(endo1)", "C-C-C-C(endo2)"),
    note="two coupled torsions inside the same 6-ring; DESIGN 11.3 well-posedness test",
    rotamer_values=(),
)

SYSTEMS: Dict[str, BenchSystem] = {
    s.name: s for s in (_BUTANOL, _DISULFIDE, _RING_MIXED, _RING_BOTH)
}


def get_system(name: str) -> BenchSystem:
    if name not in SYSTEMS:
        raise KeyError(f"unknown system {name!r}; have {sorted(SYSTEMS)}")
    return SYSTEMS[name]


# --------------------------------------------------------------------------
# AMBER topology
# --------------------------------------------------------------------------


def amber_bin_dir() -> Optional[str]:
    """Directory holding antechamber/tleap, even when it is not on PATH.

    The project env ships AmberTools inside the conda env's ``bin`` but the
    shell PATH does not necessarily include it.
    """
    if shutil.which("antechamber"):
        return os.path.dirname(shutil.which("antechamber"))
    import sys

    cand = os.path.join(os.path.dirname(sys.executable))
    if os.path.exists(os.path.join(cand, "antechamber")):
        return cand
    return None


def _run(cmd: Sequence[str], cwd: str, env: Dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


@dataclass
class Topology:
    prmtop: str
    inpcrd: str
    mol2: str
    frcmod: str
    atom_types: Tuple[str, ...]
    elements: Tuple[str, ...]


def build_topology(system: BenchSystem, work_dir: str, force_field: str = "gaff2") -> Topology:
    """antechamber (AM1-BCC) -> parmchk2 -> tleap, cached in ``work_dir``.

    Raises RuntimeError if AmberTools is missing or the element order changes.
    """
    os.makedirs(work_dir, exist_ok=True)
    prmtop = os.path.join(work_dir, "lig.prmtop")
    inpcrd = os.path.join(work_dir, "lig.inpcrd")
    mol2 = os.path.join(work_dir, "lig.mol2")
    frcmod = os.path.join(work_dir, "lig.frcmod")

    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = system.mol(embed_seed=0xC0FFEE, mmff=True)
    elements = tuple(a.GetSymbol() for a in m.GetAtoms())

    if not (os.path.exists(prmtop) and os.path.exists(mol2)):
        bindir = amber_bin_dir()
        if bindir is None:
            raise RuntimeError("AmberTools (antechamber) not found")
        env = dict(os.environ)
        env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
        env.setdefault("AMBERHOME", os.path.dirname(bindir))

        molfile = os.path.join(work_dir, "lig.mol")
        AllChem.MolToMolFile(m, molfile)
        r = _run(
            ["antechamber", "-i", "lig.mol", "-fi", "mdl", "-o", "lig.mol2", "-fo", "mol2",
             "-c", "bcc", "-at", force_field, "-pf", "y", "-nc", "0"],
            work_dir, env,
        )
        if not os.path.exists(mol2) or os.path.getsize(mol2) == 0:
            raise RuntimeError(f"antechamber failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        r = _run(["parmchk2", "-i", "lig.mol2", "-f", "mol2", "-o", "lig.frcmod",
                  "-s", force_field], work_dir, env)
        if not os.path.exists(frcmod):
            raise RuntimeError(f"parmchk2 failed:\n{r.stderr[-2000:]}")
        leapin = os.path.join(work_dir, "tleap.in")
        with open(leapin, "w") as fh:
            fh.write(
                f"source leaprc.{force_field}\n"
                f"LIG = loadmol2 lig.mol2\n"
                f"loadamberparams lig.frcmod\n"
                f"saveamberparm LIG lig.prmtop lig.inpcrd\n"
                f"savepdb LIG lig.pdb\n"
                f"quit\n"
            )
        r = _run(["tleap", "-f", "tleap.in"], work_dir, env)
        if not os.path.exists(prmtop) or os.path.getsize(prmtop) == 0:
            raise RuntimeError(f"tleap failed:\n{r.stdout[-2000:]}")

    types, els = _read_mol2_types(mol2)
    if tuple(els) != elements:
        raise RuntimeError(
            f"{system.name}: antechamber reordered atoms.\n"
            f"  rdkit: {elements}\n  mol2 : {tuple(els)}"
        )
    return Topology(prmtop, inpcrd, mol2, frcmod, tuple(types), elements)


def _read_mol2_types(path: str) -> Tuple[List[str], List[str]]:
    """Return (gaff atom types, element symbols) in mol2 order."""
    types: List[str] = []
    els: List[str] = []
    in_atoms = False
    with open(path) as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("@<TRIPOS>"):
                in_atoms = s == "@<TRIPOS>ATOM"
                continue
            if in_atoms and s:
                parts = s.split()
                if len(parts) < 6:
                    continue
                t = parts[5]
                types.append(t)
                # mol2 SYBYL-style types from antechamber are GAFF types like
                # c3, hc, oh, ss; the element is the leading letter(s).
                els.append(_element_from_gaff(t, parts[1]))
    return types, els


_TWO_LETTER = {"cl", "br", "si"}


def _element_from_gaff(gaff_type: str, atom_name: str) -> str:
    t = gaff_type.lower()
    if t[:2] in _TWO_LETTER:
        return t[:2].capitalize()
    return t[0].upper()
