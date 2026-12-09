"""
Topology and force-field export for ParametrizANI2.

Everything downstream of the fit lives here: molecule preparation, the torsion
inventory the fitting engine's ``shared`` design-matrix mode consumes, writing
an ``frcmod`` for **several** fitted atom-type quartets at once, rebuilding
AMBER/GROMACS/OpenMM topologies from it, and verifying that what AMBER ends up
assigning is what was fitted.

This is the generalization of ParametrizANI v1's ``topology_gen.py``, which
could export exactly one dihedral.

====================================================================
THE FITTED GLOBAL CONSTANT IS NOT EXPORTABLE - COMPARE RELATIVE ENERGIES ONLY
====================================================================

The fit (DESIGN.md 3.1/3.3) is

    E_fit(phi) = c0 + E_MM^zeroed(phi)
                 + sum_q sum_n A_{q,n} cos(n * phi_q - delta_{q,n})

while the AMBER torsion form an ``frcmod`` can express is

    E_amber(phi) = sum_q sum_n (PK_{q,n} / IDIVF) * (1 + cos(PN * phi_q - PHASE))

With ``PK = A`` and ``PHASE = delta`` the *shape* is identical, but every AMBER
term carries its own ``+PK`` constant, so

    E_fit - (E_MM^zeroed + E_amber) = c0 - sum_{q,n} A_{q,n} = const.

``FitResult.constant`` has **no slot in an frcmod** and is deliberately not
written: the AMBER dihedral record has no constant field, and a ``PN = 0`` term
is not a portable way to smuggle one in (v1 silently dropped exactly such a
term - see DESIGN.md 7). The consequence is a hard rule for every caller:

    *All* round-trip, RMSE and validation comparisons between ``E_fit`` and a
    rebuilt topology must be done on **relative** energies - subtract a common
    reference point from both sides first.  Comparing absolute energies will
    show a constant disagreement of ``c0 - sum A``, which is correct behaviour
    and not a bug.

The same sentence is written into the frcmod title line
(:data:`CONSTANT_OFFSET_REMARK`) so that the file carries its own caveat.

AMBER DIHE format notes (the sharp edges, all verified against
AmberTools 24.8 ``tleap`` and ParmEd 4.3.1 on this machine)
-----------------------------------------------------------

* Record layout, copied from ``gaff2.dat``/``parmchk2``::

      at1-at2-at3-at4  IDIVF        PK          PHASE              PN
      |<--- 11 ---->|<- 4 ->|<-- 9 -->|<---- 14 ---->|<------ 16 ----->|
      c3-c3-c3-c3   1    0.520         0.000           3.000

* The **type field is 2 characters per type**, left-justified and padded, with
  ``-`` separators: ``o -c -ns-c3``, ``X -c3-c3-X ``.  GAFF/GAFF2 really do
  have one-character types (``c n o s f i``) and ``parmchk2`` really does emit
  ``X`` wildcards, so the padding is not cosmetic.  Types longer than two
  characters cannot be represented in this record at all and are refused.

* **All but the last term of a given type must carry a NEGATIVE PN.**  A
  positive ``PN`` means "this type is finished".  ``tleap`` happens to be
  permissive and appends anyway, but **ParmEd truncates the series to the last
  line**, and ParmEd is what the GROMACS and OpenMM export paths go through -
  so a wrong sign silently throws away every term but one in those outputs.

* An frcmod **wildcard** (``X -c3-c3-X``) does **not** override a *specific*
  entry in ``gaff2.dat``; worse, a wildcard zero can be *appended* to the
  parm.dat wildcard series as an extra term rather than replacing it.  Zeroing
  a torsion therefore requires an **explicit specific zero line for every
  quartet the molecule actually contains** on that central bond - which is what
  :func:`update_frcmod` emits.  A matching wildcard line in the baseline is
  additionally zeroed in place (never deleted: deleting it could leave
  ``tleap`` with no parameter at all).

* That in-place zeroing of the baseline wildcard is **not** a second line of
  defence - it is load-bearing, and the direction of the merge is decided by
  **file order**.  Measured on AmberTools 24.8 with n-butane and a baseline
  ``X -c3-c3-X  9  9.900  0.000  3.000``: an explicit ``c3-c3-c3-hc`` zero
  written *before* the wildcard does not suppress it - ``tleap`` appends
  ``PK/IDIVF = 1.100`` kcal/mol to the specific series - while the same zero
  written *after* the wildcard does suppress it.  :func:`update_frcmod` inserts
  its lines at the top of the ``DIHE`` section, i.e. in the losing order, so
  ``zero_wildcards=False`` leaks a non-zero baseline wildcard onto every
  specific quartet on the bond.  The default is ``True`` and the non-default
  records a loud warning in :attr:`FrcmodUpdate.warnings`.

* ``PK >= 0`` always.  The fitting engine folds the sign into ``PHASE``
  (DESIGN.md 3.1).  A negative ``PK`` is legal AMBER but is refused here;
  :func:`fold_to_positive_pk` does the conversion explicitly, and *changes the
  unexportable constant by 2*|PK|*, which is why it is not done silently.

* ``PN = 0`` terms are refused: see the constant caveat above.

No silent failures
------------------
Every external tool (``antechamber``, ``parmchk2``, ``tleap``) is run with its
output captured; a non-zero exit, a missing expected output file, or a
``Fatal Error``/``Errors = N`` banner in ``tleap``'s log raises
:class:`ExternalToolError` carrying the captured stdout/stderr.  A half-built
topology is never returned.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

from .types import DihedralSpec, FitTerm, ParameterSet, TorsionInstance

logger = logging.getLogger(__name__)

__all__ = [
    # defaults / constants
    "DEFAULT_FORCE_FIELD",
    "DEFAULT_CHARGE_METHOD",
    "DEFAULT_PK_DECIMALS",
    "DEFAULT_PHASE_DECIMALS",
    "CONSTANT_OFFSET_REMARK",
    "FRCMOD_SECTIONS",
    # errors
    "ExternalToolError",
    "FrcmodFormatError",
    # tool discovery
    "amber_executable",
    "ambertools_available",
    # mol2 / connectivity
    "Mol2Topology",
    "read_mol2",
    # preparation
    "MoleculePrep",
    "prepare_molecule",
    "smiles_to_sdf",
    "run_antechamber",
    "run_parmchk2",
    # geometry
    "measure_dihedral",
    "measure_dihedrals",
    # inventory
    "canonical_quartet_key",
    "canonical_bond_key",
    "enumerate_torsions",
    "resolve_dihedral_specs",
    "TorsionInventory",
    "build_torsion_inventory",
    # frcmod
    "DiheRecord",
    "FrcmodUpdate",
    "format_type_field",
    "format_dihe_line",
    "phase_in_range",
    "parameter_set_lines",
    "fold_to_positive_pk",
    "write_frcmod",
    "read_frcmod",
    "update_frcmod",
    # export
    "generate_amber",
    "generate_gromacs",
    "generate_openmm",
    "generate_all",
    # verification
    "RoundTripReport",
    "amber_torsion_parameter_sets",
    "prmtop_torsion_energy",
    "analytic_torsion_energy",
    "torsion_energy_at_angles",
    "verify_frcmod_round_trip",
]


# --------------------------------------------------------------------------
# documented defaults
# --------------------------------------------------------------------------

#: Atom typing / parameter set used by ``antechamber -at`` and ``parmchk2 -s``
#: and sourced by ``tleap`` as ``leaprc.<force_field>``.  v1's default.
DEFAULT_FORCE_FIELD = "gaff2"

#: ``antechamber -c`` flag.  ``bcc`` is AM1-BCC, v1's default.  Charges are
#: *not* refitted by ParametrizANI2 (DESIGN.md 11.6).
DEFAULT_CHARGE_METHOD = "bcc"

#: Decimals written for ``PK`` and ``PHASE``.  ``gaff2.dat``/``parmchk2`` use 3.
#: 7 and 6 are what ``fitting.frcmod_dihe_lines`` writes: at 4/4 the export's
#: own text rounding cost up to ~1e-3 kcal/mol over a grid (``n_terms`` x half
#: a 1e-4 quantum; ``benchmarks/validation/export_faithfulness.py``), at 7/6 it
#: is ~1e-6..1e-5.  Everything after the 11-character type field is
#: free-format, so the wider numbers only widen the line: ``tleap`` reads them
#: back with 0 errors and 0 warnings, every DIHE record recovered, worst PK
#: difference 4.6e-08 (``benchmarks/validation/export_tleap_roundtrip.py``).
#: Owner decision of 2026-12-09 (DESIGN 3.8h).
DEFAULT_PK_DECIMALS = 7
DEFAULT_PHASE_DECIMALS = 6

#: Written as the frcmod title line.  The frcmod format has exactly one free
#: text line (line 1): anything else before the first section header is parsed
#: as data by ParmEd, so the caveat has to fit here.
CONSTANT_OFFSET_REMARK = (
    "Remark: ParametrizANI2 fitted torsions. The fitted GLOBAL CONSTANT is NOT "
    "exportable - AMBER sum PK(1+cos(PN*phi-PHASE)) differs from E_fit by a "
    "constant, so validate RELATIVE energies only."
)

#: Short form stamped as a trailing comment on every line this module inserts.
#: Also the idempotence marker: a line carrying it is one we own.
_LINE_TAG_FIT = "PANI2 fit (relative E only)"
_LINE_TAG_ZERO = "PANI2 zeroed"

#: frcmod section keywords, in ParmEd's spelling.  ``None`` maps the title line.
FRCMOD_SECTIONS = (
    "MASS",
    "BOND",
    "ANGLE",
    "ANGL",
    "DIHE",
    "DIHED",
    "DIHEDRAL",
    "IMPR",
    "IMPROP",
    "IMPROPER",
    "NONB",
    "NONBON",
    "NONBOND",
    "NONBONDED",
    "LJEDIT",
)

_DIHE_SECTION_NAMES = frozenset({"DIHE", "DIHED", "DIHEDRAL"})

# AMBER DIHE record column widths (type field, IDIVF, PK, PHASE, PN).
_TYPE_FIELD_WIDTH = 11
_IDIVF_WIDTH = 4
_PK_WIDTH = 9
_PHASE_WIDTH = 14
_PN_WIDTH = 16

# Mirrors ParmEd's parameter-file regexes so that anything we accept, ParmEd
# accepts, and vice versa.
_FLOAT = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
_DIHE_RE = re.compile(
    r"^(..?)-(..?)-(..?)-(..?)\s+" + _FLOAT + r"\s+" + _FLOAT + r"\s+" + _FLOAT + r"\s+" + _FLOAT
)
_DIHE_CONT_RE = re.compile(
    r"^\s*" + _FLOAT + r"\s+" + _FLOAT + r"\s+" + _FLOAT + r"\s+" + _FLOAT
)


class ExternalToolError(RuntimeError):
    """An external program failed, or produced no/partial output.

    Carries the command, return code and captured stdout/stderr so a failure is
    diagnosable from the exception alone.
    """

    def __init__(
        self,
        tool: str,
        command: Sequence[str],
        returncode: Optional[int],
        stdout: str,
        stderr: str,
        detail: str = "",
    ) -> None:
        self.tool = tool
        self.command = list(command)
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""
        self.detail = detail
        msg = [f"{tool} failed"]
        if returncode is not None:
            msg.append(f"(exit {returncode})")
        if detail:
            msg.append(f"- {detail}")
        msg.append("\n  command: " + " ".join(self.command))
        if self.stderr.strip():
            msg.append("\n  stderr:\n" + _indent(self.stderr[-4000:]))
        if self.stdout.strip():
            msg.append("\n  stdout:\n" + _indent(self.stdout[-4000:]))
        super().__init__(" ".join(msg))


class FrcmodFormatError(ValueError):
    """An frcmod line, or a parameter set, cannot be expressed in AMBER's
    fixed-column DIHE record."""


def _indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in text.rstrip().splitlines())


# --------------------------------------------------------------------------
# external tools
# --------------------------------------------------------------------------


def amber_executable(name: str) -> str:
    """Absolute path to an AmberTools executable.

    Looked up in ``PATH``, then ``$AMBERHOME/bin``, then next to the running
    interpreter (which is where a conda AmberTools install puts them even when
    the environment is not activated).

    Raises
    ------
    ExternalToolError
        If the executable cannot be found anywhere.
    """
    found = shutil.which(name)
    if found:
        return found
    candidates = []
    amberhome = os.environ.get("AMBERHOME")
    if amberhome:
        candidates.append(os.path.join(amberhome, "bin", name))
    candidates.append(os.path.join(os.path.dirname(sys.executable), name))
    for cand in candidates:
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise ExternalToolError(
        name,
        [name],
        None,
        "",
        "",
        detail=(
            f"executable not found in PATH, $AMBERHOME/bin or "
            f"{os.path.dirname(sys.executable)!r}; install AmberTools or set AMBERHOME"
        ),
    )


def ambertools_available(tools: Sequence[str] = ("antechamber", "parmchk2", "tleap")) -> bool:
    """True if every named AmberTools executable can be located.

    Intended for ``pytest.mark.skipif`` and for a caller that wants to degrade
    gracefully; the library code itself raises instead.
    """
    try:
        for tool in tools:
            amber_executable(tool)
    except ExternalToolError:
        return False
    return True


def _run(
    command: Sequence[str],
    *,
    tool: str,
    cwd: Optional[str] = None,
    expect_files: Sequence[str] = (),
    check_returncode: bool = True,
    extra_env: Optional[Mapping[str, str]] = None,
) -> subprocess.CompletedProcess:
    """Run ``command``, capture everything, and raise on any sign of failure.

    Never uses a shell, so paths containing spaces are safe.
    """
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    logger.debug("running %s: %s", tool, " ".join(command))
    proc = subprocess.run(
        list(command), cwd=cwd, capture_output=True, text=True, env=env, check=False
    )
    if check_returncode and proc.returncode != 0:
        raise ExternalToolError(tool, command, proc.returncode, proc.stdout, proc.stderr)
    for path in expect_files:
        full = path if os.path.isabs(path) else os.path.join(cwd or os.getcwd(), path)
        if not os.path.exists(full) or os.path.getsize(full) == 0:
            raise ExternalToolError(
                tool,
                command,
                proc.returncode,
                proc.stdout,
                proc.stderr,
                detail=f"expected output {full!r} is missing or empty",
            )
    return proc


_TLEAP_ERRORS_RE = re.compile(r"Errors\s*=\s*(\d+)")


def _check_tleap_log(
    command: Sequence[str], proc: subprocess.CompletedProcess, expect_files: Sequence[str]
) -> None:
    """``tleap`` is not trustworthy on exit status alone, so check its banner too."""
    log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    n_errors = 0
    for match in _TLEAP_ERRORS_RE.finditer(log):
        n_errors = max(n_errors, int(match.group(1)))
    fatal = "Fatal Error" in log
    missing = [
        p for p in expect_files if not os.path.exists(p) or os.path.getsize(p) == 0
    ]
    if proc.returncode != 0 or fatal or n_errors > 0 or missing:
        detail_parts = []
        if fatal:
            detail_parts.append("tleap reported a Fatal Error")
        if n_errors:
            detail_parts.append(f"tleap reported Errors = {n_errors}")
        if missing:
            detail_parts.append("missing/empty output: " + ", ".join(missing))
        raise ExternalToolError(
            "tleap",
            command,
            proc.returncode,
            proc.stdout,
            proc.stderr,
            detail="; ".join(detail_parts) or "unknown failure",
        )


# --------------------------------------------------------------------------
# mol2 reading (atom types + connectivity)
# --------------------------------------------------------------------------


@dataclass
class Mol2Topology:
    """Atom types, charges, bonds and coordinates from a TRIPOS mol2 file.

    All atom indices are **0-based** (mol2 itself is 1-based); this matches
    :class:`~parametrizani2.types.DihedralSpec.indices`.
    """

    path: str
    atom_names: List[str] = field(default_factory=list)
    atom_types: List[str] = field(default_factory=list)
    #: best-effort chemical element symbols (see :func:`_guess_element`); the
    #: authoritative atom typing is :attr:`atom_types`
    elements: List[str] = field(default_factory=list)
    charges: List[float] = field(default_factory=list)
    #: unique, each stored once as ``(lo, hi)``, 0-based
    bonds: List[Tuple[int, int]] = field(default_factory=list)
    coords: Optional[np.ndarray] = None
    residue_names: List[str] = field(default_factory=list)

    @property
    def n_atoms(self) -> int:
        return len(self.atom_types)

    def ring_bonds(self) -> Set[Tuple[int, int]]:
        """Every bond that lies in a ring, as ``(lo, hi)`` pairs.

        A bond is in a ring exactly when its two atoms are still connected
        after it is removed, which needs only the bond graph -- no RDKit, no
        coordinates, no SSSR perception.  That is the same criterion
        ``conformers.MoleculeContext.ring_bond_flags`` uses ("is its central
        bond in a ring"), which is what decides the code path, rather than
        "all four atoms are in a ring".

        Exists because ``DihedralSpec.in_ring`` was never derived from the
        molecule, so ``cli._check_ring_refusal`` -- the refusal
        ``docs/limitations.md`` says "the CLI, the Python API and the notebook
        all enforce" -- could not fire (audit finding G-6).
        """
        adjacency: Dict[int, Set[int]] = {}
        for i, j in self.bonds:
            adjacency.setdefault(int(i), set()).add(int(j))
            adjacency.setdefault(int(j), set()).add(int(i))
        out: Set[Tuple[int, int]] = set()
        for i, j in self.bonds:
            a, b = int(i), int(j)
            # breadth-first from a to b with the bond a-b removed
            seen = {a}
            stack = [a]
            found = False
            while stack and not found:
                node = stack.pop()
                for nxt in adjacency.get(node, ()):
                    if node == a and nxt == b:
                        continue
                    if node == b and nxt == a:
                        continue
                    if nxt == b:
                        found = True
                        break
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if found:
                out.add((min(a, b), max(a, b)))
        return out

    @property
    def neighbors(self) -> Dict[int, List[int]]:
        """Adjacency list, each neighbour list sorted."""
        adj: Dict[int, List[int]] = {i: [] for i in range(self.n_atoms)}
        for a, b in self.bonds:
            adj[a].append(b)
            adj[b].append(a)
        return {k: sorted(v) for k, v in adj.items()}

    def types_of(self, indices: Iterable[int]) -> Tuple[str, ...]:
        return tuple(self.atom_types[i] for i in indices)


#: two-letter element symbols that a mol2 atom name can start with, longest
#: first so that ``Cl1`` is chlorine and not carbon
_TWO_LETTER_ELEMENTS = (
    "Cl", "Br", "Si", "Se", "Sn", "Zn", "Fe", "Mg", "Mn", "Cu", "Ni", "Co",
    "Na", "Li", "Ca", "Al", "As", "Ba", "Cs", "Rb", "Sr", "Ti", "Pt", "Pd",
)


def _guess_element(atom_name: str, atom_type: str) -> str:
    """Best-effort element symbol for a mol2 atom.

    SYBYL types carry it (``C.3`` -> ``C``).  GAFF/GAFF2 types do not
    (``c3``, ``h1``, ``os`` are all element+subtype), so the *atom name* is
    used, which ``antechamber`` writes as element plus index (``C1``, ``Cl2``).
    A heuristic, hence the "best-effort": nothing in this module depends on it
    and :attr:`Mol2Topology.atom_types` is the authoritative typing.
    """
    if "." in atom_type:
        return atom_type.split(".")[0].capitalize()
    match = re.match(r"[A-Za-z]+", atom_name)
    stem = match.group(0) if match else atom_type
    for symbol in _TWO_LETTER_ELEMENTS:
        if stem[:2].lower() == symbol.lower():
            return symbol
    return stem[:1].upper()


def read_mol2(path: str, *, lowercase_types: bool = True) -> Mol2Topology:
    """Parse the ATOM and BOND blocks of a mol2 file.

    Parameters
    ----------
    path
        mol2 file, typically ``antechamber`` output so that column 6 holds
        GAFF/GAFF2 atom types rather than SYBYL ones.
    lowercase_types
        Lower-case the atom types, as ParametrizANI v1 does.  GAFF/GAFF2 types
        are lower-case anyway; set False for an upper-case force field (ff19SB)
        so that type keys match the frcmod spelling, since all type matching in
        this module is case-sensitive (and so is AMBER's).
    """
    topo = Mol2Topology(path=os.path.abspath(path))
    coords: List[Tuple[float, float, float]] = []
    section: Optional[str] = None
    seen_bonds = set()
    with open(path, "r") as handle:
        for raw in handle:
            if raw.startswith("@<TRIPOS>"):
                tag = raw.strip()[len("@<TRIPOS>") :].upper()
                section = tag if tag in ("ATOM", "BOND") else None
                continue
            if section is None:
                continue
            parts = raw.split()
            if section == "ATOM":
                if len(parts) < 6 or not parts[0].isdigit():
                    continue
                topo.atom_names.append(parts[1])
                coords.append((float(parts[2]), float(parts[3]), float(parts[4])))
                atype = parts[5]
                topo.atom_types.append(atype.lower() if lowercase_types else atype)
                topo.elements.append(_guess_element(parts[1], atype))
                topo.residue_names.append(parts[7] if len(parts) > 7 else "")
                topo.charges.append(float(parts[8]) if len(parts) > 8 else 0.0)
            elif section == "BOND":
                if len(parts) < 4 or not parts[0].isdigit():
                    continue
                a, b = int(parts[1]) - 1, int(parts[2]) - 1
                key = (min(a, b), max(a, b))
                if a != b and key not in seen_bonds:
                    seen_bonds.add(key)
                    topo.bonds.append(key)
    if not topo.atom_types:
        raise ValueError(f"No ATOM block found in mol2 file {path!r}")
    topo.coords = np.asarray(coords, dtype=float)
    bad = [i for i, (a, b) in enumerate(topo.bonds) if not (0 <= a < topo.n_atoms and 0 <= b < topo.n_atoms)]
    if bad:
        raise ValueError(f"mol2 {path!r} has bond records referencing atoms outside the ATOM block")
    return topo


# --------------------------------------------------------------------------
# molecule preparation:  input -> mol2 (+charges) -> frcmod -> prmtop
# --------------------------------------------------------------------------

#: ``antechamber -fi`` format for a given input extension.
_ANTECHAMBER_INPUT_FORMATS = {
    ".mol2": "mol2",
    ".sdf": "sdf",
    ".mol": "mdl",
    ".mdl": "mdl",
    ".pdb": "pdb",
    ".ac": "ac",
}

#: ``antechamber -c`` flag for a human-readable charge-method name.
_CHARGE_FLAGS = {
    "am1bcc": "bcc",
    "bcc": "bcc",
    "abcg2": "abcg2",
    "resp": "resp",
    "gasteiger": "gas",
    "gas": "gas",
    "mulliken": "mul",
    "read": "rc",
    "rc": "rc",
    "none": None,
}


@dataclass
class MoleculePrep:
    """Everything :func:`prepare_molecule` produced, with the inputs recorded."""

    work_dir: str
    source: str
    mol2: str
    frcmod: str
    topology: Mol2Topology
    force_field: str
    charge_method: str
    net_charge: Optional[int] = None
    prmtop: Optional[str] = None
    inpcrd: Optional[str] = None
    pdb: Optional[str] = None
    lib: Optional[str] = None
    structure_file: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


def smiles_to_sdf(smiles: str, out_path: str, *, random_seed: int = 0xF00D) -> str:
    """Embed a SMILES string into one 3D conformer and write an SDF.

    This is a *preparation* convenience only - a single ETKDG embed plus an MMFF
    cleanup, enough to give ``antechamber`` a sane geometry.  Real conformer
    generation for the scan is ``conformers.py``'s job.

    Requires RDKit.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"RDKit failed to embed SMILES {smiles!r} in 3D")
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    except Exception:  # pragma: no cover - MMFF typing gap, UFF is the fallback
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    Chem.MolToMolFile(mol, out_path)
    return os.path.abspath(out_path)


def _formal_charge_from_smiles(smiles: str) -> Optional[int]:
    try:
        from rdkit import Chem
    except ImportError:  # pragma: no cover
        return None
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else int(Chem.GetFormalCharge(mol))


def run_antechamber(
    input_file: str,
    output_mol2: str,
    *,
    force_field: str = DEFAULT_FORCE_FIELD,
    charge_method: str = DEFAULT_CHARGE_METHOD,
    net_charge: Optional[int] = None,
    input_format: Optional[str] = None,
    charges_file: Optional[str] = None,
    residue_name: Optional[str] = None,
    acdoctor: bool = True,
    extra_args: Sequence[str] = (),
) -> str:
    """Assign atom types and charges with ``antechamber``.

    Parameters
    ----------
    charge_method
        Key of :data:`_CHARGE_FLAGS`; ``'bcc'``/``'am1bcc'`` (the default) is
        AM1-BCC.  ``'rc'``/``'read'`` reads pre-computed charges from
        ``charges_file`` (one value per line; comments stripped).
    net_charge
        Passed as ``-nc``.  Left to ``antechamber`` when ``None``.
    acdoctor
        ``antechamber``'s input sanity checker.  On by default because the
        problems it catches otherwise surface as a cryptic ``sqm`` failure.

    Returns
    -------
    str
        Absolute path of the written mol2.
    """
    exe = amber_executable("antechamber")
    input_file = os.path.abspath(input_file)
    output_mol2 = os.path.abspath(output_mol2)
    work = os.path.dirname(output_mol2) or "."
    os.makedirs(work, exist_ok=True)

    key = charge_method.lower()
    if key not in _CHARGE_FLAGS:
        raise ValueError(
            f"Unknown charge_method {charge_method!r}; expected one of "
            f"{sorted(_CHARGE_FLAGS)}"
        )
    flag = _CHARGE_FLAGS[key]

    if input_format is None:
        ext = os.path.splitext(input_file)[1].lower()
        input_format = _ANTECHAMBER_INPUT_FORMATS.get(ext)
        if input_format is None:
            raise ValueError(
                f"Cannot infer an antechamber -fi format from extension {ext!r}; "
                f"pass input_format explicitly (known: {sorted(_ANTECHAMBER_INPUT_FORMATS)})"
            )

    cmd = [
        exe,
        "-i", input_file,
        "-fi", input_format,
        "-o", output_mol2,
        "-fo", "mol2",
        "-at", force_field,
        "-pf", "y",
        "-dr", "yes" if acdoctor else "no",
    ]
    if flag is not None:
        cmd += ["-c", flag]
    if flag == "rc":
        if charges_file is None:
            raise ValueError("charge_method='rc' requires charges_file")
        cleaned = os.path.join(work, "read_charges.dat")
        _write_clean_charges(charges_file, cleaned)
        cmd += ["-cf", cleaned]
    if net_charge is not None:
        cmd += ["-nc", str(int(net_charge))]
    if residue_name is not None:
        cmd += ["-rn", residue_name]
    cmd += list(extra_args)

    _run(cmd, tool="antechamber", cwd=work, expect_files=[output_mol2])
    logger.info("antechamber wrote %s (%s, charges=%s)", output_mol2, force_field, charge_method)
    return output_mol2


def _write_clean_charges(src: str, dst: str) -> str:
    """Strip comments/blank lines so ``antechamber -c rc -cf`` can read the file."""
    charges: List[float] = []
    with open(src, "r") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            for token in stripped.split():
                try:
                    charges.append(float(token))
                except ValueError:
                    continue
    if not charges:
        raise ValueError(f"No numeric charges found in {src!r}")
    with open(dst, "w") as handle:
        for q in charges:
            handle.write(f"{q:.6f}\n")
    return dst


def run_parmchk2(
    mol2_file: str,
    output_frcmod: str,
    *,
    force_field: str = DEFAULT_FORCE_FIELD,
    all_parameters: bool = False,
) -> str:
    """Generate the baseline frcmod with ``parmchk2``.

    Parameters
    ----------
    all_parameters
        ``parmchk2 -a Y``: emit **every** parameter the molecule uses, not just
        the ones missing from the parameter set.  Off by default (v1
        behaviour).  Turning it on makes the frcmod a self-contained record of
        what the molecule is actually parameterized with, which makes the
        zeroing in :func:`update_frcmod` visible in a diff - but it also means
        the frcmod now overrides ``gaff2.dat`` for everything, so a later change
        to the parameter set will not reach the molecule.

    Notes
    -----
    ``parmchk2`` exits 0 and writes a *valid but parameter-free* frcmod when the
    force field already covers the molecule (this is the normal case for, e.g.,
    1-butanol with GAFF2), so an frcmod with an empty ``DIHE`` block is not an
    error.  This is exactly why :func:`update_frcmod` must be able to *add*
    explicit zero lines for quartets that were never in the frcmod.
    """
    exe = amber_executable("parmchk2")
    mol2_file = os.path.abspath(mol2_file)
    output_frcmod = os.path.abspath(output_frcmod)
    os.makedirs(os.path.dirname(output_frcmod) or ".", exist_ok=True)
    cmd = [exe, "-i", mol2_file, "-f", "mol2", "-o", output_frcmod, "-s", force_field]
    if all_parameters:
        cmd += ["-a", "Y"]
    _run(
        cmd,
        tool="parmchk2",
        cwd=os.path.dirname(output_frcmod) or ".",
        expect_files=[output_frcmod],
    )
    logger.info("parmchk2 wrote %s", output_frcmod)
    return output_frcmod


def prepare_molecule(
    source: str,
    work_dir: str,
    *,
    force_field: str = DEFAULT_FORCE_FIELD,
    charge_method: str = DEFAULT_CHARGE_METHOD,
    net_charge: Optional[int] = None,
    charges_file: Optional[str] = None,
    residue_name: str = "MOL",
    all_parameters: bool = False,
    build_topology: bool = True,
    prefix: str = "SYS",
    random_seed: int = 0xF00D,
) -> MoleculePrep:
    """SMILES/SDF/mol/mol2/PDB -> typed mol2 -> baseline frcmod -> prmtop/inpcrd.

    Reuses ParametrizANI v1's path: ``antechamber`` for atom types and AM1-BCC
    charges, ``parmchk2`` for missing parameters, ``tleap`` for the topology.

    Parameters
    ----------
    source
        A SMILES string, or a path to ``.sdf``/``.mol``/``.mol2``/``.pdb``.  A
        SMILES input is embedded once with RDKit (see :func:`smiles_to_sdf`).
        A ``.mol2`` input is still run through ``antechamber`` so that the atom
        types are the requested ``force_field``'s and not whatever the file
        carried.
    force_field
        Default ``'gaff2'``.  Used for ``antechamber -at``, ``parmchk2 -s`` and
        ``source leaprc.<force_field>``.
    charge_method
        Default ``'bcc'`` (AM1-BCC).  Charges are never refitted later, so any
        charge error is absorbed into the torsion terms (DESIGN.md 11.6).
    net_charge
        ``antechamber -nc``.  Inferred from a SMILES input, otherwise left to
        ``antechamber``.
    all_parameters
        See :func:`run_parmchk2`.
    build_topology
        Run ``tleap``.  Set False to stop after the frcmod (useful when the
        frcmod is about to be rewritten anyway).

    Returns
    -------
    MoleculePrep
    """
    work_dir = os.path.abspath(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    # A SMILES string can legitimately contain '/' and '\' (cis/trans bonds),
    # so "contains a separator" is not a path test.  A known structure-file
    # extension is.
    extension = os.path.splitext(source)[1].lower()
    looks_like_path = os.path.exists(source) or extension in _ANTECHAMBER_INPUT_FORMATS
    if looks_like_path:
        if not os.path.exists(source):
            raise FileNotFoundError(f"structure file {source!r} does not exist")
        structure = os.path.abspath(source)
    else:
        structure = smiles_to_sdf(
            source, os.path.join(work_dir, "input_from_smiles.sdf"), random_seed=random_seed
        )
        if net_charge is None:
            net_charge = _formal_charge_from_smiles(source)

    mol2 = run_antechamber(
        structure,
        os.path.join(work_dir, "ligand.mol2"),
        force_field=force_field,
        charge_method=charge_method,
        net_charge=net_charge,
        charges_file=charges_file,
        residue_name=residue_name,
    )
    frcmod = run_parmchk2(
        mol2,
        os.path.join(work_dir, "ligand.frcmod"),
        force_field=force_field,
        all_parameters=all_parameters,
    )
    topo = read_mol2(mol2)

    prep = MoleculePrep(
        work_dir=work_dir,
        source=source,
        mol2=mol2,
        frcmod=frcmod,
        topology=topo,
        force_field=force_field,
        charge_method=charge_method,
        net_charge=net_charge,
        structure_file=structure,
    )
    if build_topology:
        built = generate_amber(
            mol2,
            frcmod,
            os.path.join(work_dir, "amber"),
            prefix=prefix,
            force_field=force_field,
        )
        prep.prmtop = built["prmtop"]
        prep.inpcrd = built["inpcrd"]
        prep.pdb = built["pdb"]
        prep.lib = built.get("lib")
        prep.extras["amber"] = built
    return prep


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------


def measure_dihedral(
    positions: np.ndarray, i: int, j: int, k: int, l: int
) -> float:
    """Dihedral i-j-k-l in degrees, in ``[-180, 180)``.

    ``positions`` is ``(natoms, 3)`` in Angstrom.  Sign convention is the
    IUPAC/AMBER one, matching ``openmm`` and RDKit's ``GetDihedralDeg``.
    """
    p = np.asarray(positions, dtype=float)
    b0 = p[i] - p[j]
    b1 = p[k] - p[j]
    b2 = p[l] - p[k]
    norm = np.linalg.norm(b1)
    if norm < 1e-12:
        raise ValueError(f"degenerate central bond {j}-{k}: atoms coincide")
    b1 = b1 / norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) < 1e-12 or np.linalg.norm(w) < 1e-12:
        raise ValueError(f"dihedral {i}-{j}-{k}-{l} is collinear and undefined")
    angle = np.degrees(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))
    # canonical half-open interval, +180 -> -180 (types.wrap_deg convention)
    return float((angle + 180.0) % 360.0 - 180.0)


def measure_dihedrals(
    positions: np.ndarray, quartets: Sequence[Sequence[int]]
) -> np.ndarray:
    """:func:`measure_dihedral` over a list of index quartets."""
    return np.array(
        [measure_dihedral(positions, *tuple(q)) for q in quartets], dtype=float
    )


# --------------------------------------------------------------------------
# torsion inventory
# --------------------------------------------------------------------------


def canonical_quartet_key(atom_types: Sequence[str]) -> str:
    """Reversal-invariant key for an atom-type quartet.

    Identical rule to :attr:`DihedralSpec.quartet_key`: AMBER torsion types are
    symmetric under reversal, so ``a-b-c-d`` and ``d-c-b-a`` are one parameter
    set and the lexicographically smaller spelling wins.  Comparison is
    case-sensitive, as AMBER's is.
    """
    types = [str(t).strip() for t in atom_types]
    if len(types) != 4:
        raise ValueError(f"expected 4 atom types, got {types!r}")
    fwd = "-".join(types)
    rev = "-".join(reversed(types))
    return min(fwd, rev)


def canonical_bond_key(type_a: str, type_b: str) -> str:
    """Reversal-invariant key for a *central bond* atom-type pair."""
    a, b = str(type_a).strip(), str(type_b).strip()
    return min(f"{a}-{b}", f"{b}-{a}")


def _is_wildcard_key(quartet_key: str) -> bool:
    return any(part.upper() == "X" for part in quartet_key.split("-"))


def _quartet_key_central_bond(quartet_key: str) -> str:
    """Central-bond key of a quartet key.  Only the inner pair, never the outer.

    v1's ``_contains_central_pattern`` also compared ``types[2]-types[3]`` (the
    *outer* bond), which over-zeroes: with a fitted central bond ``c3-oh`` it
    matches ``c3-c3-c3-oh`` whose central bond is ``c3-c3``.
    """
    parts = quartet_key.split("-")
    if len(parts) != 4:
        raise ValueError(f"not a type quartet key: {quartet_key!r}")
    return canonical_bond_key(parts[1], parts[2])


def enumerate_torsions(topology: Mol2Topology) -> List[Tuple[int, int, int, int]]:
    """Every proper torsion i-j-k-l in the molecule, each listed once.

    A torsion exists for every bond ``j-k`` and every pair of substituents
    ``i`` on ``j`` and ``l`` on ``k`` with ``i != k``, ``l != j``, ``i != l``.
    The two spellings ``(i,j,k,l)`` and ``(l,k,j,i)`` are the same torsion and
    only the lexicographically smaller index tuple is returned.
    """
    adj = topology.neighbors
    out: List[Tuple[int, int, int, int]] = []
    seen = set()
    for j, k in topology.bonds:
        for i in adj[j]:
            if i == k:
                continue
            for l in adj[k]:
                if l == j or l == i:
                    continue
                quartet = (i, j, k, l)
                canon = min(quartet, tuple(reversed(quartet)))
                if canon in seen:
                    continue
                seen.add(canon)
                out.append(canon)
    return sorted(out)


def resolve_dihedral_specs(
    topology: Mol2Topology, specs: Sequence[DihedralSpec]
) -> List[DihedralSpec]:
    """Fill in ``atom_types`` on any :class:`DihedralSpec` that lacks them.

    ``DihedralSpec`` is frozen, so new instances are returned.  A spec that
    already carries ``atom_types`` is validated against the molecule and a
    mismatch raises - silently trusting a stale quartet would mis-key every
    parameter set downstream.
    """
    out: List[DihedralSpec] = []
    # Audit finding G-6: `in_ring` was passed through from the caller and
    # never derived, so it was always False for anything the CLI built and
    # `cli._check_ring_refusal` was unreachable. Derive it here, from the bond
    # graph, for every spec that did not already declare it.
    ring_bonds = topology.ring_bonds()
    for spec in specs:
        idx = tuple(int(i) for i in spec.indices)
        if len(idx) != 4 or len(set(idx)) != 4:
            raise ValueError(f"dihedral {spec.name or idx} needs 4 distinct atom indices, got {idx}")
        for i in idx:
            if not 0 <= i < topology.n_atoms:
                raise ValueError(
                    f"dihedral {spec.name or idx}: atom index {i} outside "
                    f"[0, {topology.n_atoms - 1}] for {topology.path!r}"
                )
        actual = topology.types_of(idx)
        central = (min(idx[1], idx[2]), max(idx[1], idx[2]))
        in_ring = bool(spec.in_ring or central in ring_bonds)
        if spec.atom_types is None:
            out.append(
                DihedralSpec(
                    indices=idx, atom_types=actual, in_ring=in_ring,
                    name=spec.name,
                )
            )
            continue
        given = tuple(str(t).strip() for t in spec.atom_types)
        if canonical_quartet_key(given) != canonical_quartet_key(actual):
            raise ValueError(
                f"dihedral {spec.name or idx} declares atom types {given} but "
                f"{topology.path!r} has {actual} at those indices"
            )
        out.append(
            spec if spec.in_ring == in_ring
            else DihedralSpec(
                indices=idx, atom_types=spec.atom_types, in_ring=in_ring,
                name=spec.name,
            )
        )
    return out


@dataclass
class TorsionInventory:
    """Every torsion in the molecule, mapped to its atom-type parameter set.

    This is what the fitting engine's ``shared`` design-matrix mode consumes
    (DESIGN.md 3.4): the basis column for a parameter set is the sum over
    *every* instance carrying that set, so a methyl group contributes three
    instances and several distinct quartets can share one central bond.

    Attributes
    ----------
    instances
        One :class:`TorsionInstance` per proper torsion, in a deterministic
        order.  ``is_driven`` is True for the exact index quartets (in either
        direction) that the driven :class:`DihedralSpec` list names.
    by_quartet
        ``quartet_key -> indices into instances``.
    quartet_atom_types
        ``quartet_key -> the canonical type quartet`` (the spelling the key was
        built from), ready to hand to :func:`format_type_field`.
    driven
        The resolved driven specs.
    driven_central_bond_quartets
        Per driven dihedral, keyed by its 0-based central bond ``(min, max)``
        atom-index pair: the quartet keys of every torsion sharing **that exact
        bond**.  This is the "which parameter sets ride along on this bond"
        report.
    type_bond_quartets
        ``central-bond type key -> quartet keys`` over the whole molecule.  A
        force field cannot distinguish two instances of the same type, so this
        - not the per-instance set above - is what has to be zeroed.
    idivf
        ``IDIVF`` stamped on every instance.  1 by default and by design: in
        ``shared`` mode the sum over instances is explicit, so dividing again
        would double-count (DESIGN.md 3.4).
    """

    instances: List[TorsionInstance] = field(default_factory=list)
    by_quartet: Dict[str, List[int]] = field(default_factory=dict)
    quartet_atom_types: Dict[str, Tuple[str, str, str, str]] = field(default_factory=dict)
    driven: List[DihedralSpec] = field(default_factory=list)
    driven_central_bond_quartets: Dict[Tuple[int, int], List[str]] = field(default_factory=dict)
    type_bond_quartets: Dict[str, List[str]] = field(default_factory=dict)
    idivf: int = 1
    topology: Optional[Mol2Topology] = None

    @property
    def n_instances(self) -> int:
        return len(self.instances)

    @property
    def driven_quartet_keys(self) -> List[str]:
        """Parameter-set keys of the driven dihedrals, de-duplicated.

        Two driven dihedrals with the same quartet are **one** parameter set
        (tied parameters, DESIGN.md 3.5), so this can be shorter than
        ``driven``.
        """
        keys: List[str] = []
        for spec in self.driven:
            if spec.quartet_key not in keys:
                keys.append(spec.quartet_key)
        return keys

    def instances_for(self, quartet_key: str) -> List[TorsionInstance]:
        return [self.instances[i] for i in self.by_quartet.get(quartet_key, ())]

    def quartets_on_type_bond(self, central_bond_key: str) -> List[str]:
        return list(self.type_bond_quartets.get(central_bond_key, ()))

    def instances_on_driven_type_bonds(
        self, dihedrals: Sequence[Sequence[int]], atom_types: Sequence[str]
    ) -> List[TorsionInstance]:
        """Every proper torsion whose GAFF energy ``E_MM`` actually removed.

        That is: central **type** bond equal to a driven dihedral's.  This is
        the correct ``shared``-mode instance list, because it is exactly the
        set ``mm.py``'s default ``zeroing="atom_types"`` flattens and
        ``update_frcmod`` zeroes or overwrites.  Driven torsions come first,
        in the order they are driven.

        **Why this is the reference configuration** (pre-audit item 5): the
        argument is specification, not score.  A ``shared`` design matrix
        built from a *larger* list has columns for torsions whose energy is
        still in ``E_MM``; built from a *smaller* one it has no column for
        torsions whose energy was taken out.  Either way the design matrix
        and the zeroing describe different sets of torsions, and the fit is
        misspecified whatever RMSE it reports.

        Added to the package for audit finding 11.  The benchmark harness has
        always used this set -- ``gtfit.instances_on_zeroed_type_bonds`` --
        and every published floor comes from it, but the **CLI** fitted the
        whole inventory, so a fresh ``fit`` run wrote frcmod records for
        quartets ``mm.py`` never zeroed: 2 on 1-butanol, 4 on CH3CH2SSCH2OH
        and 7 on acetanilide, the last including every benzene-ring torsion
        type.  One definition, in the package, is the repair.
        """
        at = list(atom_types)
        driven_bonds = {
            canonical_bond_key(at[int(q[1])], at[int(q[2])]) for q in dihedrals
        }
        driven_idx = {tuple(int(i) for i in q) for q in dihedrals}
        driven_idx |= {tuple(reversed(q)) for q in list(driven_idx)}
        out: List[TorsionInstance] = []
        for ins in self.instances:
            q = tuple(int(i) for i in ins.indices)
            if canonical_bond_key(at[q[1]], at[q[2]]) not in driven_bonds:
                continue
            out.append(
                TorsionInstance(
                    indices=q, quartet_key=ins.quartet_key,
                    idivf=ins.idivf, is_driven=q in driven_idx,
                )
            )
        order = {tuple(int(x) for x in d): i for i, d in enumerate(dihedrals)}
        out.sort(
            key=lambda ins: (
                0 if tuple(ins.indices) in order else 1,
                order.get(tuple(ins.indices), 0),
                tuple(ins.indices),
            )
        )
        return out

    def zero_targets(self, quartet_keys: Iterable[str]) -> List[str]:
        """Quartet keys that share a central **type** bond with any of ``quartet_keys``.

        The set :func:`update_frcmod` zeroes under ``zero_scope='central_bond'``,
        fitted quartets included (the caller removes those).

        Sorted within each central bond, so the list depends on the molecule
        and not on the order the atoms happen to be numbered in the input.
        """
        bonds = {_quartet_key_central_bond(k) for k in quartet_keys}
        out: List[str] = []
        for bond in sorted(bonds):
            for key in sorted(self.type_bond_quartets.get(bond, ())):
                if key not in out:
                    out.append(key)
        return out

    def describe(self) -> str:
        """Human-readable summary, for logs and the run record."""
        lines = [
            f"{self.n_instances} proper torsions, "
            f"{len(self.by_quartet)} distinct atom-type quartets, IDIVF={self.idivf}"
        ]
        for key in sorted(self.by_quartet):
            n = len(self.by_quartet[key])
            driven = any(self.instances[i].is_driven for i in self.by_quartet[key])
            lines.append(
                f"  {key:<16s} {n:3d} instance(s)"
                f"{'  <- driven' if driven else ''}"
            )
        for spec in self.driven:
            bond = tuple(sorted(spec.central_bond))
            shared = self.driven_central_bond_quartets.get(bond, [])
            lines.append(
                f"  driven {spec.name or spec.indices} central bond {bond}: "
                f"{len(shared)} quartet(s) sharing it: {', '.join(shared)}"
            )
        return "\n".join(lines)


def build_torsion_inventory(
    topology: Mol2Topology | str,
    dihedrals: Sequence[DihedralSpec] = (),
    *,
    idivf: int = 1,
) -> TorsionInventory:
    """Enumerate every torsion in the molecule and map it to a parameter set.

    Parameters
    ----------
    topology
        A :class:`Mol2Topology` or a path to a mol2 file.
    dihedrals
        The driven :class:`DihedralSpec` list.  ``atom_types`` is filled in from
        the molecule when missing (:func:`resolve_dihedral_specs`).
    idivf
        ``IDIVF`` for every instance; see :attr:`TorsionInventory.idivf`.

    Returns
    -------
    TorsionInventory
    """
    topo = read_mol2(topology) if isinstance(topology, str) else topology
    specs = resolve_dihedral_specs(topo, list(dihedrals))

    driven_canon = set()
    for spec in specs:
        quartet = tuple(int(i) for i in spec.indices)
        driven_canon.add(min(quartet, tuple(reversed(quartet))))

    inv = TorsionInventory(idivf=int(idivf), driven=specs, topology=topo)
    for quartet in enumerate_torsions(topo):
        types = topo.types_of(quartet)
        key = canonical_quartet_key(types)
        canonical_types = tuple(key.split("-"))
        inv.quartet_atom_types.setdefault(key, canonical_types)  # type: ignore[arg-type]
        inv.instances.append(
            TorsionInstance(
                indices=quartet,
                quartet_key=key,
                idivf=int(idivf),
                is_driven=quartet in driven_canon,
            )
        )
        inv.by_quartet.setdefault(key, []).append(len(inv.instances) - 1)
        bond_key = canonical_bond_key(types[1], types[2])
        bucket = inv.type_bond_quartets.setdefault(bond_key, [])
        if key not in bucket:
            bucket.append(key)

    # which parameter sets ride along on each driven dihedral's central bond
    by_atom_bond: Dict[Tuple[int, int], List[str]] = {}
    for inst in inv.instances:
        bond = tuple(sorted(inst.indices[1:3]))
        bucket = by_atom_bond.setdefault(bond, [])  # type: ignore[arg-type]
        if inst.quartet_key not in bucket:
            bucket.append(inst.quartet_key)
    for spec in specs:
        bond = tuple(sorted(spec.central_bond))
        inv.driven_central_bond_quartets[bond] = sorted(by_atom_bond.get(bond, []))  # type: ignore[index]

    missing = [
        spec for spec in specs
        if min(tuple(spec.indices), tuple(reversed(tuple(spec.indices))))
        not in {min(i.indices, tuple(reversed(i.indices))) for i in inv.instances}
    ]
    if missing:
        raise ValueError(
            "driven dihedral(s) are not proper torsions of this molecule "
            "(check the connectivity and the 0-based indices): "
            + ", ".join(str(m.name or m.indices) for m in missing)
        )
    for key in inv.by_quartet:
        inv.by_quartet[key] = sorted(inv.by_quartet[key])
    # the quartet lists are reported and consumed as sets; sorting them makes
    # the report a function of the molecule rather than of its atom numbering
    for bond in inv.type_bond_quartets:
        inv.type_bond_quartets[bond] = sorted(inv.type_bond_quartets[bond])
    logger.info("torsion inventory: %s", inv.describe().splitlines()[0])
    return inv


# --------------------------------------------------------------------------
# frcmod: formatting
# --------------------------------------------------------------------------


def format_type_field(atom_types: Sequence[str]) -> str:
    """The 11-character AMBER dihedral type field.

    Two characters per type, left-justified and space-padded, ``-`` separated:
    ``c3-c3-c3-oh``, ``o -c -ns-c3``, ``X -c3-c3-X ``.

    Raises
    ------
    FrcmodFormatError
        If a type is empty or longer than two characters: the AMBER record has
        no room for it, and silently truncating would write a different
        parameter than the caller asked for.
    """
    types = [str(t).strip() for t in atom_types]
    if len(types) != 4:
        raise FrcmodFormatError(f"expected 4 atom types, got {types!r}")
    for t in types:
        if not t:
            raise FrcmodFormatError(f"empty atom type in {types!r}")
        if len(t) > 2:
            raise FrcmodFormatError(
                f"atom type {t!r} is {len(t)} characters; the AMBER DIHE record "
                f"holds at most 2 per type, so {types!r} cannot be written"
            )
    return "-".join(f"{t:<2s}" for t in types)


def phase_in_range(phase: float, decimals: int = DEFAULT_PHASE_DECIMALS) -> float:
    """``phase`` wrapped into ``[0, 360)`` **at the written precision**.

    ``amber_terms_from_coefficients`` builds ``PHASE`` as
    ``degrees(atan2(b, a)) % 360``, so a term whose sine coefficient is
    numerically zero but very slightly *negative* comes out as
    ``359.9999999999996`` -- inside the documented ``[0, 360)`` as a float,
    but rendered ``360.0000``, which is not.  Rounding first and wrapping
    after keeps the written number inside the range, and - since whether
    that last bit of the sine coefficient is ``+0`` or ``-0`` depends on the
    order the design-matrix columns were summed in - keeps the exported file
    identical when the input atoms are relabelled.

    ``cos(n phi - 360)`` and ``cos(n phi)`` are the same function, so this
    changes no energy; it changes what the file *says*.
    """
    value = float(phase) % 360.0
    rounded = round(value, int(decimals))
    if rounded >= 360.0:
        return 0.0
    return value


def _right_field(text: str, width: int) -> str:
    """Right-justify ``text`` in ``width`` columns, always keeping one space.

    Everything after the 11-character type field is free-format, so the columns
    are cosmetic - but the *separator* is not.  A value that exactly fills its
    field (``IDIVF=4`` next to ``PK=10.000000`` at 6 decimals in 9 columns)
    would run into its neighbour and become unparseable by AMBER and by us, so
    the field widens by one rather than losing the space.
    """
    return " " + text.rjust(max(width - 1, len(text)))


def format_dihe_line(
    atom_types: Sequence[str],
    idivf: int,
    pk: float,
    phase: float,
    pn: float,
    *,
    comment: str = "",
    pk_decimals: int = DEFAULT_PK_DECIMALS,
    phase_decimals: int = DEFAULT_PHASE_DECIMALS,
) -> str:
    """One AMBER ``DIHE`` record.

    ``pn`` is the **signed** periodicity as it goes into the file: negative on
    every term of a type except the last.  ``pk`` must be ``>= 0``.
    """
    pk = float(pk)
    if pk < 0.0:
        raise FrcmodFormatError(
            f"PK must be >= 0 (got {pk!r} for {list(atom_types)!r}); the fitting "
            "engine folds the sign into PHASE - see fold_to_positive_pk()"
        )
    if int(round(abs(float(pn)))) == 0:
        raise FrcmodFormatError(
            f"PN must be non-zero (got {pn!r} for {list(atom_types)!r}); a PN=0 "
            "term is a constant, and the fitted global constant is not exportable"
        )
    if int(idivf) < 1:
        raise FrcmodFormatError(f"IDIVF must be >= 1, got {idivf!r}")
    line = (
        f"{format_type_field(atom_types):<{_TYPE_FIELD_WIDTH}s}"
        + _right_field(f"{int(idivf):d}", _IDIVF_WIDTH)
        + _right_field(f"{pk:.{pk_decimals}f}", _PK_WIDTH)
        + _right_field(
            f"{phase_in_range(phase, phase_decimals):.{phase_decimals}f}",
            _PHASE_WIDTH,
        )
        + _right_field(f"{float(pn):.3f}", _PN_WIDTH)
    )
    if comment:
        if "SCEE=" in comment or "SCNB=" in comment:
            raise FrcmodFormatError(
                "comment must not contain SCEE=/SCNB=, which AMBER readers "
                f"interpret as 1-4 scaling: {comment!r}"
            )
        line += "      " + comment
    return line


def fold_to_positive_pk(term: FitTerm) -> FitTerm:
    """Rewrite a negative-``pk`` term as a positive one.

    ``-A * (1 + cos(x))`` and ``A * (1 + cos(x + 180))`` have the same shape but
    differ by the constant ``2A``.  Since the exported AMBER energy already
    differs from ``E_fit`` by an unexportable constant (see the module
    docstring), the fold is harmless for relative energies - but it *does*
    change that constant, so it is never applied silently.
    """
    if term.pk >= 0:
        return term
    return FitTerm(
        periodicity=term.periodicity,
        pk=-term.pk,
        phase=(term.phase + 180.0) % 360.0,
        idivf=term.idivf,
    )


def parameter_set_lines(
    parameter_set: ParameterSet,
    *,
    comment: Optional[str] = _LINE_TAG_FIT,
    pk_decimals: int = DEFAULT_PK_DECIMALS,
    phase_decimals: int = DEFAULT_PHASE_DECIMALS,
) -> List[str]:
    """Render one :class:`ParameterSet` as AMBER ``DIHE`` records.

    Term order is **preserved**: the caller's last term terminates the series
    (positive ``PN``) and every earlier term gets a negative ``PN``.  A set with
    no terms renders as a single explicit zero line, which is the honest
    spelling of "this quartet is zeroed" - it is not dropped.
    """
    types = _parameter_set_atom_types(parameter_set)
    terms = list(parameter_set.terms)
    if not terms:
        logger.warning(
            "parameter set %s has no terms; writing a single explicit zero line",
            parameter_set.quartet_key,
        )
        return [
            format_dihe_line(
                types, 1, 0.0, 0.0, 1.0,
                comment=_LINE_TAG_ZERO,
                pk_decimals=pk_decimals,
                phase_decimals=phase_decimals,
            )
        ]
    for term in terms:
        if int(term.periodicity) <= 0:
            raise FrcmodFormatError(
                f"parameter set {parameter_set.quartet_key} has a term with "
                f"periodicity {term.periodicity}; AMBER has no record for a "
                "constant term and the fitted global constant is not exportable "
                "(see the module docstring)"
            )
    seen_per = [int(t.periodicity) for t in terms]
    if len(set(seen_per)) != len(seen_per):
        logger.warning(
            "parameter set %s repeats a periodicity %s; AMBER will sum them",
            parameter_set.quartet_key,
            seen_per,
        )
    lines = []
    last = len(terms) - 1
    for idx, term in enumerate(terms):
        pn = float(abs(int(term.periodicity)))
        if idx != last:
            pn = -pn
        lines.append(
            format_dihe_line(
                types,
                term.idivf,
                term.pk,
                term.phase,
                pn,
                comment=comment or "",
                pk_decimals=pk_decimals,
                phase_decimals=phase_decimals,
            )
        )
    return lines


def _parameter_set_atom_types(parameter_set: ParameterSet) -> Tuple[str, str, str, str]:
    """The type quartet to write for a parameter set.

    Falls back to splitting ``quartet_key``, which is how the fitting engine
    spells a key built from atom types.
    """
    if parameter_set.atom_types is not None:
        types = tuple(str(t).strip() for t in parameter_set.atom_types)
    else:
        types = tuple(p.strip() for p in str(parameter_set.quartet_key).split("-"))
    # DihedralSpec.quartet_key falls back to the 0-based atom indices when the
    # atom types are unknown; that key is not an atom-type quartet and must not
    # be written into a force field as if it were.
    if len(types) != 4 or not all(types) or all(t.isdigit() for t in types):
        raise FrcmodFormatError(
            f"parameter set {parameter_set.quartet_key!r} carries no usable atom-type "
            "quartet; set ParameterSet.atom_types (a quartet_key built from atom "
            "indices cannot be written to an frcmod)"
        )
    return types  # type: ignore[return-value]


# --------------------------------------------------------------------------
# frcmod: parsing
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DiheRecord:
    """One parsed AMBER ``DIHE`` record."""

    atom_types: Tuple[str, str, str, str]
    idivf: int
    pk: float
    phase: float
    pn: float
    comment: str = ""
    raw: str = ""
    line_no: int = -1

    @property
    def quartet_key(self) -> str:
        return canonical_quartet_key(self.atom_types)

    @property
    def central_bond_key(self) -> str:
        return canonical_bond_key(self.atom_types[1], self.atom_types[2])

    @property
    def periodicity(self) -> int:
        return int(round(abs(self.pn)))

    @property
    def continues(self) -> bool:
        """True if a further term of this type follows (negative ``PN``)."""
        return self.pn < 0

    @property
    def is_wildcard(self) -> bool:
        return any(t.upper() == "X" for t in self.atom_types)

    @property
    def is_zero(self) -> bool:
        return abs(self.pk) <= 0.0

    def as_term(self) -> FitTerm:
        return FitTerm(
            periodicity=self.periodicity,
            pk=self.pk,
            phase=self.phase,
            idivf=self.idivf,
        )


def _section_of(line: str) -> Optional[str]:
    """Section keyword if ``line`` is an frcmod section header, else None."""
    stripped = line.strip()
    if not stripped:
        return None
    token = stripped.split()[0].upper()
    return token if token in FRCMOD_SECTIONS else None


def parse_dihe_line(
    line: str, *, line_no: int = -1, last_types: Optional[Tuple[str, str, str, str]] = None
) -> Optional[DiheRecord]:
    """Parse one ``DIHE`` record, or return None if the line holds no record.

    Supports the continuation form AMBER allows, where a further term of a
    multi-term type omits the type field; ``last_types`` supplies it.
    """
    if not line.strip():
        return None
    match = _DIHE_RE.match(line)
    if match is not None:
        a1, a2, a3, a4, div, pk, phase, pn = match.groups()
        types = (a1.strip(), a2.strip(), a3.strip(), a4.strip())
        comment = line[match.end() :].strip()
    else:
        cont = _DIHE_CONT_RE.match(line)
        if cont is None or last_types is None:
            return None
        div, pk, phase, pn = cont.groups()
        types = last_types
        comment = line[cont.end() :].strip()
    if not all(types):
        raise FrcmodFormatError(f"DIHE line {line_no} has an empty atom type: {line!r}")
    return DiheRecord(
        atom_types=types,  # type: ignore[arg-type]
        idivf=int(round(float(div))),
        pk=float(pk),
        phase=float(phase),
        pn=float(pn),
        comment=comment,
        raw=line,
        line_no=line_no,
    )


def read_frcmod(path: str) -> Dict[str, ParameterSet]:
    """Read an frcmod's ``DIHE`` section back into :class:`ParameterSet` objects.

    Values are returned **exactly as written**: ``FitTerm.pk`` is the file's
    ``PK`` and ``FitTerm.idivf`` its ``IDIVF``, so that
    ``read_frcmod(write_frcmod(x)) == x``.  ``ParameterSet.energy`` applies
    ``pk / idivf``, which is what AMBER does.  (ParmEd, by contrast, folds
    ``IDIVF`` into ``phi_k`` and loses it.)

    AMBER's multi-term semantics are honoured: a positive ``PN`` finishes a
    type, and a later record for a finished type **replaces** it rather than
    extending it.  Term order within a type is the file order.

    Returns
    -------
    dict
        ``quartet_key -> ParameterSet``.
    """
    sets: Dict[str, ParameterSet] = {}
    finished: Dict[str, bool] = {}
    section: Optional[str] = None
    last_types: Optional[Tuple[str, str, str, str]] = None
    with open(path, "r") as handle:
        lines = handle.read().splitlines()
    for line_no, line in enumerate(lines[1:], start=2):  # line 1 is the title
        name = _section_of(line)
        if name is not None:
            section = name
            last_types = None
            continue
        if section not in _DIHE_SECTION_NAMES or not line.strip():
            continue
        record = parse_dihe_line(line, line_no=line_no, last_types=last_types)
        if record is None:
            raise FrcmodFormatError(
                f"{path}:{line_no}: could not parse DIHE line {line!r}"
            )
        last_types = record.atom_types
        key = record.quartet_key
        if key not in sets or finished.get(key, True):
            sets[key] = ParameterSet(
                quartet_key=key,
                atom_types=tuple(key.split("-")),  # type: ignore[arg-type]
                terms=[],
            )
        sets[key].terms.append(record.as_term())
        finished[key] = not record.continues
    unfinished = [k for k, done in finished.items() if not done]
    if unfinished:
        logger.warning(
            "%s: dihedral type(s) %s end on a negative PN - the series is "
            "truncated at end of file",
            path,
            ", ".join(sorted(unfinished)),
        )
    return sets


def write_frcmod(
    path: str,
    parameter_sets: Mapping[str, ParameterSet],
    *,
    title: str = CONSTANT_OFFSET_REMARK,
    pk_decimals: int = DEFAULT_PK_DECIMALS,
    phase_decimals: int = DEFAULT_PHASE_DECIMALS,
    extra_zero_quartets: Sequence[Sequence[str]] = (),
) -> str:
    """Write a standalone frcmod holding only the given dihedral parameters.

    Useful for inspecting a fit on its own.  A *production* topology wants
    :func:`update_frcmod`, which keeps the baseline ``parmchk2`` output's other
    sections and zeroes what the fit replaces.

    Parameters
    ----------
    extra_zero_quartets
        Type quartets to write explicit zero lines for.
    """
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out: List[str] = [title, ""]
    for section in ("MASS", "BOND", "ANGLE"):
        out += [section, ""]
    out.append("DIHE")
    for key in sorted(parameter_sets):
        out += parameter_set_lines(
            parameter_sets[key], pk_decimals=pk_decimals, phase_decimals=phase_decimals
        )
    for types in extra_zero_quartets:
        out.append(
            format_dihe_line(
                types, 1, 0.0, 0.0, 1.0, comment=_LINE_TAG_ZERO,
                pk_decimals=pk_decimals, phase_decimals=phase_decimals,
            )
        )
    out += ["", "IMPROPER", "", "NONBON", ""]
    with open(path, "w") as handle:
        handle.write("\n".join(out) + "\n")
    logger.info("wrote frcmod %s (%d parameter set(s))", path, len(parameter_sets))
    return path


# --------------------------------------------------------------------------
# frcmod: the core generalization - update for SEVERAL quartets at once
# --------------------------------------------------------------------------


@dataclass
class FrcmodUpdate:
    """What :func:`update_frcmod` did, so a caller can assert on it."""

    path: str
    baseline: str
    fitted_quartets: List[str] = field(default_factory=list)
    zeroed_quartets: List[str] = field(default_factory=list)
    #: zeroed quartets that were not in the baseline frcmod at all - they live
    #: in ``gaff2.dat``, where only an explicit *specific* frcmod line can
    #: override them
    added_zero_quartets: List[str] = field(default_factory=list)
    zeroed_wildcards: List[str] = field(default_factory=list)
    central_bonds: List[str] = field(default_factory=list)
    #: central type bonds this export replaces that ``mm.py`` did NOT zero --
    #: non-empty means the export is inconsistent with the fit (DESIGN 6.1,
    #: audit finding 11)
    undriven_bonds: List[str] = field(default_factory=list)
    #: the fitted quartets responsible for :attr:`undriven_bonds`
    undriven_quartets: List[str] = field(default_factory=list)
    removed_lines: List[str] = field(default_factory=list)
    inserted_lines: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - logging convenience
        return (
            f"{self.path}: fitted {self.fitted_quartets}, zeroed "
            f"{len(self.zeroed_quartets)} quartet(s) on bonds {self.central_bonds}"
        )


def update_frcmod(
    baseline_frcmod: str,
    parameter_sets: Mapping[str, ParameterSet],
    output_file: str,
    *,
    inventory: Optional[TorsionInventory] = None,
    mol2_file: Optional[str] = None,
    dihedrals: Sequence[DihedralSpec] = (),
    zero_scope: str = "central_bond",
    zero_wildcards: bool = True,
    on_unzeroed: str = "warn",
    pk_decimals: int = DEFAULT_PK_DECIMALS,
    phase_decimals: int = DEFAULT_PHASE_DECIMALS,
    title: Optional[str] = CONSTANT_OFFSET_REMARK,
) -> FrcmodUpdate:
    """Inject several fitted parameter sets into a baseline frcmod.

    The generalization of v1's ``TopologyGenerator.update_frcmod``, which
    handled exactly one dihedral.  For **each** fitted quartet:

    1. every ``DIHE`` record matching that quartet - or, under the default
       ``zero_scope='central_bond'``, sharing its central atom-**type** bond -
       is zeroed, and
    2. the fitted terms are inserted, with correct ``PN`` signs.

    Zeroing is unavoidably at the level of atom **types**, not instances: an
    additive type-based force field cannot zero one ``c3-c3`` torsion and keep
    another.  ``mm.py`` zeroes exactly the same set when it computes ``E_MM``
    (DESIGN.md 6), which is what makes the fit and the export consistent.

    Because a frcmod *wildcard* cannot override a *specific* entry in
    ``gaff2.dat`` (verified on AmberTools 24.8), an explicit specific zero line
    is written for every quartet the molecule actually contains on a zeroed
    bond, even when that quartet never appeared in the baseline frcmod.  Supply
    ``inventory`` (or ``mol2_file`` + ``dihedrals``) so that set is known;
    without it only the quartets already present in the frcmod can be zeroed and
    a warning says so.

    Parameters
    ----------
    baseline_frcmod
        Usually ``parmchk2`` output.  Sections other than ``DIHE`` are copied
        through unchanged, line for line.
    parameter_sets
        ``quartet_key -> ParameterSet``, e.g. ``FitResult.parameter_sets``.
    output_file
        Written frcmod.  May equal ``baseline_frcmod`` (the update is read
        fully before anything is written), which is what makes repeated
        application idempotent.
    inventory
        The molecule's :class:`TorsionInventory`.  Strongly recommended.
    mol2_file, dihedrals
        Used to build an inventory when one is not supplied.
    zero_scope
        ``'central_bond'`` (default, v1's behaviour), ``'quartet'`` (zero only
        the fitted quartets themselves - leaves the other torsions on the bond
        at their force-field values, so only use it if ``mm.py`` did the same),
        or ``'all'`` (zero every proper-torsion type in the molecule; a
        diagnostic, it throws away the whole GAFF torsion surface).
    zero_wildcards
        Also zero matching ``X -a-b-X `` records in the baseline.  They are
        zeroed in place, never deleted: deleting one could leave ``tleap`` with
        no parameter for a torsion at all.  **Leave this at True.**  It is not
        a belt-and-braces extra: because ``tleap`` resolves wildcard-versus-
        specific by *file order* and this function inserts its specific lines
        above the surviving baseline records, a non-zero wildcard left in place
        is appended to every specific quartet on the bond rather than
        overridden by it (measured: 1.100 kcal/mol per term on n-butane, on 26
        of its 27 ``c3-c3`` terms).  ``False`` is kept for diagnostics and
        records that leak in :attr:`FrcmodUpdate.warnings`.
    title
        Replacement for the frcmod title line.  The frcmod format has exactly
        one free-text line, so this is where the constant-offset caveat goes.
        ``None`` keeps the baseline's title.

    Returns
    -------
    FrcmodUpdate
    """
    if zero_scope not in ("central_bond", "quartet", "all"):
        raise ValueError(
            f"zero_scope must be 'central_bond', 'quartet' or 'all', got {zero_scope!r}"
        )
    if on_unzeroed not in ("warn", "raise"):
        raise ValueError(
            f"on_unzeroed must be 'warn' or 'raise', got {on_unzeroed!r} "
            "(exporting a torsion mm.py never zeroed is never ignored "
            "silently: it is DESIGN 6.1's failure mode)"
        )
    baseline_frcmod = os.path.abspath(baseline_frcmod)
    output_file = os.path.abspath(output_file)
    report = FrcmodUpdate(path=output_file, baseline=baseline_frcmod)

    if inventory is None and mol2_file is not None:
        inventory = build_torsion_inventory(mol2_file, dihedrals)

    # ---- which quartets are we fitting?
    fitted: Dict[str, ParameterSet] = {}
    for key, pset in parameter_sets.items():
        canon = canonical_quartet_key(_parameter_set_atom_types(pset))
        if canon != key:
            logger.debug("parameter set key %r canonicalized to %r", key, canon)
        if canon in fitted:
            raise ValueError(
                f"two parameter sets map to the same canonical quartet {canon!r}; "
                "AMBER torsion types are reversal-symmetric, so they are one set"
            )
        fitted[canon] = pset
    report.fitted_quartets = sorted(fitted)

    # ---- which quartets must be zeroed?
    with open(baseline_frcmod, "r") as handle:
        baseline_text = handle.read()
    baseline_lines = baseline_text.splitlines()
    baseline_records = _collect_dihe_records(baseline_lines, baseline_frcmod)

    if zero_scope == "quartet":
        target_bonds: List[str] = []
        zero_keys: List[str] = []
    else:
        if zero_scope == "all":
            if inventory is None:
                raise ValueError("zero_scope='all' needs an inventory (or mol2_file)")
            target_bonds = sorted(inventory.type_bond_quartets)
        else:
            bonds = {_quartet_key_central_bond(k) for k in fitted}
            for spec in (inventory.driven if inventory is not None else list(dihedrals)):
                if spec.atom_types is not None:
                    bonds.add(canonical_bond_key(spec.atom_types[1], spec.atom_types[2]))
            target_bonds = sorted(bonds)
        zero_keys = []
        for bond in target_bonds:
            if inventory is not None:
                for key in inventory.type_bond_quartets.get(bond, ()):
                    if key not in zero_keys:
                        zero_keys.append(key)
            for record in baseline_records:
                if record.central_bond_key == bond and record.quartet_key not in zero_keys:
                    zero_keys.append(record.quartet_key)
        if inventory is None:
            report.warnings.append(
                "no torsion inventory supplied: only quartets already present in "
                f"{os.path.basename(baseline_frcmod)} could be zeroed. Quartets that "
                "live in the force-field parameter file are NOT neutralized, because "
                "a frcmod wildcard does not override a specific parm.dat entry."
            )
    report.central_bonds = target_bonds

    # ---- DESIGN 6.1 consistency: is the export touching bonds mm.py kept?
    #
    # Audit finding 11.  A frcmod DIHE record *replaces* the ``gaff2.dat``
    # value, so every bond in ``target_bonds`` has its GAFF torsion surface
    # removed from the exported force field.  ``mm.py`` removes the GAFF
    # energy only on the **driven** central type bonds.  Any bond in the first
    # set and not the second is therefore fitted against an ``E_MM`` that
    # still contained its torsion and exported without it -- the failure mode
    # DESIGN 6.1 describes, and measured by the auditor on guaiacol as a
    # 0.1801 kcal/mol unfaithful export and a benzene ring puckered to 57 deg.
    #
    # ``target_bonds`` grows beyond the driven set whenever ``parameter_sets``
    # carries a quartet whose central bond is not driven, which is what
    # ``design_mode="shared"`` over the whole ``TorsionInventory`` produces.
    # The benchmark harness avoids it by fitting the consistent type-level
    # instance list; the CLI does not.
    driven_bonds: Set[str] = set()
    for spec in (inventory.driven if inventory is not None else list(dihedrals)):
        types = getattr(spec, "atom_types", None)
        if types is not None:
            driven_bonds.add(canonical_bond_key(types[1], types[2]))
    if driven_bonds and zero_scope != "all":
        extra_bonds = sorted(b for b in target_bonds if b not in driven_bonds)
        extra_keys = sorted(
            k for k in fitted if _quartet_key_central_bond(k) not in driven_bonds
        )
        report.undriven_bonds = extra_bonds
        report.undriven_quartets = extra_keys
        if extra_bonds:
            message = (
                f"{os.path.basename(output_file)} replaces the force field's "
                f"torsions on {len(extra_bonds)} central bond(s) that are NOT "
                f"driven: {extra_bonds}. mm.py removes the GAFF energy only on "
                f"the driven bonds {sorted(driven_bonds)}, so these torsions "
                "were present in E_MM when the fit was made and are absent "
                "from the exported force field (DESIGN 6.1). "
                + (
                    f"The fitted quartets responsible are {extra_keys}. "
                    if extra_keys else ""
                )
                + "Measured consequence on an aromatic molecule: a 0.1801 "
                "kcal/mol unfaithful export and a benzene ring puckered 57 deg "
                "out of plane under plain minimization. Fit the consistent "
                "type-level instance list (every proper torsion on a driven "
                "central TYPE bond) instead, or pass on_unzeroed='raise' to "
                "refuse the export."
            )
            report.warnings.append(message)
            if on_unzeroed == "raise":
                raise ValueError(message)
            logger.warning("%s", message)
    else:
        report.undriven_bonds = []
        report.undriven_quartets = []

    zero_keys = [k for k in zero_keys if k not in fitted]
    wildcard_keys = [k for k in zero_keys if _is_wildcard_key(k)]
    if not zero_wildcards:
        kept_nonzero = sorted({
            r.quartet_key
            for r in baseline_records
            if r.is_wildcard
            and r.quartet_key in wildcard_keys
            and abs(r.pk) > 0.0
        })
        zero_keys = [k for k in zero_keys if k not in wildcard_keys]
        wildcard_keys = []
        if kept_nonzero:
            report.warnings.append(
                "zero_wildcards=False left the NON-ZERO baseline wildcard(s) "
                + ", ".join(kept_nonzero)
                + " on a central bond that is being zeroed, and that LEAKS. "
                "tleap merges a wildcard with a specific record by file order: "
                "the specific lines this function inserts go at the top of the "
                "DIHE section, so a wildcard further down is APPENDED as an "
                "extra term to every specific quartet on the bond instead of "
                "being overridden by it. Measured on n-butane with a baseline "
                "'X -c3-c3-X  9  9.900  0.000  3.000': after the update both "
                "c3-c3-c3-hc and hc-c3-c3-hc come back from tleap carrying "
                "PK/IDIVF = 1.100 kcal/mol on top of their explicit zero, i.e. "
                "26 of the molecule's 27 c3-c3 torsion terms keep GAFF energy "
                "that E_MM had removed. Use zero_wildcards=True (the default)."
            )
    report.zeroed_wildcards = sorted(wildcard_keys)
    report.zeroed_quartets = sorted(zero_keys)

    baseline_keys = {r.quartet_key for r in baseline_records}
    report.added_zero_quartets = sorted(k for k in zero_keys if k not in baseline_keys)

    # ---- the lines we will insert, in a deterministic order
    inserted: List[str] = []
    for key in sorted(fitted):
        inserted += parameter_set_lines(
            fitted[key], pk_decimals=pk_decimals, phase_decimals=phase_decimals
        )
    zero_types: Dict[str, Tuple[str, str, str, str]] = {}
    for key in sorted(zero_keys):
        if inventory is not None and key in inventory.quartet_atom_types:
            zero_types[key] = inventory.quartet_atom_types[key]
        else:
            zero_types[key] = tuple(key.split("-"))  # type: ignore[assignment]
    for key in sorted(zero_keys):
        inserted.append(
            format_dihe_line(
                zero_types[key], 1, 0.0, 0.0, 1.0, comment=_LINE_TAG_ZERO,
                pk_decimals=pk_decimals, phase_decimals=phase_decimals,
            )
        )
    report.inserted_lines = list(inserted)

    drop_keys = set(fitted) | set(zero_keys)

    # ---- rewrite, touching the DIHE section only
    out: List[str] = []
    section: Optional[str] = None
    last_types: Optional[Tuple[str, str, str, str]] = None
    dihe_seen = False
    for line_no, line in enumerate(baseline_lines, start=1):
        if line_no == 1:
            out.append(title if title is not None else line)
            continue
        name = _section_of(line)
        if name is not None:
            out.append(line)
            section = name
            last_types = None
            if name in _DIHE_SECTION_NAMES:
                dihe_seen = True
                out.extend(inserted)
            continue
        if section not in _DIHE_SECTION_NAMES or not line.strip():
            out.append(line)
            continue
        record = parse_dihe_line(line, line_no=line_no, last_types=last_types)
        if record is None:
            raise FrcmodFormatError(
                f"{baseline_frcmod}:{line_no}: could not parse DIHE line {line!r}"
            )
        last_types = record.atom_types
        if record.quartet_key in drop_keys:
            report.removed_lines.append(line)
        else:
            out.append(line)
    if not dihe_seen:
        out += ["DIHE"] + inserted + [""]
        report.warnings.append(
            f"{os.path.basename(baseline_frcmod)} had no DIHE section; one was appended"
        )

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w") as handle:
        handle.write("\n".join(out) + "\n")

    for message in report.warnings:
        logger.warning("update_frcmod: %s", message)
    logger.info(
        "update_frcmod wrote %s: %d fitted quartet(s), %d zeroed (%d added), "
        "%d wildcard(s), central bonds %s",
        output_file,
        len(fitted),
        len(zero_keys),
        len(report.added_zero_quartets),
        len(wildcard_keys),
        target_bonds,
    )
    return report


def _collect_dihe_records(lines: Sequence[str], path: str) -> List[DiheRecord]:
    """Every ``DIHE`` record in an frcmod's line list."""
    records: List[DiheRecord] = []
    section: Optional[str] = None
    last_types: Optional[Tuple[str, str, str, str]] = None
    for line_no, line in enumerate(lines, start=1):
        if line_no == 1:
            continue
        name = _section_of(line)
        if name is not None:
            section = name
            last_types = None
            continue
        if section not in _DIHE_SECTION_NAMES or not line.strip():
            continue
        record = parse_dihe_line(line, line_no=line_no, last_types=last_types)
        if record is None:
            raise FrcmodFormatError(f"{path}:{line_no}: could not parse DIHE line {line!r}")
        last_types = record.atom_types
        records.append(record)
    return records


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


def generate_amber(
    mol2_file: str,
    frcmod_file: str,
    out_dir: str,
    *,
    prefix: str = "SYS",
    force_field: str = DEFAULT_FORCE_FIELD,
    unit_name: str = "LIG",
    system_name: str = "SYS",
    two_stage: bool = True,
    extra_leaprc: Sequence[str] = (),
    box: Optional[Sequence[float]] = None,
) -> Dict[str, str]:
    """Build ``prmtop``/``inpcrd`` with ``tleap`` using ``frcmod_file``.

    Keeps v1's two-stage ``saveoff``/``loadoff`` shape.

    Deviations from v1, both deliberate:

    * only ``leaprc.<force_field>`` is sourced by default (v1 also sourced
      ff19SB, DNA.OL15, RNA.OL3 and GLYCAM, which a single small molecule does
      not need); add them back through ``extra_leaprc`` if a complex is being
      built.
    * no periodic box unless ``box`` is given (v1 always set ``{50,50,50}``).
      Torsion parameterization is a gas-phase calculation, and a box changes
      OpenMM's default nonbonded handling downstream.

    Returns
    -------
    dict
        ``prmtop``, ``inpcrd``, ``pdb``, ``lib``, ``mol2``, ``frcmod`` and the
        ``tleap`` input paths.
    """
    exe = amber_executable("tleap")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    mol2_file = os.path.abspath(mol2_file)
    frcmod_file = os.path.abspath(frcmod_file)
    for src in (mol2_file, frcmod_file):
        if not os.path.exists(src) or os.path.getsize(src) == 0:
            raise FileNotFoundError(f"tleap input {src!r} is missing or empty")

    paths = {
        "prmtop": os.path.join(out_dir, f"{prefix}.prmtop"),
        "inpcrd": os.path.join(out_dir, f"{prefix}.inpcrd"),
        "pdb": os.path.join(out_dir, f"{prefix}.pdb"),
        "lib": os.path.join(out_dir, f"{prefix}.lib"),
        "mol2": mol2_file,
        "frcmod": frcmod_file,
    }
    leaprc = [f"leaprc.{force_field}"] + list(extra_leaprc)
    source_block = "\n".join(f"source {rc}" for rc in leaprc)

    if two_stage:
        stage1 = os.path.join(out_dir, "tleap_stage1.in")
        script1 = (
            f"{source_block}\n"
            f"{unit_name} = loadmol2 {mol2_file}\n"
            f"loadamberparams {frcmod_file}\n"
            f"saveoff {unit_name} {paths['lib']}\n"
            "quit\n"
        )
        proc = _write_and_run_tleap(exe, script1, stage1, out_dir)
        _check_tleap_log([exe, "-f", stage1], proc, [paths["lib"]])

        stage2 = os.path.join(out_dir, "tleap_stage2.in")
        box_line = (
            f"set {system_name} box {{{box[0]},{box[1]},{box[2]}}}\n" if box else ""
        )
        script2 = (
            f"{source_block}\n"
            f"loadamberparams {frcmod_file}\n"
            f"loadoff {paths['lib']}\n"
            f"{system_name} = loadmol2 {mol2_file}\n"
            f"check {system_name}\n"
            f"charge {system_name}\n"
            f"{box_line}"
            f"saveamberparm {system_name} {paths['prmtop']} {paths['inpcrd']}\n"
            f"savepdb {system_name} {paths['pdb']}\n"
            "quit\n"
        )
        proc = _write_and_run_tleap(exe, script2, stage2, out_dir)
        _check_tleap_log([exe, "-f", stage2], proc, [paths["prmtop"], paths["inpcrd"]])
        paths["tleap_stage1"] = stage1
        paths["tleap_stage2"] = stage2
    else:
        single = os.path.join(out_dir, "tleap.in")
        box_line = (
            f"set {unit_name} box {{{box[0]},{box[1]},{box[2]}}}\n" if box else ""
        )
        script = (
            f"{source_block}\n"
            f"{unit_name} = loadmol2 {mol2_file}\n"
            f"loadamberparams {frcmod_file}\n"
            f"saveoff {unit_name} {paths['lib']}\n"
            f"{box_line}"
            f"saveamberparm {unit_name} {paths['prmtop']} {paths['inpcrd']}\n"
            f"savepdb {unit_name} {paths['pdb']}\n"
            "quit\n"
        )
        proc = _write_and_run_tleap(exe, script, single, out_dir)
        _check_tleap_log([exe, "-f", single], proc, [paths["prmtop"], paths["inpcrd"]])
        paths["tleap_in"] = single

    logger.info("tleap built %s", paths["prmtop"])
    return paths


def _write_and_run_tleap(
    exe: str, script: str, script_path: str, cwd: str
) -> subprocess.CompletedProcess:
    with open(script_path, "w") as handle:
        handle.write(script)
    return _run(
        [exe, "-f", script_path],
        tool="tleap",
        cwd=cwd,
        check_returncode=False,  # the log banner is the real check
    )


def generate_gromacs(
    prmtop_file: str,
    inpcrd_file: str,
    out_dir: str,
    *,
    prefix: str = "system",
    via_openmm: bool = False,
) -> Dict[str, str]:
    """Convert an AMBER topology to GROMACS ``.top``/``.gro``/``.pdb`` with ParmEd.

    Parameters
    ----------
    via_openmm
        Route through an OpenMM ``System`` and ``parmed.openmm.load_topology``,
        as v1 does.  Off by default: loading the ``prmtop`` with ParmEd directly
        is one conversion instead of two and keeps the 1-4 scaling factors that
        the OpenMM round trip has to re-derive.  Both paths are kept because
        they are a useful cross-check of each other.

    Notes
    -----
    This path reads the *prmtop*, so it inherits whatever ``tleap`` made of the
    frcmod.  It does **not** re-read the frcmod, which is why the ``PN`` sign
    convention matters here: ParmEd truncates a multi-term type whose
    non-final terms carry a positive ``PN``.
    """
    import parmed

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "top": os.path.join(out_dir, f"{prefix}.top"),
        "gro": os.path.join(out_dir, f"{prefix}.gro"),
        "pdb": os.path.join(out_dir, f"{prefix}.pdb"),
    }
    if via_openmm:
        from openmm import unit
        from openmm.app import AmberInpcrdFile, AmberPrmtopFile

        prmtop = AmberPrmtopFile(prmtop_file)
        inpcrd = AmberInpcrdFile(inpcrd_file)
        system = prmtop.createSystem(
            nonbondedCutoff=1 * unit.nanometer, constraints=None
        )
        structure = parmed.openmm.load_topology(
            prmtop.topology, system, inpcrd.positions
        )
    else:
        structure = parmed.load_file(prmtop_file, xyz=inpcrd_file)
    for key in ("top", "gro", "pdb"):
        structure.save(paths[key], overwrite=True)
    for key, path in paths.items():
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            raise RuntimeError(f"ParmEd produced no GROMACS {key} at {path!r}")
    logger.info("GROMACS topology written to %s", out_dir)
    return paths


def generate_openmm(
    prmtop_file: str,
    inpcrd_file: str,
    out_dir: str,
    *,
    prefix: str = "system",
    constraints: None = None,
    nonbonded_cutoff_nm: Optional[float] = None,
) -> Dict[str, str]:
    """Serialize an OpenMM ``System`` (XML) plus a PDB from an AMBER topology.

    ``constraints=None`` and no cutoff by default: the X-H bonds must stay
    flexible so the MM surface matches the reference surface (DESIGN.md 6), and
    a gas-phase ligand wants no cutoff.
    """
    from openmm import XmlSerializer, unit
    from openmm.app import AmberInpcrdFile, AmberPrmtopFile, PDBFile

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    prmtop = AmberPrmtopFile(prmtop_file)
    inpcrd = AmberInpcrdFile(inpcrd_file)
    kwargs: Dict[str, Any] = {"constraints": constraints, "removeCMMotion": False}
    if nonbonded_cutoff_nm is not None:
        kwargs["nonbondedCutoff"] = nonbonded_cutoff_nm * unit.nanometer
    system = prmtop.createSystem(**kwargs)

    paths = {
        "xml": os.path.join(out_dir, f"{prefix}.xml"),
        "pdb": os.path.join(out_dir, f"{prefix}.pdb"),
    }
    with open(paths["xml"], "w") as handle:
        handle.write(XmlSerializer.serialize(system))
    with open(paths["pdb"], "w") as handle:
        PDBFile.writeFile(prmtop.topology, inpcrd.positions, handle)
    for key, path in paths.items():
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            raise RuntimeError(f"OpenMM export produced no {key} at {path!r}")
    logger.info("OpenMM system written to %s", paths["xml"])
    return paths


def generate_all(
    mol2_file: str,
    frcmod_file: str,
    out_dir: str,
    *,
    formats: Sequence[str] = ("amber", "gromacs", "openmm"),
    prefix: str = "SYS",
    force_field: str = DEFAULT_FORCE_FIELD,
    **amber_kwargs: Any,
) -> Dict[str, Dict[str, str]]:
    """``generate_amber`` then the requested downstream formats."""
    out_dir = os.path.abspath(out_dir)
    results: Dict[str, Dict[str, str]] = {}
    amber = generate_amber(
        mol2_file,
        frcmod_file,
        os.path.join(out_dir, "amber"),
        prefix=prefix,
        force_field=force_field,
        **amber_kwargs,
    )
    results["amber"] = amber
    if "gromacs" in formats:
        results["gromacs"] = generate_gromacs(
            amber["prmtop"], amber["inpcrd"], os.path.join(out_dir, "gromacs")
        )
    if "openmm" in formats:
        results["openmm"] = generate_openmm(
            amber["prmtop"], amber["inpcrd"], os.path.join(out_dir, "openmm")
        )
    return results


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------


def amber_torsion_parameter_sets(
    prmtop_file: str, *, include_impropers: bool = False
) -> Dict[str, ParameterSet]:
    """What AMBER *actually* assigned, read back out of a rebuilt ``prmtop``.

    This is the end of the round trip: fitted terms -> frcmod -> ``tleap`` ->
    ``prmtop``.  Comparing the result with the fitted
    :class:`~parametrizani2.types.ParameterSet` catches a wrong ``PN`` sign, a
    mis-padded type field, or a quartet that was never zeroed.

    ``prmtop`` stores ``PK/IDIVF``, so the returned terms always have
    ``idivf = 1`` and ``pk`` already divided.  ``PHASE`` comes back through a
    degree->radian->degree round trip inside AMBER and is accurate to about
    ``1e-4`` degrees, not exactly.
    """
    import parmed

    structure = parmed.load_file(prmtop_file)
    # grouped per 4-atom path first, so that two instances of one type being
    # given different series (which leap can do when a frcmod wildcard merges
    # with a parm.dat entry) is reported instead of quietly unioned
    per_path: Dict[str, Dict[Tuple[int, ...], set]] = {}
    for dihedral in structure.dihedrals:
        if dihedral.improper and not include_impropers:
            continue
        atoms = (dihedral.atom1, dihedral.atom2, dihedral.atom3, dihedral.atom4)
        key = canonical_quartet_key(tuple(atom.type for atom in atoms))
        path = tuple(atom.idx for atom in atoms)
        path = min(path, tuple(reversed(path)))
        term = (
            int(round(float(dihedral.type.per))),
            float(dihedral.type.phi_k),
            float(dihedral.type.phase),
        )
        per_path.setdefault(key, {}).setdefault(path, set()).add(term)

    collected: Dict[str, set] = {}
    for key, paths in per_path.items():
        distinct = {frozenset(terms) for terms in paths.values()}
        if len(distinct) > 1:
            logger.warning(
                "%s: atom-type quartet %s is not assigned uniformly across its "
                "%d instances (%d different term sets); the union is reported",
                os.path.basename(prmtop_file),
                key,
                len(paths),
                len(distinct),
            )
        collected[key] = set().union(*paths.values())

    out: Dict[str, ParameterSet] = {}
    for key, terms in collected.items():
        ordered = sorted(terms, key=lambda t: (t[0], t[1], t[2]))
        out[key] = ParameterSet(
            quartet_key=key,
            atom_types=tuple(key.split("-")),  # type: ignore[arg-type]
            terms=[
                FitTerm(periodicity=per, pk=pk, phase=phase, idivf=1)
                for per, pk, phase in ordered
            ],
        )
    return out


def _positions_from(prmtop_file: str, positions: Any, inpcrd_file: Optional[str]) -> np.ndarray:
    if positions is not None:
        return np.asarray(positions, dtype=float)
    if inpcrd_file is None:
        raise ValueError("pass either positions (natoms, 3) in Angstrom, or inpcrd_file")
    import parmed

    structure = parmed.load_file(prmtop_file, xyz=inpcrd_file)
    return np.asarray(structure.coordinates, dtype=float)


def prmtop_torsion_energy(
    prmtop_file: str,
    positions: Optional[np.ndarray] = None,
    *,
    inpcrd_file: Optional[str] = None,
    platform: str = "Reference",
) -> float:
    """Torsion energy OpenMM computes from a rebuilt ``prmtop``, in kcal/mol.

    The ``PeriodicTorsionForce`` is put in its own force group and evaluated
    alone, so the number is the torsion term and nothing else.  AMBER impropers
    live in the same force and are therefore included - use
    :func:`analytic_torsion_energy` with ``include_impropers=False`` to see the
    proper-only part.

    This is the "what does AMBER really assign" probe Phase 3 needs: with the
    fitted torsions zeroed everywhere except the fitted quartets, the value at
    a given set of dihedral angles must equal the analytic
    ``sum PK/IDIVF * (1 + cos(PN*phi - PHASE))``.
    """
    import openmm
    from openmm import unit
    from openmm.app import AmberPrmtopFile

    pos = _positions_from(prmtop_file, positions, inpcrd_file)
    prmtop = AmberPrmtopFile(prmtop_file)
    system = prmtop.createSystem(constraints=None, removeCMMotion=False)
    torsion_group = 1
    found = False
    for force in system.getForces():
        if isinstance(force, openmm.PeriodicTorsionForce):
            force.setForceGroup(torsion_group)
            found = True
        else:
            force.setForceGroup(0)
    if not found:
        raise RuntimeError(f"{prmtop_file!r} has no PeriodicTorsionForce")
    context = openmm.Context(
        system,
        openmm.VerletIntegrator(1.0 * unit.femtosecond),
        openmm.Platform.getPlatformByName(platform),
    )
    context.setPositions(pos * unit.angstrom)
    state = context.getState(getEnergy=True, groups={torsion_group})
    return float(
        state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    )


def analytic_torsion_energy(
    prmtop_file: str,
    positions: Optional[np.ndarray] = None,
    *,
    inpcrd_file: Optional[str] = None,
    include_impropers: bool = True,
    quartet_keys: Optional[Iterable[str]] = None,
) -> float:
    """``sum PK * (1 + cos(PN*phi - PHASE))`` over a ``prmtop``'s torsion list.

    Evaluated from ParmEd's view of the topology, independently of OpenMM, so
    that the two can be cross-checked.  ``prmtop`` ``phi_k`` is already
    ``PK/IDIVF``.

    Parameters
    ----------
    quartet_keys
        Restrict the sum to these canonical type quartets.
    """
    import parmed

    pos = _positions_from(prmtop_file, positions, inpcrd_file)
    structure = parmed.load_file(prmtop_file)
    wanted = None if quartet_keys is None else set(quartet_keys)
    total = 0.0
    for dihedral in structure.dihedrals:
        if dihedral.improper and not include_impropers:
            continue
        atoms = (dihedral.atom1, dihedral.atom2, dihedral.atom3, dihedral.atom4)
        if wanted is not None:
            if canonical_quartet_key(tuple(a.type for a in atoms)) not in wanted:
                continue
        phi = measure_dihedral(pos, *(a.idx for a in atoms))
        total += float(dihedral.type.phi_k) * (
            1.0
            + np.cos(
                np.radians(float(dihedral.type.per) * phi - float(dihedral.type.phase))
            )
        )
    return float(total)


def torsion_energy_at_angles(
    prmtop_file: str,
    quartet_key: str,
    angles_deg: Sequence[float],
    *,
    include_impropers: bool = False,
) -> np.ndarray:
    """Torsion energy AMBER assigns to **one** quartet, at the given angles.

    Reads the series out of the rebuilt ``prmtop`` (so it reflects what
    ``tleap`` made of the frcmod, not what was fitted) and evaluates it per
    *instance*.  Multiply by the number of instances carrying the quartet
    (:meth:`TorsionInventory.instances_for`) for the molecule's total.

    Raises
    ------
    KeyError
        If the quartet is absent from the topology - which, after an
        :func:`update_frcmod`, means the fitted parameters never arrived.
    """
    sets = amber_torsion_parameter_sets(prmtop_file, include_impropers=include_impropers)
    key = canonical_quartet_key(quartet_key.split("-"))
    if key not in sets:
        raise KeyError(
            f"quartet {key!r} is not in {os.path.basename(prmtop_file)}; "
            f"present: {sorted(sets)}"
        )
    return np.asarray(sets[key].energy(np.asarray(angles_deg, dtype=float)), dtype=float)


@dataclass
class RoundTripReport:
    """Outcome of :func:`verify_frcmod_round_trip`."""

    ok: bool
    max_pk_error: float = 0.0
    max_phase_error_deg: float = 0.0
    missing_quartets: List[str] = field(default_factory=list)
    term_count_mismatch: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    residual_nonzero: List[str] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)

    def __str__(self) -> str:  # pragma: no cover - logging convenience
        head = "OK" if self.ok else "FAILED"
        return (
            f"frcmod round trip {head}: max |dPK| = {self.max_pk_error:.3e} kcal/mol, "
            f"max |dPHASE| = {self.max_phase_error_deg:.3e} deg"
            + ("" if self.ok else "; " + "; ".join(self.messages))
        )


def verify_frcmod_round_trip(
    parameter_sets: Mapping[str, ParameterSet],
    *,
    frcmod_file: Optional[str] = None,
    prmtop_file: Optional[str] = None,
    zeroed_quartets: Sequence[str] = (),
    pk_tol: float = 1e-4,
    phase_tol_deg: float = 1e-3,
) -> RoundTripReport:
    """Check that fitted parameters survived the trip to a topology.

    Compares the fitted :class:`ParameterSet` objects against the frcmod they
    were written to (exact, up to the written number of decimals) and/or
    against the rebuilt ``prmtop`` (where ``PHASE`` has passed through AMBER's
    degree/radian conversion, hence ``phase_tol_deg``).

    ``zeroed_quartets`` are additionally asserted to carry no non-zero term in
    the ``prmtop`` - the check that the zeroing in :func:`update_frcmod`
    actually reached the force field.

    Only *parameters* are compared; the fitted global constant is not
    exportable and is not part of the round trip (see the module docstring).

    Terms whose ``PK`` is zero are **ignored on the actual side**.  A fitted
    term is never zero (:func:`parametrizani2.fitting.amber_terms_from_coefficients`
    drops anything below ``export_pk_tol``), while ``tleap`` routinely *adds*
    one: when the baseline frcmod carried a wildcard on the fitted central
    bond, the zeroed wildcard is appended to the fitted quartet's series as an
    extra ``PK = 0`` term.  Counting it made this function report "expected 1
    term(s), found 2 - check the PN signs" on a round trip whose ``PK`` and
    ``PHASE`` were both exact, which is a false alarm *and* points at the
    wrong cause.  A wrongly signed series shows up as **fewer** terms, so
    ignoring the zeros does not weaken that detection; the number ignored is
    reported in :attr:`RoundTripReport.messages`.
    """
    report = RoundTripReport(ok=True)
    targets: List[Tuple[str, Dict[str, ParameterSet], float]] = []
    if frcmod_file is not None:
        targets.append(("frcmod", read_frcmod(frcmod_file), 0.0))
    if prmtop_file is not None:
        targets.append(("prmtop", amber_torsion_parameter_sets(prmtop_file), phase_tol_deg))
    if not targets:
        raise ValueError("pass frcmod_file and/or prmtop_file")

    for label, actual, phase_slack in targets:
        for key, expected in parameter_sets.items():
            canon = canonical_quartet_key(_parameter_set_atom_types(expected))
            got = actual.get(canon)
            if got is None:
                report.ok = False
                report.missing_quartets.append(f"{label}:{canon}")
                report.messages.append(f"{label} has no parameters for {canon}")
                continue
            # AMBER's wildcard merge appends PK = 0 terms; a fitted term is
            # never zero, so they cannot be ours and must not be counted
            live = [t for t in got.terms if abs(t.pk) > 0.0]
            n_ignored = len(got.terms) - len(live)
            if n_ignored:
                report.messages.append(
                    f"{label} {canon}: ignored {n_ignored} PK=0 term(s) that "
                    "AMBER appended (a zeroed wildcard on the same central "
                    "bond); they add no energy"
                )
            if len(live) != len(expected.terms):
                report.ok = False
                report.term_count_mismatch[f"{label}:{canon}"] = (
                    len(expected.terms),
                    len(live),
                )
                report.messages.append(
                    f"{label} {canon}: expected {len(expected.terms)} term(s), "
                    f"found {len(live)} - check the PN signs"
                )
                continue
            expected_terms = sorted(
                expected.terms, key=lambda t: (t.periodicity, t.pk / t.idivf)
            )
            got_terms = sorted(live, key=lambda t: (t.periodicity, t.pk / t.idivf))
            for want, have in zip(expected_terms, got_terms):
                if int(want.periodicity) != int(have.periodicity):
                    report.ok = False
                    report.messages.append(
                        f"{label} {canon}: periodicity {want.periodicity} vs {have.periodicity}"
                    )
                    continue
                d_pk = abs(want.pk / want.idivf - have.pk / have.idivf)
                d_phase = abs(((want.phase - have.phase + 180.0) % 360.0) - 180.0)
                report.max_pk_error = max(report.max_pk_error, d_pk)
                report.max_phase_error_deg = max(report.max_phase_error_deg, d_phase)
                if d_pk > pk_tol:
                    report.ok = False
                    report.messages.append(
                        f"{label} {canon} n={want.periodicity}: PK {want.pk / want.idivf} "
                        f"vs {have.pk / have.idivf} (|d| = {d_pk:.3e} > {pk_tol:.3e})"
                    )
                if d_phase > max(phase_tol_deg, phase_slack):
                    report.ok = False
                    report.messages.append(
                        f"{label} {canon} n={want.periodicity}: PHASE {want.phase} "
                        f"vs {have.phase} (|d| = {d_phase:.3e} deg)"
                    )

    if prmtop_file is not None and zeroed_quartets:
        assigned = amber_torsion_parameter_sets(prmtop_file)
        for key in zeroed_quartets:
            canon = canonical_quartet_key(key.split("-"))
            pset = assigned.get(canon)
            if pset is None:
                continue
            residual = [t for t in pset.terms if abs(t.pk) > pk_tol]
            if residual:
                report.ok = False
                report.residual_nonzero.append(canon)
                report.messages.append(
                    f"prmtop {canon} should be zeroed but still carries "
                    f"{[(t.periodicity, t.pk) for t in residual]}"
                )
    logger.info("%s", report)
    return report
