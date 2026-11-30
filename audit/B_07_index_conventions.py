"""Auditor B, item 2: the four index conventions, and the off-by-one that the
shipped guard does not catch.

Sections
  A  all five readers of a shipped molecule must agree atom for atom:
     mol2 (1-based serials -> 0-based), ParmEd (0-based), mm.read_prmtop_atom_types,
     the RDKit molblock stored in benchmarks/ground_truth/work/*/topology.json,
     and the atomic numbers in *_geoms.npz.  Also: is the sequence even
     SHIFT-SENSITIVE, i.e. would an off-by-one show up at all?
  B  a molecule rebuilt so that atom 0 and atom 1 have DIFFERENT atom types
     (the shipped ones all start c3, c3), carried through antechamber-free
     tleap, and re-checked.
  C  the 1-based/0-based guard.  tests/test_validation_invariance.py asserts
     that butane's 1-based (1,2,3,4) is refused -- but it is refused because
     C2-C3-C4-H1 is not a bonded path, not because anything checks the
     convention.  On 1-butanol (1,2,3,4) IS a proper torsion, so the 1-based
     spelling of the C-C-C-C torsion is silently accepted as C-C-C-O.

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  export AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit
  export PATH=$AMBERHOME/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  python audit/B_07_index_conventions.py
Writes audit/data/B_07_index_conventions.json.  Deterministic; no RNG.
"""
import json, os, shutil, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T
from parametrizani2.mm import read_prmtop_atom_types
from parametrizani2.types import DihedralSpec

warnings.simplefilter("ignore")
OUT = {}
GT = os.path.abspath(os.path.join("benchmarks", "ground_truth"))
TOPO = os.path.join(GT, "topology")
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "index"))
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)

PT = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}


def mol2_elements(path):
    """My own mol2 reader, so the comparison is not read_mol2 against itself."""
    els, section = [], None
    for line in open(path):
        if line.startswith("@<TRIPOS>"):
            section = line.strip()[len("@<TRIPOS>"):].upper()
            continue
        if section == "ATOM":
            p = line.split()
            if len(p) >= 6 and p[0].isdigit():
                els.append(p[1][0].upper() if p[1][:2].upper() != "CL" else "Cl")
    return els


def molblock_numbers(molblock):
    """Element symbols from a V2000 molblock, read by hand."""
    lines = molblock.splitlines()
    n = int(lines[3][0:3])
    return [lines[4 + i].split()[3] for i in range(n)]


# ------------------------------------------------------------------ A
rows = {}
for name in ("butane", "butanol", "ccssco"):
    mol2 = os.path.join(TOPO, f"{name}.mol2")
    prmtop = os.path.join(TOPO, f"{name}.prmtop")
    topo = T.read_mol2(mol2)
    import parmed
    st = parmed.load_file(prmtop)
    tj = json.load(open(os.path.join(GT, "work", name, "topology.json")))
    g = np.load(os.path.join(GT, f"{name}_geoms.npz"), allow_pickle=True)
    conv = {
        "mol2_read_mol2": list(topo.elements),
        "mol2_my_parser": mol2_elements(mol2),
        "parmed": [a.element_name for a in st.atoms],
        "topology_json_molblock": molblock_numbers(tj["molblock"]),
        "topology_json_numbers": [PT[int(z)] for z in tj["numbers"]],
        "geoms_npz_numbers": [PT[int(z)] for z in g["numbers"]],
    }
    types = {
        "mol2": [t.strip() for t in topo.atom_types],
        "prmtop_read_prmtop_atom_types": read_prmtop_atom_types(prmtop),
        "parmed": [a.type for a in st.atoms],
        "topology_json": [str(t) for t in tj["atom_types"]],
    }
    ref = conv["mol2_read_mol2"]
    seq = ref
    rows[name] = {
        "n_atoms": topo.n_atoms,
        "all_element_readers_agree": all(v == ref for v in conv.values()),
        "disagreeing_element_readers": [k for k, v in conv.items() if v != ref],
        "all_type_readers_agree": all(v == types["mol2"] for v in types.values()),
        "disagreeing_type_readers": [k for k, v in types.items() if v != types["mol2"]],
        "parmed_idx_is_0_based": [a.idx for a in st.atoms] == list(range(topo.n_atoms)),
        "mol2_bonds_equal_prmtop_bonds":
            {(min(b.atom1.idx, b.atom2.idx), max(b.atom1.idx, b.atom2.idx))
             for b in st.bonds} == set(topo.bonds),
        # would a one-atom shift be visible at all?
        "element_sequence": "".join(ref),
        "shift_by_1_detectable_elements": seq[1:] + seq[:1] != seq,
        "shift_by_1_detectable_types": types["mol2"][1:] + types["mol2"][:1] != types["mol2"],
        "atom0_type": types["mol2"][0], "atom1_type": types["mol2"][1],
        "atom0_and_atom1_same_type": types["mol2"][0] == types["mol2"][1],
        "n_positions_where_type_i_equals_type_i_plus_1":
            sum(1 for i in range(topo.n_atoms - 1)
                if types["mol2"][i] == types["mol2"][i + 1]),
    }
OUT["A_shipped_molecules"] = rows

# ------------------------------------------------------------------ B
# rebuild 1-butanol with the hydroxyl H first and the O second, so that an
# off-by-one between atom 0 and atom 1 can no longer cancel.
src = os.path.join(TOPO, "butanol.mol2")
topo0 = T.read_mol2(src)
n = topo0.n_atoms
order = [14, 4, 0, 1, 2, 3] + [i for i in range(n) if i not in (14, 4, 0, 1, 2, 3)]
old_of_new = order
new_of_old = [0] * n
for new, old in enumerate(old_of_new):
    new_of_old[old] = new
dst = os.path.join(TMP, "butanol_ho_first.mol2")
lines = open(src).read().splitlines()
out, section, i = [], None, 0
while i < len(lines):
    line = lines[i]
    if line.startswith("@<TRIPOS>"):
        section = line.strip()[len("@<TRIPOS>"):].upper()
        out.append(line); i += 1
        if section == "ATOM":
            block = []
            while i < len(lines) and not lines[i].startswith("@<TRIPOS>"):
                block.append(lines[i]); i += 1
            keep = [l for l in block if l.split() and l.split()[0].isdigit()]
            for new, old in enumerate(old_of_new):
                p = keep[old].split(); p[0] = str(new + 1)
                out.append("    " + " ".join(p))
        continue
    if section == "BOND" and line.split() and line.split()[0].isdigit():
        p = line.split()
        p[1] = str(new_of_old[int(p[1]) - 1] + 1)
        p[2] = str(new_of_old[int(p[2]) - 1] + 1)
        out.append("    " + " ".join(p)); i += 1
        continue
    out.append(line); i += 1
open(dst, "w").write("\n".join(out) + "\n")

topo1 = T.read_mol2(dst)
frc = T.run_parmchk2(dst, os.path.join(TMP, "ho_first.frcmod"))
built = T.generate_amber(dst, frc, os.path.join(TMP, "amber_ho_first"))
import parmed
st1 = parmed.load_file(built["prmtop"])
driven_new = [tuple(new_of_old[a] for a in q) for q in [(0, 1, 2, 3), (1, 2, 3, 4)]]
specs1 = T.resolve_dihedral_specs(
    topo1, [DihedralSpec(indices=driven_new[0], name="CCCC"),
            DihedralSpec(indices=driven_new[1], name="CCCO")])
inv1 = T.build_torsion_inventory(topo1, specs1)
specs0 = T.resolve_dihedral_specs(
    topo0, [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC"),
            DihedralSpec(indices=(1, 2, 3, 4), name="CCCO")])
inv0 = T.build_torsion_inventory(topo0, specs0)
OUT["B_atom0_differs_from_atom1"] = {
    "new_order_old_indices": [int(x) for x in old_of_new],
    "atom0_type": topo1.atom_types[0], "atom1_type": topo1.atom_types[1],
    "atom0_and_atom1_same_type": topo1.atom_types[0] == topo1.atom_types[1],
    "shift_by_1_detectable_types":
        list(topo1.atom_types[1:]) + [topo1.atom_types[0]] != list(topo1.atom_types),
    "mol2_types_equal_read_prmtop_atom_types":
        read_prmtop_atom_types(built["prmtop"]) == list(topo1.atom_types),
    "mol2_types_equal_parmed": [a.type for a in st1.atoms] == list(topo1.atom_types),
    "mol2_elements_equal_parmed":
        [a.element_name for a in st1.atoms] == list(topo1.elements),
    "parmed_bonds_equal_mol2_bonds":
        {(min(b.atom1.idx, b.atom2.idx), max(b.atom1.idx, b.atom2.idx))
         for b in st1.bonds} == set(topo1.bonds),
    "driven_quartet_keys_same_as_original":
        inv1.driven_quartet_keys == inv0.driven_quartet_keys,
    "driven_quartet_keys": inv1.driven_quartet_keys,
    "instances_per_quartet_same_as_original":
        {k: len(v) for k, v in sorted(inv1.by_quartet.items())}
        == {k: len(v) for k, v in sorted(inv0.by_quartet.items())},
    "zero_targets_same_as_original":
        inv1.zero_targets(inv1.driven_quartet_keys)
        == inv0.zero_targets(inv0.driven_quartet_keys),
    # the off-by-one probe: shift every driven index by +1 and see what happens
    "shifted_spec_result": None,
}
try:
    bad = T.resolve_dihedral_specs(
        topo1, [DihedralSpec(indices=tuple(a + 1 for a in driven_new[0]))])
    OUT["B_atom0_differs_from_atom1"]["shifted_spec_result"] = {
        "accepted": True, "types": list(bad[0].atom_types),
        "quartet_key": bad[0].quartet_key}
except Exception as exc:
    OUT["B_atom0_differs_from_atom1"]["shifted_spec_result"] = {
        "accepted": False, "error": f"{type(exc).__name__}: {exc}"}

# ------------------------------------------------------------------ C
cases = {}
for name, one_based, intended in (("butane", (1, 2, 3, 4), (0, 1, 2, 3)),
                                  ("butanol", (1, 2, 3, 4), (0, 1, 2, 3)),
                                  ("ccssco", (1, 2, 3, 4), (0, 1, 2, 3))):
    mol2 = os.path.join(TOPO, f"{name}.mol2")
    topo = T.read_mol2(mol2)
    row = {"intended_types": list(topo.types_of(intended)),
           "intended_key": T.canonical_quartet_key(topo.types_of(intended))}
    try:
        inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=one_based)])
        row.update({
            "one_based_spelling_accepted": True,
            "accepted_as_types": list(topo.types_of(one_based)),
            "accepted_as_key": inv.driven_quartet_keys[0],
            "same_parameter_set_as_intended":
                inv.driven_quartet_keys[0] == row["intended_key"],
            "accepted_central_bond_key": T.canonical_bond_key(
                topo.atom_types[one_based[1]], topo.atom_types[one_based[2]]),
            "intended_central_bond_key": T.canonical_bond_key(
                topo.atom_types[intended[1]], topo.atom_types[intended[2]]),
            "zero_targets_accepted": inv.zero_targets(inv.driven_quartet_keys),
            "zero_targets_intended": T.build_torsion_inventory(
                topo, [DihedralSpec(indices=intended)]).zero_targets(
                    [row["intended_key"]]),
        })
        row["zero_set_identical_so_the_mm_guard_cannot_notice"] = (
            row["zero_targets_accepted"] == row["zero_targets_intended"])
    except Exception as exc:
        row.update({"one_based_spelling_accepted": False,
                    "error": f"{type(exc).__name__}: {exc}"})
    # the documented protection: declare the atom types as well
    try:
        T.resolve_dihedral_specs(topo, [DihedralSpec(
            indices=one_based, atom_types=tuple(topo.types_of(intended)))])
        row["declaring_atom_types_catches_it"] = False
    except ValueError:
        row["declaring_atom_types_catches_it"] = True
    cases[name] = row
OUT["C_one_based_guard"] = cases

with open(os.path.join("audit", "data", "B_07_index_conventions.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=str)
print(json.dumps(OUT, indent=1, default=str))
