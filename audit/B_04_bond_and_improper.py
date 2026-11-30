"""Auditor B, items 6 and 7.

item 6  several distinct quartets on ONE central bond: exactly one explicit
        zero each, no double-zero, no missed zero, and no quartet that is both
        fitted and zeroed.  Probed on N-methylformamide (4 quartets on the
        amide C-N bond, built here from SMILES with the public API) and on
        1-butanol with TWO driven torsions whose central bonds have the SAME
        atom-type key (c3-c3) -- the case where the two fitted sets could
        fight each other.
item 7  proper-vs-improper collisions.  Acetanilide really has two atom-type
        quartets that occur BOTH as a proper torsion and as an improper
        (ca-ca-ca-ha, ca-ca-ca-ns), so the collision is not hypothetical.
        Driving a ring ca-ca bond puts both of them in the zero set.

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  export AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit
  export PATH=$AMBERHOME/bin:$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  python audit/B_04_bond_and_improper.py

Writes audit/data/B_04_bond_and_improper.json.  antechamber seed 0xF00D (the
package default).
"""
import collections, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T
from parametrizani2.types import DihedralSpec, FitTerm, ParameterSet

OUT = {}
TOPO = os.path.abspath(os.path.join("benchmarks", "ground_truth", "topology"))
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "bond"))
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)
GRID = np.linspace(-180, 180, 181)


def dihe_lines(path):
    out, section = [], None
    for i, line in enumerate(open(path).read().splitlines()):
        name = T._section_of(line) if i else None
        if name:
            section = name
            continue
        if section in ("DIHE", "DIHED", "DIHEDRAL") and line.strip():
            out.append(line)
    return out


def improper_lines(path):
    out, section = [], None
    for i, line in enumerate(open(path).read().splitlines()):
        name = T._section_of(line) if i else None
        if name:
            section = name
            continue
        if section == "IMPROPER" and line.strip():
            out.append(line)
    return out


def zero_line_census(path, zeroed, fitted):
    lines = dihe_lines(path)
    recs = []
    last = None
    for ln in lines:
        r = T.parse_dihe_line(ln, last_types=last)
        last = r.atom_types
        recs.append(r)
    per_key = collections.Counter(r.quartet_key for r in recs)
    zeros = collections.Counter(r.quartet_key for r in recs if abs(r.pk) == 0.0)
    nonzero = collections.Counter(r.quartet_key for r in recs if abs(r.pk) > 0.0)
    return {
        "n_dihe_lines": len(recs),
        "lines_per_key": dict(per_key),
        "zero_lines_per_key": dict(zeros),
        "nonzero_lines_per_key": dict(nonzero),
        "zeroed_quartets": sorted(zeroed),
        "fitted_quartets": sorted(fitted),
        "keys_both_fitted_and_zeroed": sorted(set(zeroed) & set(fitted)),
        "zeroed_keys_with_not_exactly_one_zero_line":
            {k: zeros.get(k, 0) for k in sorted(zeroed) if zeros.get(k, 0) != 1},
        "zeroed_keys_that_also_carry_a_nonzero_line":
            {k: nonzero[k] for k in sorted(zeroed) if nonzero.get(k, 0)},
    }


def prmtop_rows(prmtop, include_impropers=True):
    import parmed
    st = parmed.load_file(prmtop)
    rows = []
    for d in st.dihedrals:
        if d.improper and not include_impropers:
            continue
        atoms = (d.atom1, d.atom2, d.atom3, d.atom4)
        rows.append({"key": T.canonical_quartet_key(tuple(a.type for a in atoms)),
                     "path": tuple(a.idx for a in atoms),
                     "improper": bool(d.improper),
                     "per": int(round(float(d.type.per))),
                     "phi_k": float(d.type.phi_k),
                     "phase": float(d.type.phase)})
    return rows


# =====================================================================
# item 6a: N-methylformamide, 4 quartets on the amide C-N bond
# =====================================================================
nmf_dir = os.path.join(TMP, "nmf")
prep = T.prepare_molecule("CNC=O", nmf_dir, build_topology=False)
topo = prep.topology
OUT["nmf_atom_types"] = list(topo.atom_types)
# find the amide C-N bond (c - ns / c - n) and a proper torsion across it
bonds = [(i, j) for i, j in topo.bonds]
cn = [(i, j) for i, j in bonds
      if {topo.atom_types[i][0], topo.atom_types[j][0]} == {"c", "n"}
      and topo.atom_types[i] in ("c",) or topo.atom_types[j] in ("c",)]
amide = None
for i, j in bonds:
    ti, tj = topo.atom_types[i], topo.atom_types[j]
    if (ti.startswith("c") and tj.startswith("n")) or (ti.startswith("n") and tj.startswith("c")):
        if ti in ("c",) or tj in ("c",):
            amide = (i, j)
            break
assert amide is not None, topo.atom_types
nb = topo.neighbors
i0 = [a for a in nb[amide[0]] if a != amide[1]][0]
l0 = [a for a in nb[amide[1]] if a != amide[0]][0]
driven = (i0, amide[0], amide[1], l0)
specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=driven, name="amide")])
inv = T.build_torsion_inventory(topo, specs)
bond_key = T.canonical_bond_key(topo.atom_types[amide[0]], topo.atom_types[amide[1]])
OUT["nmf"] = {
    "driven": list(driven),
    "driven_types": list(topo.types_of(driven)),
    "central_bond_key": bond_key,
    "quartets_on_that_type_bond": inv.quartets_on_type_bond(bond_key),
    "n_quartets_on_bond": len(inv.quartets_on_type_bond(bond_key)),
    "instances_per_quartet": {k: len(inv.instances_for(k))
                              for k in sorted(inv.by_quartet)},
    "zero_targets": inv.zero_targets(inv.driven_quartet_keys),
}
fit = ParameterSet(specs[0].quartet_key, tuple(specs[0].quartet_key.split("-")),
                   [FitTerm(2, 1.0, 180.0, 1)])
frc = os.path.join(nmf_dir, "updated.frcmod")
upd = T.update_frcmod(prep.frcmod, {fit.quartet_key: fit}, frc, inventory=inv)
OUT["nmf"]["census"] = zero_line_census(frc, upd.zeroed_quartets, upd.fitted_quartets)
built = T.generate_amber(prep.mol2, frc, os.path.join(nmf_dir, "amber"))
rows = prmtop_rows(built["prmtop"])
nz = [r for r in rows if not r["improper"] and abs(r["phi_k"]) > 1e-9]
OUT["nmf"]["prmtop"] = {
    "nonzero_proper_keys": sorted({r["key"] for r in nz}),
    "nonzero_on_target_bond": sorted(
        {r["key"] for r in nz
         if T.canonical_bond_key(*r["key"].split("-")[1:3]) == bond_key}),
    "n_improper_terms": sum(1 for r in rows if r["improper"]),
    "improper_keys": sorted({r["key"] for r in rows if r["improper"]}),
}
rt = T.verify_frcmod_round_trip({fit.quartet_key: fit}, frcmod_file=frc,
                                prmtop_file=built["prmtop"],
                                zeroed_quartets=upd.zeroed_quartets)
OUT["nmf"]["round_trip"] = {"ok": bool(rt.ok), "residual_nonzero": list(rt.residual_nonzero),
                            "messages": list(rt.messages)}

# =====================================================================
# item 6b: TWO fitted sets whose central bonds share one type key (c3-c3)
# =====================================================================
ol_mol2 = os.path.join(TOPO, "butanol.mol2")
specs_ol = T.resolve_dihedral_specs(T.read_mol2(ol_mol2),
    [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC"),
     DihedralSpec(indices=(1, 2, 3, 4), name="CCCO")])
inv_ol = T.build_torsion_inventory(ol_mol2, specs_ol)
sets_ol = {
    "c3-c3-c3-c3": ParameterSet("c3-c3-c3-c3", ("c3",) * 4, [FitTerm(3, 0.21, 0.0, 1)]),
    "c3-c3-c3-oh": ParameterSet("c3-c3-c3-oh", ("c3", "c3", "c3", "oh"),
                                [FitTerm(1, 1.25, 43.75, 1)]),
}
wd = os.path.join(TMP, "butanol_two")
os.makedirs(wd, exist_ok=True)
frc = os.path.join(wd, "updated.frcmod")
upd = T.update_frcmod(os.path.join(TOPO, "butanol.frcmod"), sets_ol, frc, inventory=inv_ol)
built = T.generate_amber(ol_mol2, frc, wd)
rows = prmtop_rows(built["prmtop"])
OUT["butanol_two_sets"] = {
    "central_bonds": list(upd.central_bonds),
    "census": zero_line_census(frc, upd.zeroed_quartets, upd.fitted_quartets),
    "prmtop_nonzero_keys": sorted({r["key"] for r in rows
                                   if not r["improper"] and abs(r["phi_k"]) > 1e-9}),
    "prmtop_n_terms_per_key": dict(collections.Counter(
        r["key"] for r in rows if not r["improper"])),
    "round_trip_ok": bool(T.verify_frcmod_round_trip(
        sets_ol, frcmod_file=frc, prmtop_file=built["prmtop"],
        zeroed_quartets=upd.zeroed_quartets).ok),
}

# =====================================================================
# item 7: acetanilide, where ca-ca-ca-ha and ca-ca-ca-ns are BOTH proper and
# improper.  Drive a ring ca-ca bond so both land in the zero set.
# =====================================================================
ac_mol2 = os.path.join(TOPO, "acetanilide.mol2")
ac_frc = os.path.join(TOPO, "acetanilide.frcmod")
ac_topo = T.read_mol2(ac_mol2)
OUT["acetanilide_atom_types"] = list(ac_topo.atom_types)
# a proper torsion whose central bond is a ring ca-ca bond
ring = None
for q in T.enumerate_torsions(ac_topo):
    t = ac_topo.types_of(q)
    if t[1] == "ca" and t[2] == "ca" and t[0] == "ca" and t[3] == "ca":
        ring = q
        break
assert ring is not None
specs_ac = T.resolve_dihedral_specs(ac_topo, [DihedralSpec(indices=ring, name="ring")])
inv_ac = T.build_torsion_inventory(ac_topo, specs_ac)
fit_ac = ParameterSet("ca-ca-ca-ca", ("ca",) * 4, [FitTerm(2, 3.625, 180.0, 1)])
wd = os.path.join(TMP, "acetanilide")
os.makedirs(wd, exist_ok=True)
frc = os.path.join(wd, "updated.frcmod")
upd = T.update_frcmod(ac_frc, {"ca-ca-ca-ca": fit_ac}, frc, inventory=inv_ac)
built = T.generate_amber(ac_mol2, frc, wd)
rows = prmtop_rows(built["prmtop"])
base_rows = prmtop_rows(os.path.join(TOPO, "acetanilide.prmtop"))

def imp_table(rs):
    return sorted((r["key"], r["path"], r["per"], round(r["phi_k"], 6), round(r["phase"], 3))
                  for r in rs if r["improper"])

collision = ["ca-ca-ca-ha", "ca-ca-ca-ns"]
OUT["acetanilide"] = {
    "driven": list(ring),
    "zeroed_quartets": list(upd.zeroed_quartets),
    "collision_keys_in_zero_set": [k for k in collision if k in upd.zeroed_quartets],
    "census": zero_line_census(frc, upd.zeroed_quartets, upd.fitted_quartets),
    "improper_section_unchanged": improper_lines(frc) == improper_lines(ac_frc),
    "improper_lines_written": improper_lines(frc),
    "impropers_before": imp_table(base_rows),
    "impropers_after": imp_table(rows),
    "impropers_identical": imp_table(base_rows) == imp_table(rows),
    "propers_nonzero_after": sorted({
        r["key"] for r in rows if not r["improper"] and abs(r["phi_k"]) > 1e-9}),
    "collision_keys_proper_terms_after": {
        k: sorted({(r["per"], round(r["phi_k"], 6), round(r["phase"], 3))
                   for r in rows if r["key"] == k and not r["improper"]})
        for k in collision},
    "collision_keys_improper_terms_after": {
        k: sorted({(r["per"], round(r["phi_k"], 6), round(r["phase"], 3))
                   for r in rows if r["key"] == k and r["improper"]})
        for k in collision},
}
# what the two public readers make of the collision
sets_noimp = T.amber_torsion_parameter_sets(built["prmtop"], include_impropers=False)
sets_imp = T.amber_torsion_parameter_sets(built["prmtop"], include_impropers=True)
OUT["acetanilide"]["reader"] = {
    k: {"include_impropers=False": [(t.periodicity, t.pk, t.phase) for t in
                                    sets_noimp.get(k, ParameterSet(k, None, [])).terms],
        "include_impropers=True": [(t.periodicity, t.pk, t.phase) for t in
                                   sets_imp.get(k, ParameterSet(k, None, [])).terms]}
    for k in collision}
e_f = np.asarray(T.torsion_energy_at_angles(built["prmtop"], "ca-ca-ca-ns", GRID,
                                            include_impropers=False))
e_t = np.asarray(T.torsion_energy_at_angles(built["prmtop"], "ca-ca-ca-ns", GRID,
                                            include_impropers=True))
OUT["acetanilide"]["torsion_energy_at_angles_ca-ca-ca-ns"] = {
    "range_include_impropers_False": float(e_f.max() - e_f.min()),
    "range_include_impropers_True": float(e_t.max() - e_t.min()),
    "max_abs_difference": float(np.max(np.abs(e_t - e_f))),
}
rt = T.verify_frcmod_round_trip({"ca-ca-ca-ca": fit_ac}, frcmod_file=frc,
                                prmtop_file=built["prmtop"],
                                zeroed_quartets=upd.zeroed_quartets)
OUT["acetanilide"]["round_trip"] = {"ok": bool(rt.ok),
                                    "residual_nonzero": list(rt.residual_nonzero),
                                    "messages": list(rt.messages)}

with open(os.path.join("audit", "data", "B_04_bond_and_improper.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=str)
print("wrote audit/data/B_04_bond_and_improper.json")
