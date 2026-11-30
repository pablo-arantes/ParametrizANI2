"""Auditor B, follow-up to items 3/10 and to bug 8: is the EXPORTED FILE really
identical when the input atoms are relabelled?

tests/test_validation_invariance.py::test_relabelling_the_atoms_leaves_the_
exported_frcmod_identical pins this for ONE hard-coded permutation of n-butane
through topology.update_frcmod (4 decimals).  Here the same question is asked
on 1-butanol, for 10 seeded permutations, through BOTH writers:

  topology.update_frcmod       4 dp  -- the production file
  fitting.to_frcmod            7 dp PK / 6 dp PHASE -- the diagnostic file

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python audit/B_06_export_reproducibility.py
Writes audit/data/B_06_export_reproducibility.json.  Seeds 0..4, two families.
"""
import difflib, json, os, shutil, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T, fitting
from parametrizani2.types import DihedralSpec, FitSettings, SamplePoint

warnings.simplefilter("ignore")
GT = os.path.abspath(os.path.join("benchmarks", "ground_truth"))
TOPO = os.path.join(GT, "topology")
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "export"))
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)
OUT = {}


def permute_mol2(src, dst, perm):
    old_of_new = list(perm)
    new_of_old = [0] * len(perm)
    for new, old in enumerate(old_of_new):
        new_of_old[old] = new
    lines = open(src).read().splitlines()
    out, section = [], None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("@<TRIPOS>"):
            section = line.strip()[len("@<TRIPOS>"):].upper()
            out.append(line)
            i += 1
            if section == "ATOM":
                block = []
                while i < len(lines) and not lines[i].startswith("@<TRIPOS>"):
                    block.append(lines[i]); i += 1
                keep = [l for l in block if l.split() and l.split()[0].isdigit()]
                for new, old in enumerate(old_of_new):
                    parts = keep[old].split()
                    parts[0] = str(new + 1)
                    out.append("    " + " ".join(parts))
            continue
        if section == "BOND" and line.split() and line.split()[0].isdigit():
            p = line.split()
            p[1] = str(new_of_old[int(p[1]) - 1] + 1)
            p[2] = str(new_of_old[int(p[2]) - 1] + 1)
            out.append("    " + " ".join(p)); i += 1
            continue
        out.append(line); i += 1
    open(dst, "w").write("\n".join(out) + "\n")
    return new_of_old


def load_points(name, inv, perm=None):
    g = np.load(os.path.join(GT, f"{name}_grid.npz"), allow_pickle=True)
    gm = np.load(os.path.join(GT, f"{name}_geoms.npz"), allow_pickle=True)
    geom = np.asarray(gm["geom_mm"], dtype=float)
    if perm is not None:
        idx = np.empty(len(perm), dtype=int)
        for old, new in enumerate(perm):
            idx[new] = old
        geom = geom[:, idx, :]
    quartets = [tuple(i.indices) for i in inv.instances]
    pts = []
    for n in range(len(g["e_ref"])):
        if not bool(g["ok"][n]):
            continue
        ang = T.measure_dihedrals(geom[n], quartets)
        pts.append(SamplePoint(
            point_id=int(g["point_id"][n]), target=tuple(g["target"][n]),
            e_ref=float(g["e_ref"][n]), e_mm=float(g["e_mm"][n]),
            angles_mm=tuple(g["angles_mm"][n]), geom_mm=geom[n],
            angles_instances={i: float(v) for i, v in enumerate(ang)}, ok=True))
    return pts


# a baseline with a real GAFF2-like wildcard + specific entry, as the shipped
# parmchk2 baseline for butanol is empty of DIHE records
BASELINE = os.path.join(TMP, "base.frcmod")
open(BASELINE, "w").write(
    "Remark\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n"
    "X -c3-c3-X    9    1.400         0.000           3.000\n"
    "c3-c3-c3-c3   1    0.520         0.000           3.000\n"
    "c3-c3-c3-oh   1    0.180         0.000          -3.000\n"
    "c3-c3-c3-oh   1    0.250         0.000           1.000\n"
    "\nIMPROPER\n\nNONBON\n\n")

NAME = "butanol"
DRIVEN = [(0, 1, 2, 3), (1, 2, 3, 4)]
base_mol2 = os.path.join(TOPO, f"{NAME}.mol2")
topo0 = T.read_mol2(base_mol2)
n = topo0.n_atoms
driven_atoms = sorted({a for q in DRIVEN for a in q})
fs = FitSettings(design_mode="shared")


def build(mol2, driven, perm=None):
    topo = T.read_mol2(mol2)
    specs = T.resolve_dihedral_specs(
        topo, [DihedralSpec(indices=q, name=f"d{i}") for i, q in enumerate(driven)])
    inv = T.build_torsion_inventory(topo, specs)
    pts = load_points(NAME, inv, perm=perm)
    res = fitting.fit(fitting.build_fit_data(pts, specs, inv.instances, fs), fs)
    tag = os.path.basename(mol2).replace(".mol2", "")
    upd_path = os.path.join(TMP, f"{tag}_updated.frcmod")
    rep = T.update_frcmod(BASELINE, res.parameter_sets, upd_path, inventory=inv)
    return {
        "res": res,
        "update_dihe": [l for l in open(upd_path).read().splitlines()
                        if "-" in l[:11] and l.strip() and not l.strip()[0].isupper()
                        or l.startswith("X -")],
        "update_full": open(upd_path).read(),
        "to_frcmod": fitting.to_frcmod(res),
        "fitted": sorted(rep.fitted_quartets), "zeroed": sorted(rep.zeroed_quartets),
    }


ref = build(base_mol2, DRIVEN)
OUT["baseline"] = {
    "update_dihe": ref["update_dihe"], "fitted": ref["fitted"], "zeroed": ref["zeroed"],
    "to_frcmod_dihe": [l for l in ref["to_frcmod"].splitlines() if "-" in l[:12] and "." in l],
}
rows = {}
for family in ("full", "nondriven"):
    for seed in range(5):
        rng = np.random.default_rng(seed)
        if family == "full":
            perm = list(rng.permutation(n))
        else:
            free = [a for a in range(n) if a not in driven_atoms]
            sh = list(rng.permutation(free)); k = 0
            perm = []
            for a in range(n):
                if a in driven_atoms:
                    perm.append(a)
                else:
                    perm.append(sh[k]); k += 1
        tag = f"{family}_seed{seed}"
        pm2 = os.path.join(TMP, f"{NAME}_{tag}.mol2")
        new_of_old = permute_mol2(base_mol2, pm2, perm)
        got = build(pm2, [tuple(new_of_old[a] for a in q) for q in DRIVEN],
                    perm=new_of_old)
        du = [l for l in difflib.unified_diff(
            ref["update_dihe"], got["update_dihe"], lineterm="", n=0)][2:]
        dt = [l for l in difflib.unified_diff(
            ref["to_frcmod"].splitlines(), got["to_frcmod"].splitlines(),
            lineterm="", n=0)][2:]
        rows[tag] = {
            "update_frcmod_dihe_identical": ref["update_dihe"] == got["update_dihe"],
            "update_frcmod_whole_file_identical": ref["update_full"] == got["update_full"],
            "update_frcmod_diff": du,
            "to_frcmod_identical": ref["to_frcmod"] == got["to_frcmod"],
            "to_frcmod_diff": dt,
            "to_frcmod_diff_is_title_only": bool(dt) and all(
                ("fitted constant" in l) or l.startswith("@@") for l in dt),
            "fitted_same": ref["fitted"] == got["fitted"],
            "zeroed_same": ref["zeroed"] == got["zeroed"],
        }
OUT["permutations"] = rows
OUT["summary"] = {
    "n_perms": len(rows),
    "n_update_frcmod_dihe_identical": sum(
        1 for r in rows.values() if r["update_frcmod_dihe_identical"]),
    "n_update_frcmod_whole_file_identical": sum(
        1 for r in rows.values() if r["update_frcmod_whole_file_identical"]),
    "n_to_frcmod_identical": sum(1 for r in rows.values() if r["to_frcmod_identical"]),
    "n_to_frcmod_diff_title_only": sum(
        1 for r in rows.values() if r["to_frcmod_diff_is_title_only"]),
}
with open(os.path.join("audit", "data", "B_06_export_reproducibility.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print(json.dumps(OUT["summary"], indent=1))
for t, r in rows.items():
    if not r["update_frcmod_dihe_identical"] or not r["to_frcmod_identical"]:
        print("==", t, "update_identical", r["update_frcmod_dihe_identical"],
              "to_frcmod_identical", r["to_frcmod_identical"],
              "title_only", r["to_frcmod_diff_is_title_only"])
        for l in (r["update_frcmod_diff"] or [])[:8]:
            print("   U", l)
        for l in (r["to_frcmod_diff"] or [])[:8]:
            print("   F", l)
print("wrote audit/data/B_06_export_reproducibility.json")
