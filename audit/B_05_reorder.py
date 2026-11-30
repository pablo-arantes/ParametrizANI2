"""Auditor B, items 3, 10 and 5 (invariance half): permute the ATOM ORDER of the
input molecule and demand bit-identical fitted parameters.

This is a different test from tests/test_validation_invariance.py's
``test_relabelling_the_atoms_leaves_the_fitted_parameters_unchanged``: that one
relabels a synthetic molecule and fits synthetic rotated geometries.  Here the
*shipped ANI-2x ground-truth grids* are refitted after permuting the mol2, with
every instance angle re-measured from the permuted geometry, so the whole chain
mol2 -> inventory -> instance list -> angles_instances -> design matrix ->
model selection -> export is exercised on real data.  Two permutation families
are used, five seeds each:

  full       every atom permuted (driven indices are remapped with it)
  nondriven  the driven atoms are pinned and only the spectators move
             (this is the family that slipped through before)

Also here, because they are the same machinery:
  * IDIVF 1 vs 3 must give the same physics (item 5);
  * ``fit(data, settings, specs=...)`` -- the keyword is accepted and ignored.

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python audit/B_05_reorder.py
Writes audit/data/B_05_reorder.json.  Seeds: 0..4 per family (numpy default_rng).
"""
import json, os, shutil, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T, fitting
from parametrizani2.types import DihedralSpec, FitSettings, SamplePoint

warnings.simplefilter("ignore")
OUT = {}
GT = os.path.abspath(os.path.join("benchmarks", "ground_truth"))
TOPO = os.path.join(GT, "topology")
TMP = os.path.abspath(os.path.join("audit", "tmp_B", "reorder"))
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)

MOLS = {
    "butane": {"driven": [(0, 1, 2, 3)], "labels": ["CCCC"]},
    "butanol": {"driven": [(0, 1, 2, 3), (1, 2, 3, 4)], "labels": ["CCCC", "CCCO"]},
}


def permute_mol2(src, dst, perm):
    """Write ``src`` with its ATOM block reordered by ``perm`` (new[i] = old[perm[i]]).

    Atom serials and every BOND record are renumbered consistently.  Nothing
    else in the file is touched.  My own writer -- the package has none.
    """
    old_of_new = list(perm)
    new_of_old = [0] * len(perm)
    for new, old in enumerate(old_of_new):
        new_of_old[old] = new
    lines = open(src).read().splitlines()
    out, section, atom_lines = [], None, []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("@<TRIPOS>"):
            section = line.strip()[len("@<TRIPOS>"):].upper()
            out.append(line)
            i += 1
            if section == "ATOM":
                atom_lines = []
                while i < len(lines) and not lines[i].startswith("@<TRIPOS>"):
                    atom_lines.append(lines[i])
                    i += 1
                keep = [l for l in atom_lines if l.split() and l.split()[0].isdigit()]
                assert len(keep) == len(perm), (len(keep), len(perm))
                for new, old in enumerate(old_of_new):
                    parts = keep[old].split()
                    parts[0] = str(new + 1)
                    out.append("    " + " ".join(parts))
            continue
        if section == "BOND" and line.split() and line.split()[0].isdigit():
            p = line.split()
            a, b = int(p[1]) - 1, int(p[2]) - 1
            p[1], p[2] = str(new_of_old[a] + 1), str(new_of_old[b] + 1)
            out.append("    " + " ".join(p))
            i += 1
            continue
        out.append(line)
        i += 1
    open(dst, "w").write("\n".join(out) + "\n")
    return dst, new_of_old


def load_points(name, inv, perm=None):
    """SamplePoints for a molecule's shipped grid, instance angles measured by me.

    ``perm`` (new_of_old) permutes the stored geometry columns so the geometry
    matches the permuted mol2.  Energies are atom-order invariant by physics,
    so they are reused unchanged -- that is exactly what makes this a clean
    invariance test.
    """
    g = np.load(os.path.join(GT, f"{name}_grid.npz"), allow_pickle=True)
    gm = np.load(os.path.join(GT, f"{name}_geoms.npz"), allow_pickle=True)
    geom = np.asarray(gm["geom_mm"], dtype=float)
    geom_ref = np.asarray(gm["geom_ref"], dtype=float)
    if perm is not None:
        idx = np.empty(len(perm), dtype=int)
        for old, new in enumerate(perm):
            idx[new] = old
        geom = geom[:, idx, :]
        geom_ref = geom_ref[:, idx, :]
    quartets = [tuple(i.indices) for i in inv.instances]
    pts = []
    for n in range(len(g["e_ref"])):
        if not bool(g["ok"][n]):
            continue
        ang = T.measure_dihedrals(geom[n], quartets)
        pts.append(SamplePoint(
            point_id=int(g["point_id"][n]), target=tuple(g["target"][n]),
            e_ref=float(g["e_ref"][n]), e_mm=float(g["e_mm"][n]),
            angles_mm=tuple(g["angles_mm"][n]), angles_ref=tuple(g["angles_ref"][n]),
            geom_mm=geom[n], geom_ref=geom_ref[n],
            angles_instances={i: float(v) for i, v in enumerate(ang)}, ok=True))
    return pts


def fingerprint(res):
    """Everything about a fit that must not depend on the atom numbering."""
    return {
        "term_sets": {k: sorted(int(x) for x in v) for k, v in res.term_sets.items()},
        "cos": {k: {int(n): float(a) for n, a in sorted(ps.cos_coeffs.items())}
                for k, ps in sorted(res.parameter_sets.items())},
        "sin": {k: {int(n): float(b) for n, b in sorted(ps.sin_coeffs.items())}
                for k, ps in sorted(res.parameter_sets.items())},
        "terms": {k: sorted((int(t.periodicity), float(t.pk), float(t.phase), int(t.idivf))
                            for t in ps.terms)
                  for k, ps in sorted(res.parameter_sets.items())},
        "constant": float(res.constant),
        "rmse_train": float(res.rmse_train),
        "rmse_cv": None if res.rmse_cv is None else float(res.rmse_cv),
        "rank": int(res.rank),
        "n_params": int(res.n_params),
        "cond": float(res.condition_number),
        "ridge_used": float(res.ridge_used),
        "cancellation_ratio": float(res.cancellation_ratio),
        "sum_abs_pk": float(res.sum_abs_pk),
        "instances_per_set": {k: int(v) for k, v in sorted(res.instances_per_set.items())},
        "frcmod": fitting.to_frcmod(res),
    }


def compare(a, b):
    keys = sorted(set(a["cos"]) | set(b["cos"]))
    d_cos = d_sin = d_pk = d_phase = 0.0
    for k in keys:
        ca, cb = a["cos"].get(k, {}), b["cos"].get(k, {})
        sa, sb = a["sin"].get(k, {}), b["sin"].get(k, {})
        for n in set(ca) | set(cb):
            d_cos = max(d_cos, abs(ca.get(n, 0.0) - cb.get(n, 0.0)))
        for n in set(sa) | set(sb):
            d_sin = max(d_sin, abs(sa.get(n, 0.0) - sb.get(n, 0.0)))
        ta, tb = a["terms"].get(k, []), b["terms"].get(k, [])
        if len(ta) == len(tb):
            for x, y in zip(ta, tb):
                d_pk = max(d_pk, abs(x[1] / x[3] - y[1] / y[3]))
                d_phase = max(d_phase, abs(((x[2] - y[2] + 180.0) % 360.0) - 180.0))
        else:
            d_pk = float("inf")
    # energy of the exported series, on a common grid, summed per instance
    grid = np.linspace(-180.0, 180.0, 181)
    def series(f, key):
        tot = np.zeros_like(grid)
        for per, pk, ph, div in f["terms"].get(key, []):
            tot += (pk / div) * (1.0 + np.cos(np.radians(per * grid - ph)))
        return tot
    d_energy = 0.0
    for k in keys:
        ea, eb = series(a, k), series(b, k)
        d_energy = max(d_energy, float(np.max(np.abs(
            (ea - ea.mean()) - (eb - eb.mean())))))
    return {
        "term_sets_identical": a["term_sets"] == b["term_sets"],
        "term_sets_a": a["term_sets"], "term_sets_b": b["term_sets"],
        "max_abs_dcos": d_cos, "max_abs_dsin": d_sin,
        "max_abs_dpk_over_idivf": d_pk, "max_abs_dphase_deg": d_phase,
        "max_abs_dE_per_quartet_centered_kcal": d_energy,
        "d_rmse_train": abs(a["rmse_train"] - b["rmse_train"]),
        "d_rmse_cv": (None if a["rmse_cv"] is None or b["rmse_cv"] is None
                      else abs(a["rmse_cv"] - b["rmse_cv"])),
        "d_constant": abs(a["constant"] - b["constant"]),
        "d_ridge_used": abs(a["ridge_used"] - b["ridge_used"]),
        "d_cancellation_ratio": abs(a["cancellation_ratio"] - b["cancellation_ratio"]),
        "rank_same": a["rank"] == b["rank"], "n_params_same": a["n_params"] == b["n_params"],
        "instances_per_set_same": a["instances_per_set"] == b["instances_per_set"],
        "frcmod_identical": a["frcmod"] == b["frcmod"],
        "rmse_train_a": a["rmse_train"], "rmse_train_b": b["rmse_train"],
    }


def run(name, mol2, specs_idx, settings):
    topo = T.read_mol2(mol2)
    specs = T.resolve_dihedral_specs(
        topo, [DihedralSpec(indices=q, name=f"d{i}") for i, q in enumerate(specs_idx)])
    inv = T.build_torsion_inventory(topo, specs)
    perm = None
    return topo, specs, inv


for name, cfg in MOLS.items():
    base_mol2 = os.path.join(TOPO, f"{name}.mol2")
    topo0 = T.read_mol2(base_mol2)
    n = topo0.n_atoms
    specs0 = T.resolve_dihedral_specs(
        topo0, [DihedralSpec(indices=q, name=l)
                for q, l in zip(cfg["driven"], cfg["labels"])])
    inv0 = T.build_torsion_inventory(topo0, specs0)
    pts0 = load_points(name, inv0)
    res = {}
    for mode in ("shared", "nominal"):
        fs = FitSettings(design_mode=mode)
        data0 = fitting.build_fit_data(pts0, specs0, inv0.instances, fs)
        base = fingerprint(fitting.fit(data0, fs))
        rows = {}
        driven_atoms = sorted({a for q in cfg["driven"] for a in q})
        for family in ("full", "nondriven"):
            for seed in range(5):
                rng = np.random.default_rng(seed)
                if family == "full":
                    perm = list(rng.permutation(n))           # new -> old
                else:
                    free = [a for a in range(n) if a not in driven_atoms]
                    shuffled = list(rng.permutation(free))
                    perm = []
                    k = 0
                    for a in range(n):
                        if a in driven_atoms:
                            perm.append(a)
                        else:
                            perm.append(shuffled[k]); k += 1
                tag = f"{family}_seed{seed}"
                pm2 = os.path.join(TMP, f"{name}_{tag}.mol2")
                _, new_of_old = permute_mol2(base_mol2, pm2, perm)
                if perm == list(range(n)):
                    rows[tag] = {"skipped": "identity permutation"}
                    continue
                topo1 = T.read_mol2(pm2)
                # the same molecule?  types must follow the atoms
                assert [topo1.atom_types[new_of_old[i]] for i in range(n)] == \
                       list(topo0.atom_types), tag
                specs1 = T.resolve_dihedral_specs(topo1, [
                    DihedralSpec(indices=tuple(new_of_old[a] for a in q), name=l)
                    for q, l in zip(cfg["driven"], cfg["labels"])])
                inv1 = T.build_torsion_inventory(topo1, specs1)
                pts1 = load_points(name, inv1, perm=new_of_old)
                data1 = fitting.build_fit_data(pts1, specs1, inv1.instances, fs)
                got = fingerprint(fitting.fit(data1, fs))
                cmp = compare(base, got)
                cmp["permutation_new_of_old"] = [int(x) for x in new_of_old]
                cmp["n_instances"] = inv1.n_instances
                cmp["instance_order_changed"] = (
                    [tuple(i.indices) for i in inv1.instances]
                    != [tuple(new_of_old[a] for a in i.indices) for i in inv0.instances])
                rows[tag] = cmp
        res[mode] = {"baseline": {k: v for k, v in base.items() if k != "frcmod"},
                     "permutations": rows}
    OUT[name] = res

# ---------------------------------------------------------------- item 5
fs1 = FitSettings(idivf=1)
fs3 = FitSettings(idivf=3)
mol2 = os.path.join(TOPO, "butanol.mol2")
topo = T.read_mol2(mol2)
specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC"),
                                        DihedralSpec(indices=(1, 2, 3, 4), name="CCCO")])
inv = T.build_torsion_inventory(topo, specs)
pts = load_points("butanol", inv)
f1 = fingerprint(fitting.fit(fitting.build_fit_data(pts, specs, inv.instances, fs1), fs1))
f3 = fingerprint(fitting.fit(fitting.build_fit_data(pts, specs, inv.instances, fs3), fs3))
OUT["idivf_1_vs_3"] = compare(f1, f3)
OUT["idivf_1_vs_3"]["idivf_written_1"] = sorted(
    {t[3] for ts in f1["terms"].values() for t in ts})
OUT["idivf_1_vs_3"]["idivf_written_3"] = sorted(
    {t[3] for ts in f3["terms"].values() for t in ts})

# ------------------------------------------- the dead `specs=` keyword
fs = FitSettings()
data = fitting.build_fit_data(pts, specs, inv.instances, fs)
a = fingerprint(fitting.fit(data, fs))
b = fingerprint(fitting.fit(data, fs, specs=specs))
wrong = [DihedralSpec(indices=(14, 4, 3, 2), atom_types=("ho", "oh", "c3", "c3"),
                      name="nonsense")]
c = fingerprint(fitting.fit(data, fs, specs=wrong))
import copy
data_noDriven = fitting.FitData(
    angles=copy.deepcopy(data.angles), e_ref=data.e_ref.copy(), e_mm=data.e_mm.copy(),
    weights=data.weights.copy(), atom_types=dict(data.atom_types), driven_keys=[])
d = fingerprint(fitting.fit(data_noDriven, fs, specs=specs))
OUT["specs_keyword_is_ignored"] = {
    "no_specs_vs_correct_specs_identical": a == b,
    "no_specs_vs_WRONG_specs_identical": a == c,
    "driven_keys_recorded": list(data.driven_keys),
    "dropping_driven_keys_changes_the_selection": a["term_sets"] != d["term_sets"],
    "term_sets_with_driven_keys": a["term_sets"],
    "term_sets_without_driven_keys": d["term_sets"],
    "rmse_with": a["rmse_train"], "rmse_without": d["rmse_train"],
    "max_dpk_with_vs_without": compare(a, d)["max_abs_dpk_over_idivf"],
    "max_dE_with_vs_without": compare(a, d)["max_abs_dE_per_quartet_centered_kcal"],
}

with open(os.path.join("audit", "data", "B_05_reorder.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print("wrote audit/data/B_05_reorder.json")
