"""Auditor B, item 9: use symmetry to make an independent prediction the fit
must satisfy, then ask whether the code ENFORCES it or merely inherits it.

All three ground-truth molecules are achiral, so the exact surface obeys
E(-phi) = E(phi) (in d dimensions: E(-phi_1..-phi_d) = E(phi)).  The default
basis is phase_mode="asymmetric", i.e. every parameter set carries free sine
columns, so nothing in the fit imposes the symmetry.  Measured here:

  1. the mirror asymmetry of the DATA I feed in (reference and E_MM);
  2. the mirror asymmetry of the FITTED correction and of the EXPORTED series;
  3. how far each exported PHASE is from the symmetry-allowed {0, 180};
  4. a controlled demonstration that the fit absorbs a deliberately injected
     antisymmetric component silently, and that phase_mode="symmetric" is the
     only thing that refuses it.

  cd /Users/pabloarantes/Downloads/ParametrizANI2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python audit/B_08_symmetry.py
Writes audit/data/B_08_symmetry.json.  Synthetic part: rng seed 0.
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

from parametrizani2 import topology as T, fitting
from parametrizani2.types import DihedralSpec, FitSettings, SamplePoint, wrap_deg

warnings.simplefilter("ignore")
OUT = {}
GT = os.path.abspath(os.path.join("benchmarks", "ground_truth"))
TOPO = os.path.join(GT, "topology")


def mirror_pairs(angles, tol=1e-6):
    """(i, j) with angles[j] == -angles[i] on the torus, j possibly == i."""
    A = wrap_deg(np.asarray(angles, dtype=float))
    out = []
    for i in range(A.shape[0]):
        d = np.abs(wrap_deg(A + A[i]))          # |phi_j - (-phi_i)|
        k = int(np.argmin(np.max(d, axis=1)))
        if np.max(np.abs(wrap_deg(A[k] + A[i]))) <= tol:
            out.append((i, k))
    return out


def asym_rms(values, pairs):
    v = np.asarray(values, dtype=float)
    d = np.array([v[i] - v[j] for i, j in pairs])
    return float(np.sqrt(np.mean(d * d))), float(np.max(np.abs(d)))


rows = {}
for name, driven in (("butane", [(0, 1, 2, 3)]),
                     ("butanol", [(0, 1, 2, 3), (1, 2, 3, 4)])):
    mol2 = os.path.join(TOPO, f"{name}.mol2")
    topo = T.read_mol2(mol2)
    specs = T.resolve_dihedral_specs(
        topo, [DihedralSpec(indices=q, name=f"d{i}") for i, q in enumerate(driven)])
    inv = T.build_torsion_inventory(topo, specs)
    g = np.load(os.path.join(GT, f"{name}_grid.npz"), allow_pickle=True)
    gm = np.load(os.path.join(GT, f"{name}_geoms.npz"), allow_pickle=True)
    geom = np.asarray(gm["geom_mm"], dtype=float)
    ok = np.asarray(g["ok"], dtype=bool)
    quartets = [tuple(i.indices) for i in inv.instances]
    pts, keep = [], []
    for n in range(len(ok)):
        if not ok[n]:
            continue
        keep.append(n)
        ang = T.measure_dihedrals(geom[n], quartets)
        pts.append(SamplePoint(
            point_id=int(g["point_id"][n]), target=tuple(g["target"][n]),
            e_ref=float(g["e_ref"][n]), e_mm=float(g["e_mm"][n]),
            angles_mm=tuple(g["angles_mm"][n]), geom_mm=geom[n],
            angles_instances={i: float(v) for i, v in enumerate(ang)}, ok=True))
    keep = np.asarray(keep)
    targets = np.asarray(g["target"], dtype=float)[keep]
    pairs = mirror_pairs(targets)
    e_ref = np.asarray(g["e_ref"], dtype=float)[keep]
    e_mm = np.asarray(g["e_mm"], dtype=float)[keep]
    row = {
        "n_nodes": int(len(keep)), "n_mirror_pairs": len(pairs),
        "data_E_ref_asym_rms_kcal": asym_rms(e_ref, pairs)[0],
        "data_E_ref_asym_max_kcal": asym_rms(e_ref, pairs)[1],
        "data_E_mm_asym_rms_kcal": asym_rms(e_mm, pairs)[0],
        "data_delta_asym_rms_kcal": asym_rms(e_ref - e_mm, pairs)[0],
        "data_delta_asym_max_kcal": asym_rms(e_ref - e_mm, pairs)[1],
    }
    for mode in ("shared", "nominal"):
        fs = FitSettings(design_mode=mode)
        data = fitting.build_fit_data(pts, specs, inv.instances, fs)
        res = fitting.fit(data, fs)
        # the fitted correction at the nodes, and at the mirrored nodes
        corr = fitting.amber_correction(res.parameter_sets, data.angles)
        mirrored = {k: -v for k, v in data.angles.items()}
        corr_m = fitting.amber_correction(res.parameter_sets, mirrored)
        dd = np.asarray(corr) - np.asarray(corr_m)
        a = float(np.sqrt(np.mean(dd * dd)))
        b = float(np.max(np.abs(dd)))
        phases = [(k, t.periodicity, t.phase,
                   min(abs(((t.phase - p + 180) % 360) - 180) for p in (0.0, 180.0)))
                  for k, ps in sorted(res.parameter_sets.items()) for t in ps.terms]
        sin_norm = {k: float(np.sqrt(sum(v * v for v in ps.sin_coeffs.values())))
                    for k, ps in sorted(res.parameter_sets.items())}
        cos_norm = {k: float(np.sqrt(sum(v * v for v in ps.cos_coeffs.values())))
                    for k, ps in sorted(res.parameter_sets.items())}
        row[mode] = {
            "rmse_train": float(res.rmse_train),
            "fit_mirror_asym_rms_kcal": a, "fit_mirror_asym_max_kcal": b,
            "correction_range_kcal": float(res.correction_range),
            "worst_phase_distance_from_0_or_180_deg": max(p[3] for p in phases) if phases else None,
            "phases": [[p[0], int(p[1]), float(p[2]), float(p[3])] for p in phases],
            "sin_coefficient_norm_per_set": sin_norm,
            "cos_coefficient_norm_per_set": cos_norm,
            "total_sin_norm": float(np.sqrt(sum(v * v for v in sin_norm.values()))),
            "total_cos_norm": float(np.sqrt(sum(v * v for v in cos_norm.values()))),
            "symmetry_warning_in_result": [w for w in res.warnings
                                           if "symmet" in w.lower() or "mirror" in w.lower()],
        }
    rows[name] = row
OUT["ground_truth"] = rows

# ---- controlled demonstration: does anything refuse an antisymmetric signal?
rng = np.random.default_rng(0)
phi = np.arange(-180.0, 180.0, 10.0)
base = 1.0 * (1.0 + np.cos(np.radians(3 * phi)))
demo = {}
for label, y in (("exactly_symmetric", base),
                 ("plus_0.05_sin_phi", base + 0.05 * np.sin(np.radians(phi))),
                 ("plus_0.50_sin_phi", base + 0.50 * np.sin(np.radians(phi)))):
    for pm in ("asymmetric", "symmetric"):
        fs = FitSettings(phase_mode=pm, design_mode="nominal", random_state=0)
        res = fitting.fit_surface(phi, y, keys=["c3-c3-c3-c3"],
                                  atom_types={"c3-c3-c3-c3": ("c3",) * 4}, settings=fs)
        ps = res.parameter_sets["c3-c3-c3-c3"]
        fine = np.linspace(-180, 180, 721)
        e = ps.energy(fine)
        e_m = ps.energy(-fine)
        demo[f"{label}|{pm}"] = {
            "rmse_train": float(res.rmse_train),
            "sin_coeffs": {int(k): float(v) for k, v in sorted(ps.sin_coeffs.items())},
            "phases": [[int(t.periodicity), float(t.phase)] for t in ps.terms],
            "exported_mirror_asym_max_kcal": float(np.max(np.abs(e - e_m))),
            "any_warning_about_symmetry": [w for w in res.warnings
                                           if "symmet" in w.lower()],
            "n_warnings": len(res.warnings),
        }
OUT["synthetic_demo"] = demo

with open(os.path.join("audit", "data", "B_08_symmetry.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float)[:4000])
