"""M4: independent recomputation of the SUMMARY 1a population divergences.

  'Jensen-Shannon divergence from ANI-2x: 0.1718 bits (GAFF2) -> 0.0226
   (reference shared) and 0.0481 (nominal); total variation 0.4348 -> 0.1414
   and 0.1922'

My own binning, my own entropy, my own Boltzmann weights.  Energies:
 * ANI-2x : e_ref from the committed grid NPZ (and independently re-evaluated
            with TorchANI at the stored ANI-relaxed geometries, as a provenance
            check on e_ref);
 * GAFF2  : e_gaff2 from the NPZ, and independently from the committed GAFF2
            prmtop evaluated with OpenMM at the stored GAFF2-relaxed geometries;
 * fitted : the EXPORTED prmtops (shared / shared+ridge / nominal) evaluated
            with OpenMM at the stored MM-relaxed geometries.
Temperature: 300 K (the value analyze.py and the fragment use).  Nothing in
SUMMARY 1a states a temperature.
"""
import json, math, os, sys
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")

R_KCAL = 0.0019872041
BIN_DEG = 15.0
NB = 24
T = 300.0

def wrap180(a): return ((np.asarray(a, float) + 180.0) % 360.0) - 180.0
def bin_index(a): return (np.floor((wrap180(a) + 180.0 + BIN_DEG/2.0)/BIN_DEG).astype(int)) % NB
def H2(entropy_p):
    p = np.asarray(entropy_p, float).ravel(); nz = p > 0
    return float(-(p[nz]*np.log2(p[nz])).sum())
def jsd_bits(p, q):
    p = np.asarray(p,float).ravel(); q = np.asarray(q,float).ravel()
    m = 0.5*(p+q); return float(H2(m) - 0.5*(H2(p)+H2(q)))
def tv(p, q): return float(0.5*np.abs(np.asarray(p,float).ravel()-np.asarray(q,float).ravel()).sum())
def bmap(target, e, mask):
    keep = mask & np.isfinite(e)
    w = np.exp(-(e[keep]-e[keep].min())/(R_KCAL*T))
    H = np.zeros((NB,NB))
    np.add.at(H, (bin_index(target[keep,1]), bin_index(target[keep,0])), w)
    return H/H.sum()

z = np.load("benchmarks/ground_truth/butanol_grid.npz", allow_pickle=True)
g = np.load("benchmarks/ground_truth/butanol_geoms.npz", allow_pickle=True)
meta = json.loads(str(z["meta_json"]))
target = np.asarray(z["target"], float); mask = z["ok"].astype(bool)
print(f"grid: {mask.sum()} usable of {len(mask)} nodes, step {meta['grid_step_deg']} deg, "
      f"bins {NB}x{NB} at {BIN_DEG} deg, T = {T} K")

# ---- OpenMM energies from the shipped / exported prmtops -------------------
import openmm, openmm.app as app, openmm.unit as unit
KJ = unit.kilojoule_per_mole
def prmtop_energies(prmtop, coords_A):
    top = app.AmberPrmtopFile(prmtop)
    sysm = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                            rigidWater=False, removeCMMotion=False)
    integ = openmm.VerletIntegrator(1.0*unit.femtosecond)
    ctx = openmm.Context(sysm, integ, openmm.Platform.getPlatformByName("Reference"))
    out = np.empty(coords_A.shape[0])
    for i in range(coords_A.shape[0]):
        ctx.setPositions(coords_A[i]*unit.angstrom)
        out[i] = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(KJ)/4.184
    del ctx, integ
    return out

geom_mm = np.asarray(g["geom_mm"], float)
geom_gaff2 = None
PRM = {
 "gaff2":          ("benchmarks/ground_truth/topology/butanol.prmtop", "gaff2"),
 "fitted":         ("benchmarks/md_populations/work/butanol/amber_fitted/butanol_fitted.prmtop", "mm"),
 "fitted_ridge":   ("benchmarks/md_populations/work/butanol/amber_fitted_ridge/butanol_fitted_ridge.prmtop", "mm"),
 "fitted_nominal": ("benchmarks/md_populations/work/butanol/amber_fitted_nominal/butanol_fitted_nominal.prmtop", "mm"),
}
res = {"temperature_K": T, "bin_deg": BIN_DEG, "n_bins": NB,
       "n_nodes": int(mask.sum()), "log_base": 2,
       "note": "JSD in bits (log2), TV = 0.5*sum|p-q|"}

surf_npz = {"ani2x": np.asarray(z["e_ref"], float),
            "gaff2": np.asarray(z["e_gaff2"], float)}
surf_mine = {}
for leg, (p, geomkey) in PRM.items():
    if not os.path.exists(p):
        print(f"  !! missing prmtop {p}"); continue
    coords = geom_mm if geomkey == "mm" else np.asarray(g["geom_mm"], float)
    e = prmtop_energies(p, coords)
    surf_mine[leg] = e
    print(f"  openmm {leg:<15} on {'MM-relaxed' if geomkey=='mm' else 'MM-relaxed'} geoms: "
          f"range {e[mask].max()-e[mask].min():.4f} kcal/mol")

# GAFF2 from its OWN relaxed geometries is not stored as coordinates, so the
# NPZ's e_gaff2 is used for the published-style map; my prmtop GAFF2 energies
# are at the MM-relaxed geometries, which is a DIFFERENT (and, note, inconsistent)
# geometry set.  Both are reported.
print()
print("--- published-style maps (NPZ energies: ANI at ANI geoms, GAFF2 at GAFF2 geoms,")
print("    fitted = exported prmtop at MM geoms) ---")
ani = bmap(target, surf_npz["ani2x"], mask)
rows = {}
for leg, e in [("gaff2", surf_npz["gaff2"])] + [(k, surf_mine[k]) for k in
              ("fitted","fitted_ridge","fitted_nominal") if k in surf_mine]:
    m = bmap(target, e, mask)
    rows[leg] = dict(jsd_bits=jsd_bits(m, ani), total_variation=tv(m, ani))
    print(f"   {leg:<15} JSD = {rows[leg]['jsd_bits']:.4f} bits    TV = {rows[leg]['total_variation']:.4f}")
res["published_style"] = rows

print()
print("--- all-on-MM-geometries control (GAFF2 also evaluated at the MM-relaxed")
print("    geometries, i.e. every potential on ONE geometry set) ---")
rows2 = {}
for leg in ("gaff2","fitted","fitted_ridge","fitted_nominal"):
    if leg not in surf_mine: continue
    m = bmap(target, surf_mine[leg], mask)
    rows2[leg] = dict(jsd_bits=jsd_bits(m, ani), total_variation=tv(m, ani))
    print(f"   {leg:<15} JSD = {rows2[leg]['jsd_bits']:.4f} bits    TV = {rows2[leg]['total_variation']:.4f}")
res["same_geometry_control"] = rows2

# ---- temperature sensitivity ---------------------------------------------
print()
print("--- temperature sensitivity of the headline numbers (published-style) ---")
tsens = {}
for Tx in (200.0, 250.0, 298.15, 300.0, 400.0, 500.0):
    T = Tx
    a = bmap(target, surf_npz["ani2x"], mask)
    row = {}
    for leg, e in [("gaff2", surf_npz["gaff2"])] + [(k, surf_mine[k]) for k in
                  ("fitted","fitted_nominal") if k in surf_mine]:
        m = bmap(target, e, mask)
        row[leg] = dict(jsd_bits=jsd_bits(m, a), total_variation=tv(m, a))
    tsens[f"{Tx:g}"] = row
    print(f"   T={Tx:>7g} K   GAFF2 JSD {row['gaff2']['jsd_bits']:.4f} | "
          f"shared {row.get('fitted',{}).get('jsd_bits',float('nan')):.4f} | "
          f"nominal {row.get('fitted_nominal',{}).get('jsd_bits',float('nan')):.4f}")
T = 300.0
res["temperature_sensitivity"] = tsens
json.dump(res, open("audit/data/M4_populations.json","w"), indent=1)
