"""M3: my own OpenMM Langevin MD on the committed butanol topologies.

Independent instrument: the project used ase.md.langevin.Langevin; I use
OpenMM's LangevinMiddleIntegrator (BAOAB) with the same nominal settings
(dt = 1 fs, friction 1 ps^-1, no constraints, removeCMMotion=False, vacuum,
float64 via the Reference/CPU platform), 0.5 ps equilibration discarded,
10 ps production, kinetic temperature sampled every 20 fs (501 frames).

Step 0 calibrates the harness against the project's recorded node forces.
"""
import json, os, math, sys
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
import openmm, openmm.app as app, openmm.unit as unit

KJ = unit.kilojoule_per_mole
KJNM = unit.kilojoule_per_mole/unit.nanometer
NREP = int(os.environ.get("M3_NREP", "12"))
PROD_PS = float(os.environ.get("M3_PROD_PS", "10.0"))
SEED0 = 20251124

LEGS = {
 "gaff2":        "benchmarks/ground_truth/topology/butanol.prmtop",
 "fitted":       "benchmarks/md_populations/work/butanol/amber_fitted/butanol_fitted.prmtop",
 "fitted_ridge": "benchmarks/md_populations/work/butanol/amber_fitted_ridge/butanol_fitted_ridge.prmtop",
 "fitted_nominal":"benchmarks/md_populations/work/butanol/amber_fitted_nominal/butanol_fitted_nominal.prmtop",
}
g = np.load("benchmarks/ground_truth/butanol_geoms.npz", allow_pickle=True)
X0 = np.asarray(g["geom_mm"], float)[0]          # node row 0, the project's start

def make(prmtop):
    top = app.AmberPrmtopFile(prmtop)
    s = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                         rigidWater=False, removeCMMotion=False)
    return top, s

out = {"settings": dict(timestep_fs=1.0, friction_per_ps=1.0, equilibration_ps=0.5,
                        production_ps=PROD_PS, sample_interval_fs=20.0,
                        n_replicas=NREP, seed_base=SEED0, platform="CPU",
                        removeCMMotion=False, constraints=None, vacuum=True,
                        integrator="openmm.LangevinMiddleIntegrator (BAOAB)"),
       "start": dict(node_row=0, source="benchmarks/ground_truth/butanol_geoms.npz:geom_mm[0]"),
       "calibration_node_forces": {}, "ladder": {}, "sustained": {}}

# ---------- 0. calibration: node forces at the start geometry ----------
print("0. node forces at the stored relaxed geometry of grid node 0 (kcal/mol/A)")
print(f"   {'leg':<16}{'mine max|F|':>13}{'mine rms|F|':>13}{'reported max':>14}")
REPORTED = {"gaff2":0.2497425586084392, "fitted":96.85908355413184,
            "fitted_ridge":12.060172406531894, "fitted_nominal":None}
for leg, p in LEGS.items():
    top, s = make(p)
    integ = openmm.VerletIntegrator(1.0*unit.femtosecond)
    ctx = openmm.Context(s, integ, openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(X0*unit.angstrom)
    st = ctx.getState(getForces=True, getEnergy=True)
    F = st.getForces(asNumpy=True).value_in_unit(KJNM)/4.184/10.0   # kcal/mol/A
    mx = float(np.abs(F).max()); rms = float(np.sqrt((F**2).sum(1).mean()))
    e = st.getPotentialEnergy().value_in_unit(KJ)/4.184
    print(f"   {leg:<16}{mx:>13.4f}{rms:>13.4f}{str(REPORTED[leg]):>14}")
    out["calibration_node_forces"][leg] = dict(max_abs_force_kcal_per_A=mx,
        rms_force_kcal_per_A=rms, energy_kcal=e, reported_max=REPORTED[leg])
    del ctx, integ
print()

def run(prmtop, T, prod_ps, seed, eq_ps=0.5, dt_fs=1.0, sample_fs=20.0, cap=6000.0):
    top, s = make(prmtop)
    integ = openmm.LangevinMiddleIntegrator(T*unit.kelvin, 1.0/unit.picosecond,
                                            dt_fs*unit.femtosecond)
    integ.setRandomNumberSeed(int(seed) % (2**31-1))
    ctx = openmm.Context(s, integ, openmm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1"})
    ctx.setPositions(X0*unit.angstrom)
    ctx.setVelocitiesToTemperature(T*unit.kelvin, int(seed) % (2**31-1))
    ndof = 3*s.getNumParticles()      # no constraints, no COM removal
    try:
        integ.step(int(eq_ps*1000/dt_fs))
    except Exception as ex:
        del ctx, integ; return dict(ok=False, reason=f"equilibration blew up: {ex}")
    nsamp = int(prod_ps*1000/sample_fs)
    every = int(sample_fs/dt_fs)
    Ts = np.empty(nsamp+1)
    st = ctx.getState(getEnergy=True)
    Ts[0] = 2*st.getKineticEnergy().value_in_unit(KJ)/(ndof*0.00831446261815324)
    for i in range(1, nsamp+1):
        try: integ.step(every)
        except Exception as ex:
            del ctx, integ; return dict(ok=False, reason=f"blew up at {i*sample_fs} fs: {ex}", n_frames=i)
        st = ctx.getState(getEnergy=True)
        ke = st.getKineticEnergy().value_in_unit(KJ)
        Ts[i] = 2*ke/(ndof*0.00831446261815324)
        if not np.isfinite(Ts[i]) or Ts[i] > cap:
            del ctx, integ
            return dict(ok=False, reason=f"kinetic T {Ts[i]:.3g} K exceeds the {cap:g} K cap",
                        n_frames=i+1, max_temperature_K=float(np.nanmax(Ts[:i+1])),
                        mean_temperature_K=float(np.nanmean(Ts[:i+1])))
    del ctx, integ
    return dict(ok=True, n_frames=nsamp+1, mean_temperature_K=float(Ts.mean()),
                max_temperature_K=float(Ts.max()), sd_within_K=float(Ts.std()),
                ndof=ndof)

# ---------- 1. the ladder ----------
print("1. Langevin ladder, 0.5 ps production at each target, 6000 K cap")
print(f"   {'leg':<16}{'1 K':>22}{'100 K':>22}{'300 K':>22}")
for leg, p in LEGS.items():
    row = {}
    cells = []
    for T in (1.0, 100.0, 300.0):
        r = run(p, T, 0.5, SEED0)
        row[str(T)] = r
        cells.append(f"{r.get('mean_temperature_K', float('nan')):.3g}/{r.get('max_temperature_K', float('nan')):.3g}"
                     + ("" if r["ok"] else " FAIL"))
    print(f"   {leg:<16}" + "".join(f"{c:>22}" for c in cells))
    out["ladder"][leg] = row
print("   (cells are mean/max kinetic temperature in K)")
print()

# ---------- 2. sustained replicas at 300 K and at 1 K ----------
for T in (300.0, 1.0):
    print(f"2. sustained {PROD_PS:g} ps at {T:g} K, {NREP} replicas (stream seed+1000*r)")
    print(f"   {'leg':<16}{'mean of means':>15}{'sd of means':>13}{'min':>9}{'max':>9}"
          f"{'worst max T':>13}{'n_ok':>6}")
    tab = {}
    for leg, p in LEGS.items():
        means, maxs, nok, fails = [], [], 0, []
        for r in range(NREP):
            res = run(p, T, PROD_PS, SEED0 + 1000*r)
            if res["ok"]:
                nok += 1; means.append(res["mean_temperature_K"]); maxs.append(res["max_temperature_K"])
            else:
                fails.append(res.get("reason",""))
        if means:
            mm = float(np.mean(means)); sd = float(np.std(means, ddof=1)) if len(means)>1 else 0.0
            band = 0.15
            oob = sum(1 for x in means if abs(x-T)/T > band)
            print(f"   {leg:<16}{mm:>15.2f}{sd:>13.2f}{min(means):>9.1f}{max(means):>9.1f}"
                  f"{max(maxs):>13.1f}{nok:>6}   out-of-band {oob}/{nok}")
            tab[leg] = dict(n_ok=nok, mean_of_means_K=mm, sd_of_means_K=sd,
                            min_mean_K=min(means), max_mean_K=max(means),
                            worst_max_K=max(maxs), out_of_band=oob,
                            mean_over_target=mm/T, per_replica_means_K=means)
        else:
            print(f"   {leg:<16}{'ALL FAILED':>15}  e.g. {fails[0][:70]}")
            tab[leg] = dict(n_ok=0, all_failed=True, example_reason=fails[0])
    out["sustained"][f"{T:g}K"] = tab
    print()
json.dump(out, open("audit/data/M3_md_butanol.json","w"), indent=1)
