"""M3d: is the cold-target excess a start-up transient or sustained heating?
Longer run at a 1 K target, temperature reported in 5 ps windows, with and
without a prior minimisation of the start geometry."""
import json, os, math
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
import openmm, openmm.app as app, openmm.unit as unit
KJ = unit.kilojoule_per_mole
LEGS = {
 "butanol/gaff2":        ("benchmarks/ground_truth/topology/butanol.prmtop",
                          "benchmarks/ground_truth/butanol_geoms.npz"),
 "butanol/ridge":        ("benchmarks/md_populations/work/butanol/amber_fitted_ridge/butanol_fitted_ridge.prmtop",
                          "benchmarks/ground_truth/butanol_geoms.npz"),
 "butanol/nominal":      ("benchmarks/md_populations/work/butanol/amber_fitted_nominal/butanol_fitted_nominal.prmtop",
                          "benchmarks/ground_truth/butanol_geoms.npz"),
 "acet24s8/gaff2":       ("audit/work/acetanilide24s8_gaff2/sys.prmtop",
                          "benchmarks/ground_truth/unseen/acetanilide24s8_geoms.npz"),
 "acet24s8/ridge":       ("audit/work/acetanilide24s8_ridge/sys.prmtop",
                          "benchmarks/ground_truth/unseen/acetanilide24s8_geoms.npz"),
 "acet30/ridge":         ("audit/work/acetanilide_ridge/sys.prmtop",
                          "benchmarks/ground_truth/unseen/acetanilide_geoms.npz"),
}
T = 1.0; TOT = 30.0; SAMP = 50.0; SEED = 20251124
out = {"target_K": T, "total_ps": TOT, "sample_fs": SAMP, "legs": {}}
print(f"1 K target, {TOT:g} ps, dt 1 fs, gamma 1/ps, BAOAB; mean kinetic T per 5 ps window")
print(f"{'leg':<20}{'minimised':>10}" + "".join(f"{f'{i*5}-{(i+1)*5}ps':>12}" for i in range(int(TOT//5))))
for name, (prm, geomp) in LEGS.items():
    g = np.load(geomp, allow_pickle=True); X0 = np.asarray(g["geom_mm"], float)[0]
    top = app.AmberPrmtopFile(prm)
    for minimise in (False, True):
        s = top.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                             rigidWater=False, removeCMMotion=False)
        integ = openmm.LangevinMiddleIntegrator(T*unit.kelvin, 1.0/unit.picosecond, 1.0*unit.femtosecond)
        integ.setRandomNumberSeed(SEED)
        ctx = openmm.Context(s, integ, openmm.Platform.getPlatformByName("CPU"), {"Threads":"1"})
        ctx.setPositions(X0*unit.angstrom)
        if minimise:
            openmm.LocalEnergyMinimizer.minimize(ctx, 1e-4, 5000)
        ctx.setVelocitiesToTemperature(T*unit.kelvin, SEED)
        ndof = 3*s.getNumParticles(); kB = 0.00831446261815324
        n = int(TOT*1000/SAMP); every = int(SAMP)
        Ts = np.empty(n)
        bad = None
        for i in range(n):
            try: integ.step(every)
            except Exception as e: bad = str(e)[:60]; Ts[i:] = np.nan; break
            Ts[i] = 2*ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(KJ)/(ndof*kB)
        per = int(5*1000/SAMP)
        win = [float(np.nanmean(Ts[k*per:(k+1)*per])) for k in range(int(TOT//5))]
        print(f"{name:<20}{str(minimise):>10}" + "".join(f"{w:>12.3f}" for w in win)
              + ("  "+bad if bad else ""))
        out["legs"][f"{name}|min={minimise}"] = dict(windows_K=win, blew_up=bad)
        del ctx, integ
json.dump(out, open("audit/data/M3d_coldcontrol.json","w"), indent=1)
