"""M3c: my own OpenMM MD on acetanilide, from topologies I rebuilt with tleap
from the committed mol2 + committed frcmods.  Calibrated against the project's
recorded node forces before any dynamics is believed."""
import json, os, math
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
import openmm, openmm.app as app, openmm.unit as unit
KJ = unit.kilojoule_per_mole; KJNM = unit.kilojoule_per_mole/unit.nanometer
NREP = int(os.environ.get("M3_NREP","12")); PROD = float(os.environ.get("M3_PROD_PS","10"))
SEED0 = 20251124
MOLS = {
 "acetanilide_30deg":  ("benchmarks/ground_truth/unseen/acetanilide_geoms.npz",
                        {"gaff2":"audit/work/acetanilide_gaff2/sys.prmtop",
                         "fitted":"audit/work/acetanilide_fitted/sys.prmtop",
                         "fitted_ridge":"audit/work/acetanilide_ridge/sys.prmtop"},
                        {"gaff2":0.060579637910429654,"fitted":14.42609511927014,
                         "fitted_ridge":15.152304189339533}),
 "acetanilide_24deg_8starts": ("benchmarks/ground_truth/unseen/acetanilide24s8_geoms.npz",
                        {"gaff2":"audit/work/acetanilide24s8_gaff2/sys.prmtop",
                         "fitted":"audit/work/acetanilide24s8_fitted/sys.prmtop",
                         "fitted_ridge":"audit/work/acetanilide24s8_ridge/sys.prmtop"},
                        {"gaff2":0.1280588763997603,"fitted":2.473952111579378,
                         "fitted_ridge":3.415148718028495}),
}
def make(p):
    t = app.AmberPrmtopFile(p)
    return t.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                          rigidWater=False, removeCMMotion=False)
def run(sysm, X0, T, prod_ps, seed, eq_ps=0.5, dt=1.0, samp=20.0, cap=6000.0):
    integ = openmm.LangevinMiddleIntegrator(T*unit.kelvin, 1.0/unit.picosecond, dt*unit.femtosecond)
    integ.setRandomNumberSeed(int(seed)%(2**31-1))
    ctx = openmm.Context(sysm, integ, openmm.Platform.getPlatformByName("CPU"), {"Threads":"1"})
    ctx.setPositions(X0*unit.angstrom); ctx.setVelocitiesToTemperature(T*unit.kelvin, int(seed)%(2**31-1))
    ndof = 3*sysm.getNumParticles(); kB = 0.00831446261815324
    try: integ.step(int(eq_ps*1000/dt))
    except Exception as e:
        del ctx, integ; return dict(ok=False, reason=str(e)[:90])
    n = int(prod_ps*1000/samp); every = int(samp/dt); Ts = np.empty(n+1)
    Ts[0] = 2*ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(KJ)/(ndof*kB)
    for i in range(1, n+1):
        try: integ.step(every)
        except Exception as e:
            del ctx, integ; return dict(ok=False, reason=str(e)[:90])
        Ts[i] = 2*ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(KJ)/(ndof*kB)
        if not np.isfinite(Ts[i]) or Ts[i] > cap:
            del ctx, integ
            return dict(ok=False, reason=f"T={Ts[i]:.3g} K > {cap:g} K cap",
                        mean_temperature_K=float(np.nanmean(Ts[:i+1])),
                        max_temperature_K=float(np.nanmax(Ts[:i+1])))
    del ctx, integ
    return dict(ok=True, n_frames=n+1, mean_temperature_K=float(Ts.mean()),
                max_temperature_K=float(Ts.max()), ndof=ndof)

out = {"settings": dict(timestep_fs=1.0, friction_per_ps=1.0, equilibration_ps=0.5,
        production_ps=PROD, sample_interval_fs=20.0, n_replicas=NREP, seed_base=SEED0,
        integrator="openmm.LangevinMiddleIntegrator (BAOAB)", platform="CPU/1 thread",
        topologies="rebuilt by audit/M3b_build_acetanilide.sh from the committed mol2+frcmods")}
for tag, (geomp, legs, refF) in MOLS.items():
    g = np.load(geomp, allow_pickle=True); X0 = np.asarray(g["geom_mm"], float)[0]
    print(f"### {tag}  ({X0.shape[0]} atoms, 3N = {3*X0.shape[0]})")
    out[tag] = {"calibration": {}, "sustained": {}, "ladder": {}}
    print(f"   calibration: max|F| at the stored node-0 relaxed geometry (kcal/mol/A)")
    sysms = {}
    for leg, p in legs.items():
        s = make(p); sysms[leg] = s
        ii = openmm.VerletIntegrator(1.0*unit.femtosecond)
        c = openmm.Context(s, ii, openmm.Platform.getPlatformByName("Reference"))
        c.setPositions(X0*unit.angstrom)
        F = c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(KJNM)/4.184/10.0
        mx = float(np.abs(F).max())
        print(f"      {leg:<14} mine {mx:>10.4f}   project {refF[leg]:>10.4f}   "
              f"{'MATCH' if abs(mx-refF[leg])<1e-3*max(1,refF[leg]) else 'DIFFERS'}")
        out[tag]["calibration"][leg] = dict(mine=mx, project=refF[leg])
        del c, ii
    for T in (300.0, 1.0):
        print(f"   sustained {PROD:g} ps at {T:g} K, {NREP} replicas")
        tab = {}
        for leg, s in sysms.items():
            means, maxs, fails = [], [], []
            for r in range(NREP):
                res = run(s, X0, T, PROD, SEED0+1000*r)
                (means.append(res["mean_temperature_K"]) or maxs.append(res["max_temperature_K"])) if res["ok"] else fails.append(res["reason"])
                if res["ok"]: maxs.append(res["max_temperature_K"]) if len(maxs)<len(means) else None
            if means:
                mm=float(np.mean(means)); sd=float(np.std(means,ddof=1)) if len(means)>1 else 0.0
                oob=sum(1 for x in means if abs(x-T)/T>0.15)
                print(f"      {leg:<14} mean {mm:>8.2f} +- {sd:>6.2f} K   min {min(means):>7.1f} max {max(means):>7.1f}"
                      f"   ratio {mm/T:.4f}   out-of-band {oob}/{len(means)}   n_failed {len(fails)}")
                tab[leg]=dict(n_ok=len(means), mean_of_means_K=mm, sd_of_means_K=sd,
                              min_mean_K=min(means), max_mean_K=max(means),
                              mean_over_target=mm/T, out_of_band=oob, n_failed=len(fails),
                              per_replica_means_K=means)
            else:
                print(f"      {leg:<14} ALL {NREP} FAILED: {fails[0]}")
                tab[leg]=dict(n_ok=0, n_failed=len(fails), example_reason=fails[0])
        out[tag]["sustained"][f"{T:g}K"]=tab
    # paired ridge - gaff2 and fitted - gaff2
    for T in ("300K","1K"):
        t = out[tag]["sustained"][T]
        if "gaff2" in t and t["gaff2"].get("n_ok"):
            a=np.array(t["gaff2"]["per_replica_means_K"])
            for leg in ("fitted","fitted_ridge"):
                if t.get(leg,{}).get("n_ok")==len(a):
                    b=np.array(t[leg]["per_replica_means_K"]); d=b-a
                    tt=d.mean()/(d.std(ddof=1)/math.sqrt(len(d)))
                    print(f"   paired {leg} - gaff2 at {T}: {d.mean():+.2f} +- {d.std(ddof=1):.2f} K  t = {tt:+.3f} (n={len(d)})")
                    out[tag].setdefault("paired",{})[f"{leg}_minus_gaff2_{T}"]=dict(
                        mean_delta_K=float(d.mean()), sd_K=float(d.std(ddof=1)), t=float(tt), n=len(d))
    print()
json.dump(out, open("audit/data/M3c_md_acetanilide.json","w"), indent=1)
