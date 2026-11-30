"""M3e: the project equilibrates for 0.5 ps before a 10 ps production run.
M3d showed the exported force fields release a large start-geometry transient
that takes 5-10 ps to dissipate.  Does the published 300 K 'runs too hot'
result survive a proper equilibration?"""
import json, os, math
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
import openmm, openmm.app as app, openmm.unit as unit
KJ = unit.kilojoule_per_mole
SEED0 = 20251124; NREP = 12
SETS = {
 "acetanilide_30deg": ("benchmarks/ground_truth/unseen/acetanilide_geoms.npz",
   {"gaff2":"audit/work/acetanilide_gaff2/sys.prmtop",
    "fitted":"audit/work/acetanilide_fitted/sys.prmtop",
    "fitted_ridge":"audit/work/acetanilide_ridge/sys.prmtop"}),
 "acetanilide_24deg_8starts": ("benchmarks/ground_truth/unseen/acetanilide24s8_geoms.npz",
   {"gaff2":"audit/work/acetanilide24s8_gaff2/sys.prmtop",
    "fitted":"audit/work/acetanilide24s8_fitted/sys.prmtop",
    "fitted_ridge":"audit/work/acetanilide24s8_ridge/sys.prmtop"}),
 "butanol": ("benchmarks/ground_truth/butanol_geoms.npz",
   {"gaff2":"benchmarks/ground_truth/topology/butanol.prmtop",
    "fitted_ridge":"benchmarks/md_populations/work/butanol/amber_fitted_ridge/butanol_fitted_ridge.prmtop",
    "fitted_nominal":"benchmarks/md_populations/work/butanol/amber_fitted_nominal/butanol_fitted_nominal.prmtop"}),
}
def run(sysm, X0, T, eq_ps, prod_ps, seed, dt=1.0, samp=20.0, cap=6000.0):
    integ = openmm.LangevinMiddleIntegrator(T*unit.kelvin, 1.0/unit.picosecond, dt*unit.femtosecond)
    integ.setRandomNumberSeed(int(seed)%(2**31-1))
    ctx = openmm.Context(sysm, integ, openmm.Platform.getPlatformByName("CPU"), {"Threads":"1"})
    ctx.setPositions(X0*unit.angstrom); ctx.setVelocitiesToTemperature(T*unit.kelvin, int(seed)%(2**31-1))
    ndof=3*sysm.getNumParticles(); kB=0.00831446261815324
    try: integ.step(int(eq_ps*1000/dt))
    except Exception: del ctx, integ; return None
    n=int(prod_ps*1000/samp); every=int(samp/dt); Ts=np.empty(n)
    for i in range(n):
        try: integ.step(every)
        except Exception: del ctx, integ; return None
        Ts[i]=2*ctx.getState(getEnergy=True).getKineticEnergy().value_in_unit(KJ)/(ndof*kB)
        if not np.isfinite(Ts[i]) or Ts[i]>cap: del ctx, integ; return None
    del ctx, integ; return float(Ts.mean())
out={"n_replicas":NREP,"target_K":300.0,"production_ps":10.0,
     "note":"paired on the replica seed; project protocol is equilibration_ps = 0.5"}
print("300 K, 10 ps production, 12 replicas; effect of the equilibration length")
for tag,(geomp,legs) in SETS.items():
    g=np.load(geomp,allow_pickle=True); X0=np.asarray(g["geom_mm"],float)[0]
    sysms={k: app.AmberPrmtopFile(p).createSystem(nonbondedMethod=app.NoCutoff,
            constraints=None, rigidWater=False, removeCMMotion=False) for k,p in legs.items()}
    print(f"\n### {tag}")
    print(f"   {'eq (ps)':>8}" + "".join(f"{k:>22}" for k in legs) + f"{'paired vs gaff2':>34}")
    out[tag]={}
    for eq in (0.5, 2.0, 5.0, 10.0):
        vals={}
        for k,s in sysms.items():
            m=[run(s,X0,300.0,eq,10.0,SEED0+1000*r) for r in range(NREP)]
            vals[k]=[x for x in m if x is not None]
        cells=[]
        for k in legs:
            v=np.array(vals[k])
            cells.append(f"{v.mean():.1f}+-{v.std(ddof=1):.1f} ({len(v)})" if len(v) else "ALL FAILED")
        pair=""
        if len(vals.get("gaff2",[]))==NREP:
            a=np.array(vals["gaff2"])
            for k in legs:
                if k=="gaff2" or len(vals[k])!=NREP: continue
                d=np.array(vals[k])-a; t=d.mean()/(d.std(ddof=1)/math.sqrt(len(d)))
                pair += f" {k.replace('fitted_','')}:{d.mean():+.1f}K t={t:+.2f}"
                out[tag].setdefault(f"eq{eq:g}",{})[f"{k}_minus_gaff2"]=dict(
                    mean_delta_K=float(d.mean()), sd_K=float(d.std(ddof=1)), t=float(t))
        print(f"   {eq:>8.1f}" + "".join(f"{c:>22}" for c in cells) + f"  {pair}")
        for k in legs:
            v=np.array(vals[k])
            out[tag].setdefault(f"eq{eq:g}",{})[k]=dict(n=len(v),
                mean_K=float(v.mean()) if len(v) else None,
                sd_K=float(v.std(ddof=1)) if len(v)>1 else None,
                ratio=float(v.mean()/300.0) if len(v) else None,
                out_of_band=int((np.abs(v-300)/300>0.15).sum()) if len(v) else None)
json.dump(out, open("audit/data/M3e_equilibration.json","w"), indent=1)
