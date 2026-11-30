"""M5f: measure the mirror-symmetry violation of each committed grid myself,
to check the quoted values AND that the reflection repair really was 'measured
but not applied' (an applied repair would read ~0)."""
import json, os, numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
out={}
print(f"{'grid':<18}{'step':>6}{'nodes':>7}{'pairs':>7}{'mirror RMS':>12}{'max':>9}{'n>0.05':>8}  quoted")
QUOTED={"acetanilide":0.4804514479657792,"acetanilide24":1.0048747719798197,
        "acetanilide24s8":0.4006057636753502,"glycol":0.00011896529242989895}
for mol in ("acetanilide","acetanilide24","acetanilide24s8","glycol"):
    z=np.load(f"benchmarks/ground_truth/unseen/{mol}_grid.npz",allow_pickle=True)
    m=json.loads(str(z["meta_json"])); tgt=np.asarray(z["target"],float)
    e=np.asarray(z["e_ref"],float); ok=z["ok"].astype(bool)
    key={}
    for i in range(len(tgt)):
        if ok[i]: key[tuple(np.round(((tgt[i]+180.0)%360.0)-180.0,6))]=i
    diffs=[]; pairs=0
    seen=set()
    for k,i in key.items():
        mk=tuple(np.round(((-np.array(k)+180.0)%360.0)-180.0,6))
        j=key.get(mk)
        if j is None or (min(i,j),max(i,j)) in seen: continue
        seen.add((min(i,j),max(i,j)))
        if i==j: continue
        pairs+=1; diffs.append(e[i]-e[j])
    diffs=np.array(diffs)
    rms=float(np.sqrt((diffs**2).mean())); mx=float(np.abs(diffs).max())
    nbig=int((np.abs(diffs)>0.05).sum())
    print(f"{mol:<18}{m['grid_step_deg']:>6.0f}{int(ok.sum()):>7}{pairs:>7}{rms:>12.4f}{mx:>9.4f}{nbig:>8}  {QUOTED[mol]:.4f}")
    out[mol]=dict(step_deg=m["grid_step_deg"], n_nodes=int(ok.sum()), n_mirror_pairs=pairs,
                  mirror_rms_kcal=rms, mirror_max_kcal=mx, n_pairs_over_tol=nbig,
                  quoted=QUOTED[mol])
json.dump(out,open("audit/data/M5f_mirror.json","w"),indent=1)
