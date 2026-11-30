"""M2d: independent recomputation of the geometric near-collinearity claim --
'on butanol's C3-C4 bond the nine torsions hold those offsets to 1.17-3.85 deg sd'
-- straight from the committed relaxed geometries."""
import json, os, numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")

def dihedral(p0,p1,p2,p3):
    b0 = p0-p1; b1 = p2-p1; b2 = p3-p2
    b1n = b1/np.linalg.norm(b1,axis=-1,keepdims=True)
    v = b0 - (b0*b1n).sum(-1,keepdims=True)*b1n
    w = b2 - (b2*b1n).sum(-1,keepdims=True)*b1n
    x = (v*w).sum(-1); y = (np.cross(b1n,v)*w).sum(-1)
    return np.degrees(np.arctan2(y,x))

out = {}
for mol, bonds in (("butanol", None), ("butane", None)):
    g = np.load(f"benchmarks/ground_truth/{mol}_geoms.npz", allow_pickle=True)
    gr = np.load(f"benchmarks/ground_truth/{mol}_grid.npz", allow_pickle=True)
    m = json.loads(str(gr["meta_json"]))
    X = g["geom_mm"].astype(np.float64)
    nums = np.array(m["numbers"]); types = m["atom_types"]
    # bond list by distance (covalent-ish cutoff)
    n = X.shape[1]
    D = np.linalg.norm(X[0][:,None,:]-X[0][None,:,:],axis=-1)
    cut = {(6,6):1.8,(6,8):1.7,(6,1):1.3,(8,1):1.2,(6,16):2.0,(16,16):2.3,(8,8):1.7,(1,1):0.9,(7,1):1.2,(6,7):1.7,(7,8):1.6}
    bl=[]
    for i in range(n):
        for j in range(i+1,n):
            c = cut.get((nums[i],nums[j])) or cut.get((nums[j],nums[i])) or 1.8
            if D[i,j] < c: bl.append((i,j))
    nb = {i:[] for i in range(n)}
    for i,j in bl: nb[i].append(j); nb[j].append(i)
    out[mol] = {}
    for (b,c) in bl:
        if nums[b]!=6 or nums[c]!=6: continue
        A=[a for a in nb[b] if a!=c]; Dd=[d for d in nb[c] if d!=b]
        if len(A)<1 or len(Dd)<1: continue
        quartets=[(a,b,c,d) for a in A for d in Dd]
        if len(quartets) != 9: continue
        phis = np.array([dihedral(X[:,q[0]],X[:,q[1]],X[:,q[2]],X[:,q[3]]) for q in quartets])
        ref = phis[0]
        rows=[]
        for q,p in zip(quartets,phis):
            dev = ((p-ref+180.0)%360.0)-180.0
            # circular mean, then snap to the nearest multiple of 120 deg
            cm = np.degrees(np.arctan2(np.sin(np.radians(dev)).mean(),
                                      np.cos(np.radians(dev)).mean()))
            nominal = round(cm/120.0)*120.0
            resid = ((dev-nominal+180.0)%360.0)-180.0
            rows.append(dict(quartet=list(map(int,q)),
                             key="-".join(types[i] for i in q),
                             nominal_offset_deg=float(nominal),
                             deviation_sd_deg=float(resid.std()),
                             deviation_max_abs_deg=float(np.abs(resid).max())))
        sds=[r["deviation_sd_deg"] for r in rows if r["deviation_sd_deg"]>1e-9]
        print(f"{mol} bond {b}-{c} ({types[b]}-{types[c]}): 9 torsions, offset sd range "
              f"{min(sds):.4f} - {max(sds):.4f} deg, worst max|dev| {max(r['deviation_max_abs_deg'] for r in rows):.4f}")
        out[mol][f"bond_{b}_{c}"]=dict(rows=rows, sd_min=min(sds), sd_max=max(sds),
                                       max_abs=max(r['deviation_max_abs_deg'] for r in rows))
json.dump(out, open("audit/data/M2d_offsets.json","w"), indent=1)
