"""M2c: is `cancellation_ratio = sum|PK| / range(correction)` a well-defined
diagnostic?  Four independent probes, all with code I wrote.

(1) reproduce the published range/ratio from the committed frcmod + grid;
(2) grid dependence: recompute range on a dense angular grid;
(3) exact-reparametrisation invariance: split every term into two frcmod lines
    that leave the potential bit-identical and watch the ratio;
(4) tabulate ratio vs the MD outcome actually measured, to see whether the
    thresholds classify correctly outside the 3 calibration molecules.
"""
import json, math, os, itertools
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")

def parse(path):
    terms, section = [], None
    for raw in open(path):
        s = raw.strip(); up = s.upper()
        if up in ("MASS","BOND","ANGLE","DIHE","IMPROPER","NONBON","NONB","LJEDIT"):
            section = up; continue
        if section != "DIHE" or not s: continue
        q = "-".join(p.strip() for p in raw[:11].split("-")); rest = raw[11:].split()
        if len(rest) < 4: continue
        try: idivf, pk, phase, pn = (float(x) for x in rest[:4])
        except ValueError: continue
        terms.append(dict(q=q, idivf=idivf, pk=pk, phase=phase, n=int(round(abs(pn)))))
    return terms

def ekey(types, quad):
    a,b,c,d = (types[i] for i in quad)
    return f"{a}-{b}-{c}-{d}", f"{d}-{c}-{b}-{a}"

def correction(terms, types, instances, ang_deg):
    """total exported torsion correction, kcal/mol, per row of ang_deg (deg)."""
    tmap = {}
    for t in terms: tmap.setdefault(t["q"], []).append(t)
    E = np.zeros(ang_deg.shape[0]); nmatch = 0
    for j, quad in enumerate(instances):
        f, r = ekey(types, quad)
        tt = tmap.get(f) or tmap.get(r)
        if tt is None: continue
        nmatch += 1
        phi = np.radians(ang_deg[:, j])
        for t in tt:
            E += (t["pk"]/t["idivf"])*(1.0 + np.cos(t["n"]*phi - math.radians(t["phase"])))
    return E, nmatch

CASES = [
  ("butanol", "benchmarks/ground_truth/butanol_grid.npz", "benchmarks/md_populations/exported/butanol_fitted.frcmod", 1042.7285),
  ("butanol", "benchmarks/ground_truth/butanol_grid.npz", "benchmarks/md_populations/exported/butanol_fitted_ridge.frcmod", 4.9438),
  ("butanol", "benchmarks/ground_truth/butanol_grid.npz", "benchmarks/md_populations/exported/butanol_fitted_nominal.frcmod", 0.6496),
  ("butane",  "benchmarks/ground_truth/butane_grid.npz",  "benchmarks/md_populations/exported/butane_fitted.frcmod", 990.9814),
  ("butane",  "benchmarks/ground_truth/butane_grid.npz",  "benchmarks/md_populations/exported/butane_fitted_nominal.frcmod", 0.5511),
  ("ccssco",  "benchmarks/ground_truth/ccssco_grid.npz",  "benchmarks/md_populations/exported/ccssco_fitted.frcmod", 18.2429),
  ("ccssco",  "benchmarks/ground_truth/ccssco_grid.npz",  "benchmarks/md_populations/exported/ccssco_fitted_ridge.frcmod", 3.2288),
  ("acetanilide", "benchmarks/ground_truth/unseen/acetanilide_grid.npz", "benchmarks/md_populations/exported/acetanilide_fitted.frcmod", 11.6849),
  ("acetanilide", "benchmarks/ground_truth/unseen/acetanilide_grid.npz", "benchmarks/md_populations/exported/acetanilide_fitted_ridge.frcmod", 9.6258),
  ("acetanilide24", "benchmarks/ground_truth/unseen/acetanilide24_grid.npz", "benchmarks/md_populations/exported/acetanilide24_fitted_ridge.frcmod", 9.4221),
  ("acetanilide24s8", "benchmarks/ground_truth/unseen/acetanilide24s8_grid.npz", "benchmarks/md_populations/exported/acetanilide24s8_fitted_ridge.frcmod", 4.0648),
  ("glycol", "benchmarks/ground_truth/unseen/glycol_grid.npz", "benchmarks/md_populations/exported/glycol_fitted.frcmod", 1067.9852),
  ("glycol", "benchmarks/ground_truth/unseen/glycol_grid.npz", "benchmarks/md_populations/exported/glycol_fitted_ridge.frcmod", 2.6509),
]

res = {}
print(f"{'frcmod':<46}{'sum|PK|':>11}{'range(mine)':>12}{'ratio(mine)':>12}{'ratio(pub)':>11}  match")
for mol, npzp, frc, pub in CASES:
    z = np.load(npzp, allow_pickle=True); m = json.loads(str(z["meta_json"]))
    types, inst = m["atom_types"], m["instances"]
    ok = z["ok"].astype(bool)
    ang = z["angles_instances_mm"][ok]
    terms = parse(frc)
    E, nm = correction(terms, types, inst, ang)
    sumpk = sum(abs(t["pk"])/t["idivf"] for t in terms)
    rng = float(E.max()-E.min()); ratio = sumpk/rng
    ok_match = abs(ratio-pub)/pub < 2e-3
    print(f"{os.path.basename(frc):<46}{sumpk:>11.4f}{rng:>12.4f}{ratio:>12.4f}{pub:>11.4f}  {'YES' if ok_match else 'NO'}")
    res[frc] = dict(molecule=mol, sum_abs_pk=sumpk, range_on_committed_grid=rng,
                    ratio_mine=ratio, ratio_published=pub, reproduces=bool(ok_match),
                    n_instances_matched=nm, n_instances=len(inst), n_nodes=int(ok.sum()))
print()

# ---------- (2) grid dependence: densify the driven axes using the mean
#              instance-vs-driven offsets measured on the committed grid ----------
print("(2) grid dependence of range(correction).  Instance angles modelled as")
print("    driven angle + its measured mean offset, so the SAME model can be")
print("    evaluated on the committed node set and on a dense 2 deg grid.")
print(f"{'frcmod':<46}{'range@nodes':>12}{'range@dense':>12}{'ratio@nodes':>12}{'ratio@dense':>12}{'pub verdict':>13}{'dense verdict':>14}")
def verdict(r):
    return "SEVERE" if r >= 100 else ("warn" if r >= 10 else "clean")
for mol, npzp, frc, pub in CASES:
    z = np.load(npzp, allow_pickle=True); m = json.loads(str(z["meta_json"]))
    types, inst, dih = m["atom_types"], m["instances"], m["dihedrals"]
    ok = z["ok"].astype(bool); ang = z["angles_instances_mm"][ok]; tgt = z["target"][ok]
    d = len(dih)
    # which driven axis does each instance follow?  the one it correlates with
    # (instances share a central bond with exactly one driven torsion)
    offs = []
    for j in range(ang.shape[1]):
        best, bestsd = None, 1e9
        for k in range(d):
            dev = ((ang[:, j] - tgt[:, k] + 180.0) % 360.0) - 180.0
            sd = dev.std()
            if sd < bestsd: bestsd, best = sd, (k, float(((dev+180)%360-180).mean()), float(sd))
        offs.append(best)
    step = m["grid_step_deg"]
    axis_nodes = np.arange(-180.0, 180.0, step)
    nodes = np.array(list(itertools.product(axis_nodes, repeat=d)))
    dense_axis = np.arange(-180.0, 180.0, 2.0)
    if len(dense_axis)**d > 400000:
        dense_axis = np.arange(-180.0, 180.0, 6.0)
    dense = np.array(list(itertools.product(dense_axis, repeat=d)))
    def model(pts):
        A = np.zeros((len(pts), len(inst)))
        for j, (k, mu, sd) in enumerate(offs): A[:, j] = pts[:, k] + mu
        return A
    terms = parse(frc); sumpk = sum(abs(t["pk"])/t["idivf"] for t in terms)
    En, _ = correction(terms, types, inst, model(nodes))
    Ed, _ = correction(terms, types, inst, model(dense))
    rn, rd = float(En.max()-En.min()), float(Ed.max()-Ed.min())
    print(f"{os.path.basename(frc):<46}{rn:>12.4f}{rd:>12.4f}{sumpk/rn:>12.4f}{sumpk/rd:>12.4f}"
          f"{verdict(pub):>13}{verdict(sumpk/rd):>14}")
    res[frc].update(range_ideal_nodes=rn, range_ideal_dense=rd,
                    ratio_ideal_nodes=sumpk/rn, ratio_ideal_dense=sumpk/rd,
                    dense_step_deg=float(dense_axis[1]-dense_axis[0]),
                    verdict_published=verdict(pub), verdict_dense=verdict(sumpk/rd))
print()

# ---------- (3) exact reparametrisation ----------
print("(3) Split every exported line into two lines that sum to it exactly")
print("    (PK -> PK*(1+s) and -PK*s at PHASE+180).  The potential, its")
print("    gradient and every energy are bit-identical; only sum|PK| changes.")
mol, npzp, frc, pub = CASES[1]   # butanol ridge (the shipped force field)
z = np.load(npzp, allow_pickle=True); m = json.loads(str(z["meta_json"]))
terms = parse(frc)
base_sum = sum(abs(t["pk"])/t["idivf"] for t in terms)
ok = z["ok"].astype(bool); ang = z["angles_instances_mm"][ok]
E0, _ = correction(terms, m["atom_types"], m["instances"], ang)
rng0 = float(E0.max()-E0.min())
split_rows = []
for s in (0.0, 1.0, 5.0, 50.0, 500.0):
    new = []
    for t in terms:
        new.append(dict(t, pk=t["pk"]*(1.0+s)))
        new.append(dict(t, pk=t["pk"]*s, phase=(t["phase"]+180.0) % 360.0))
    E1, _ = correction(new, m["atom_types"], m["instances"], ang)
    # the constant offset changes (each extra line adds its own +PK), so compare
    # the SHAPE: max deviation of (E1 - mean) from (E0 - mean)
    dev = float(np.abs((E1-E1.mean())-(E0-E0.mean())).max())
    sm = sum(abs(t["pk"])/t["idivf"] for t in new)
    r = float(E1.max()-E1.min())
    print(f"    s={s:<6} sum|PK|={sm:>12.2f}  range={r:>8.4f}  ratio={sm/r:>10.2f}  "
          f"max|shape change|={dev:.2e}  verdict={verdict(sm/r)}")
    split_rows.append(dict(s=s, sum_abs_pk=sm, range=r, ratio=sm/r, max_shape_change=dev,
                           verdict=verdict(sm/r)))
res["__reparametrisation_probe__"] = dict(
    frcmod=frc, baseline_sum_abs_pk=base_sum, baseline_range=rng0, rows=split_rows,
    note="every row is the SAME potential; sum|PK| and the ratio are not functions "
         "of the force field, only of how the parameter list is written")
json.dump(res, open("audit/data/M2c_cancellation_diagnostic.json","w"), indent=1)
