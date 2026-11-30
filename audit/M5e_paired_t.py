"""M5e: verify the 48-replica claims from the per-replica data committed in the
JSONs -- the paired t, the -12.2 K improvement, and the out-of-band rates."""
import json, math, os
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
def load(f): return json.load(open("reports/data/"+f))

RUNS = {"30deg":"item9c_md_acetanilide30_replicas.json",
        "24deg_4starts":"item9c_md_acetanilide24.json",
        "24deg_8starts":"item9c_md_acetanilide24s8.json"}
D = {}
print("per-replica sustained means, 48 replicas, 10 ps, 300 K target")
print(f"{'run':<16}{'leg':<14}{'n':>4}{'mean':>9}{'sd':>8}{'min':>8}{'max':>8}{'oob/15%':>9}{'ratio':>7}")
for tag, f in RUNS.items():
    d = load(f); s = d["sustained_spread"]; T = s["temperature_K"]; D[tag] = {}
    for leg, v in s["legs"].items():
        reps = v["replicas"]
        means = np.array([r["mean_temperature_K"] for r in reps if r.get("ok", True)])
        idx = [r["replica"] for r in reps if r.get("ok", True)]
        D[tag][leg] = dict(idx=idx, means=means)
        oob = int((np.abs(means-T)/T > 0.15).sum())
        print(f"{tag:<16}{leg:<14}{len(means):>4}{means.mean():>9.2f}{means.std(ddof=1):>8.2f}"
              f"{means.min():>8.1f}{means.max():>8.1f}{oob:>6}/{len(means):<3}{means.mean()/T:>7.4f}")
print()
out = {}
def paired(a_tag, b_tag, leg):
    A = D[a_tag][leg]; B = D[b_tag][leg]
    common = sorted(set(A["idx"]) & set(B["idx"]))
    a = np.array([A["means"][A["idx"].index(i)] for i in common])
    b = np.array([B["means"][B["idx"].index(i)] for i in common])
    d = b - a
    n = len(d); sd = d.std(ddof=1); t = d.mean()/(sd/math.sqrt(n))
    return dict(n=n, mean_delta_K=float(d.mean()), sd_delta_K=float(sd),
                t=float(t), se=float(sd/math.sqrt(n)))
for leg in ("fitted","fitted_ridge","gaff2"):
    r = paired("30deg","24deg_4starts",leg)
    print(f"paired 30 deg -> 24 deg (4 starts), leg {leg:<13}: "
          f"delta = {r['mean_delta_K']:+.2f} +- {r['sd_delta_K']:.2f} K  (n={r['n']})  t = {r['t']:+.3f}")
    out[f"30_to_24_4starts_{leg}"] = r
print("   claim: ridged export improves by -12.2 +- 25.1 K, paired t = -3.37")
print()
for leg in ("fitted","fitted_ridge","gaff2"):
    r = paired("30deg","24deg_8starts",leg)
    print(f"paired 30 deg -> 24 deg (8 starts), leg {leg:<13}: "
          f"delta = {r['mean_delta_K']:+.2f} +- {r['sd_delta_K']:.2f} K  t = {r['t']:+.3f}")
    out[f"30_to_24_8starts_{leg}"] = r
print()
# ridge vs gaff2 within each run, unpaired AND paired (same seed streams)
print("ridge vs GAFF2 within one run (same replica seeds, so pairable):")
for tag in RUNS:
    A = D[tag]["gaff2"]; B = D[tag]["fitted_ridge"]
    common = sorted(set(A["idx"]) & set(B["idx"]))
    a = np.array([A["means"][A["idx"].index(i)] for i in common])
    b = np.array([B["means"][B["idx"].index(i)] for i in common])
    d = b - a; t = d.mean()/(d.std(ddof=1)/math.sqrt(len(d)))
    print(f"   {tag:<16} ridge - gaff2 = {d.mean():+.2f} +- {d.std(ddof=1):.2f} K  t = {t:+.3f} (n={len(d)})")
    out[f"ridge_minus_gaff2_{tag}"] = dict(n=len(d), mean_delta_K=float(d.mean()),
                                           sd_delta_K=float(d.std(ddof=1)), t=float(t))
print()
# the 354.1 K single trajectory against its own leg
d30 = load(RUNS["30deg"])
m = np.array([r["mean_temperature_K"] for r in d30["sustained_spread"]["legs"]["fitted_ridge"]["replicas"]])
single = d30["sustained"]["results"]["fitted_ridge"]["mean_temperature_K"]
print(f"the published single trajectory 354.1 K against its own 48-replica leg "
      f"({m.mean():.1f} +- {m.std(ddof=1):.1f}): z = {(single-m.mean())/m.std(ddof=1):+.2f} sd")
out["single_traj_z"] = dict(single=single, leg_mean=float(m.mean()),
                            leg_sd=float(m.std(ddof=1)),
                            z=float((single-m.mean())/m.std(ddof=1)))
# per-replica stats of the within-trajectory spread, to answer "can 10 ps resolve 7 K"
print()
print("statistical resolution of a single 10 ps trajectory mean:")
for tag in RUNS:
    for leg in ("gaff2","fitted_ridge"):
        mm = D[tag][leg]["means"]
        print(f"   {tag:<16}{leg:<14} replica-to-replica sd of the 10 ps mean = {mm.std(ddof=1):.2f} K "
              f"-> a single trajectory's 68% interval is +-{mm.std(ddof=1):.1f} K")
json.dump(out, open("audit/data/M5e_paired_t.json","w"), indent=1)
