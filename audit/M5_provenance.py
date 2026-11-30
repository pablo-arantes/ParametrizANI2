"""M5: every claim in SUMMARY 0/1a/7 and the item9* fragments, checked against
the committed reports/data/*.json it claims to summarise."""
import json, os, glob
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")

def L(p): return json.load(open(p))

files = {os.path.basename(f): f for f in glob.glob("reports/data/*.json")}
out = {}

# ---------- 1. the MD stability / sustained numbers ----------
print("="*100)
print("MD legs: ladder + sustained + spread, straight out of the committed JSON")
print("="*100)
for name in ["md_stability_ridge_vs_raw.json", "md_sustained_300K_ridge.json",
             "item9b_md_butanol.json", "item9b_md_ccssco.json", "item9b_md_glycol.json",
             "item9b_md_acetanilide.json", "item9c_md_acetanilide24.json",
             "item9c_md_acetanilide24s8.json", "item9c_md_acetanilide30_replicas.json",
             "md_populations_butanol_stability.json", "md_populations_butane_stability.json",
             "md_populations_ccssco_stability.json"]:
    p = files.get(name)
    if p is None:
        print(f"\n### {name}: MISSING"); continue
    d = L(p)
    print(f"\n### {name}   top-level keys: {list(d.keys())}")
    out[name] = {}
    # verdicts
    if "verdict" in d and isinstance(d["verdict"], dict):
        for leg, v in d["verdict"].items():
            if not isinstance(v, dict): continue
            keep = {k: v.get(k) for k in ("fit_rmse","cancellation_ratio","max_abs_pk","ridge_used",
                    "max_abs_force_at_node_kcal_per_A","bond_strain","intact","ladder_all_ok",
                    "sustained_mean_K","sustained_max_K","sustained_mean_over_target",
                    "thermostat_faithful","sustained_target_K","ladder_max_temperature_K") if k in v}
            print(f"   verdict[{leg}] = {json.dumps(keep)}")
            out[name].setdefault("verdict", {})[leg] = keep
    for sect in ("ladder","sustained","sustained_spread","paired","stability","sustained_1K",
                 "minimization","node_forces","populations","boltzmann","diagnostics"):
        if sect in d:
            s = d[sect]
            if isinstance(s, dict):
                sub = {k: v for k, v in s.items() if not isinstance(v, (dict, list))}
                print(f"   [{sect}] scalars: {json.dumps(sub)[:400]}")
                for k2 in ("legs","results","legs_run"):
                    if k2 in s and isinstance(s[k2], dict):
                        for leg, lv in s[k2].items():
                            if isinstance(lv, dict):
                                flat = {k: v for k, v in lv.items() if not isinstance(v,(dict,list))}
                                print(f"     {sect}.{k2}[{leg}] = {json.dumps(flat)[:600]}")
                                out[name].setdefault(sect, {}).setdefault(leg, flat)
                            else:
                                print(f"     {sect}.{k2}[{leg}] = {str(lv)[:200]}")
json.dump(out, open("audit/data/M5_md_json_extract.json","w"), indent=1)
