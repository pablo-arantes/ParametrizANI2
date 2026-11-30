import json, os
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
for f in ("item9b_md_butanol.json","item9b_md_ccssco.json","item9b_md_glycol.json",
          "item9b_md_acetanilide.json","item9c_md_acetanilide24.json","item9c_md_acetanilide24s8.json"):
    d=json.load(open("reports/data/"+f))
    print("###",f)
    for leg,v in d["force_fields"].items():
        fit=v.get("diagnostics",{}).get("fit")
        if not fit: continue
        print(f"  {leg}: ratio={fit['cancellation_ratio']:.4f} range={fit['correction_range']:.4f} "
              f"sum|PK|={fit['sum_abs_pk']:.4f} ridge={fit['ridge_used']} rmse={fit['rmse_train']:.4f} cv={fit['rmse_cv']:.4f}")
        for w in fit.get("warnings",[]): print("     WARN:", w)
    print()
# nominal legs: where are their diagnostics?
for f in ("md_populations_butanol_forces.json","md_populations_butane_forces.json","md_populations_ccssco_forces.json"):
    d=json.load(open("reports/data/"+f))
    print("###",f,"cancellation __total__:")
    for leg,c in d["cancellation"].items():
        print(f"  {leg}: {json.dumps(c.get('__total__'))}")
    print("  condition_numbers:", json.dumps(d.get("condition_numbers")))
    print("  energy_rmse:", {k:round(v['energy_rmse_vs_ani_kcal'],4) for k,v in d['legs'].items()})
