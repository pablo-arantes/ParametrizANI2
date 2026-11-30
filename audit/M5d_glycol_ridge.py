import json, os
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
for f in ("item9b_md_glycol.json","item9b_md_butanol.json","item9b_md_ccssco.json",
          "item9b_md_acetanilide.json","item9c_md_acetanilide24.json","item9c_md_acetanilide24s8.json"):
    d=json.load(open("reports/data/"+f))
    print("###",f)
    for leg,v in d["force_fields"].items():
        dd=v.get("diagnostics",{})
        print(f"   {leg:<14} fit_rmse={v.get('fit_rmse')}")
        print(f"       diagnostics={json.dumps(dd)[:700]}")
    nf=d.get("node_forces",{}).get("legs",{})
    for leg,v in nf.items():
        print(f"   node_forces[{leg}] = {json.dumps({k:x for k,x in v.items() if not isinstance(x,(dict,list))})[:300]}")
    print()
