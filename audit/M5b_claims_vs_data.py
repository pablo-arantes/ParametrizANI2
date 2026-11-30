"""M5b: targeted check of each quoted number against the committed JSON."""
import json, os, math
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
def L(p): return json.load(open("reports/data/"+p))
rows = []
def chk(claim, reported, got, note=""):
    rows.append(dict(claim=claim, reported=reported, measured=got, note=note))
    print(f"{claim:<62} reported={str(reported):<22} in-json={str(got):<24} {note}")

# --- SUMMARY 0: butanol raw shared blows up ---
d = L("md_stability_ridge_vs_raw.json")
chk("butanol raw shared: lowest failed ladder target (K)", "1 K and 300 K fail",
    d["ladder"]["legs"]["fitted"]["lowest_failed_K"])
chk("butanol raw shared: bond strain under minimisation", "19%",
    round((d["minimization"]["legs"]["fitted"]["max_bond_ratio"]-1)*100, 2))
chk("butanol ridge: ladder highest ok", "1/100/300 stable",
    d["ladder"]["legs"]["fitted_ridge"]["highest_ok_K"])

# 3.9e12 K at 1 K
for f in ("item9b_md_butanol.json","md_stability_ridge_vs_raw.json"):
    dd = L(f)
    lad = dd.get("ladder",{}).get("legs",{})
    for leg,v in lad.items():
        if isinstance(v,dict):
            print(f"   [{f}] ladder[{leg}] = {json.dumps({k:x for k,x in v.items() if not isinstance(x,(dict,list))})}")
            mt = v.get("max_temperature_K") or v.get("temperatures_K")
            if isinstance(v.get("runs"),(dict,list)): print("      runs:", json.dumps(v["runs"])[:500])
print()
b = L("item9b_md_butanol.json")
print("item9b_md_butanol keys:", list(b.keys()))
print("  ladder:", json.dumps(b.get("ladder"))[:1500])
print()
print("  sustained:", json.dumps(b.get("sustained"))[:2000])
print()
print("  verdict:", json.dumps(b.get("verdict"))[:2500])
