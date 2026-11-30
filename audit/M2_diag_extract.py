import json, os
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
def tree(d, pre='', depth=0, maxd=2):
    if depth>maxd: return
    if isinstance(d,dict):
        for k,v in d.items():
            if isinstance(v,(dict,list)):
                print(f"{pre}{k}: {type(v).__name__}[{len(v)}]"); tree(v,pre+'  ',depth+1,maxd)
            else: print(f"{pre}{k} = {v!r}"[:230])
    elif isinstance(d,list):
        if d and isinstance(d[0],(dict,list)):
            print(f"{pre}[0 of {len(d)}]"); tree(d[0],pre+'  ',depth+1,maxd)
        else: print(f"{pre}{d!r}"[:230])
for f in ("md_populations_butane_stability.json","md_populations_butane_forces.json",
          "md_populations_butanol_forces.json"):
    print("="*90); print("###",f)
    tree(json.load(open("reports/data/"+f)), maxd=2)
