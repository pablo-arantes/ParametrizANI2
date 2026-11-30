import json, os
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
def L(p): return json.load(open("reports/data/"+p))
def ladder_means(d, f):
    print(f"--- {f}: ladder means/max per leg")
    for leg, v in d["ladder"]["legs"].items():
        for e in v["ladder"]:
            print(f"    {leg:<14} target={e['temperature_K']:>6} ok={str(e['ok']):<5} "
                  f"mean={e['mean_temperature_K']:.4g} max={e['max_temperature_K']:.4g}")
def sustained(d, f):
    s = d.get("sustained", {})
    print(f"--- {f}: sustained (single replica)")
    for leg, r in s.get("results", {}).items():
        st = r.get("settings", {})
        print(f"    {leg:<14} T*={r.get('temperature_K')} mean={r.get('mean_temperature_K'):.4f} "
              f"max={r.get('max_temperature_K'):.4f} frames={r.get('n_frames')} "
              f"| dt={st.get('timestep_fs')}fs gamma={st.get('friction_per_ps')}/ps "
              f"eq={st.get('equilibration_ps')}ps seed={st.get('seed')} dof={st.get('dof')}")
def spread(d, f):
    s = d.get("sustained_spread")
    if not s: return
    print(f"--- {f}: sustained_spread  n_replicas={s.get('n_replicas')} T*={s.get('temperature_K')}")
    for leg, v in s.get("legs", {}).items():
        flat = {k: (round(x,4) if isinstance(x,float) else x) for k,x in v.items() if not isinstance(x,(dict,list))}
        print(f"    {leg:<14} {json.dumps(flat)}")
    for k, v in s.items():
        if k not in ("legs","n_replicas","temperature_K","what","production_ps"):
            print(f"    [{k}] {json.dumps(v)[:800]}")
for f in ("item9b_md_butanol.json","item9b_md_ccssco.json","item9b_md_glycol.json",
          "item9b_md_acetanilide.json","item9c_md_acetanilide24.json",
          "item9c_md_acetanilide24s8.json","item9c_md_acetanilide30_replicas.json"):
    d = L(f); print("="*90); print("###", f)
    ladder_means(d, f); sustained(d, f); spread(d, f)
    v = d.get("verdict", {})
    print(f"--- {f}: verdict compact")
    for leg, lv in v.items():
        keep = {k: (round(x,4) if isinstance(x,float) else x) for k,x in lv.items()
                if k in ("fit_rmse","cancellation_ratio","max_abs_pk","ridge_used",
                         "max_abs_force_at_node_kcal_per_A","bond_strain","integrable",
                         "sustained_mean_K","sustained_max_K","sustained_mean_over_target",
                         "sustained_mean_over_gaff2","thermostat_faithful")}
        print(f"    {leg:<14} {json.dumps(keep)}")
