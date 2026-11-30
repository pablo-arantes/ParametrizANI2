"""M4b: provenance check on the reference surface itself -- re-evaluate ANI-2x
at the 576 stored ANI-relaxed geometries and compare with the committed e_ref."""
import json, os, numpy as np, torch
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
torch.set_num_threads(1)
HARTREE = 627.5094740631
z = np.load("benchmarks/ground_truth/butanol_grid.npz", allow_pickle=True)
g = np.load("benchmarks/ground_truth/butanol_geoms.npz", allow_pickle=True)
m = json.loads(str(z["meta_json"]))
import torchani
model = torchani.models.ANI2x(periodic_table_index=True).double()
nums = torch.tensor(np.asarray(m["numbers"])[None, :], dtype=torch.long)
X = np.asarray(g["geom_ref"], float)
e = np.empty(X.shape[0])
with torch.no_grad():
    for i in range(X.shape[0]):
        c = torch.tensor(X[i][None, :, :], dtype=torch.float64)
        e[i] = model((nums, c)).energies.item()*HARTREE
ok = z["ok"].astype(bool)
ref = np.asarray(z["e_ref"], float)
# e_ref is relative (min-shifted); compare after removing the mean offset
mine = e - e[ok].min(); pub = ref - ref[ok].min()
d = mine[ok]-pub[ok]
print(f"ANI-2x re-evaluated at the stored ANI-relaxed geometries, {ok.sum()} nodes")
print(f"  committed e_ref range   = {pub[ok].max()-pub[ok].min():.6f} kcal/mol")
print(f"  my re-evaluation range  = {mine[ok].max()-mine[ok].min():.6f} kcal/mol")
print(f"  difference: mean {d.mean():+.3e}  rms {np.sqrt((d**2).mean()):.3e}  max|.| {np.abs(d).max():.3e} kcal/mol")
json.dump(dict(n=int(ok.sum()), rms_diff_kcal=float(np.sqrt((d**2).mean())),
               max_abs_diff_kcal=float(np.abs(d).max()),
               committed_range=float(pub[ok].max()-pub[ok].min()),
               mine_range=float(mine[ok].max()-mine[ok].min()),
               model="torchani.models.ANI2x(periodic_table_index=True).double()",
               geometries="benchmarks/ground_truth/butanol_geoms.npz:geom_ref"),
          open("audit/data/M4b_ani_reference.json","w"), indent=1)
