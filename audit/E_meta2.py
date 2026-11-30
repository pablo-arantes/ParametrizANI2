import json, os, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for name in ("butanol", "ccssco"):
    p = os.path.join(ROOT, "benchmarks/ground_truth", f"{name}_grid.npz")
    with np.load(p, allow_pickle=True) as z:
        meta = json.loads(str(z["meta_json"].item()))
    print("="*20, name)
    for k in ("molecule","smiles","numbers","natoms","atom_types","dihedrals",
              "dihedral_labels","quartet_keys","instances","instance_keys",
              "instance_level","instance_zeroing","instance_level_note",
              "geometry","mm","reference","generation_stats","note",
              "topology_shipped","parametrizani2_version","created","export"):
        if k in meta:
            v = meta[k]
            s = json.dumps(v)
            print(f"  {k}: {s[:900]}")
