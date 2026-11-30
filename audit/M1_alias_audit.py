"""M1: independent aliasing audit of every committed frcmod.

Parses Amber frcmod DIHE blocks by hand; reads each molecule's grid step from
the grid NPZ meta_json (NOT from the reports); recomputes the "unconstrainable"
sine content and the node torque.

Physics (my own derivation):
  E_term = (PK/IDIVF) * (1 + cos(PN*phi - PHASE))
         = (PK/IDIVF) * (1 + cos(PHASE)cos(n phi) + sin(PHASE)sin(n phi))
  Grid nodes sit at phi_k = -180 + k*step (deg).
  sin(n*phi_k) = sin(-180 n + n k step).
  This vanishes for EVERY integer k iff  n*step  = 0 (mod 180)
  (and -180n is always a multiple of 180).
  => the aliased periodicities at a given step are the n with n*step % 180 == 0.
Run: cwd = repo root.
"""
import json, glob, os, math, sys
import numpy as np

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
os.chdir(REPO)

# ---------- frcmod parser (mine) ----------
def parse_frcmod_dihe(path):
    """Return list of dicts for the DIHE block: quartet, idivf, pk, phase, pn."""
    terms = []
    section = None
    with open(path) as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            s = line.strip()
            up = s.upper()
            if up in ("MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON", "NONB", "LJEDIT"):
                section = up
                continue
            if section != "DIHE" or not s:
                continue
            # columns: first 11 chars are the 4 atom types "aa-bb-cc-dd"
            quartet = line[:11].strip()
            rest = line[11:].split()
            if len(rest) < 4:
                continue
            try:
                idivf = float(rest[0]); pk = float(rest[1])
                phase = float(rest[2]); pn = float(rest[3])
            except ValueError:
                continue
            terms.append(dict(quartet=quartet, idivf=idivf, pk=pk, phase=phase, pn=pn,
                              n=int(round(abs(pn)))))
    return terms

def aliased_ns(step_deg, nmax=24):
    """n such that sin(n*phi)=0 at every node phi=-180+k*step."""
    out = []
    for n in range(1, nmax + 1):
        v = (n * step_deg) % 180.0
        if min(v, 180.0 - v) < 1e-9:
            out.append(n)
    return out

# ---------- discover every committed frcmod ----------
import subprocess
tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
frcmods_tracked = sorted(p for p in tracked if p.endswith(".frcmod"))
frcmods_disk = sorted(p[2:] if p.startswith("./") else p
                      for p in glob.glob("**/*.frcmod", recursive=True)
                      if ".claude" not in p)

# ---------- grid steps, read from each grid NPZ meta_json ----------
steps = {}
for f in glob.glob("benchmarks/ground_truth/*_grid.npz") + glob.glob("benchmarks/ground_truth/unseen/*_grid.npz"):
    z = np.load(f, allow_pickle=True)
    m = json.loads(str(z["meta_json"]))
    mol = m["molecule"]
    steps[mol] = dict(step_deg=m["grid_step_deg"], d=m["d"], n_grid_points=m["n_grid_points"],
                      npz=f, smiles=m["smiles"])
    # how far are the ACHIEVED angles from the nodes?  the sine column is only
    # exactly zero at exact nodes.
    tgt = z["target"]; ach = z["angles_mm"]
    ok = z["ok"].astype(bool)
    dev = np.abs(((ach - tgt + 180.0) % 360.0) - 180.0)[ok]
    steps[mol]["max_achieved_offset_deg"] = float(dev.max())
    steps[mol]["rms_achieved_offset_deg"] = float(np.sqrt((dev ** 2).mean()))
    steps[mol]["n_ok"] = int(ok.sum())

# map frcmod path -> molecule
def mol_of(path):
    b = os.path.basename(path).replace(".frcmod", "")
    for suf in ("_fitted_ridge", "_fitted_nominal", "_fitted"):
        if b.endswith(suf):
            return b[: -len(suf)]
    return b

results = {"frcmods_tracked": frcmods_tracked,
           "n_frcmods_tracked": len(frcmods_tracked),
           "frcmods_on_disk_untracked": sorted(set(frcmods_disk) - set(frcmods_tracked)),
           "exported_dir_count": len(glob.glob("benchmarks/md_populations/exported/*.frcmod")),
           "grid_steps_from_meta_json": steps,
           "alias_rule": {},
           "per_frcmod": {}}

for st in (10.0, 15.0, 20.0, 24.0, 30.0, 12.0, 18.0, 36.0, 45.0, 5.0):
    results["alias_rule"][f"{st:g}"] = aliased_ns(st)

for path in frcmods_tracked:
    mol = mol_of(path)
    terms = parse_frcmod_dihe(path)
    rec = dict(molecule=mol, n_dihe_terms=len(terms))
    if mol in steps:
        step = steps[mol]["step_deg"]
        al = aliased_ns(step)
        rec["step_deg"] = step
        rec["aliased_n"] = al
        present = sorted({t["n"] for t in terms if t["n"] in al})
        rec["aliased_n_present"] = present
        tot = 0.0; torque = 0.0; det = []
        for t in terms:
            if t["n"] in al:
                amp = abs(t["pk"]) / t["idivf"] * abs(math.sin(math.radians(t["phase"])))
                tot += amp
                torque += t["n"] * amp
                det.append(dict(quartet=t["quartet"], n=t["n"], pk=t["pk"],
                                phase=t["phase"], idivf=t["idivf"],
                                sine_amp=amp, torque=t["n"] * amp))
        rec["unconstrained_sine_sum_kcal"] = tot
        rec["node_torque_kcal_per_rad"] = torque
        rec["aliased_terms"] = det
        # n=6 content regardless of step
        n6 = [t for t in terms if t["n"] == 6]
        rec["n6_n_terms"] = len(n6)
        rec["n6_sum_abs_pk"] = sum(abs(t["pk"]) / t["idivf"] for t in n6)
        rec["n6_max_abs_pk"] = max((abs(t["pk"]) / t["idivf"] for t in n6), default=0.0)
        rec["n6_terms"] = [dict(quartet=t["quartet"], pk=t["pk"], phase=t["phase"]) for t in n6]
        # all-term summary (for M2 cross-check)
        rec["sum_abs_pk_all"] = sum(abs(t["pk"]) / t["idivf"] for t in terms)
        rec["max_abs_pk_all"] = max((abs(t["pk"]) / t["idivf"] for t in terms), default=0.0)
        rec["periodicities_present"] = sorted({t["n"] for t in terms})
    else:
        rec["step_deg"] = None
        rec["note"] = "no grid NPZ for this molecule (GAFF2 baseline / v1 baseline frcmod)"
        rec["sum_abs_pk_all"] = sum(abs(t["pk"]) / t["idivf"] for t in terms)
        rec["max_abs_pk_all"] = max((abs(t["pk"]) / t["idivf"] for t in terms), default=0.0)
        rec["periodicities_present"] = sorted({t["n"] for t in terms})
    results["per_frcmod"][path] = rec

with open("audit/data/M1_alias_audit.json", "w") as fh:
    json.dump(results, fh, indent=1)

# ---------- print ----------
print("tracked frcmods:", len(frcmods_tracked))
print("untracked on disk:", results["frcmods_on_disk_untracked"])
print("exported/ dir:", results["exported_dir_count"])
print()
print("alias rule  (n with n*step %% 180 == 0, n<=24):")
for k, v in results["alias_rule"].items():
    print(f"  step {k:>4} deg -> aliased n = {v}")
print()
print("grid steps from meta_json:")
for m, s in sorted(steps.items()):
    print(f"  {m:<16} step={s['step_deg']:>5} d={s['d']} nodes={s['n_grid_points']:>4} "
          f"ok={s['n_ok']:>4} max|achieved-target|={s['max_achieved_offset_deg']:.4f} deg "
          f"rms={s['rms_achieved_offset_deg']:.4f}")
print()
hdr = f"{'frcmod':<58} {'step':>5} {'alias n':>10} {'sin sum':>9} {'torque':>8} {'n6 sum':>8} {'n6 max':>8}"
print(hdr); print("-" * len(hdr))
for p, r in results["per_frcmod"].items():
    if r["step_deg"] is None:
        print(f"{p:<58} {'-':>5} {'(baseline, no grid)':>10}")
        continue
    print(f"{p:<58} {r['step_deg']:>5.0f} {str(r['aliased_n_present']):>10} "
          f"{r['unconstrained_sine_sum_kcal']:>9.4f} {r['node_torque_kcal_per_rad']:>8.4f} "
          f"{r['n6_sum_abs_pk']:>8.4f} {r['n6_max_abs_pk']:>8.4f}")
