"""M1b: is the 'unconstrainable' sine content really zero at every node?

The report claims PK*|sin PHASE| is "zero at every node, so neither fitted nor
scored".  But the design matrix (and the scoring) use the ACHIEVED relaxed
angles, which deviate from the exact node targets.  This script measures the
actual energy contribution of the sine half of the aliased terms, over the real
achieved instance angles of the committed grid.
"""
import json, math, os
import numpy as np
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")
import importlib.util
spec = importlib.util.spec_from_file_location("m1", "audit/M1_alias_audit.py")

# re-use the parser by copy (avoid executing the whole audit)
def parse_frcmod_dihe(path):
    terms, section = [], None
    for raw in open(path):
        s = raw.strip(); up = s.upper()
        if up in ("MASS","BOND","ANGLE","DIHE","IMPROPER","NONBON","NONB","LJEDIT"):
            section = up; continue
        if section != "DIHE" or not s: continue
        q = raw[:11].strip(); rest = raw[11:].split()
        if len(rest) < 4: continue
        try: idivf, pk, phase, pn = (float(x) for x in rest[:4])
        except ValueError: continue
        terms.append(dict(quartet=q, idivf=idivf, pk=pk, phase=phase, n=int(round(abs(pn)))))
    return terms

def canon(q):
    a,b,c,d = q
    return (a,b,c,d) if (b,c) <= (c,b) or True else (d,c,b,a)

def key(types, quad):
    a,b,c,d = (types[i] for i in quad)
    fwd = f"{a}-{b}-{c}-{d}"; rev = f"{d}-{c}-{b}-{a}"
    return fwd, rev

out = {}
for mol, step, frc in [
    ("acetanilide", 30.0, "benchmarks/md_populations/exported/acetanilide_fitted.frcmod"),
    ("acetanilide", 30.0, "benchmarks/md_populations/exported/acetanilide_fitted_ridge.frcmod"),
    ("glycol", 30.0, "benchmarks/md_populations/exported/glycol_fitted.frcmod"),
]:
    npz = f"benchmarks/ground_truth/unseen/{mol}_grid.npz"
    z = np.load(npz, allow_pickle=True); m = json.loads(str(z["meta_json"]))
    types = m["atom_types"]; inst = m["instances"]
    ang = z["angles_instances_mm"]          # (nodes, n_inst) achieved, deg
    tgt = z["target"]
    terms = parse_frcmod_dihe(frc)
    aliased = [t for t in terms if (t["n"]*step) % 180.0 < 1e-9 or abs((t["n"]*step) % 180.0 - 180.0) < 1e-9]
    # map frcmod quartet string (with the frcmod's own spacing stripped) to terms
    def norm(s): return "-".join(p.strip() for p in s.split("-"))
    tmap = {}
    for t in terms:
        tmap.setdefault(norm(t["quartet"]), []).append(t)
    e_sin = np.zeros(ang.shape[0]); e_cos = np.zeros(ang.shape[0]); matched = 0
    e_sin_exact = np.zeros(ang.shape[0])
    for j, quad in enumerate(inst):
        fwd, rev = key(types, quad)
        tt = tmap.get(norm(fwd)) or tmap.get(norm(rev))
        if tt is None: continue
        matched += 1
        phi = np.radians(ang[:, j])
        # exact-node version of this instance's angle: the instance is NOT a
        # driven dihedral in general, so only driven ones have exact targets.
        for t in tt:
            if (t["n"]*step) % 180.0 < 1e-9 or abs((t["n"]*step) % 180.0 - 180.0) < 1e-9:
                a = t["pk"]/t["idivf"]
                e_sin += a*math.sin(math.radians(t["phase"]))*np.sin(t["n"]*phi)
                e_cos += a*math.cos(math.radians(t["phase"]))*np.cos(t["n"]*phi)
    ok = z["ok"].astype(bool)
    rec = dict(frcmod=frc, step=step, n_aliased_terms=len(aliased),
               n_instances=len(inst), n_instances_matched=matched,
               sine_part_rms_kcal=float(np.sqrt((e_sin[ok]**2).mean())),
               sine_part_range_kcal=float(e_sin[ok].max()-e_sin[ok].min()),
               sine_part_max_abs_kcal=float(np.abs(e_sin[ok]).max()),
               cos_part_range_kcal=float(e_cos[ok].max()-e_cos[ok].min()),
               sum_abs_pk_sin_amp=float(sum(abs(t["pk"])/t["idivf"]*abs(math.sin(math.radians(t["phase"]))) for t in aliased)),
               max_achieved_offset_deg=float(np.abs(((ang - 0)*0).max())))
    out[frc] = rec
    print(f"{frc}")
    print(f"   aliased terms={rec['n_aliased_terms']}  instances matched={matched}/{len(inst)}")
    print(f"   SINE half of the aliased terms, over the real achieved angles:")
    print(f"     RMS = {rec['sine_part_rms_kcal']:.6f} kcal/mol   range = {rec['sine_part_range_kcal']:.6f}   max|.| = {rec['sine_part_max_abs_kcal']:.6f}")
    print(f"   COSINE half of the same terms: range = {rec['cos_part_range_kcal']:.4f}")
    print(f"   sum PK|sin PHASE| (the report's metric) = {rec['sum_abs_pk_sin_amp']:.4f}")
    print()
json.dump(out, open("audit/data/M1b_sine_content_on_grid.json","w"), indent=1)
