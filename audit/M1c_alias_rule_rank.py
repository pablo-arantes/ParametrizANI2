"""M1c: verify the project's alias rule by measuring the numerical rank of a
design matrix I build myself, at exact node angles, for d=1 and d=2."""
import json, numpy as np, itertools, os
os.chdir("/Users/pabloarantes/Downloads/ParametrizANI2")

GAFF = (1, 2, 3, 4, 6)
HOPKINS = (1, 2, 3, 4, 5)

def design(step, ns, d=1):
    """columns: constant, then per-dihedral per-n  cos and sin."""
    axis = np.arange(-180.0, 180.0, step)
    nodes = np.array(list(itertools.product(axis, repeat=d)))
    cols = [np.ones(len(nodes))]
    for k in range(d):
        phi = np.radians(nodes[:, k])
        for n in ns:
            cols.append(np.cos(n * phi)); cols.append(np.sin(n * phi))
    A = np.column_stack(cols)
    return A, nodes

def my_rule(step, ns, nmax=None):
    sin0 = [n for n in ns if abs((n*step) % 180.0) < 1e-9 or abs((n*step) % 180.0 - 180.0) < 1e-9]
    cosc = [n for n in ns if abs((n*step) % 360.0) < 1e-9 or abs((n*step) % 360.0 - 360.0) < 1e-9]
    pairs = []
    for i, n in enumerate(ns):
        for m in ns[i+1:]:
            for dd, kind in (((m-n), 'diff'), ((m+n), 'sum')):
                v = (dd*step) % 360.0
                if min(v, 360.0-v) < 1e-9:
                    pairs.append((n, m, kind)); break
    return sin0, cosc, pairs

out = {}
print(f"{'basis':<9}{'step':>6}{'d':>3}{'cols':>6}{'rank':>6}{'full?':>7}  predicted-loss/set  my rule")
for basis, name in ((GAFF, 'gaff'), (HOPKINS, 'hopkins')):
    for step in (5.0, 10.0, 12.0, 15.0, 18.0, 20.0, 24.0, 30.0, 36.0, 40.0, 45.0, 60.0, 72.0, 90.0):
        for d in (1, 2):
            if (360.0/step)**d > 20000: continue
            A, nodes = design(step, basis, d)
            r = int(np.linalg.matrix_rank(A, tol=1e-9*max(A.shape)*np.abs(A).max()))
            sin0, cosc, pairs = my_rule(step, list(basis))
            loss = len(sin0) + len(cosc) + 2*len(pairs)
            full = (r == A.shape[1])
            if d == 1:
                print(f"{name:<9}{step:>6.0f}{d:>3}{A.shape[1]:>6}{r:>6}{str(full):>7}  loss={loss:<3} sin0={sin0} cosconst={cosc} pairs={pairs}")
            out[f"{name}|{step:g}|d{d}"] = dict(ncols=A.shape[1], rank=r, full=full,
                                                predicted_loss_per_set=loss,
                                                observed_loss=A.shape[1]-r,
                                                sin_vanishes=sin0, cos_is_constant=cosc,
                                                collinear_pairs=pairs)
print()
print("d=2 check (loss should be d*predicted_loss_per_set):")
for k, v in out.items():
    if '|d2' in k and not v['full']:
        print(f"  {k:<22} cols={v['ncols']:>3} rank={v['rank']:>3} observed_loss={v['observed_loss']:>2} "
              f"predicted(d*loss)={2*v['predicted_loss_per_set']:>2}")
# coarsest alias-free step, my own computation
cands = [1.,2.,3.,4.,5.,6.,8.,9.,10.,12.,15.,18.,20.,24.,30.,36.,40.,45.,60.,72.,90.,120.,180.]
for basis, name in ((GAFF,'gaff'),(HOPKINS,'hopkins')):
    clean = [h for h in cands if not any(my_rule(h, list(basis)))]
    print(f"\n{name}: my coarsest alias-free step = {max(clean)} deg   (clean list: {clean})")
    out[f"coarsest_{name}"] = max(clean)
    out[f"clean_list_{name}"] = clean
json.dump(out, open("audit/data/M1c_alias_rule_rank.json","w"), indent=1)
