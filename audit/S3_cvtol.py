"""S3: `cv_tol` sensitivity, measured by auditor S.

(a) the full-grid consistent shared floor at cv_tol in {1e-4, 0.01, 0.05};
(b) the SAME at 25 random row permutations, so the claimed cost can be read
    against the row-order noise of the estimate itself (S4);
(c) held-out scoring: fit a draw-order prefix, score on the nodes NOT trained
    on, for each cv_tol, both design modes;
(d) n_folds: k in {2,3,5,10,LOO} on the full-grid fit.
"""
import argparse, json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings, centred_rmse, blocks_from
from parametrizani2 import fitting
from parametrizani2.fitting import amber_correction
import audit.S1_stopping as S1
warnings.filterwarnings("ignore")

CVS = [1e-4, 0.01, 0.05]
BIG_N = {"butane": 24, "butanol": 240, "ccssco": 420, "acetanilide": 96, "glycol": 420}

def heldout_nodes_rmse(g, res, mode, inst, tab, train_rows):
    """RMSE over the usable nodes NOT in train_rows (mean-centred)."""
    ok = np.flatnonzero(g.mask())
    rest = np.setdiff1d(ok, train_rows)
    if mode == "shared":
        corr = amber_correction(res.parameter_sets, blocks_from(inst, tab[rest]))
    else:
        ang = np.asarray(g.a["angles_mm"], float)[rest]
        blk = {}
        for i, k in enumerate(g.driven_keys()):
            blk.setdefault(k, []).append(ang[:, i])
        corr = amber_correction(res.parameter_sets, {k: np.column_stack(v) for k, v in blk.items()})
    model = np.asarray(g.a["e_mm"], float)[rest] + corr
    return centred_rmse(np.asarray(g.a["e_ref"], float)[rest], model), int(rest.size)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecules", nargs="+",
                    default=["butane", "butanol", "ccssco", "acetanilide", "glycol"])
    ap.add_argument("--perms", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="audit/data/S3_cvtol.json")
    a = ap.parse_args()
    out = {"floors": {}, "perm_dists": {}, "heldout": {}, "nfolds": {}}
    for name in a.molecules:
        g = Grid(name, zeroing="type", with_geoms=True)
        inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
        ok = np.flatnonzero(g.mask())
        # (a) + (b)
        for cv in CVS:
            st = floor_settings("shared", cv_tol=cv)
            d0, _, _ = make_data(g, None, "shared", inst, tab)
            r0 = fitting.fit(d0, st)
            f0 = score_on_grid(g, r0, "shared", inst, tab)
            out["floors"][f"{name}/cv{cv:g}"] = dict(rmse=f0, n_params=int(r0.n_params))
            vals = []
            for p in range(a.perms):
                rows = ok.copy(); np.random.default_rng(10_000 + p).shuffle(rows)
                d, _, _ = make_data(g, rows, "shared", inst, tab)
                vals.append(score_on_grid(g, fitting.fit(d, st), "shared", inst, tab))
            v = np.array(vals)
            out["perm_dists"][f"{name}/cv{cv:g}"] = dict(
                natural=f0, mean=float(v.mean()), sd=float(v.std(ddof=1)),
                min=float(v.min()), max=float(v.max()))
            print(f"{name:12s} cv={cv:<7g} floor(natural)={f0:.4f} ({r0.n_params} params)  "
                  f"perms {v.mean():.4f}+-{v.std(ddof=1):.4f} [{v.min():.4f},{v.max():.4f}]", flush=True)
        # (c)
        N = min(BIG_N[name], int(0.75 * ok.size))
        for mode in ("nominal", "shared"):
            for sm in ("grid-random", "sobol"):
                for cv in CVS:
                    st = floor_settings(mode, cv_tol=cv)
                    hs, fs = [], []
                    for s in range(a.seeds):
                        o = S1.draw_order(g, s, N, sm)
                        d, _, _ = make_data(g, o, mode, inst, tab)
                        try:
                            r = fitting.fit(d, st)
                        except Exception:
                            continue
                        ho, nrest = heldout_nodes_rmse(g, r, mode, inst, tab, o)
                        hs.append(ho); fs.append(score_on_grid(g, r, mode, inst, tab))
                    if hs:
                        out["heldout"][f"{name}/{mode}/{sm}/cv{cv:g}"] = dict(
                            N=N, n_seeds=len(hs), heldout_rmse_mean=float(np.mean(hs)),
                            heldout_rmse_sd=float(np.std(hs, ddof=1)) if len(hs) > 1 else 0.0,
                            full_rmse_mean=float(np.mean(fs)))
        # (d)
        # LOO on a 5,832-node grid is 5,832 solves per candidate model and does
        # not finish; it is measured at the project's own sparse N in S3b instead.
        for k in (2, 3, 5, 10, "loo"):
            if k == "loo" and ok.size > 600:
                out["nfolds"][f"{name}/k{k}"] = dict(skipped="LOO not affordable at this grid size; see S3b")
                continue
            kk = int(ok.size) if k == "loo" else k
            st = floor_settings("shared", n_folds=kk)
            d0, _, _ = make_data(g, None, "shared", inst, tab)
            try:
                r = fitting.fit(d0, st)
                out["nfolds"][f"{name}/k{k}"] = dict(
                    rmse=score_on_grid(g, r, "shared", inst, tab), n_params=int(r.n_params))
            except Exception as e:
                out["nfolds"][f"{name}/k{k}"] = dict(error=str(e)[:200])
        print(f"{name:12s} n_folds: " + "  ".join(
            f"k={k}:" + ("skipped" if "rmse" not in out["nfolds"][f"{name}/k{k}"]
                         else f"{out['nfolds'][f'{name}/k{k}']['rmse']:.4f}")
            for k in (2, 3, 5, 10, "loo")), flush=True)
        json.dump(out, open(a.out, "w"), indent=2)
    json.dump(out, open(a.out, "w"), indent=2)
    print("->", a.out)
