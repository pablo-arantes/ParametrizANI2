"""S4: the fold-keying defect.

`fitting._fold_indices(n, settings)` permutes `range(n)` with a seeded RNG, so
fold membership is a function of ROW POSITION. Permuting the rows of the
training matrix therefore changes which point lands in which CV fold, which
changes the greedy model selection, which changes the selected model and hence
the full-grid floor.

This measures, per molecule:
  * the floor at the NATURAL row order (= what the harness reproduces, and
    therefore what reports/ quote),
  * the distribution of the floor over `--n-perm` random row permutations,
  * where the natural order sits in that distribution (z-score, rank),
  * how much the SELECTED MODEL moves (number of free parameters, term sets).

Usage:
  python audit/S4_fold_keying.py --molecules butane butanol ccssco acetanilide glycol \
         --n-perm 50 --design-mode shared
Seeds: permutation p uses numpy default_rng(10_000 + p); p = -1 is the natural
(identity) order.
"""
import argparse, json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings, blocks_from
from parametrizani2 import fitting

warnings.filterwarnings("ignore")

QUOTED = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006,
          "acetanilide": 0.7806, "glycol": 0.6545}
PERM_MEAN_REPORTED = {"butane": (0.0146, 0.0058), "butanol": (0.2247, 0.0054),
                      "ccssco": (1.4992, 0.0007), "acetanilide": (0.8805, 0.1050),
                      "glycol": (0.6499, 0.0059)}


def terms_sig(res):
    return {k: sorted(int(n) for n in v) for k, v in sorted(res.term_sets.items())}


def run(name, n_perm, design_mode, extra):
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances() if design_mode == "shared" else None
    tab = g.instance_angle_table(inst, "mm") if design_mode == "shared" else None
    st = floor_settings(design_mode, **extra)
    ok = np.flatnonzero(g.mask())
    recs = []
    for p in range(-1, n_perm):
        if p < 0:
            rows = ok.copy()
        else:
            rows = ok.copy()
            np.random.default_rng(10_000 + p).shuffle(rows)
        data, _, _ = make_data(g, rows, design_mode, inst, tab)
        res = fitting.fit(data, st)
        rmse = score_on_grid(g, res, design_mode, inst, tab)
        recs.append(dict(perm=p, rmse=float(rmse), n_params=int(res.n_params),
                         rmse_train=float(res.rmse_train),
                         rmse_cv=None if res.rmse_cv is None else float(res.rmse_cv),
                         terms=terms_sig(res)))
    nat = recs[0]
    perms = recs[1:]
    vals = np.array([r["rmse"] for r in perms])
    mu, sd = float(vals.mean()), float(vals.std(ddof=1))
    z = (nat["rmse"] - mu) / sd if sd > 0 else float("nan")
    n_better = int(np.sum(vals < nat["rmse"]))
    uniq_models = {json.dumps(r["terms"], sort_keys=True) for r in perms}
    uniq_models_with_nat = uniq_models | {json.dumps(nat["terms"], sort_keys=True)}
    return dict(
        molecule=name, d=g.d, design_mode=design_mode, n_perm=len(perms),
        natural_rmse=nat["rmse"], natural_n_params=nat["n_params"],
        quoted=QUOTED.get(name),
        natural_equals_quoted=(QUOTED.get(name) is not None
                               and abs(nat["rmse"] - QUOTED[name]) < 5e-5),
        perm_mean=mu, perm_sd=sd, perm_min=float(vals.min()),
        perm_max=float(vals.max()), perm_median=float(np.median(vals)),
        z_of_natural=float(z),
        n_perms_better_than_natural=n_better,
        pct_perms_better=100.0 * n_better / len(perms),
        n_params_min=int(min(r["n_params"] for r in perms)),
        n_params_max=int(max(r["n_params"] for r in perms)),
        n_params_natural=nat["n_params"],
        n_distinct_models=len(uniq_models_with_nat),
        natural_model_also_seen_in_perms=(
            json.dumps(nat["terms"], sort_keys=True) in uniq_models),
        reported_perm_mean_sd=PERM_MEAN_REPORTED.get(name),
        records=recs,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecules", nargs="+",
                    default=["butane", "butanol", "ccssco", "acetanilide", "glycol"])
    ap.add_argument("--n-perm", type=int, default=50)
    ap.add_argument("--design-mode", default="shared")
    ap.add_argument("--cv-tol", type=float, default=None)
    ap.add_argument("--out", default="audit/data/S4_fold_keying.json")
    a = ap.parse_args()
    extra = {} if a.cv_tol is None else {"cv_tol": a.cv_tol}
    out = {}
    for nm in a.molecules:
        t0 = time.time()
        r = run(nm, a.n_perm, a.design_mode, extra)
        out[nm] = r
        print(f"{nm:13s} d={r['d']}  natural={r['natural_rmse']:.4f} "
              f"(quoted {r['quoted']}, match={r['natural_equals_quoted']})  "
              f"perm {r['perm_mean']:.4f} +- {r['perm_sd']:.4f}  "
              f"[{r['perm_min']:.4f}, {r['perm_max']:.4f}]  z={r['z_of_natural']:+.2f}  "
              f"better={r['n_perms_better_than_natural']}/{r['n_perm']}  "
              f"nparams {r['n_params_min']}-{r['n_params_max']} (nat {r['n_params_natural']}) "
              f"models={r['n_distinct_models']}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print("->", a.out)
