"""S1: the stopping rule at d = 1, 2, 3 -- auditor S's own loop.

Written from scratch. Nothing from benchmarks/** is imported. The two
criteria are re-implemented here from their specifications; the package's
`HeldOutSplit` / `HeldOutMonitor` ARE used, because they are the artifacts
under test (and they are public API).

Arms, all on the same draw sequence per seed:
  corr_change/nominal : the rule DESIGN 5 specifies, re-implemented:
        max change of the exported correction on a 5 deg analytic grid over
        the last k=5 refits < 0.05 kcal/mol, AND the CV plateau
        (best-in-window vs best-before, <= 0.01), window reset on a
        term-set switch.  Nominal mode only (a shared correction has no
        value at an uncomputed node).
  heldout/<mode>      : reserve 1/6 systematically, never fit it, stop when
        min(best in the last `window` eligible refits) is no better than
        min(before) by more than `tol_kcal`.

Two floors are reported for every gap:
  * `floor_unridged`  -- the published floor (ridge_auto off), which is what
    reports/ compare against;
  * `floor_same_reg`  -- the full-grid fit under THE SAME regularisation as
    the arm's own fits, which is the only like-for-like comparison.

Example:
  python audit/S1_stopping.py --molecule butanol --runs 20 --n-max 400
Seeds: sampler seed = run index 0..runs-1. Fold seed = FitSettings.random_state = 0.
"""
import argparse, json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import (Grid, make_data, score_on_grid, floor_settings,
                         settings as mk_settings, blocks_from, centred_rmse)
from parametrizani2 import fitting
from parametrizani2.fitting import amber_correction
from parametrizani2.driver import HeldOutSettings, HeldOutMonitor, HeldOutSplit
from parametrizani2.sampling import Sampler, SamplingSettings

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- draw order
def draw_order(g, seed, n_max, mode):
    """Node indices in sampler draw order; index i of the list has point_id i."""
    lookup = {tuple(np.round(r, 6)): i for i, r in enumerate(np.asarray(g.a["target"], float))}
    s = Sampler(g.d, SamplingSettings(mode=mode, grid_step_deg=float(g.meta["grid_step_deg"]),
                                      seed=int(seed)))
    ok = g.mask()
    out = []
    while len(out) < n_max and not s.exhausted:
        for t in s.next_batch(8):
            i = lookup.get(tuple(np.round(np.asarray(t), 6)))
            if i is None or not ok[i]:
                continue
            out.append(i)
            if len(out) >= n_max:
                break
    return np.asarray(out, int)


# -------------------------------------------------------------- my own scoring
def heldout_rmse_mine(g, res, mode, inst, tab, train_rows, held_rows):
    """RMSE on the reserve, constant taken from the TRAINING residuals."""
    def corr(rows):
        if mode == "shared":
            return amber_correction(res.parameter_sets, blocks_from(inst, tab[rows]))
        ang = np.asarray(g.a["angles_mm"], float)[rows]
        blk = {}
        for i, k in enumerate(g.driven_keys()):
            blk.setdefault(k, []).append(ang[:, i])
        return amber_correction(res.parameter_sets, {k: np.column_stack(v) for k, v in blk.items()})
    er = np.asarray(g.a["e_ref"], float); em = np.asarray(g.a["e_mm"], float)
    rt = er[train_rows] - (em[train_rows] + corr(train_rows))
    shift = float(np.mean(rt))
    rh = er[held_rows] - (em[held_rows] + corr(held_rows)) - shift
    return float(np.sqrt(np.mean(rh ** 2)))


def analytic_grid(d, step=5.0):
    ax = np.arange(-180.0, 180.0, step)
    return np.stack(np.meshgrid(*([ax] * d), indexing="ij"), -1).reshape(-1, d)


def nominal_corr_on_grid(res, keys, grid):
    blk = {}
    for i, k in enumerate(keys):
        blk.setdefault(k, []).append(grid[:, i])
    blk = {k: np.column_stack(v) for k, v in blk.items()}
    present = {k: v for k, v in blk.items() if k in res.parameter_sets}
    if not present:
        return np.zeros(grid.shape[0])
    return np.asarray(amber_correction(res.parameter_sets, present), float)


def terms_sig(res):
    return tuple(sorted((k, tuple(sorted(int(n) for n in v))) for k, v in res.term_sets.items()))


# ------------------------------------------------------------------ one seed
def run_seed(g, inst, tab, seed, n_max, n_min_fit, batch, modes, hs, ridge_on,
             arms, sample_mode, grid5, floors):
    order = draw_order(g, seed, n_max, sample_mode)
    split = HeldOutSplit(hs)
    kw = {} if ridge_on else dict(ridge_auto=False, ridge=0.0)
    rec = {"seed": seed, "n_drawn": int(order.size), "arms": {}}

    # ---- the specified correction-change rule, nominal -------------------
    if "corr" in arms:
        st = mk_settings(design_mode="nominal", angle_source="mm", **kw)
        prev = None; last_terms = None; changes = []; cvs = []
        stop = None; series = []
        for n in range(n_min_fit, order.size + 1, batch):
            rows = order[:n]
            data, _, _ = make_data(g, rows, "nominal", None, None)
            try:
                res = fitting.fit(data, st)
            except Exception:
                continue
            c = nominal_corr_on_grid(res, g.driven_keys(), grid5)
            t = terms_sig(res)
            if last_terms is not None and t != last_terms:
                changes = []           # reset_window_on_term_switch = True
            last_terms = t
            if prev is not None:
                changes.append(float(np.max(np.abs((c - np.mean(c)) - (prev - np.mean(prev))))))
            prev = c
            cvs.append(None if res.rmse_cv is None else float(res.rmse_cv))
            series.append([n, changes[-1] if changes else None])
            corr_ok = len(changes) >= 5 and max(changes[-5:]) <= 0.05
            good = [v for v in cvs if v is not None]
            cv_ok = None
            if len(good) >= 6:
                cv_ok = (min(good[:-5]) - min(good[-5:])) <= 0.01
            if corr_ok and (cv_ok is None or cv_ok):
                full = score_on_grid(g, res, "nominal", inst, tab)
                stop = dict(stop_n=n, rmse_full=full,
                            gap_unridged=full - floors["nominal"]["unridged"],
                            gap_same_reg=full - floors["nominal"]["ridge_on" if ridge_on else "unridged"])
                # the shared shadow: same points, shared mode, at this N
                sst = mk_settings(design_mode="shared", angle_source="mm", **kw)
                sdata, _, _ = make_data(g, rows, "shared", inst, tab)
                sres = fitting.fit(sdata, sst)
                sfull = score_on_grid(g, sres, "shared", inst, tab)
                stop["shared_shadow"] = sfull
                stop["shared_shadow_gap_unridged"] = sfull - floors["shared"]["unridged"]
                stop["shared_shadow_gap_same_reg"] = sfull - floors["shared"]["ridge_on" if ridge_on else "unridged"]
                break
        rec["arms"]["corr_change/nominal"] = dict(stop=stop, n_refits=len(series))

    # ---- the held-out rule ----------------------------------------------
    for mode in modes:
        if f"heldout/{mode}" not in arms and "heldout" not in arms:
            continue
        st = mk_settings(design_mode=mode, angle_source="mm", **kw)
        hm = HeldOutMonitor(hs)
        stop = None; first_elig = None; series = []
        # refits whose reserve is below min_heldout are kept OUT of the
        # plateau history by the monitor, so they cannot change the stop;
        # start where the reserve is complete.  --full-sweep checks this.
        n0 = n_min_fit
        if not FULL_SWEEP:
            need = int(hs.max_heldout) * int(round(1.0 / hs.fraction))
            k = max(0, -(-(need - n_min_fit) // batch))
            n0 = n_min_fit + k * batch
        for n in range(n0, order.size + 1, batch):
            rows = order[:n]
            pid_held = np.array([split.is_heldout(i) for i in range(n)])
            tr, he = rows[~pid_held], rows[pid_held]
            if tr.size == 0:
                continue
            data, _, _ = make_data(g, tr, mode, inst, tab)
            try:
                res = fitting.fit(data, st)
            except Exception:
                continue
            ho = heldout_rmse_mine(g, res, mode, inst, tab, tr, he) if he.size else None
            state = hm.update(ho, n_train=int(tr.size), n_heldout=int(he.size))
            if first_elig is None and state.n_eligible >= hs.window + 1:
                first_elig = n
            series.append([n, int(tr.size), int(he.size), ho])
            if state.converged:
                full = score_on_grid(g, res, mode, inst, tab)
                stop = dict(stop_n=n, n_train=int(tr.size), n_heldout=int(he.size),
                            rmse_full=full,
                            gap_unridged=full - floors[mode]["unridged"],
                            gap_same_reg=full - floors[mode]["ridge_on" if ridge_on else "unridged"],
                            rmse_heldout=ho)
                break
        rec["arms"][f"heldout/{mode}"] = dict(stop=stop, first_eligible_n=first_elig,
                                              n_refits=len(series), series=series)
    return rec


FULL_SWEEP = False

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--n-max", type=int, default=None)
    ap.add_argument("--modes", nargs="+", default=["nominal", "shared"])
    ap.add_argument("--arms", nargs="+", default=["corr", "heldout"])
    ap.add_argument("--ridge-on", action="store_true",
                    help="use the SHIPPED FitSettings (ridge_auto=True)")
    ap.add_argument("--sample-mode", default="grid-random")
    ap.add_argument("--full-sweep", action="store_true",
                    help="refit from n_min_fit instead of from a complete reserve")
    ap.add_argument("--min-heldout", type=int, default=None)
    ap.add_argument("--max-heldout", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--cv-tol", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    FULL_SWEEP = a.full_sweep

    g = Grid(a.molecule, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    over = {k: v for k, v in (("fraction", a.fraction), ("window", a.window),
                              ("min_heldout", a.min_heldout),
                              ("max_heldout", a.max_heldout)) if v is not None}
    hs = HeldOutSettings(**over)
    kwcv = {} if a.cv_tol is None else dict(cv_tol=a.cv_tol)
    floors = {}
    for mode in ("nominal", "shared"):
        floors[mode] = {}
        for lbl, kw in (("unridged", dict(ridge_auto=False, ridge=0.0)), ("ridge_on", {})):
            st = mk_settings(design_mode=mode, angle_source="mm", **kw, **kwcv)
            d0, _, _ = make_data(g, None, mode, inst, tab)
            r0 = fitting.fit(d0, st)
            floors[mode][lbl] = score_on_grid(g, r0, mode, inst, tab)
    n_max = a.n_max or {1: 36, 2: 400, 3: 480}[g.d]
    batch = max(1, g.d)
    n_min_fit = 2 * g.d + 4
    print(f"# {a.molecule} d={g.d} runs={a.runs} n_max={n_max} batch={batch} "
          f"n_min_fit={n_min_fit} sample={a.sample_mode} ridge_on={a.ridge_on} "
          f"cv_tol={'shipped 1e-4' if a.cv_tol is None else a.cv_tol}")
    print(f"# HeldOutSplit: {HeldOutSplit(hs).state()}")
    print(f"# floors: {json.dumps({k: {kk: round(vv,4) for kk,vv in v.items()} for k,v in floors.items()})}")
    grid5 = analytic_grid(g.d, 5.0) if "corr" in a.arms else None

    recs = []
    t0 = time.time()
    for s in range(a.runs):
        recs.append(run_seed(g, inst, tab, s, n_max, n_min_fit, batch, a.modes,
                             hs, a.ridge_on, a.arms, a.sample_mode, grid5, floors))
        print(f"  seed {s}: " + "  ".join(
            f"{k}={'-' if v['stop'] is None else v['stop']['stop_n']}"
            for k, v in recs[-1]["arms"].items()) + f"   ({time.time()-t0:.0f}s)", flush=True)

    summ = {"molecule": a.molecule, "d": g.d, "runs": a.runs, "n_max": n_max,
            "batch": batch, "n_min_fit": n_min_fit, "sample_mode": a.sample_mode,
            "ridge_on": a.ridge_on, "cv_tol": a.cv_tol,
            "heldout_settings": HeldOutSplit(hs).state(), "floors": floors,
            "arms": {}, "runs_raw": recs}
    for arm in sorted({k for r in recs for k in r["arms"]}):
        got = [r["arms"][arm] for r in recs if arm in r["arms"]]
        fired = [x["stop"] for x in got if x["stop"] is not None]
        fe = [x.get("first_eligible_n") for x in got if x.get("first_eligible_n")]
        def q(key):
            v = [f[key] for f in fired if f.get(key) is not None]
            if not v: return None
            a_ = np.asarray(v, float)
            return dict(n=len(v), median=float(np.median(a_)), q1=float(np.percentile(a_,25)),
                        q3=float(np.percentile(a_,75)), min=float(a_.min()), max=float(a_.max()),
                        mean=float(a_.mean()))
        summ["arms"][arm] = dict(
            n_fired=len(fired), n_runs=len(got), stop_n=q("stop_n"),
            gap_unridged=q("gap_unridged"), gap_same_reg=q("gap_same_reg"),
            rmse_full=q("rmse_full"),
            shared_shadow_gap_unridged=q("shared_shadow_gap_unridged"),
            shared_shadow_gap_same_reg=q("shared_shadow_gap_same_reg"),
            first_eligible_n=(None if not fe else dict(min=int(min(fe)), max=int(max(fe)),
                                                       median=float(np.median(fe)))),
            n_stopped_at_first_eligible=sum(
                1 for x in got if x["stop"] is not None and x.get("first_eligible_n")
                and x["stop"]["stop_n"] <= x["first_eligible_n"]))
        m = summ["arms"][arm]
        s_ = m["stop_n"]; gu = m["gap_unridged"]; gs = m["gap_same_reg"]
        stxt = "-" if not s_ else "{:.0f} [{:.0f}-{:.0f}] {:.0f}-{:.0f}".format(
            s_["median"], s_["q1"], s_["q3"], s_["min"], s_["max"])
        gutxt = "-" if not gu else "{:+.4f}".format(gu["median"])
        gstxt = "-" if not gs else "{:+.4f}".format(gs["median"])
        print("  {:22s} {}/{}  stopN={}  gap(published floor)={}  "
              "gap(same-reg floor)={}  1st-elig={}  at-1st={}".format(
                  arm, m["n_fired"], m["n_runs"], stxt, gutxt, gstxt,
                  m["first_eligible_n"], m["n_stopped_at_first_eligible"]))
    path = a.out or f"audit/data/S1_stopping_{a.molecule}.json"
    json.dump(summ, open(path, "w"), indent=2)
    print("->", path)
