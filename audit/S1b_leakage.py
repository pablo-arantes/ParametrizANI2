"""S1b: the no-leakage claim, re-tested and then pushed harder.

Claim: "No leakage, asserted three ways including poisoning every held-out
energy and checking the fitted `pk`/`phase` are bit-identical."

Test 1 (their test, extended): poison every held-out energy on a REAL
molecule in the SHARED design mode that ships (their test is on a synthetic
surface in nominal mode) and check pk/phase are bit-identical. Poison is
applied in the grid arrays, upstream of the draw, so the whole pipeline runs
on the poisoned data.

Test 2: does the poison move the STOPPING DECISION? (it must, and it must
move it only through the reserve's score, never through the fit.)

Test 3: the leak channel their guard cannot see -- `ActiveLoop._hint_for`
picks the nearest ALREADY-COMPUTED point's geometry as the warm start for a
new point, with no regard for whether that point is in the reserve. Shown by
code inspection plus a count of how often the nearest neighbour of a
training target is a reserved point.
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, settings as mk_settings, blocks_from
from parametrizani2 import fitting
from parametrizani2.driver import HeldOutSettings, HeldOutSplit
from parametrizani2.types import periodic_distance
import audit.S1_stopping as S1
warnings.filterwarnings("ignore")

out = {}
for name, mode in [("butanol", "shared"), ("butanol", "nominal"), ("ccssco", "shared")]:
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    hs = HeldOutSettings()
    split = HeldOutSplit(hs)
    order = S1.draw_order(g, 0, 240, "grid-random")
    held_mask = np.array([split.is_heldout(i) for i in range(order.size)])
    tr, he = order[~held_mask], order[held_mask]
    st = mk_settings(design_mode=mode, angle_source="mm", ridge_auto=False, ridge=0.0)

    data, _, _ = make_data(g, tr, mode, inst, tab)
    clean = fitting.fit(data, st)

    # poison IN THE GRID ARRAYS, upstream of everything
    g2 = Grid(name, zeroing="type", with_geoms=True)
    g2.a["e_ref"] = np.asarray(g2.a["e_ref"], float).copy()
    g2.a["e_mm"] = np.asarray(g2.a["e_mm"], float).copy()
    rng = np.random.default_rng(777)
    g2.a["e_ref"][he] += rng.normal(0, 1e6, he.size)
    g2.a["e_mm"][he] -= rng.normal(0, 7.5e5, he.size)
    data2, _, _ = make_data(g2, tr, mode, inst, tab)
    dirty = fitting.fit(data2, st)

    identical = (dirty.rmse_train == clean.rmse_train
                 and set(dirty.parameter_sets) == set(clean.parameter_sets))
    maxdiff = 0.0
    for k, ps in clean.parameter_sets.items():
        got = dirty.parameter_sets[k]
        if [t.periodicity for t in got.terms] != [t.periodicity for t in ps.terms]:
            identical = False; continue
        for a, b in zip(ps.terms, got.terms):
            maxdiff = max(maxdiff, abs(a.pk - b.pk), abs(a.phase - b.phase))
            if a.pk != b.pk or a.phase != b.phase:
                identical = False
    ho_clean = S1.heldout_rmse_mine(g, clean, mode, inst, tab, tr, he)
    ho_dirty = S1.heldout_rmse_mine(g2, dirty, mode, inst, tab, tr, he)
    out[f"{name}/{mode}"] = dict(
        n_train=int(tr.size), n_heldout=int(he.size),
        bit_identical=bool(identical), max_abs_param_diff=float(maxdiff),
        heldout_rmse_clean=ho_clean, heldout_rmse_poisoned=ho_dirty,
        poison_visible_on_reserve=bool(abs(ho_dirty - ho_clean) > 1.0))
    print(f"{name}/{mode:8s} n_train={tr.size} n_held={he.size}  "
          f"bit-identical={identical} (max |dparam|={maxdiff:g})  "
          f"heldout RMSE {ho_clean:.4f} -> {ho_dirty:.4g}")

# --- test 3: how often is a training target's nearest computed neighbour a
#     reserved point?  That is the warm-start-hint leak channel.
hint = {}
for name in ["butanol", "ccssco"]:
    g = Grid(name, zeroing="type", with_geoms=False)
    split = HeldOutSplit(HeldOutSettings())
    order = S1.draw_order(g, 0, 240, "grid-random")
    targ = np.asarray(g.a["target"], float)[order]
    held = np.array([split.is_heldout(i) for i in range(order.size)])
    n_from_reserve = 0; n_train_pts = 0
    for i in range(1, order.size):
        if held[i]:
            continue           # a reserved point's own hint
        n_train_pts += 1
        dists = [periodic_distance(tuple(targ[j]), tuple(targ[i])) for j in range(i)]
        j = int(np.argmin(dists))
        if held[j]:
            n_from_reserve += 1
    hint[name] = dict(n_training_points=n_train_pts,
                      n_whose_nearest_computed_neighbour_is_reserved=n_from_reserve,
                      fraction=n_from_reserve / max(1, n_train_pts))
    print(f"{name}: {n_from_reserve}/{n_train_pts} "
          f"({100*n_from_reserve/max(1,n_train_pts):.1f}%) training points would take "
          f"their warm-start geometry from a RESERVED point under "
          f"ActiveLoopSettings(use_warm_start_hint=True)")
out["warm_start_hint_channel"] = hint
json.dump(out, open("audit/data/S1b_leakage.json", "w"), indent=2)
