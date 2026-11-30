"""S1c: derive N_min from the shipped settings and check the published arithmetic.

Claim: "the criterion cannot fire before N_min = max_heldout/fraction +
window*batch (196 at d=2 and 204 at d=3)".

N_min is derived here directly from HeldOutSplit/HeldOutMonitor semantics
rather than from the formula, and then compared with the formula.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from parametrizani2.driver import HeldOutSettings, HeldOutSplit, HeldOutMonitor

hs = HeldOutSettings()
split = HeldOutSplit(hs)
out = {"shipped": split.state()}

# the smallest N at which the reserve is complete: scan point_ids
n_complete = None
held = 0
for pid in range(0, 100000):
    if split.is_heldout(pid):
        held += 1
    if held >= hs.max_heldout:
        n_complete = pid + 1          # ids 0..pid drawn => N = pid+1
        break
out["N_reserve_complete"] = n_complete
out["formula_max_heldout_over_fraction"] = hs.max_heldout / hs.fraction

for d in (1, 2, 3):
    batch = max(1, d)
    n_min_fit = 2 * d + 4
    # the refit grid actually visited by the harness: n_min_fit, +batch, ...
    visited = [n for n in range(n_min_fit, 1200, batch)]
    # eligible refits are those with n_heldout >= min_heldout
    eligible = []
    for n in visited:
        h = sum(1 for pid in range(n) if split.is_heldout(pid))
        if h >= hs.min_heldout:
            eligible.append(n)
        if len(eligible) >= hs.window + 1:
            break
    # cross-check with the monitor itself
    mon = HeldOutMonitor(hs)
    fired_at = None
    for n in visited:
        h = sum(1 for pid in range(n) if split.is_heldout(pid))
        st = mon.update(0.5, n_train=n - h, n_heldout=h)   # a perfectly flat curve
        if st.converged:
            fired_at = n
            break
    out[f"d{d}"] = dict(
        batch=batch, n_min_fit=n_min_fit,
        formula=hs.max_heldout / hs.fraction + hs.window * batch,
        first_N_on_refit_grid_with_complete_reserve=eligible[0] if eligible else None,
        earliest_possible_fire_N=eligible[hs.window] if len(eligible) > hs.window else None,
        monitor_fires_at_on_a_flat_curve=fired_at,
    )
    r = out[f"d{d}"]
    print(f"d={d}: batch={batch}, first fit at N={n_min_fit}; reserve complete at N={n_complete}; "
          f"formula says N_min={r['formula']:.0f}; the monitor on a perfectly flat held-out "
          f"curve fires at N={fired_at}  ->  {'MATCH' if fired_at == r['formula'] else 'MISMATCH'}")
json.dump(out, open("audit/data/S1c_nmin.json", "w"), indent=2)
