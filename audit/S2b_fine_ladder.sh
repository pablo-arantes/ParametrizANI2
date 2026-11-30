#!/bin/zsh
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
while ! grep -q ALLDONE2 audit/data/S23_run2.log; do sleep 20; done
echo "=== S2b: the '6 points saved at d=2' claim, on a ladder fine enough to see 6 points ==="
$PY - <<'PYEOF' 2>/dev/null
import json, os, sys, warnings
sys.path.insert(0, os.getcwd())
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings
from parametrizani2 import fitting
import audit.S1_stopping as S1
warnings.filterwarnings("ignore")
ns = list(range(21, 73, 3))
out = {}
for name, modes in [("butanol", ["nominal", "shared"])]:
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    for mode in modes:
        st = floor_settings(mode)
        d0, _, _ = make_data(g, None, mode, inst, tab)
        floor = score_on_grid(g, fitting.fit(d0, st), mode, inst, tab)
        res = {}
        for sm in ("grid-random", "sobol"):
            reach = []
            for s in range(10):
                o = S1.draw_order(g, s, max(ns), sm)
                hit = None
                for n in ns:
                    if o.size < n: continue
                    dd, _, _ = make_data(g, o[:n], mode, inst, tab)
                    try: r = fitting.fit(dd, st)
                    except Exception: continue
                    if score_on_grid(g, r, mode, inst, tab) <= floor + 0.1:
                        hit = n; break
                reach.append(hit)
            got = [x for x in reach if x]
            res[sm] = dict(reach=reach, n_reached=len(got),
                           median=None if not got else float(np.median(got)))
        saved = (None if res["grid-random"]["median"] is None or res["sobol"]["median"] is None
                 else res["grid-random"]["median"] - res["sobol"]["median"])
        out[f"{name}/{mode}"] = dict(floor=floor, ns=ns, **res, points_saved=saved)
        print(f"{name}/{mode:8s} floor={floor:.4f}  N to reach floor+0.1 (median of 10 seeds): "
              f"grid-random={res['grid-random']['median']} ({res['grid-random']['n_reached']}/10)  "
              f"sobol={res['sobol']['median']} ({res['sobol']['n_reached']}/10)  saved={saved}")
json.dump(out, open("audit/data/S2b_fine_ladder.json", "w"), indent=2)
PYEOF
echo S2BDONE
