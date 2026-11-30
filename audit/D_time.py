"""Time one sweep so the full D2 run can be sized."""
import os
import sys
import time
import warnings

sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import D_lib as L  # noqa: E402

warnings.simplefilter("ignore")
import logging  # noqa: E402
logging.getLogger("parametrizani2.fitting").setLevel(logging.ERROR)

for name, nmax in (("butane", 36), ("butanol", 48), ("ccssco", 56)):
    g = L.load_grid(name)
    pts = L.points_of(g)
    for dm in ("nominal", "shared"):
        st = L.settings_for("gaff", dm)
        blocks = L.blocks_of(g, dm)
        order = L.sample_order(g, "sobol", 0, nmax)
        t0 = time.time()
        for n in range(4, min(nmax, len(order)) + 1):
            res = L.fit_subset(g, pts, order[:n], st)
            m = L.model_of(g, res, blocks)
            g.rmse_full(m)
        dt = time.time() - t0
        print(f"{name:8s} {dm:8s} {nmax - 3:3d} fits in {dt:6.2f}s "
              f"({dt / (nmax - 3) * 1000:6.1f} ms/fit)", flush=True)
