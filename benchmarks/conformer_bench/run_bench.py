#!/usr/bin/env python
"""Driver for the conformer-generation benchmark.

Run from the repository root with the project environment, e.g.

    PY=/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/python
    $PY -m benchmarks.conformer_bench.run_bench --stage all

Stages (each writes its own JSON into ``--work``, so they can be rerun
independently and the report step just reads them back):

``probes``  SetDihedralDeg verification, FixInternals pull range, reference
            potential noise floor, nearest-neighbour warm-start distances
``main``    the five strategies x systems x targets x starts comparison
``ring``    ring coupling probe + the two coarse 2D ring grids
``td``      TorsionDrive wavefront propagation (strategy (d))
``report``  aggregate everything, write the figures and the markdown tables
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")

MAIN_SYSTEMS = ("butanol", "ssdisulfide", "ring_mixed")
PROBE_SYSTEMS = ("butanol", "ssdisulfide", "ring_mixed", "ring_both")


def _dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, default=lambda o: None)


def stage_probes(work: str) -> Dict:
    from dataclasses import asdict

    from .probes import (ani_noise_floor, ase_vs_rdkit_rotation,
                         measure_pull_range, nearest_neighbour_distances,
                         stereo_probe, verify_set_dihedral)
    from .ring import ring_size_scan
    from .systems import SYSTEMS

    out: Dict[str, object] = {}
    print("[probes] SetDihedralDeg verification")
    sd = []
    for name in PROBE_SYSTEMS:
        rep = verify_set_dihedral(SYSTEMS[name], n_trials=24)
        d = asdict(rep)
        d["rows"] = d["rows"][:5]          # keep the file small
        d["ring_exceptions"] = sorted(set(d["ring_exceptions"]))
        sd.append(d)
        print(f"   {name}: same_bond={rep.max_change_same_bond:.3g} "
              f"other_acyclic={rep.max_change_other_bond_acyclic:.3g} "
              f"other_ring={rep.max_change_other_bond_ring:.3g} "
              f"order_spread={rep.max_order_spread_angle:.3g}")
    out["setdihedral"] = sd

    print("[probes] ase.Atoms.set_dihedral (no mask) vs rdkit SetDihedralDeg")
    av = []
    for name in ("butanol", "ssdisulfide", "ring_mixed"):
        av.extend(ase_vs_rdkit_rotation(SYSTEMS[name]))
    for r in av:
        print(f"   {r['system']} {r['quartet']}: ase moved "
              f"{r['ase_n_atoms_moved']}/{r['n_atoms']} atoms, bond strain "
              f"{r['ase_max_bond_strain']:.3f}; rdkit moved "
              f"{r.get('rdkit_n_atoms_moved', '-')} atoms")
    out["ase_vs_rdkit"] = av

    print("[probes] FixInternals pull range")
    pr = []
    for name in ("butanol", "ssdisulfide"):
        pr.extend(measure_pull_range(SYSTEMS[name]))
    out["pull_range"] = pr

    print("[probes] reference potential noise floor")
    nf = []
    for name in ("butanol", "ring_mixed"):
        for dt in ("float32", "float64"):
            nf.append(ani_noise_floor(SYSTEMS[name], n=8, dtype=dt))
    out["noise_floor"] = nf

    print("[probes] nearest-neighbour warm-start distances")
    nn = []
    for d in (1, 2, 3, 4):
        nn.extend(nearest_neighbour_distances(d, n_points=(20, 40, 60, 80, 120, 200, 400)))
    out["nn"] = nn

    print("[probes] chirality / stereo check on (R)-2-butanol")
    sp = stereo_probe(n_targets=8)
    sp["rows"] = sp["rows"][:4]
    print(f"   stereocentres {sp['potential_stereocenters']}, input CIP "
          f"{sp['cip_of_input']}; mirrored control detected = "
          f"{sp['mirror_detected']} ({sp['mirror_problems']}); "
          f"{sp['n_ref_stereo_changed']}/{sp['n_points']} real points flipped")
    out["stereo"] = sp

    print("[probes] reachable fraction of a 2D torus vs ring size")
    rs = ring_size_scan()
    for r in rs:
        print(f"   {r['label']:32s} ring {r['ring_size']:2d}: "
              f"{r['occupied']}/{r['total']} bins = {r['coverage']:.1%} "
              f"({r['coverage_within_window']:.1%} within 10 kcal/mol)")
    out["ring_size_scan"] = rs

    _dump(out, os.path.join(work, "probes.json"))
    return out


def stage_main(work: str, n_targets: int, n_starts: int, n_anchors: int,
               n_workers: int) -> Dict:
    from .bench import run_system, summarize

    res, summ = [], []
    for name in MAIN_SYSTEMS:
        print(f"[main] {name}")
        r = run_system(name, os.path.join(work, "main"), n_targets=n_targets,
                       n_starts=n_starts, n_anchors=n_anchors, n_workers=n_workers)
        s = summarize(r)
        res.append(dict(system=name, n_rows=len(r["rows"])))
        summ.append(s)
        for k, v in s["per_strategy"].items():
            print(f"   {k:16s} ok={v['n_ok']:3d}/{v['n_points']:3d} "
                  f"hystEref_med={v['hyst_ref_median']:.4f} "
                  f"hystDelta_p95={v['hyst_delta_p95']:.4f} "
                  f"above_best={v['e_above_best_mean']:.3f} "
                  f"t={v['time_mean']:.2f}s")
    out = dict(summaries=summ, meta=res)
    _dump(out, os.path.join(work, "main.json"))
    return out


def stage_ring(work: str, grid_step: float, n_workers: int) -> Dict:
    from .ring import (ring_coupling_probe, ring_grid_study, ring_manifold_probe,
                       summarize_ring)

    print("[ring] accessible-manifold probe (no restraints, no driving)")
    mps = []
    for name in ("ring_both", "ring_mixed"):
        mp = ring_manifold_probe(name, n_conf=600)
        mps.append(mp)
        print(f"   {name}: {mp['n_conf']} MMFF conformers spanning "
              f"{mp['mmff_range']:.1f} kcal/mol; the driven pair occupies "
              f"{mp['occupied_bins']}/{mp['total_bins']} 30-deg bins "
              f"({mp['coverage_frac']:.1%} of the torus); per-axis bins "
              f"{mp['marginal_bins']} of {mp['n_bins_per_axis']}; ring manifold "
              f"needs {mp['n_dims_for_95pct']} of 12 directions for 95% variance")

    print("[ring] coupling probe: drive one endocyclic torsion, watch the rest")
    cp = ring_coupling_probe("ring_both", work_dir=os.path.join(work, "ring"))
    print(f"   driven {cp['driven']}; max |corr| with another ring torsion = "
          f"{cp['max_abs_corr_other']:.2f}; worst |achieved-target| over the "
          f"sweep = {cp['max_target_err']:.1f} deg")
    print("[ring] 2D grids")
    rg = ring_grid_study(work_dir=os.path.join(work, "ring"), grid_step=grid_step,
                         n_workers=n_workers)
    sr = summarize_ring(rg)
    for k, v in sr.items():
        print(f"   {k:28s} reachable={v['frac_reachable']:.2f} "
              f"gen_err_med={v['gen_err_median']:.1f} "
              f"E_range={v['e_range']:.1f} kcal/mol")
    out = dict(ring_coupling=cp, ring_grid=rg, ring_summary=sr,
               ring_manifold=mps)
    _dump(out, os.path.join(work, "ring.json"))
    return out


def stage_anchors(work: str) -> Dict:
    """Does the warm start inherit its anchor pool's branch?"""
    from .anchor_quality import compare_pools

    out = []
    for name in ("butanol", "ssdisulfide"):
        print(f"[anchors] {name}")
        r = compare_pools(name, work=work)
        for label, v in r["pools"].items():
            print(f"   {label:24s} gap to best branch: mean {v['gap_mean']:+.3f} "
                  f"sd {v['gap_sd']:.3f} max {v['gap_max']:.3f}; "
                  f"on best branch {v['frac_on_best_branch']:.0%}; "
                  f"pool mean E {v['pool_e_mean']:.3f}")
        out.append(r)
    res = dict(anchor_quality=out)
    _dump(res, os.path.join(work, "anchors.json"))
    return res


def stage_td(work: str, grid_spacing: int) -> Dict:
    from .torsiondrive_bench import available, run_torsiondrive

    if not available():
        print("[td] torsiondrive/geometric not importable - skipping")
        out = dict(available=False)
        _dump(out, os.path.join(work, "td.json"))
        return out
    runs = []
    for name, sp in (("butanol", grid_spacing), ("ssdisulfide", 90)):
        print(f"[td] {name} spacing={sp}")
        r = run_torsiondrive(name, grid_spacing=sp, out_dir=os.path.join(work, "td"))
        r.pop("lowest_energies_kcal", None)
        print(f"   {r['n_optimizations']} optimizations for {r['n_grid_points']} "
              f"grid points ({r['n_optimizations']/max(1,r['n_grid_points']):.2f} per "
              f"point) in {r['wall_time']:.0f}s")
        runs.append(r)
    out = dict(available=True, runs=runs)
    _dump(out, os.path.join(work, "td.json"))
    return out


def _load(work, name):
    p = os.path.join(work, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def stage_report(work: str, figdir: str) -> Dict:
    from .plots import make_all

    bundle = {}
    bundle.update(_load(work, "probes.json"))
    bundle.update(_load(work, "main.json"))
    bundle.update(_load(work, "ring.json"))
    bundle.update(_load(work, "anchors.json"))
    td = _load(work, "td.json")
    if td:
        bundle["td"] = td
    made = make_all(bundle, figdir)
    print("[report] figures:")
    for p in made:
        print("   ", p)
    _dump(bundle, os.path.join(work, "bundle.json"))
    return bundle


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "probes", "main", "ring", "anchors", "td",
                             "report"])
    ap.add_argument("--work", default="work/conformer_bench")
    ap.add_argument("--figdir", default="reports/figures")
    ap.add_argument("--n-targets", type=int, default=24)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--n-anchors", type=int, default=40)
    ap.add_argument("--ring-grid-step", type=float, default=30.0)
    ap.add_argument("--td-spacing", type=int, default=60)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args(argv)

    t0 = time.time()
    if a.stage in ("all", "probes"):
        stage_probes(a.work)
    if a.stage in ("all", "main"):
        stage_main(a.work, a.n_targets, a.n_starts, a.n_anchors, a.workers)
    if a.stage in ("all", "ring"):
        stage_ring(a.work, a.ring_grid_step, a.workers)
    if a.stage in ("all", "anchors"):
        stage_anchors(a.work)
    if a.stage in ("all", "td"):
        stage_td(a.work, a.td_spacing)
    if a.stage in ("all", "report"):
        stage_report(a.work, a.figdir)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
