"""Markdown tables generated straight from the benchmark JSON.

``python -m benchmarks.conformer_bench.tables --work work/conformer_bench``
prints every table that appears in ``reports/conformer_benchmark.md``, so the
report can be regenerated from the data instead of hand-copied.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np

_LABEL = {
    "rdkit_seq": "(a) RDKit sequential",
    "rdkit_seq_v1pos": "(a) + v1 position constraints",
    "warm_mm": "(b) warm start, MM-driven",
    "warm_rdkit": "(b) warm start, RDKit twist",
    "warm_ase_a4": "(b) warm start, ASE a4-only (v1-dev)",
}
_ORDER = list(_LABEL)


def _f(x, n=3, nan="--"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return nan
    if not np.isfinite(v):
        return nan
    return f"{v:.{n}f}"


def _e(x, n=1, nan="--"):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return nan
    if not np.isfinite(v):
        return nan
    return f"{v:.{n}e}"


def table_accuracy(summaries: List[Dict]) -> str:
    out = ["| system | d | strategy | mean | median | p95 | max | MM-side median | MM-side p95 |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        for k in [x for x in _ORDER if x in s["per_strategy"]]:
            v = s["per_strategy"][k]
            out.append(
                f"| {s['system']} | {s['d']} | {_LABEL[k]} | {_e(v['err_mean'])} | "
                f"{_e(v['err_median'])} | {_e(v['err_p95'])} | {_e(v['err_max'])} | "
                f"{_f(v.get('mm_err_median'), 2)} | {_f(v.get('mm_err_p95'), 2)} |")
    return "\n".join(out)


def table_failures(summaries: List[Dict]) -> str:
    out = ["| system | strategy | points | ok | failure rate | causes |",
           "|---|---|---|---|---|---|"]
    for s in summaries:
        for k in [x for x in _ORDER if x in s["per_strategy"]]:
            v = s["per_strategy"][k]
            causes = ", ".join(f"`{c}`: {n}" for c, n in v["failure_causes"].items()) or "--"
            out.append(f"| {s['system']} | {_LABEL[k]} | {v['n_points']} | {v['n_ok']} | "
                       f"{_f(1 - v['success_rate'], 3)} | {causes} |")
    return "\n".join(out)


def table_hysteresis(summaries: List[Dict]) -> str:
    out = ["| system | d | strategy | E_ref median | E_ref p95 | E_ref max | "
           "E_MM median | E_MM p95 | delta median | delta p95 | delta max | groups |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        for k in [x for x in _ORDER if x in s["per_strategy"]]:
            v = s["per_strategy"][k]
            out.append(
                f"| {s['system']} | {s['d']} | {_LABEL[k]} | "
                f"{_f(v['hyst_ref_median'])} | {_f(v['hyst_ref_p95'])} | "
                f"{_f(v['hyst_ref_max'])} | {_f(v.get('hyst_mm_median'))} | "
                f"{_f(v.get('hyst_mm_p95'))} | {_f(v['hyst_delta_median'])} | "
                f"{_f(v['hyst_delta_p95'])} | {_f(v['hyst_delta_max'])} | "
                f"{v['n_hyst_groups']} |")
    return "\n".join(out)


def table_branch(summaries: List[Dict]) -> str:
    out = ["| system | strategy | single start: mean above best | p95 | max | "
           "best-of-4 (c): mean above best | max |",
           "|---|---|---|---|---|---|---|"]
    for s in summaries:
        for k in [x for x in _ORDER if x in s["per_strategy"]]:
            v = s["per_strategy"][k]
            out.append(f"| {s['system']} | {_LABEL[k]} | {_f(v.get('e_above_best_mean'))} | "
                       f"{_f(v.get('e_above_best_p95'))} | {_f(v.get('e_above_best_max'))} | "
                       f"{_f(v.get('ms_above_best_mean'))} | "
                       f"{_f(v.get('ms_above_best_max'))} |")
    return "\n".join(out)


def table_time(summaries: List[Dict]) -> str:
    out = ["| system | strategy | mean (s) | median (s) | p95 (s) | mean warm-start gap (deg) |",
           "|---|---|---|---|---|---|"]
    for s in summaries:
        for k in [x for x in _ORDER if x in s["per_strategy"]]:
            v = s["per_strategy"][k]
            out.append(f"| {s['system']} | {_LABEL[k]} | {_f(v['time_mean'], 2)} | "
                       f"{_f(v['time_median'], 2)} | {_f(v['time_p95'], 2)} | "
                       f"{_f(v.get('mean_start_distance'), 1)} |")
    return "\n".join(out)


def table_policies(summaries: List[Dict]) -> str:
    out = ["| system | policy | ref opts per point | targets covered | "
           "mean gap to best branch | sd | p95 | max | fraction on the best branch |",
           "|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        for label, v in s.get("policies", {}).items():
            out.append(f"| {s['system']} | {label} | {v['cost']} | "
                       f"{v['coverage']}/{v['n_targets']} | {_f(v['gap_mean'])} | "
                       f"{_f(v['gap_sd'])} | {_f(v['gap_p95'])} | {_f(v['gap_max'])} | "
                       f"{_f(v['frac_on_best_branch'], 2)} |")
    return "\n".join(out)


def table_setdihedral(reps: List[Dict]) -> str:
    out = ["| system | same central bond | other driven torsions | other acyclic bonds | "
           "other ring bonds | bond lengths (A) | vs requested target | spread over d! orders | "
           "RMSD over orders (A) | ring refusals |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in reps:
        out.append(
            f"| {r['system']} | {_e(r['max_change_same_bond'])} | "
            f"{_e(r['max_change_other_driven'])} | "
            f"{_e(r['max_change_other_bond_acyclic'])} | "
            f"{_e(r['max_change_other_bond_ring'])} | "
            f"{_e(r['max_bond_length_change'])} | {_e(r['max_target_error'])} | "
            f"{_e(r['max_order_spread_angle'])} | {_e(r['max_order_spread_rmsd'])} | "
            f"{len(r['ring_exceptions'])} |")
    return "\n".join(out)


def table_pull(pull: List[Dict]) -> str:
    out = ["| system | initial offset (deg) | reference opt succeeded | reason | BFGS steps | E (kcal/mol) |",
           "|---|---|---|---|---|---|"]
    for r in pull:
        out.append(f"| {r['system']} | {r['offset']:.0f} | {'yes' if r['ok'] else '**no**'} | "
                   f"`{r['reason'] or 'ok'}` | {r['n_steps']} | {_f(r['e_kcal'], 3)} |")
    return "\n".join(out)


def table_nn(nn: List[Dict]) -> str:
    out = ["| d | N points already computed | mean torus distance | mean max per-torsion gap | "
           "p95 max gap | mean 15-deg steps needed | p95 steps |",
           "|---|---|---|---|---|---|---|"]
    for r in nn:
        out.append(f"| {r['d']} | {r['n_points']} | {_f(r['torus_mean'], 1)} | "
                   f"{_f(r['maxcomp_mean'], 1)} | {_f(r['maxcomp_p95'], 1)} | "
                   f"{_f(r['steps_mean'], 2)} | {_f(r['steps_p95'], 1)} |")
    return "\n".join(out)


def table_ring(summary: Dict) -> str:
    out = ["| system / generator | grid nodes | reached | fraction reachable | "
           "generator median err (deg) | p95 err | E_ref range (kcal/mol) | p95 above min | top causes |",
           "|---|---|---|---|---|---|---|---|---|"]
    for k, v in summary.items():
        causes = ", ".join(f"`{c}`: {n}" for c, n in list(v["causes"].items())[:3]) or "--"
        out.append(f"| {k} | {v['n']} | {v['n_ok']} | {_f(v['frac_reachable'], 3)} | "
                   f"{_f(v['gen_err_median'], 1)} | {_f(v['gen_err_p95'], 1)} | "
                   f"{_f(v['e_range'], 1)} | {_f(v['e_p95_above_min'], 1)} | {causes} |")
    return "\n".join(out)


def table_td(td: Dict) -> str:
    if not td or not td.get("available"):
        return "_torsiondrive/geomeTRIC not available_"
    out = ["| system | d | grid spacing (deg) | grid points | reference optimizations | "
           "optimizations per point | passes | wall time (s) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in td["runs"]:
        out.append(f"| {r['system']} | {r['d']} | {r['grid_spacing']} | {r['n_grid_points']} | "
                   f"{r['n_optimizations']} | "
                   f"{_f(r['n_optimizations']/max(1,r['n_grid_points']), 2)} | "
                   f"{r['passes']} | {r['wall_time']:.0f} |")
    return "\n".join(out)


def table_ase_vs_rdkit(rows: List[Dict]) -> str:
    out = ["| system | driven torsion | atoms | ASE no-mask: atoms moved | ASE max bond strain | "
           "RDKit: atoms moved | RDKit max bond strain | RMSD between the two (A) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "rdkit_error" in r:
            out.append(f"| {r['system']} | {tuple(r['quartet'])} | {r['n_atoms']} | "
                       f"{r['ase_n_atoms_moved']} | {_f(r['ase_max_bond_strain'], 3)} | "
                       f"refused (ring bond) | -- | -- |")
            continue
        out.append(f"| {r['system']} | {tuple(r['quartet'])} | {r['n_atoms']} | "
                   f"{r['ase_n_atoms_moved']} | {_f(r['ase_max_bond_strain'], 3)} | "
                   f"{r['rdkit_n_atoms_moved']} | {_e(r['rdkit_max_bond_strain'])} | "
                   f"{_f(r['rmsd_ase_vs_rdkit'], 3)} |")
    return "\n".join(out)


def table_anchor_quality(runs: List[Dict]) -> str:
    if not runs:
        return "_not run_"
    out = ["| system | anchor pool | anchors | mean pool E_ref (kcal/mol) | "
           "gap to best branch: mean | sd | max | fraction on the best branch | failures |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        for label, v in r["pools"].items():
            out.append(f"| {r['system']} | {label} | {v['n_anchors']} | "
                       f"{_f(v['pool_e_mean'], 3)} | {_f(v['gap_mean'])} | "
                       f"{_f(v['gap_sd'])} | {_f(v['gap_max'])} | "
                       f"{_f(v['frac_on_best_branch'], 2)} | "
                       f"{v['n_fail']}/{v['n_targets']} |")
    return "\n".join(out)


def table_ring_manifold(mps: List[Dict]) -> str:
    if not mps:
        return "_not run_"
    out = ["| system | converged MMFF conformers | MMFF energy range (kcal/mol) | "
           "driven pair: occupied 30-deg bins | fraction of the torus | "
           "per-axis bins (of 12) | ring-manifold directions for 95% variance (of 12) |",
           "|---|---|---|---|---|---|---|"]
    for m in mps:
        out.append(f"| {m['system']} | {m['n_conf']} | {_f(m['mmff_range'], 1)} | "
                   f"{m['occupied_bins']}/{m['total_bins']} | "
                   f"{_f(m['coverage_frac'], 3)} | {m['marginal_bins']} | "
                   f"{m['n_dims_for_95pct']} |")
    return "\n".join(out)


def table_ring_size(rows: List[Dict]) -> str:
    if not rows:
        return "_not run_"
    out = ["| ring | SMILES | ring size | conformers | MMFF range (kcal/mol) | "
           "occupied 30-deg bins of 144 | fraction of the 2D torus | "
           "within 10 kcal/mol of the best |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['label']} | `{r['smiles']}` | {r['ring_size']} | "
                   f"{r['n_conf']} | {_f(r['mmff_range'], 1)} | "
                   f"{r['occupied']}/{r['total']} | {_f(r['coverage'], 3)} | "
                   f"{_f(r['coverage_within_window'], 3)} |")
    return "\n".join(out)


def table_stereo(sp: Dict) -> str:
    if not sp:
        return "_not run_"
    return (
        f"- molecule: `{sp['smiles']}` ({sp['system']}), "
        f"potential stereocentres {sp['potential_stereocenters']}, "
        f"input CIP {sp['cip_of_input']}\n"
        f"- positive control (geometry mirrored by hand): detected = "
        f"**{sp['mirror_detected']}**, reported as `{sp['mirror_problems']}`\n"
        f"- {sp['n_points']} real points through generate + reference optimization: "
        f"{sp['n_gen_stereo_changed']} generator stereo changes, "
        f"{sp['n_ref_stereo_changed']} post-optimization stereo changes"
    )


def table_noise(nf: List[Dict]) -> str:
    out = ["| system | model dtype | samples | energy spread under rigid motion (kcal/mol) |",
           "|---|---|---|---|"]
    for r in nf:
        out.append(f"| {r['system']} | {r['dtype']} | {r['n']} | {_e(r['spread'])} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work/conformer_bench")
    a = ap.parse_args(argv)
    b = json.load(open(os.path.join(a.work, "bundle.json")))
    s = b.get("summaries", [])
    blocks = [
        ("1. Final dihedral error after the reference optimization (degrees)",
         table_accuracy(s)),
        ("2. Failure rate by cause", table_failures(s)),
        ("3. Energy hysteresis (kcal/mol)", table_hysteresis(s)),
        ("3b. Branch gap: how far above the best branch found", table_branch(s)),
        ("4. Wall time per point", table_time(s)),
        ("Cost vs accuracy of generate-and-keep policies", table_policies(s)),
        ("SetDihedralDeg verification (max |change| in degrees)",
         table_setdihedral(b.get("setdihedral", []))),
        ("Reference-optimizer pull range", table_pull(b.get("pull_range", []))),
        ("ase.Atoms.set_dihedral with no mask vs rdkit SetDihedralDeg",
         table_ase_vs_rdkit(b.get("ase_vs_rdkit", []))),
        ("Reference potential noise floor", table_noise(b.get("noise_floor", []))),
        ("Nearest-neighbour warm-start distance", table_nn(b.get("nn", []))),
        ("Does the warm start inherit its anchor pool's branch?",
         table_anchor_quality(b.get("anchor_quality", []))),
        ("Chirality / stereo check, on a molecule that has a stereocentre",
         table_stereo(b.get("stereo", {}))),
        ("Accessible ring-torsion manifold (no restraints, no driving)",
         table_ring_manifold(b.get("ring_manifold", []))),
        ("Two adjacent endocyclic torsions: reachable fraction of the 2D torus "
         "vs ring size", table_ring_size(b.get("ring_size_scan", []))),
        ("Ring grids under forcing", table_ring(b.get("ring_summary", {}))),
        ("(d) TorsionDrive wavefront propagation", table_td(b.get("td", {}))),
    ]
    for title, body in blocks:
        print(f"\n### {title}\n\n{body}")


if __name__ == "__main__":
    main()
