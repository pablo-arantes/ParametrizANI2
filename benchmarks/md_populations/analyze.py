#!/usr/bin/env python
"""Pre-audit item 9: population maps, map distances, and the sampling diagnostics.

    python benchmarks/md_populations/analyze.py --tag T300
    python benchmarks/md_populations/analyze.py --tag T500

The histogram
-------------

A plain 2-D histogram over (C-C-C-C, C-C-C-O) with **15 degree bins**, 24 x 24
= 576 of them, with bin *centres* on the multiples of 15 degrees -- i.e. the
same nodes as the ground-truth grid, so a population map and an energy
surface can be put side by side without re-binning either.

The distances
-------------

Both are symmetric, both are finite when a bin is empty, and neither has a
free parameter -- which is why they are the two reported and why there is no
"other way round" to report:

* **Jensen-Shannon divergence** in bits, ``JSD(p,q) = H((p+q)/2) - (H(p) +
  H(q))/2``, in ``[0, 1]``.  Its square root is a metric.
* **Total-variation distance**, ``TV(p,q) = 0.5 * sum |p_i - q_i|``, in
  ``[0, 1]``: the largest probability difference any event can show.

A Kullback-Leibler divergence *would* be the asymmetric one, and it is not
reported because it is infinite whenever one map has an empty bin where the
other does not -- which happens constantly here -- so it would need a
smoothing constant, and the answer would then depend on that constant.

What makes a distance meaningful: the same-potential null
--------------------------------------------------------

A distance between two under-sampled histograms is never zero even when the
two potentials are identical.  So every cross-potential distance is reported
beside a **null**: the same distance computed between the two independent
halves of the *same* potential's own replica set (velocity seed 0 vs velocity
seed 1, each covering all nine starting rotamers).  A cross-potential
distance that is not comfortably above the nulls is not resolved by this
sample, and the write-up says so.

The converged cross-check that needs no MD
------------------------------------------

The ground-truth grid *is* a 24 x 24 relaxed energy surface for each
potential, so the Boltzmann populations on it can be computed exactly:

    p(phi) ~ exp(-E(phi) / kT)

with ``E`` the relaxed-scan energy, i.e. the populations that infinitely long
MD would approach **under the relaxed-surface approximation** (it drops the
Jacobian and the vibrational entropy of the 13 other degrees of freedom, so
it is not the true population either -- but it carries no sampling error at
all).  Reported next to the MD numbers, this separates "the fitted surface
has the wrong populations" from "the MD did not sample them".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA_DIR = os.path.join(REPO, "reports", "data")
FIG_DIR = os.path.join(REPO, "reports", "figures")

#: histogram bin width, degrees.  Equal to the butanol grid step, so bin
#: centres land on the grid nodes.
BIN_DEG = 15.0
N_BINS = int(round(360.0 / BIN_DEG))

#: kcal/mol per K
R_KCAL = 0.0019872041

#: the three wells of a C-C torsion: name -> centre in degrees
WELLS: Tuple[Tuple[str, float], ...] = (
    ("anti", 180.0),
    ("gauche+", 60.0),
    ("gauche-", -60.0),
)
#: half-width of the *core* of a well, degrees.  A transition is counted only
#: between cores, so jitter across a dividing surface is not mistaken for one.
CORE_HALF_WIDTH_DEG = 30.0

__all__ = [
    "wrap180",
    "bin_centres",
    "histogram2d",
    "jsd_bits",
    "total_variation",
    "well_labels",
    "core_labels",
    "count_transitions",
    "boltzmann_map",
    "marginal",
    "analyze",
]


# ==========================================================================
# small numerics
# ==========================================================================


def wrap180(a: np.ndarray) -> np.ndarray:
    """Wrap degrees into ``[-180, 180)``."""
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def bin_centres() -> np.ndarray:
    """The 24 bin centres: ``-180, -165, ..., 165``."""
    return -180.0 + BIN_DEG * np.arange(N_BINS)


def _bin_index(a: np.ndarray) -> np.ndarray:
    """Which bin each angle falls in, with bin centres on multiples of 15."""
    return (
        np.floor((wrap180(a) + 180.0 + BIN_DEG / 2.0) / BIN_DEG).astype(int) % N_BINS
    )


def histogram2d(angles: np.ndarray, normalize: bool = True) -> np.ndarray:
    """``(N_BINS, N_BINS)`` counts (or probabilities) over ``(phi_0, phi_1)``.

    Row index is ``phi_1`` and column index is ``phi_0``, matching the
    ``(y, x)`` convention :func:`parametrizani2.plots.grid_from_points` uses.
    """
    angles = np.atleast_2d(np.asarray(angles, dtype=float))
    if angles.shape[1] < 2:
        raise ValueError("need two dihedral columns")
    i0 = _bin_index(angles[:, 0])
    i1 = _bin_index(angles[:, 1])
    H = np.zeros((N_BINS, N_BINS), dtype=float)
    np.add.at(H, (i1, i0), 1.0)
    if normalize:
        total = H.sum()
        if total > 0:
            H = H / total
    return H


def marginal(H: np.ndarray, torsion: int) -> np.ndarray:
    """The 1-D population of one torsion, from a 2-D map.

    :func:`histogram2d` returns ``H[i_phi1, i_phi0]`` -- row is the *second*
    torsion, matching ``plots.grid_from_points``' ``Z[y, x]``.  So the
    marginal of torsion ``k`` sums over axis ``k``: ``axis=0`` collapses the
    row index and leaves the column index, which is torsion 0.  Getting this
    backwards swaps the two torsions' marginals, and because both axes have
    24 bins nothing else would notice.
    """
    H = np.asarray(H, dtype=float)
    if H.ndim != 2:
        raise ValueError("need a 2-D map")
    if torsion not in (0, 1):
        raise ValueError(f"torsion must be 0 or 1, got {torsion}")
    return H.sum(axis=torsion)


def _entropy_bits(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float).ravel()
    nz = p > 0
    return float(-np.sum(p[nz] * np.log2(p[nz])))


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits; symmetric, in ``[0, 1]``."""
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    if p.shape != q.shape:
        raise ValueError("maps have different shapes")
    m = 0.5 * (p + q)
    return float(_entropy_bits(m) - 0.5 * (_entropy_bits(p) + _entropy_bits(q)))


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """``0.5 * sum |p - q|``; symmetric, in ``[0, 1]``."""
    p = np.asarray(p, dtype=float).ravel()
    q = np.asarray(q, dtype=float).ravel()
    return float(0.5 * np.sum(np.abs(p - q)))


# ==========================================================================
# wells and transitions
# ==========================================================================


def well_labels(a: np.ndarray) -> np.ndarray:
    """Well index (0 anti, 1 gauche+, 2 gauche-) by nearest centre."""
    a = wrap180(a)
    centres = np.array([c for _, c in WELLS])
    d = np.abs(wrap180(a[..., None] - centres))
    return np.argmin(d, axis=-1)


def core_labels(a: np.ndarray) -> np.ndarray:
    """Well index inside a core, ``-1`` outside every core."""
    a = wrap180(a)
    centres = np.array([c for _, c in WELLS])
    d = np.abs(wrap180(a[..., None] - centres))
    idx = np.argmin(d, axis=-1)
    best = np.take_along_axis(d, idx[..., None], axis=-1)[..., 0]
    return np.where(best <= CORE_HALF_WIDTH_DEG, idx, -1)


def count_transitions(a: np.ndarray) -> Dict[str, int]:
    """Core-to-core well changes along one trajectory of one torsion.

    Frames outside every core are dropped first, so a trajectory rattling
    against a dividing surface contributes nothing.  The raw
    nearest-centre count is reported too, because the difference between the
    two *is* the recrossing noise.
    """
    core = core_labels(np.asarray(a, dtype=float).ravel())
    seq = core[core >= 0]
    n_core = int(np.sum(seq[1:] != seq[:-1])) if seq.size > 1 else 0
    raw = well_labels(np.asarray(a, dtype=float).ravel())
    n_raw = int(np.sum(raw[1:] != raw[:-1])) if raw.size > 1 else 0
    return {
        "core_to_core": n_core,
        "nearest_centre": n_raw,
        "frames_in_core": int(seq.size),
        "frames": int(core.size),
    }


# ==========================================================================
# Boltzmann populations on the relaxed grid
# ==========================================================================


def boltzmann_map(
    target: np.ndarray, energies: np.ndarray, temperature_K: float,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Populations ``~ exp(-E/kT)`` binned exactly like :func:`histogram2d`."""
    target = np.atleast_2d(np.asarray(target, dtype=float))
    e = np.asarray(energies, dtype=float)
    keep = np.isfinite(e) if mask is None else (mask & np.isfinite(e))
    e = e[keep]
    t = target[keep]
    w = np.exp(-(e - np.min(e)) / (R_KCAL * float(temperature_K)))
    H = np.zeros((N_BINS, N_BINS), dtype=float)
    np.add.at(H, (_bin_index(t[:, 1]), _bin_index(t[:, 0])), w)
    return H / H.sum()


def _grid_surfaces(name: str) -> Dict[str, Any]:
    """``{potential: energy on the 576 grid nodes}`` plus the targets."""
    from parametrizani2.fitting import amber_correction
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.md_populations.forcefield import nominal_fit, reference_fit
    from benchmarks.validation.gtfit import (
        angle_blocks,
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
    )

    gt, sysinfo, shared_res, shared_rmse = reference_fit(name)
    _, _, nom_res, nom_rmse = nominal_fit(name)
    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    table = measure_instance_angles(gt, instances, side="mm")
    shared_blocks = angle_blocks_for(instances, table)
    nom_blocks = angle_blocks(gt, "nominal", "mm")
    e_mm = np.asarray(gt.e_mm, dtype=float)
    return {
        "target": np.asarray(gt.target, dtype=float),
        "mask": gt.mask(),
        "surfaces": {
            "ani2x": np.asarray(gt.e_ref, dtype=float),
            "gaff2": np.asarray(gt.e_gaff2, dtype=float),
            "fitted": e_mm + amber_correction(shared_res.parameter_sets, shared_blocks),
            "fitted_nominal": e_mm + amber_correction(nom_res.parameter_sets, nom_blocks),
        },
        "rmse_vs_ani": {
            "gaff2": float(gt.gaff2_baseline_rmse()),
            "fitted": float(shared_rmse),
            "fitted_nominal": float(nom_rmse),
        },
    }


# ==========================================================================
# the analysis
# ==========================================================================


def _replica_angles(arrays, potential: str, runs) -> List[Tuple[int, np.ndarray]]:
    out = []
    for r in runs:
        if r["potential"] != potential or not r["ok"]:
            continue
        key = f"angles_{potential}_r{int(r['replica']):02d}"
        if key in arrays:
            out.append((int(r["replica"]), np.asarray(arrays[key], dtype=float)))
    out.sort()
    return out


def _jackknife(
    maps_a: Sequence[np.ndarray], maps_b: Sequence[np.ndarray], fn,
) -> Dict[str, Any]:
    """Delete-one-replica jackknife standard error of ``fn(pooled A, pooled B)``.

    A *bootstrap* would be the obvious choice and is the wrong one here: a
    divergence between two histograms is biased **upward** by resampling with
    replacement, because duplicated replicas cover fewer distinct bins than
    the real sample does.  Measured on the calibration run, the percentile
    interval sat entirely above the point estimate (0.239 with a
    [0.311, 0.782] interval), which is an artefact of the statistic, not
    uncertainty.  The delete-one jackknife never duplicates a replica and so
    does not shrink coverage.
    """
    a = np.asarray(maps_a, dtype=float)
    b = np.asarray(maps_b, dtype=float)
    theta = fn(a.mean(axis=0), b.mean(axis=0))
    loo: List[float] = []
    for i in range(a.shape[0]):
        keep = np.delete(np.arange(a.shape[0]), i)
        loo.append(fn(a[keep].mean(axis=0), b.mean(axis=0)))
    for j in range(b.shape[0]):
        keep = np.delete(np.arange(b.shape[0]), j)
        loo.append(fn(a.mean(axis=0), b[keep].mean(axis=0)))
    arr = np.asarray(loo, dtype=float)
    n = arr.size
    se = float(np.sqrt((n - 1) / n * np.sum((arr - arr.mean()) ** 2)))
    return {
        "value": float(theta),
        "jackknife_se": se,
        "n_leave_one_out": int(n),
        "loo_min": float(arr.min()),
        "loo_max": float(arr.max()),
    }


def _half_split_table(
    maps_a: Sequence[np.ndarray], halves_a: Sequence[int],
    maps_b: Sequence[np.ndarray], halves_b: Sequence[int], fn,
) -> Dict[str, Any]:
    """The four independent cross estimates from the two halves of each side.

    Transparent and assumption-free: half 0 of A against half 0 of B, half 0
    against half 1, and so on.  Their spread is an honest error bar, and
    their mean can be compared directly with the same-potential nulls, which
    are computed from the same halves.
    """
    def pooled(maps, halves, h):
        sel = [m for m, hh in zip(maps, halves) if hh == h]
        return np.mean(sel, axis=0) if sel else None

    vals: Dict[str, float] = {}
    for ha in sorted(set(halves_a)):
        for hb in sorted(set(halves_b)):
            pa, pb = pooled(maps_a, halves_a, ha), pooled(maps_b, halves_b, hb)
            if pa is None or pb is None:
                continue
            vals[f"A{ha}_vs_B{hb}"] = float(fn(pa, pb))
    arr = np.asarray(list(vals.values()), dtype=float)
    return {
        "estimates": vals,
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else float("nan"),
    }


def analyze(
    tag: str = "T300",
    name: str = "butanol",
    data_dir: str = DATA_DIR,
    *,
    with_grid: bool = True,
) -> Dict[str, Any]:
    """Everything the fragment reports, as one JSON-ready dict."""
    npz = os.path.join(data_dir, f"md_populations_{name}_{tag}.npz")
    js = os.path.join(data_dir, f"md_populations_{name}_{tag}_runs.json")
    arrays = np.load(npz)
    with open(js) as fh:
        meta = json.load(fh)
    runs = meta["runs"]
    temperature = float(meta["settings"]["temperature_K"])
    potentials = [p for p in meta["potentials"]]
    labels = meta["dihedral_labels"]

    out: Dict[str, Any] = {
        "molecule": name,
        "tag": tag,
        "temperature_K": temperature,
        "settings": meta["settings"],
        "leg_descriptions": meta["leg_descriptions"],
        "bin_deg": BIN_DEG,
        "n_bins": N_BINS,
        "dihedral_labels": labels,
        "well_definition": {
            "centres_deg": {k: v for k, v in WELLS},
            "core_half_width_deg": CORE_HALF_WIDTH_DEG,
            "assignment": "nearest well centre for populations; core-to-core for transitions",
        },
        "distance_definitions": {
            "jsd_bits": "Jensen-Shannon divergence, base 2, symmetric, in [0,1]",
            "total_variation": "0.5*sum|p-q|, symmetric, in [0,1]",
            "note": (
                "both symmetric, so there is no other way round to report; "
                "KL is omitted because it is infinite on empty bins and would "
                "need an arbitrary smoothing constant"
            ),
        },
        "integration_failures": {},
        "per_potential": {},
        "map_distances": {},
        "nulls": {},
    }

    # ---- which legs could be integrated at all --------------------------
    maps_by_potential: Dict[str, np.ndarray] = {}
    replica_maps: Dict[str, List[np.ndarray]] = {}
    replica_ids: Dict[str, List[int]] = {}
    usable: List[str] = []
    for pot in potentials:
        pot_runs = [r for r in runs if r["potential"] == pot]
        failed = [r for r in pot_runs if not r["ok"]]
        if failed:
            out["integration_failures"][pot] = {
                "n_failed": len(failed),
                "n_total": len(pot_runs),
                "frames_before_failure": [
                    int(r["diagnostics"].get("n_frames", 0)) for r in failed
                ],
                "reasons": sorted({r["reason"] for r in failed}),
            }
        per = _replica_angles(arrays, pot, pot_runs)
        if not per:
            out["per_potential"][pot] = {
                "n_replicas_ok": 0,
                "note": "no replica produced a usable trajectory",
            }
            continue
        usable.append(pot)
        replica_ids[pot] = [r for r, _ in per]
        replica_maps[pot] = [histogram2d(a) for _, a in per]
        maps_by_potential[pot] = np.mean(replica_maps[pot], axis=0)

        # ---- per-potential diagnostics ----------------------------------
        trans = {lab: [] for lab in labels}
        pops = {lab: [] for lab in labels}
        joint = []
        temps = []
        total_ps = 0.0
        for rep, ang in per:
            total_ps += ang.shape[0] * float(meta["settings"]["sample_interval_fs"]) / 1000.0
            w = well_labels(ang)
            for k, lab in enumerate(labels):
                trans[lab].append(count_transitions(ang[:, k]))
                pops[lab].append([float(np.mean(w[:, k] == j)) for j in range(3)])
            jm = np.zeros((3, 3))
            for a_, b_ in zip(w[:, 0], w[:, 1]):
                jm[a_, b_] += 1
            joint.append(jm / max(jm.sum(), 1))
            key = f"temperature_{pot}_r{rep:02d}"
            if key in arrays:
                temps.append(float(np.mean(arrays[key])))
        n_rep = len(per)
        pop_summary = {}
        for k, lab in enumerate(labels):
            arr = np.asarray(pops[lab])
            pop_summary[lab] = {
                name_: {
                    "mean_pct": float(100 * arr[:, j].mean()),
                    "sem_pct": float(100 * arr[:, j].std(ddof=1) / np.sqrt(n_rep)),
                    "sd_over_replicas_pct": float(100 * arr[:, j].std(ddof=1)),
                }
                for j, (name_, _) in enumerate(WELLS)
            }
        jarr = np.asarray(joint)
        out["per_potential"][pot] = {
            "n_replicas_ok": n_rep,
            "total_production_ps": float(total_ps),
            "mean_temperature_K": float(np.mean(temps)) if temps else None,
            "well_populations": pop_summary,
            "joint_well_populations_pct": {
                f"{a}/{b}": {
                    "mean_pct": float(100 * jarr[:, i, j].mean()),
                    "sem_pct": float(
                        100 * jarr[:, i, j].std(ddof=1) / np.sqrt(n_rep)
                    ),
                }
                for i, (a, _) in enumerate(WELLS)
                for j, (b, _) in enumerate(WELLS)
            },
            "transitions": {
                lab: {
                    "core_to_core_total": int(sum(t["core_to_core"] for t in trans[lab])),
                    "core_to_core_per_replica_median": float(
                        np.median([t["core_to_core"] for t in trans[lab]])
                    ),
                    "core_to_core_per_ns": float(
                        sum(t["core_to_core"] for t in trans[lab]) / (total_ps / 1000.0)
                    ),
                    "nearest_centre_total": int(
                        sum(t["nearest_centre"] for t in trans[lab])
                    ),
                    "replicas_with_zero": int(
                        sum(1 for t in trans[lab] if t["core_to_core"] == 0)
                    ),
                    "frames_in_core_pct": float(
                        100 * sum(t["frames_in_core"] for t in trans[lab])
                        / max(sum(t["frames"] for t in trans[lab]), 1)
                    ),
                }
                for lab in labels
            },
            "initialisation_bias": _initialisation_bias(jarr),
        }

    # ---- the same-potential null ----------------------------------------
    seed_index = {
        int(r["replica"]): int(r["velocity_seed_index"]) for r in meta["replicas"]
    }
    for pot in usable:
        halves: Dict[int, List[np.ndarray]] = {}
        for rep, m in zip(replica_ids[pot], replica_maps[pot]):
            halves.setdefault(seed_index.get(rep, 0), []).append(m)
        if len(halves) >= 2:
            keys = sorted(halves)
            a = np.mean(halves[keys[0]], axis=0)
            b = np.mean(halves[keys[1]], axis=0)
            out["nulls"][pot] = {
                "what": (
                    "split-half: velocity seed 0 (all 9 rotamer starts) vs "
                    "velocity seed 1 (the same 9), same potential"
                ),
                "jsd_bits": jsd_bits(a, b),
                "total_variation": total_variation(a, b),
            }
        else:
            # fall back to even/odd replicas
            even = [m for rep, m in zip(replica_ids[pot], replica_maps[pot]) if rep % 2 == 0]
            odd = [m for rep, m in zip(replica_ids[pot], replica_maps[pot]) if rep % 2 == 1]
            if even and odd:
                out["nulls"][pot] = {
                    "what": "split-half: even vs odd replica index, same potential",
                    "jsd_bits": jsd_bits(np.mean(even, axis=0), np.mean(odd, axis=0)),
                    "total_variation": total_variation(
                        np.mean(even, axis=0), np.mean(odd, axis=0)
                    ),
                }

    # ---- cross-potential distances --------------------------------------
    if "ani2x" in maps_by_potential:
        ref = maps_by_potential["ani2x"]
        for pot in usable:
            if pot == "ani2x":
                continue
            d = {
                "jsd_bits": jsd_bits(maps_by_potential[pot], ref),
                "total_variation": total_variation(maps_by_potential[pot], ref),
                "symmetric": True,
            }
            d["jsd_bits_jackknife"] = _jackknife(
                replica_maps[pot], replica_maps["ani2x"], jsd_bits
            )
            d["total_variation_jackknife"] = _jackknife(
                replica_maps[pot], replica_maps["ani2x"], total_variation
            )
            ha = [seed_index.get(r, 0) for r in replica_ids[pot]]
            hb = [seed_index.get(r, 0) for r in replica_ids["ani2x"]]
            d["jsd_bits_half_split"] = _half_split_table(
                replica_maps[pot], ha, replica_maps["ani2x"], hb, jsd_bits
            )
            d["total_variation_half_split"] = _half_split_table(
                replica_maps[pot], ha, replica_maps["ani2x"], hb, total_variation
            )
            # marginals, one per torsion.  The map is indexed ``[phi_1, phi_0]``
            # (row = y = the second torsion), so the marginal of torsion ``k``
            # is obtained by summing over axis ``k``: axis 0 collapses the row
            # index and leaves the column index, which is torsion 0.
            for k, lab in enumerate(labels):
                pm = marginal(maps_by_potential[pot], k)
                rm = marginal(ref, k)
                d[f"marginal_{lab}"] = {
                    "jsd_bits": jsd_bits(pm, rm),
                    "total_variation": total_variation(pm, rm),
                }
            out["map_distances"][f"{pot}_vs_ani2x"] = d

    # ---- block convergence ----------------------------------------------
    out["convergence"] = {
        pot: _block_convergence(maps_by_potential[pot], arrays, pot, runs)
        for pot in usable
    }

    # ---- the converged grid cross-check ----------------------------------
    if with_grid:
        out["grid_boltzmann"] = _grid_boltzmann_block(name, temperature)

    out["maps"] = {
        pot: maps_by_potential[pot].tolist() for pot in usable
    }
    out["bin_centres_deg"] = bin_centres().tolist()
    return out


def _initialisation_bias(jarr: np.ndarray) -> Dict[str, Any]:
    """How far the joint well populations moved off their uniform seeding.

    The 18 replicas seed the nine (well, well) combinations equally, so a
    perfectly non-ergodic run would report 1/9 = 11.1% in every cell.  The
    total-variation distance from that uniform map is therefore a direct
    measure of how much information the dynamics actually added.
    """
    pooled = jarr.mean(axis=0).ravel()
    uniform = np.full(9, 1.0 / 9.0)
    return {
        "uniform_seed_pct": 100.0 / 9.0,
        "tv_from_uniform_seeding": total_variation(pooled, uniform),
        "jsd_bits_from_uniform_seeding": jsd_bits(pooled, uniform),
        "note": (
            "the 9 starting rotamers are seeded equally, so TV near 0 means "
            "the populations are the initial condition, not the potential"
        ),
    }


def _block_convergence(full_map, arrays, pot, runs) -> Dict[str, Any]:
    """JSD between the map from the first ``f`` of each replica and the full map."""
    per = _replica_angles(arrays, pot, [r for r in runs if r["potential"] == pot])
    out = []
    # 1.0 is excluded: the map from all of every replica *is* the full map, so
    # the distance is identically zero and carries no information.
    for frac in (0.125, 0.25, 0.375, 0.5, 0.75):
        maps = []
        for _, ang in per:
            n = max(1, int(round(frac * ang.shape[0])))
            maps.append(histogram2d(ang[:n]))
        partial = np.mean(maps, axis=0)
        out.append(
            {
                "fraction": frac,
                "jsd_bits_vs_full": jsd_bits(partial, full_map),
                "total_variation_vs_full": total_variation(partial, full_map),
            }
        )
    return {
        "what": (
            "map from the first f of every replica, against the map from all "
            "of it; a plateau well below the cross-potential distances is "
            "what convergence would look like"
        ),
        "blocks": out,
    }


def _grid_boltzmann_block(name: str, temperature_K: float) -> Dict[str, Any]:
    g = _grid_surfaces(name)
    maps = {
        pot: boltzmann_map(g["target"], e, temperature_K, g["mask"])
        for pot, e in g["surfaces"].items()
    }
    out: Dict[str, Any] = {
        "what": (
            "exact Boltzmann populations on the 576-node relaxed scan, i.e. "
            "zero sampling error under the relaxed-surface approximation "
            "(no Jacobian, no vibrational entropy of the other 13 dof)"
        ),
        "temperature_K": float(temperature_K),
        "rmse_vs_ani_kcal": g["rmse_vs_ani"],
        "distances_vs_ani2x": {},
        "well_populations_pct": {},
        "maps": {pot: m.tolist() for pot, m in maps.items()},
    }
    for pot, m in maps.items():
        if pot != "ani2x":
            out["distances_vs_ani2x"][pot] = {
                "jsd_bits": jsd_bits(m, maps["ani2x"]),
                "total_variation": total_variation(m, maps["ani2x"]),
            }
        centres = bin_centres()
        lab0 = well_labels(centres)
        pops0 = [float(100 * marginal(m, 0)[lab0 == j].sum()) for j in range(3)]
        pops1 = [float(100 * marginal(m, 1)[lab0 == j].sum()) for j in range(3)]
        out["well_populations_pct"][pot] = {
            "phi0": {nm: pops0[j] for j, (nm, _) in enumerate(WELLS)},
            "phi1": {nm: pops1[j] for j, (nm, _) in enumerate(WELLS)},
        }
    return out


PRETTY = {
    "ani2x": "ANI-2x",
    "gaff2": "default GAFF2",
    "fitted": "fitted (reference `shared`)",
    "fitted_nominal": "fitted (`nominal`)",
}


def markdown_tables(res: Dict[str, Any]) -> str:
    """The fragment's section-6 tables, so they are regenerated not transcribed.

    Printed by ``--markdown``.  Keeping the tables derivable from the stored
    analysis JSON is what makes every number in the write-up rerunnable, which
    is the point of recording the commands at all.
    """
    labels = res["dihedral_labels"]
    out: List[str] = []
    T = res["temperature_K"]
    s = res["settings"]
    out.append(
        f"**{T:.0f} K**, {res['per_potential'].get('ani2x', {}).get('n_replicas_ok', 0)}"
        f" replicas x {s['production_ps']:.0f} ps production "
        f"({s['production_ps'] * 18 / 1000:.2f} ns per potential), "
        f"{BIN_DEG:.0f} deg bins.\n"
    )

    out.append("| potential | replicas ok | mean T (K) | " + " | ".join(
        f"{lab}: core-to-core transitions (per ns)" for lab in labels
    ) + " | replicas with none | TV from uniform seeding |")
    out.append("|---" * (5 + len(labels)) + "|")
    for pot in res["per_potential"]:
        d = res["per_potential"][pot]
        if "transitions" not in d:
            out.append(f"| {PRETTY.get(pot, pot)} | **0** | - | "
                       + " | ".join("-" for _ in labels)
                       + " | - | - |")
            continue
        cells = [
            f"{d['transitions'][lab]['core_to_core_total']} "
            f"({d['transitions'][lab]['core_to_core_per_ns']:.0f}/ns)"
            for lab in labels
        ]
        zero = max(d["transitions"][lab]["replicas_with_zero"] for lab in labels)
        out.append(
            f"| {PRETTY.get(pot, pot)} | {d['n_replicas_ok']} | "
            f"{d['mean_temperature_K']:.1f} | " + " | ".join(cells)
            + f" | {zero} | {d['initialisation_bias']['tv_from_uniform_seeding']:.3f} |"
        )

    out.append("")
    out.append("| pair | JSD (bits) | jackknife SE | half-split mean +- sd | TV | "
               + " | ".join(f"JSD {lab}" for lab in labels) + " |")
    out.append("|---" * (6 + len(labels) - 1) + "|")
    for key, d in res["map_distances"].items():
        jk = d["jsd_bits_jackknife"]
        hs = d["jsd_bits_half_split"]
        out.append(
            f"| {key.replace('_vs_ani2x', '')} vs ANI-2x | {d['jsd_bits']:.4f} | "
            f"{jk['jackknife_se']:.4f} | {hs['mean']:.4f} +- {hs['sd']:.4f} | "
            f"{d['total_variation']:.4f} | "
            + " | ".join(f"{d[f'marginal_{lab}']['jsd_bits']:.4f}" for lab in labels)
            + " |"
        )
    for pot, n in res["nulls"].items():
        out.append(
            f"| **null**: {PRETTY.get(pot, pot)} split-half | "
            f"{n['jsd_bits']:.4f} | - | - | {n['total_variation']:.4f} | "
            + " | ".join("-" for _ in labels) + " |"
        )

    out.append("")
    out.append("| potential | " + " | ".join(
        f"{lab} {nm}" for lab in labels for nm, _ in WELLS
    ) + " |")
    out.append("|---" * (1 + len(labels) * 3) + "|")
    for pot, d in res["per_potential"].items():
        if "well_populations" not in d:
            continue
        cells = []
        for lab in labels:
            for nm, _ in WELLS:
                w = d["well_populations"][lab][nm]
                cells.append(f"{w['mean_pct']:.1f} +- {w['sem_pct']:.1f}")
        out.append(f"| {PRETTY.get(pot, pot)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--tag", default="T300")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument(
        "--markdown", action="store_true",
        help="also print the fragment's section-6 tables",
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    res = analyze(
        args.tag, args.molecule, args.data_dir,
        with_grid=not args.no_grid,
    )
    out = args.out or os.path.join(
        args.data_dir, f"md_populations_{args.molecule}_{args.tag}_analysis.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=2, default=str)
    print(f"wrote {out}")

    # a short human summary
    print(f"\n{args.molecule} {args.tag}  T = {res['temperature_K']:.0f} K")
    for pot, fail in res["integration_failures"].items():
        print(f"  !! {pot}: {fail['n_failed']}/{fail['n_total']} replicas failed")
        for r in fail["reasons"][:2]:
            print(f"     {r}")
    print("  map distances vs ANI-2x (JSD bits / TV):")
    for key, d in res["map_distances"].items():
        jk = d.get("jsd_bits_jackknife", {})
        hs = d.get("jsd_bits_half_split", {})
        print(
            f"    {key:28s} JSD {d['jsd_bits']:.4f} +- {jk.get('jackknife_se', float('nan')):.4f}"
            f" (half-split {hs.get('mean', float('nan')):.4f} +- {hs.get('sd', float('nan')):.4f})"
            f"  TV {d['total_variation']:.4f}"
        )
    print("  same-potential nulls (JSD bits / TV):")
    for pot, d in res["nulls"].items():
        print(f"    {pot:28s} {d['jsd_bits']:.4f}  TV {d['total_variation']:.4f}")
    if "grid_boltzmann" in res:
        print("  converged grid-Boltzmann distances vs ANI-2x:")
        for pot, d in res["grid_boltzmann"]["distances_vs_ani2x"].items():
            print(f"    {pot:28s} {d['jsd_bits']:.4f}  TV {d['total_variation']:.4f}")
    print("  transitions (core-to-core, total / per ns):")
    for pot, d in res["per_potential"].items():
        if "transitions" not in d:
            continue
        bits = "  ".join(
            f"{lab}: {t['core_to_core_total']:4d} ({t['core_to_core_per_ns']:.0f}/ns)"
            for lab, t in d["transitions"].items()
        )
        print(f"    {pot:16s} {bits}")
    if args.markdown:
        print("\n" + markdown_tables(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
