"""Auditor E's own measuring instruments.

Deliberately independent of ``benchmarks/**`` and ``tests/**``: the grids and
the shipped prmtops are read as *data* (npz / prmtop files), and every fit,
every score and every cost figure is computed here through the documented
``parametrizani2.*`` public API only.

Conventions reproduced on purpose (they are the project's, and the audit is
about whether they are applied symmetrically):

* ``E_model = E_MM + amber_correction(parameter_sets, angle_blocks)``
* every RMSE is **mean-centred** over its own evaluation set (DESIGN 3.3)
* ``nominal`` blocks use the driven dihedrals' achieved angles; ``shared``
  blocks sum over every stored torsion instance of a quartet key.
"""

from __future__ import annotations

import json
import logging
import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(REPO, "benchmarks", "ground_truth")
TOPO = os.path.join(GT, "topology")

from parametrizani2.fitting import (  # noqa: E402
    FitData,
    amber_correction,
    build_fit_data,
    fit,
)
from parametrizani2.topology import canonical_quartet_key  # noqa: E402
from parametrizani2.types import (  # noqa: E402
    DihedralSpec,
    FitSettings,
    SamplePoint,
    TorsionInstance,
)


@contextmanager
def quiet():
    lvl = logging.getLogger("parametrizani2.fitting").level
    logging.getLogger("parametrizani2.fitting").setLevel(logging.ERROR)
    logging.getLogger("parametrizani2.mm").setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.getLogger("parametrizani2.fitting").setLevel(lvl)


# --------------------------------------------------------------------------
# the grid, read straight out of the npz
# --------------------------------------------------------------------------


@dataclass
class Grid:
    name: str
    variant: str
    path: str
    meta: Dict[str, Any]
    arrays: Dict[str, np.ndarray]

    @property
    def d(self) -> int:
        return int(self.meta["d"])

    @property
    def n(self) -> int:
        return int(self.arrays["target"].shape[0])

    @property
    def step_deg(self) -> float:
        return float(self.meta["grid_step_deg"])

    @property
    def n_starts(self) -> int:
        return int(self.meta.get("geometry", {}).get("n_starts") or 1)

    def mask(self) -> np.ndarray:
        return (
            np.asarray(self.arrays["ok"], dtype=bool)
            & np.isfinite(self.arrays["e_ref"])
            & np.isfinite(self.arrays["e_mm"])
        )


def load_grid(name: str, variant: str = "default") -> Grid:
    root = GT if variant in ("default", "multistart") else os.path.join(GT, "singlestart")
    path = os.path.join(root, f"{name}_grid.npz")
    with np.load(path, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta_json").item()))
    return Grid(name=name, variant=variant, path=path, meta=meta, arrays=arrays)


# --------------------------------------------------------------------------
# specs, instances, angle blocks
# --------------------------------------------------------------------------


def specs_of(g: Grid) -> List[DihedralSpec]:
    at = [str(x) for x in g.meta["atom_types"]]
    out = []
    for q, label in zip(g.meta["dihedrals"], g.meta["dihedral_labels"]):
        idx = tuple(int(i) for i in q)
        out.append(DihedralSpec(indices=idx,
                                atom_types=tuple(at[i] for i in idx),
                                name=str(label)))
    return out


def instances_of(g: Grid) -> List[TorsionInstance]:
    at = [str(x) for x in g.meta["atom_types"]]
    driven = {tuple(int(i) for i in q) for q in g.meta["dihedrals"]}
    driven |= {tuple(reversed(q)) for q in list(driven)}
    out = []
    for q in g.meta["instances"]:
        idx = tuple(int(i) for i in q)
        out.append(TorsionInstance(
            indices=idx,
            quartet_key=canonical_quartet_key([at[i] for i in idx]),
            idivf=1, is_driven=idx in driven))
    return out


def blocks_of(g: Grid, design_mode: str, source: str = "mm") -> Dict[str, np.ndarray]:
    """``{quartet_key: (N, k)}`` on **every** node of the grid."""
    if design_mode == "nominal":
        key = {"mm": "angles_mm", "ref": "angles_ref", "target": "target"}[source]
        ang = np.asarray(g.arrays[key], dtype=float)
        acc: Dict[str, List[np.ndarray]] = {}
        for i, s in enumerate(specs_of(g)):
            acc.setdefault(s.quartet_key, []).append(ang[:, i])
        return {k: np.column_stack(v) for k, v in acc.items()}
    if design_mode != "shared":
        raise ValueError(design_mode)
    tab = np.asarray(
        g.arrays[{"mm": "angles_instances_mm", "ref": "angles_instances_ref"}[source]],
        dtype=float)
    acc2: Dict[str, List[np.ndarray]] = {}
    for j, ins in enumerate(instances_of(g)):
        acc2.setdefault(ins.quartet_key, []).append(tab[:, j])
    return {k: np.column_stack(v) for k, v in acc2.items()}


def points_of(g: Grid, rows: Optional[Sequence[int]] = None) -> List[SamplePoint]:
    a = g.arrays
    inst_keys = [int(k) for k in g.meta.get("instance_keys", [])]
    rows = range(g.n) if rows is None else [int(i) for i in rows]
    out = []
    for i in rows:
        row = a["angles_instances_mm"][i]
        inst = {int(k): float(row[j]) for j, k in enumerate(inst_keys)
                if j < row.size and np.isfinite(row[j])}
        out.append(SamplePoint(
            point_id=int(a["point_id"][i]),
            target=tuple(float(x) for x in a["target"][i]),
            e_ref=float(a["e_ref"][i]) if np.isfinite(a["e_ref"][i]) else None,
            angles_ref=tuple(float(x) for x in a["angles_ref"][i]),
            e_mm=float(a["e_mm"][i]) if np.isfinite(a["e_mm"][i]) else None,
            e_mm_restraint=float(a["e_mm_restraint"][i]),
            angles_mm=tuple(float(x) for x in a["angles_mm"][i]),
            angles_instances=inst or None,
            ok=bool(a["ok"][i]), reason=str(a["reason"][i]),
        ))
    return out


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def centred_rmse(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(m) < 2:
        return float("nan")
    da = a[m] - np.mean(a[m])
    db = b[m] - np.mean(b[m])
    return float(np.sqrt(np.mean((da - db) ** 2)))


def model_surface(g: Grid, psets, blocks) -> np.ndarray:
    return np.asarray(g.arrays["e_mm"], dtype=float) + amber_correction(psets, blocks)


def score_on(g: Grid, psets, blocks, eval_mask: np.ndarray) -> float:
    return centred_rmse(np.asarray(g.arrays["e_ref"], dtype=float)[eval_mask],
                        model_surface(g, psets, blocks)[eval_mask])


def gaff2_rmse_on(g: Grid, eval_mask: np.ndarray) -> float:
    m = eval_mask & np.isfinite(g.arrays["e_gaff2"])
    return centred_rmse(np.asarray(g.arrays["e_ref"], dtype=float)[m],
                        np.asarray(g.arrays["e_gaff2"], dtype=float)[m])


def exclude(base_mask: np.ndarray, rows: Sequence[int]) -> np.ndarray:
    m = base_mask.copy()
    if len(rows):
        m[np.asarray(list(rows), dtype=int)] = False
    return m


# --------------------------------------------------------------------------
# fits
# --------------------------------------------------------------------------


def settings(design_mode: str, **kw) -> FitSettings:
    return replace(FitSettings(), design_mode=design_mode,
                   angle_source=kw.pop("angle_source", "mm"), **kw)


def joint_fit(g: Grid, rows: Sequence[int], design_mode: str, **kw):
    st = settings(design_mode, **kw)
    pts = points_of(g, rows)
    with quiet():
        data = build_fit_data(pts, specs_of(g),
                              instances_of(g) if design_mode == "shared" else None, st)
        return fit(data, st)


def joint_fit_points(g: Grid, pts: Sequence[SamplePoint], design_mode: str, **kw):
    st = settings(design_mode, **kw)
    with quiet():
        data = build_fit_data(list(pts), specs_of(g),
                              instances_of(g) if design_mode == "shared" else None, st)
        return fit(data, st)


def restrict(data: FitData, keys: Sequence[str], keep_driven: bool = False) -> FitData:
    keep = [k for k in keys if k in data.angles]
    return FitData(
        angles={k: data.angles[k] for k in keep},
        e_ref=data.e_ref, e_mm=data.e_mm, weights=data.weights,
        atom_types={k: data.atom_types.get(k) for k in keep},
        point_ids=data.point_ids,
        driven_keys=([k for k in data.driven_keys if k in keep]
                     if keep_driven else []),
    )


def key_partition(g: Grid, design_mode: str):
    """Which parameter sets each 1-D scan may identify (the project's rule)."""
    sp = specs_of(g)
    if design_mode == "nominal":
        per = {q: [s.quartet_key] for q, s in enumerate(sp)}
    else:
        inst = instances_of(g)
        per = {}
        for q, spec in enumerate(sp):
            bond = tuple(sorted(spec.central_bond))
            keys: List[str] = []
            for ins in inst:
                if tuple(sorted((ins.indices[1], ins.indices[2]))) != bond:
                    continue
                if ins.quartet_key not in keys:
                    keys.append(ins.quartet_key)
            per[q] = keys
    seen: Dict[str, int] = {}
    contested: List[str] = []
    for q in sorted(per):
        kept = []
        for k in per[q]:
            if k in seen:
                if k not in contested:
                    contested.append(k)
                continue
            seen[k] = q
            kept.append(k)
        per[q] = kept
    return per, contested


def separate_fit(g: Grid, by_dim_points: Dict[int, List[SamplePoint]],
                 design_mode: str, keep_driven: bool = False, **kw):
    """``d`` independent 1-D fits, series added.  Works for any point source."""
    st = settings(design_mode, **kw)
    sp = specs_of(g)
    inst = instances_of(g) if design_mode == "shared" else None
    per, contested = key_partition(g, design_mode)
    merged: Dict[str, Any] = {}
    n_pts = 0
    diag = []
    for q in range(g.d):
        pts = by_dim_points.get(q, [])
        n_pts += len(pts)
        keys = per[q]
        if not keys or not pts:
            continue
        with quiet():
            data = build_fit_data(list(pts), sp, inst, st)
            res = fit(restrict(data, keys, keep_driven=keep_driven), st)
        diag.append({"dim": q, "n": len(pts), "keys": list(keys),
                     "rmse_train": float(res.rmse_train),
                     "rank": int(res.rank), "n_cols": int(res.n_params),
                     "cond": float(res.condition_number),
                     "ridge_used": float(res.ridge_used)})
        for k, ps in res.parameter_sets.items():
            merged[k] = ps
    return {"parameter_sets": merged, "n_points": n_pts,
            "contested_keys": contested, "per_scan": diag,
            "keys_per_scan": {str(k): v for k, v in per.items()}}


# --------------------------------------------------------------------------
# the fixed slice (the published "separate")
# --------------------------------------------------------------------------


def slice_rows(g: Grid, dim: int, slice_at: Sequence[float]) -> np.ndarray:
    t = np.asarray(g.arrays["target"], dtype=float)
    keep = np.ones(t.shape[0], dtype=bool)
    for k in range(g.d):
        if k == dim:
            continue
        keep &= np.isclose(t[:, k], slice_at[k], atol=1e-6)
    return np.flatnonzero(keep & g.mask())


def slice_node_set(g: Grid, slice_at: Sequence[float]) -> np.ndarray:
    idx: List[int] = []
    for dim in range(g.d):
        idx.extend(int(i) for i in slice_rows(g, dim, slice_at))
    return np.array(sorted(set(idx)), dtype=int)


def minimum_slice(g: Grid) -> List[float]:
    usable = np.flatnonzero(g.mask())
    best = usable[int(np.argmin(np.asarray(g.arrays["e_ref"])[usable]))]
    return [float(x) for x in np.asarray(g.arrays["target"], dtype=float)[best]]


# --------------------------------------------------------------------------
# relaxed-scan records -> SamplePoints (the scan JSONs are data)
# --------------------------------------------------------------------------


def select_starts(scans: Dict[str, Any], rule: str = "lowest_e_ref",
                  max_starts: Optional[int] = None):
    pools: Dict[Any, List[Dict]] = {}
    for rec in scans["records"]:
        if not rec.get("ok"):
            continue
        if max_starts is not None and int(rec["start"]) >= int(max_starts):
            continue
        if rule == "first" and int(rec["start"]) != 0:
            continue
        pools.setdefault((int(rec["dim"]), float(rec["angle"])), []).append(rec)
    origin = np.asarray(scans["slice_origin"], dtype=float)

    def drift(rec):
        from parametrizani2.types import wrap_deg
        got = np.asarray(rec["angles_all_mm"], dtype=float)
        keep = [j for j in range(got.size) if j != int(rec["dim"])]
        if not keep:
            return 0.0
        return float(np.max(np.abs(wrap_deg(got[keep] - origin[keep]))))

    keyf = drift if rule == "in_basin" else (lambda r: float(r["e_ref"]))
    return {k: min(v, key=keyf) for k, v in pools.items()}


def scan_points(scans: Dict[str, Any], rule: str = "lowest_e_ref",
                max_starts: Optional[int] = None) -> Dict[int, List[SamplePoint]]:
    chosen = select_starts(scans, rule=rule, max_starts=max_starts)
    out: Dict[int, List[SamplePoint]] = {}
    pid = 0
    for (dim, angle), rec in sorted(chosen.items()):
        inst = {i: float(v) for i, v in enumerate(rec["angles_instances_mm"])
                if np.isfinite(v)}
        out.setdefault(dim, []).append(SamplePoint(
            point_id=pid, target=tuple(float(x) for x in rec["angles_all_mm"]),
            e_ref=float(rec["e_ref"]),
            angles_ref=tuple(float(x) for x in rec["angles_all_ref"]),
            e_mm=float(rec["e_mm"]), e_mm_restraint=float(rec["e_mm_restraint"]),
            angles_mm=tuple(float(x) for x in rec["angles_all_mm"]),
            angles_instances=inst, ok=True, strategy="relaxed-1d-scan"))
        pid += 1
    return out
