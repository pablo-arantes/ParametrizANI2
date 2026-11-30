"""Auditor D's own measuring instrument.

Independent of benchmarks/** and tests/**: the ground-truth NPZ files are read
here with plain numpy (they are *data*), every derived quantity is recomputed
in this file, and the only project code used is the public API
``parametrizani2.{types,fitting,sampling,topology}``.

Metric definition (so a comparison with the reports is like-for-like):
relative-energy RMSE = RMSE after removing the least-squares-optimal additive
constant, i.e. both surfaces mean-centred over the usable nodes.  That is what
``GroundTruthGrid.rmse_against_reference`` does; the definition is reproduced,
not imported.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
GT = os.path.join(REPO, "benchmarks", "ground_truth")

from parametrizani2.types import (  # noqa: E402
    DihedralSpec,
    FitSettings,
    SamplePoint,
    TorsionInstance,
)
from parametrizani2.topology import canonical_quartet_key  # noqa: E402
from parametrizani2 import fitting  # noqa: E402
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402


# ---------------------------------------------------------------- the metric
def centred_rmse(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if not np.any(m):
        return float("nan")
    da = a[m] - a[m].mean()
    db = b[m] - b[m].mean()
    return float(np.sqrt(np.mean((da - db) ** 2)))


# ---------------------------------------------------------------- the grid
@dataclass
class Grid:
    name: str
    root: str
    meta: dict
    target: np.ndarray
    angles_mm: np.ndarray
    angles_inst: np.ndarray
    e_mm: np.ndarray
    e_ref: np.ndarray
    e_gaff2: np.ndarray
    ok: np.ndarray
    inst_quartets: np.ndarray
    e_mm_field: str

    @property
    def d(self) -> int:
        return int(self.meta["d"])

    @property
    def n(self) -> int:
        return int(self.target.shape[0])

    @property
    def step_deg(self) -> float:
        return float(self.meta["grid_step_deg"])

    def mask(self) -> np.ndarray:
        return self.ok & np.isfinite(self.e_ref) & np.isfinite(self.e_mm)

    def gaff2_bar(self) -> float:
        m = self.mask() & np.isfinite(self.e_gaff2)
        return centred_rmse(self.e_ref[m], self.e_gaff2[m])

    def rmse_full(self, model) -> float:
        m = self.mask()
        return centred_rmse(self.e_ref[m], np.asarray(model, float)[m])

    def rmse_on(self, model, idx) -> float:
        """Relative-energy RMSE restricted to the node indices ``idx``."""
        idx = np.asarray(sorted(set(int(i) for i in idx)), dtype=int)
        if idx.size < 2:
            return float("nan")
        return centred_rmse(self.e_ref[idx], np.asarray(model, float)[idx])


def load_grid(name: str, root: str = GT, e_mm_field: str = "grid") -> Grid:
    z = np.load(os.path.join(root, f"{name}_grid.npz"), allow_pickle=True)
    meta = json.loads(str(z["meta_json"].item()))
    e_mm = np.asarray(z["e_mm"], float)
    angles_inst = np.asarray(z["angles_instances_mm"], float)
    if e_mm_field == "type":
        zt = np.load(os.path.join(root, f"{name}_emm_typelevel.npz"),
                     allow_pickle=True)
        e_mm = np.asarray(zt["e_mm"], float)
        angles_inst = np.asarray(zt["angles_instances_mm"], float)
        assert np.array_equal(np.asarray(zt["instance_quartets"]),
                              np.asarray(z["instance_quartets"]))
    elif e_mm_field != "grid":
        raise ValueError(e_mm_field)
    return Grid(
        name=name, root=root, meta=meta,
        target=np.asarray(z["target"], float),
        angles_mm=np.asarray(z["angles_mm"], float),
        angles_inst=angles_inst,
        e_mm=e_mm,
        e_ref=np.asarray(z["e_ref"], float),
        e_gaff2=np.asarray(z["e_gaff2"], float),
        ok=np.asarray(z["ok"], bool),
        inst_quartets=np.asarray(z["instance_quartets"], np.int64),
        e_mm_field=e_mm_field,
    )


# ------------------------------------------------- specs / instances / blocks
def specs_of(g: Grid) -> List[DihedralSpec]:
    at = list(g.meta["atom_types"])
    out = []
    for q, label in zip(g.meta["dihedrals"], g.meta["dihedral_labels"]):
        idx = tuple(int(i) for i in q)
        out.append(DihedralSpec(indices=idx,
                                atom_types=tuple(str(at[i]) for i in idx),
                                name=str(label)))
    return out


def instances_of(g: Grid) -> List[TorsionInstance]:
    """One TorsionInstance per column of ``angles_instances_mm``.

    Keyed off ``instance_quartets`` (the array the grid ships precisely so a
    consumer never has to trust a positional list), not off meta['instances'].
    """
    at = list(g.meta["atom_types"])
    driven = {tuple(int(i) for i in q) for q in g.meta["dihedrals"]}
    driven |= {tuple(reversed(q)) for q in driven}
    out = []
    for row in g.inst_quartets:
        idx = tuple(int(i) for i in row)
        out.append(TorsionInstance(
            indices=idx,
            quartet_key=canonical_quartet_key([str(at[i]) for i in idx]),
            idivf=1, is_driven=idx in driven))
    return out


def blocks_of(g: Grid, design_mode: str) -> Dict[str, np.ndarray]:
    """{quartet_key: (n_nodes, n_cols)} angles on every node of the grid."""
    if design_mode == "nominal":
        acc: Dict[str, List[np.ndarray]] = {}
        for i, s in enumerate(specs_of(g)):
            acc.setdefault(s.quartet_key, []).append(g.angles_mm[:, i])
        return {k: np.column_stack(v) for k, v in acc.items()}
    if design_mode != "shared":
        raise ValueError(design_mode)
    acc2: Dict[str, List[np.ndarray]] = {}
    for j, ins in enumerate(instances_of(g)):
        acc2.setdefault(ins.quartet_key, []).append(g.angles_inst[:, j])
    return {k: np.column_stack(v) for k, v in acc2.items()}


def points_of(g: Grid) -> List[SamplePoint]:
    keys = [int(k) for k in g.meta.get("instance_keys", [])]
    pts = []
    for i in range(g.n):
        inst = None
        if keys:
            row = g.angles_inst[i]
            inst = {int(k): float(row[j]) for j, k in enumerate(keys)
                    if j < row.size and np.isfinite(row[j])}
        pts.append(SamplePoint(
            point_id=i,
            target=tuple(float(x) for x in g.target[i]),
            e_ref=float(g.e_ref[i]) if np.isfinite(g.e_ref[i]) else None,
            angles_ref=tuple(float(x) for x in g.angles_mm[i]),
            e_mm=float(g.e_mm[i]) if np.isfinite(g.e_mm[i]) else None,
            angles_mm=tuple(float(x) for x in g.angles_mm[i]),
            angles_instances=inst,
            ok=bool(g.ok[i]),
        ))
    return pts


# ---------------------------------------------------------------- fitting
TERM_SETS = {
    "gaff": dict(periodicities=(1, 2, 3, 4, 6), term_search="greedy"),
    "n123": dict(periodicities=(1, 2, 3), term_search="greedy"),
    "n3fixed": dict(periodicities=(3,), term_search="none"),
}


def settings_for(term_config: str, design_mode: str, **kw) -> FitSettings:
    cfg = TERM_SETS[term_config]
    base = FitSettings(
        periodicities=tuple(cfg["periodicities"]),
        term_search=str(cfg["term_search"]),
        design_mode=design_mode,
        angle_source="mm",
        # benchmark convention, and what the published crossing numbers were
        # measured under (the auto ridge postdates them)
        ridge_auto=False, ridge=0.0,
        on_rank_deficient="warn",
    )
    return replace(base, **kw) if kw else base


def fit_subset(g: Grid, pts_all, idx, settings: FitSettings):
    data = fitting.build_fit_data(
        [pts_all[i] for i in idx], specs_of(g),
        instances_of(g) if settings.design_mode == "shared" else None,
        settings)
    return fitting.fit(data, settings)


def model_of(g: Grid, res, blocks) -> np.ndarray:
    return g.e_mm + fitting.amber_correction(res.parameter_sets, blocks)


def full_basis_columns(g: Grid, design_mode: str, periodicities) -> int:
    return 1 + 2 * len(tuple(periodicities)) * len(blocks_of(g, design_mode))


# ---------------------------------------------------- the schedule arithmetic
def cv_column_cap(n: int, n_folds: int = 5) -> int:
    """Widest model k-fold CV can score at n points (reproduced, not imported).

    ``fitting.cv_rmse`` returns inf as soon as any fold's training set has
    fewer rows than the candidate has columns.
    """
    k = min(int(n_folds), int(n))
    if k < 2:
        return 0
    return max(0, int(n) - int(math.ceil(n / k)))


def smallest_fittable_n(n_folds: int = 5, n_columns: int = 3) -> int:
    for n in range(2, 10000):
        if cv_column_cap(n, n_folds) >= n_columns:
            return n
    raise RuntimeError


# ---------------------------------------------------------------- sampling
def sample_order(g: Grid, mode: str, seed: int, n_want: int) -> List[int]:
    """Node indices in the order the project's own Sampler proposes them."""
    lookup = {tuple(np.round(r, 6)): i for i, r in enumerate(g.target)}
    m = g.mask()
    s = Sampler(g.d, SamplingSettings(mode=mode, grid_step_deg=g.step_deg,
                                      seed=seed))
    chosen: List[int] = []
    while len(chosen) < n_want and not s.exhausted:
        for t in s.next_batch(1):
            i = lookup.get(tuple(np.round(np.asarray(t), 6)))
            if i is None or not m[i]:
                continue
            chosen.append(i)
    return chosen
