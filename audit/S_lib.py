"""Auditor S's own harness. Reads the committed ground-truth grids (data) and
fits them through parametrizani2's *public* API only.

Nothing from benchmarks/** or tests/** is imported. The grids are NPZ data
files; the instance lists are JSON data files; everything computational here
is written by auditor S.

Run with cwd = repo root so that `parametrizani2` resolves to the repo.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2 import fitting
from parametrizani2.fitting import FitData, amber_correction
from parametrizani2.topology import canonical_quartet_key, measure_dihedrals
from parametrizani2.types import FitSettings, TorsionInstance

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(REPO, "benchmarks", "ground_truth")
UNSEEN = os.path.join(GT, "unseen")
TOPO = os.path.join(GT, "topology")

#: which directory each grid lives in
WHERE = {
    "butane": GT,
    "butanol": GT,
    "ccssco": GT,
    "acetanilide": UNSEEN,
    "acetanilide24": UNSEEN,
    "acetanilide24s8": UNSEEN,
    "glycol": UNSEEN,
}


class Grid:
    """One ground-truth grid, loaded by auditor S's own reader."""

    def __init__(self, name: str, zeroing: str = "type", with_geoms: bool = True):
        root = WHERE[name]
        with np.load(os.path.join(root, f"{name}_grid.npz"), allow_pickle=True) as z:
            self.a = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.a.pop("meta_json").item()))
        self.name = name
        self.zeroing = zeroing
        if zeroing == "type":
            side = os.path.join(root, f"{name}_emm_typelevel.npz")
            with np.load(side, allow_pickle=True) as z:
                extra = {k: z[k] for k in z.files}
            extra.pop("meta_json", None)
            assert np.array_equal(self.a["point_id"], extra["point_id"])
            self.a["ok"] = np.asarray(self.a["ok"], bool) & np.asarray(extra["ok"], bool)
            for key in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
                self.a[key] = extra[key]
        self.geoms = None
        if with_geoms:
            with np.load(os.path.join(root, f"{name}_geoms.npz"), allow_pickle=True) as z:
                self.geoms = {"geom_mm": z["geom_mm"], "geom_ref": z["geom_ref"]}
        self.inst_json = json.load(open(os.path.join(TOPO, f"{name}_instances.json")))

    # -- views ----------------------------------------------------------
    @property
    def d(self) -> int:
        return int(self.meta["d"])

    @property
    def n(self) -> int:
        return int(self.a["target"].shape[0])

    def mask(self) -> np.ndarray:
        return (
            np.asarray(self.a["ok"], bool)
            & np.isfinite(self.a["e_ref"])
            & np.isfinite(self.a["e_mm"])
        )

    def driven_quartets(self) -> List[Tuple[int, ...]]:
        return [tuple(int(i) for i in q) for q in self.meta["dihedrals"]]

    def driven_keys(self) -> List[str]:
        at = list(self.meta["atom_types"])
        return [canonical_quartet_key([str(at[i]) for i in q])
                for q in self.driven_quartets()]

    # -- the type-level instance list ------------------------------------
    def instances(self) -> List[TorsionInstance]:
        """Every torsion whose GAFF energy the type-level E_MM removed.

        Taken from the committed ``<name>_instances.json`` ``type_level``
        block (a data file), re-keyed with the public
        ``canonical_quartet_key``, and sorted driven-first the way the
        reports describe.
        """
        at = list(self.meta["atom_types"])
        driven = set(self.driven_quartets())
        driven |= {tuple(reversed(q)) for q in list(driven)}
        order = {q: i for i, q in enumerate(self.driven_quartets())}
        out = []
        for rec in self.inst_json["type_level"]:
            q = tuple(int(i) for i in rec["indices"])
            out.append(
                TorsionInstance(
                    indices=q,
                    quartet_key=canonical_quartet_key([str(at[i]) for i in q]),
                    idivf=1,
                    is_driven=q in driven,
                )
            )
        out.sort(key=lambda ins: (order.get(ins.indices, 10_000), ins.indices))
        return out

    def instance_angle_table(self, instances, side: str = "mm") -> np.ndarray:
        """``(N, n_inst)`` angles measured by me on the stored geometries."""
        stack = np.asarray(self.geoms[{"mm": "geom_mm", "ref": "geom_ref"}[side]], float)
        qs = [tuple(int(i) for i in ins.indices) for ins in instances]
        out = np.full((stack.shape[0], len(qs)), np.nan)
        ok = self.mask()
        for i in range(stack.shape[0]):
            if ok[i]:
                out[i] = measure_dihedrals(np.asarray(stack[i], float), qs)
        return out

    def atom_type_map(self, instances) -> Dict[str, Tuple[str, str, str, str]]:
        at = list(self.meta["atom_types"])
        m: Dict[str, Tuple[str, str, str, str]] = {}
        for ins in instances:
            m.setdefault(ins.quartet_key,
                         tuple(str(at[i]) for i in ins.indices))  # type: ignore
        return m


def blocks_from(instances, table: np.ndarray) -> Dict[str, np.ndarray]:
    out: Dict[str, List[np.ndarray]] = {}
    for j, ins in enumerate(instances):
        out.setdefault(ins.quartet_key, []).append(table[:, j])
    return {k: np.column_stack(v) for k, v in out.items()}


def centred_rmse(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    da = a[m] - a[m].mean()
    db = b[m] - b[m].mean()
    return float(np.sqrt(np.mean((da - db) ** 2)))


# ---------------------------------------------------------------------------
# the two fit configurations
# ---------------------------------------------------------------------------

FLOOR = dict(ridge_auto=False, ridge=0.0)


def make_data(
    g: Grid,
    rows: Optional[np.ndarray] = None,
    design_mode: str = "shared",
    instances=None,
    table=None,
) -> Tuple[FitData, object, np.ndarray]:
    """FitData for the given row subset. Returns (data, instances, table).

    ``rows`` indexes into the *usable* nodes of the grid (mask order).
    """
    ok = np.flatnonzero(g.mask())
    if rows is None:
        rows = ok
    rows = np.asarray(rows, int)
    if design_mode == "shared":
        if instances is None:
            instances = g.instances()
        if table is None:
            table = g.instance_angle_table(instances, "mm")
        blk = blocks_from(instances, table[rows])
        types = g.atom_type_map(instances)
        dkeys = sorted(set(g.driven_keys()))
    elif design_mode == "nominal":
        instances = None
        ang = np.asarray(g.a["angles_mm"], float)[rows]
        blk: Dict[str, List[np.ndarray]] = {}
        for i, k in enumerate(g.driven_keys()):
            blk.setdefault(k, []).append(ang[:, i])
        blk = {k: np.column_stack(v) for k, v in blk.items()}
        at = list(g.meta["atom_types"])
        types = {}
        for q, k in zip(g.driven_quartets(), g.driven_keys()):
            types.setdefault(k, tuple(str(at[i]) for i in q))
        dkeys = sorted(blk)
        table = None
    else:
        raise ValueError(design_mode)
    data = FitData(
        angles=blk,
        e_ref=np.asarray(g.a["e_ref"], float)[rows],
        e_mm=np.asarray(g.a["e_mm"], float)[rows],
        weights=np.ones(rows.size),
        atom_types=types,
        point_ids=np.asarray(g.a["point_id"])[rows],
        driven_keys=dkeys,
    )
    return data, instances, table


def score_on_grid(g: Grid, result, design_mode="shared", instances=None, table=None) -> float:
    """RMSE of (E_MM + exported AMBER correction) vs ANI-2x over all usable nodes."""
    if design_mode == "shared":
        if instances is None:
            instances = g.instances()
        if table is None:
            table = g.instance_angle_table(instances, "mm")
        blk = blocks_from(instances, table)
    else:
        ang = np.asarray(g.a["angles_mm"], float)
        tmp: Dict[str, List[np.ndarray]] = {}
        for i, k in enumerate(g.driven_keys()):
            tmp.setdefault(k, []).append(ang[:, i])
        blk = {k: np.column_stack(v) for k, v in tmp.items()}
    corr = amber_correction(result.parameter_sets, blk)
    model = np.asarray(g.a["e_mm"], float) + corr
    m = g.mask()
    return centred_rmse(np.asarray(g.a["e_ref"], float)[m], model[m])


def settings(**kw) -> FitSettings:
    base = FitSettings()
    return replace(base, **kw)


def floor_settings(design_mode="shared", **kw) -> FitSettings:
    d = dict(FLOOR)
    d.update(design_mode=design_mode, angle_source="mm")
    d.update(kw)
    return settings(**d)
