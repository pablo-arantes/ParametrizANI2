"""
Loader for the ParametrizANI2 ground-truth dihedral grids.

    from benchmarks.ground_truth.loader import load_ground_truth
    gt = load_ground_truth("butanol")
    gt.target.shape        # (576, 2)   requested grid angles
    gt.delta()             # E_ref - E_MM, what the torsion series must fit
    gt.gaff2_baseline_rmse()   # the number a sparse fit has to beat
    gt.as_points()         # SamplePoints, ready for any Fitter

The grids are produced by ``generate.py`` in this directory; see README.md
for exactly how.  Energies are kcal/mol, angles degrees in [-180, 180).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

__all__ = ["GroundTruthGrid", "available", "load_ground_truth"]


def available(root: Optional[str] = None) -> List[str]:
    """Names of the grids present on disk."""
    root = root or HERE
    out = []
    for fname in sorted(os.listdir(root)):
        if fname.endswith("_grid.npz"):
            out.append(fname[: -len("_grid.npz")])
    return out


def _centred_rmse(a: np.ndarray, b: np.ndarray) -> float:
    """RMSE between two surfaces after the optimal constant shift.

    Relative energies only (DESIGN section 3.3): an additive constant is not
    physics, and the least-squares-optimal constant is the difference of the
    means, so both surfaces are mean-centred before comparison.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if not np.any(mask):
        return float("nan")
    da = a[mask] - np.mean(a[mask])
    db = b[mask] - np.mean(b[mask])
    return float(np.sqrt(np.mean((da - db) ** 2)))


@dataclass
class GroundTruthGrid:
    """One full ``d``-dimensional reference surface.

    Attributes
    ----------
    target
        ``(N, d)`` requested grid angles, degrees.
    e_ref
        Constrained ANI-2x energy, kcal/mol (absolute).
    e_mm
        Restrained GAFF2 energy with the driven torsions **zeroed**,
        restraint penalty removed.
    e_gaff2
        The same minimization with default GAFF2 torsions: the baseline.
    e_mm_restraint / e_gaff2_restraint
        Restraint penalties, diagnostics.  A large penalty means the target
        angle was not reached; such points are already ``ok=False``.
    angles_ref / angles_mm / angles_gaff2
        Achieved angles on each side (they differ: both sides relax
        independently from the same start).
    angles_instances_ref / angles_instances_mm
        Every torsion instance sharing a driven central bond, measured on
        the reference and MM geometries.  ``meta["instances"]`` lists the
        quartets and ``meta["instance_keys"]`` their column order.
    ok / reason
        Per-point success flag and the reason when it failed.  **Failed
        points are kept** so the failure rate is auditable; use
        :meth:`mask` to select the usable ones.
    """

    name: str
    meta: Dict[str, Any]
    arrays: Dict[str, np.ndarray]
    geometries: Optional[Dict[str, np.ndarray]] = None

    # -- convenient views -------------------------------------------------

    def __getattr__(self, item: str) -> np.ndarray:
        arrays = self.__dict__.get("arrays") or {}
        if item in arrays:
            return arrays[item]
        raise AttributeError(item)

    @property
    def d(self) -> int:
        return int(self.meta["d"])

    @property
    def n_points(self) -> int:
        return int(self.arrays["target"].shape[0])

    @property
    def step_deg(self) -> float:
        return float(self.meta["grid_step_deg"])

    @property
    def quartet_keys(self) -> List[str]:
        return list(self.meta["quartet_keys"])

    def mask(self) -> np.ndarray:
        """Boolean mask of points usable as reference data."""
        ok = np.asarray(self.arrays["ok"], dtype=bool)
        fin = np.isfinite(self.arrays["e_ref"]) & np.isfinite(self.arrays["e_mm"])
        return ok & fin

    def delta(self) -> np.ndarray:
        """``E_ref - E_MM``: exactly what the torsion correction must fit."""
        return np.asarray(self.arrays["e_ref"]) - np.asarray(self.arrays["e_mm"])

    def relative(self, key: str = "e_ref") -> np.ndarray:
        """A surface shifted so its minimum over the usable points is zero."""
        vals = np.asarray(self.arrays[key], dtype=float).copy()
        m = self.mask()
        if np.any(m):
            vals -= np.nanmin(vals[m])
        return vals

    def gaff2_baseline_rmse(self) -> float:
        """RMSE of the **default GAFF2** surface against ANI-2x.

        Mean-centred (optimal constant removed).  This is the number a
        sparse fit has to beat -- the thesis's "GAFF point".
        """
        m = self.mask() & np.isfinite(self.arrays["e_gaff2"])
        return _centred_rmse(
            np.asarray(self.arrays["e_ref"])[m],
            np.asarray(self.arrays["e_gaff2"])[m],
        )

    def rmse_against_reference(self, e_model: Sequence[float]) -> float:
        """RMSE of any model surface against ANI-2x, mean-centred."""
        m = self.mask()
        e_model = np.asarray(e_model, dtype=float)
        if e_model.shape[0] != self.n_points:
            raise ValueError(
                f"model surface has {e_model.shape[0]} values, grid has {self.n_points}"
            )
        return _centred_rmse(np.asarray(self.arrays["e_ref"])[m], e_model[m])

    def angles_for_fit(self, source: str = "mm") -> np.ndarray:
        """``(N, d)`` angles to build a design matrix on."""
        key = {"mm": "angles_mm", "ref": "angles_ref", "target": "target"}[source]
        return np.asarray(self.arrays[key], dtype=float)

    def as_points(self, include_geometries: bool = False) -> List:
        """Convert to :class:`parametrizani2.types.SamplePoint` objects."""
        from parametrizani2.types import SamplePoint

        a = self.arrays
        inst_keys = [int(k) for k in self.meta.get("instance_keys", [])]
        pts = []
        for i in range(self.n_points):
            inst = None
            if inst_keys:
                row = a["angles_instances_mm"][i]
                inst = {
                    int(k): float(row[j])
                    for j, k in enumerate(inst_keys)
                    if j < row.size and np.isfinite(row[j])
                }
            pts.append(
                SamplePoint(
                    point_id=int(a["point_id"][i]),
                    target=tuple(float(x) for x in a["target"][i]),
                    e_ref=float(a["e_ref"][i]) if np.isfinite(a["e_ref"][i]) else None,
                    angles_ref=tuple(float(x) for x in a["angles_ref"][i]),
                    e_mm=float(a["e_mm"][i]) if np.isfinite(a["e_mm"][i]) else None,
                    e_mm_restraint=(
                        float(a["e_mm_restraint"][i])
                        if np.isfinite(a["e_mm_restraint"][i])
                        else None
                    ),
                    angles_mm=tuple(float(x) for x in a["angles_mm"][i]),
                    angles_instances=inst,
                    geom_ref=(
                        None
                        if not (include_geometries and self.geometries)
                        else np.asarray(self.geometries["geom_ref"][i], dtype=float)
                    ),
                    geom_mm=(
                        None
                        if not (include_geometries and self.geometries)
                        else np.asarray(self.geometries["geom_mm"][i], dtype=float)
                    ),
                    ok=bool(a["ok"][i]),
                    reason=str(a["reason"][i]),
                    strategy=str(self.meta.get("geometry", {}).get("strategy", "")),
                )
            )
        return pts

    def summary(self) -> str:
        m = self.mask()
        lines = [
            f"{self.name}: d={self.d}, step={self.step_deg:g} deg, "
            f"{self.n_points} nodes, {int(np.sum(m))} usable, "
            f"{int(np.sum(~m))} failed",
            f"  dihedrals: {self.meta.get('dihedral_labels')} "
            f"{self.meta.get('dihedrals')}",
            f"  E_ref span (relative): {np.nanmax(self.relative('e_ref')[m]):.3f} kcal/mol",
            f"  E_MM  span (relative): {np.nanmax(self.relative('e_mm')[m]):.3f} kcal/mol",
            f"  GAFF2 baseline RMSE  : {self.gaff2_baseline_rmse():.4f} kcal/mol",
            f"  max restraint penalty: "
            f"{np.nanmax(np.abs(self.arrays['e_mm_restraint'][m])):.4f} kcal/mol",
        ]
        reasons: Dict[str, int] = {}
        for r, good in zip(self.arrays["reason"], m):
            if good:
                continue
            key = str(r) or "unspecified"
            reasons[key] = reasons.get(key, 0) + 1
        if reasons:
            lines.append("  failures:")
            for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
                lines.append(f"    {v:5d}  {k}")
        return "\n".join(lines)


def load_ground_truth(
    name: str, root: Optional[str] = None, with_geometries: bool = False
) -> GroundTruthGrid:
    """Load one grid by name (``butane``, ``butanol``, ``ccssco``)."""
    root = root or HERE
    table = os.path.join(root, f"{name}_grid.npz")
    if not os.path.exists(table):
        raise FileNotFoundError(
            f"no ground-truth grid for {name!r} at {table}; available: "
            f"{available(root)}.  Generate it with "
            "`python benchmarks/ground_truth/generate.py --molecule " + name + "`"
        )
    with np.load(table, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays.pop("meta_json").item()))
    geoms = None
    if with_geometries:
        gpath = os.path.join(root, f"{name}_geoms.npz")
        if os.path.exists(gpath):
            with np.load(gpath, allow_pickle=True) as z:
                geoms = {"geom_ref": z["geom_ref"], "geom_mm": z["geom_mm"]}
        else:
            raise FileNotFoundError(
                f"geometries for {name!r} are not in this checkout ({gpath}); "
                "see README.md -- regenerate them with generate.py if needed"
            )
    return GroundTruthGrid(name=name, meta=meta, arrays=arrays, geometries=geoms)
