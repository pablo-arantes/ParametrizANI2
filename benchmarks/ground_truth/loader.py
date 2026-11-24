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

#: where the grids' own GAFF2 topologies live, so that ``E_MM`` is
#: reproducible at the stored geometry (``ship_topology.py``)
TOPOLOGY_DIR = os.path.join(HERE, "topology")

#: the superseded **single-start** grids, kept for comparison.  Pass
#: ``variant="singlestart"`` to :func:`load_ground_truth` to read them.
LEGACY_DIR = os.path.join(HERE, "singlestart")

#: ``variant -> directory``.  ``"default"`` is the shipped grid.
VARIANTS: Dict[str, str] = {
    "default": HERE,
    "multistart": HERE,
    "singlestart": LEGACY_DIR,
    "legacy": LEGACY_DIR,
}

__all__ = [
    "GroundTruthGrid",
    "available",
    "load_ground_truth",
    "prmtop_path",
    "topology_paths",
    "instance_lists",
    "VARIANTS",
    "TOPOLOGY_DIR",
    "LEGACY_DIR",
]


def _resolve_root(root: Optional[str], variant: str) -> str:
    """The directory to read a grid from, from ``root`` or ``variant``."""
    if root is not None:
        return root
    key = str(variant).lower()
    if key not in VARIANTS:
        raise ValueError(
            f"unknown grid variant {variant!r}; available: {sorted(VARIANTS)}"
        )
    return VARIANTS[key]


def prmtop_path(name: str) -> str:
    """The grid's own AMBER prmtop, shipped next to it.

    The grids store ``e_mm`` and ``e_gaff2``, which are GAFF2 energies on an
    AM1-BCC topology; without the topology neither is reproducible.  The file
    is committed, and ``ship_topology.py`` verifies its GAFF2 atom types
    against the ones recorded inside the grid before shipping it.
    """
    path = os.path.join(TOPOLOGY_DIR, f"{name}.prmtop")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no shipped prmtop for {name!r} at {path}; build it with "
            "`python benchmarks/ground_truth/ship_topology.py --molecule " + name + "`"
        )
    return path


def topology_paths(name: str) -> Dict[str, str]:
    """Every shipped topology file of one grid (``prmtop``/``mol2``/``frcmod``)."""
    out = {}
    for key, ext in (("prmtop", "prmtop"), ("mol2", "mol2"), ("frcmod", "frcmod")):
        path = os.path.join(TOPOLOGY_DIR, f"{name}.{ext}")
        if os.path.exists(path):
            out[key] = path
    return out


def instance_lists(name: str) -> Dict[str, Any]:
    """Both torsion-instance lists of one grid, index level and type level.

    The NPZ's ``meta["instances"]`` is the **atom-index** set (the quartets
    sharing a driven central bond), which is what ``generate.OpenMMEngine``
    zeroed.  The force field zeroes at the **atom-type** level, which is a
    different and larger set (27 vs 18 torsions on butanol).  Both are
    shipped; see ``reports/SUMMARY.md`` limitation 6 and
    ``benchmarks/ground_truth/emm_reproduction.py`` for what the difference is
    worth numerically.
    """
    path = os.path.join(TOPOLOGY_DIR, f"{name}_instances.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"no shipped instance list for {name!r} at {path}; build it with "
            "`python benchmarks/ground_truth/ship_topology.py --molecule " + name + "`"
        )
    with open(path) as fh:
        return json.load(fh)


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

    # -- instance keying --------------------------------------------------

    def instance_quartets(self) -> np.ndarray:
        """``(n_columns, 4)`` atom indices, one row per instance angle column.

        ``angles_instances_mm`` and ``angles_instances_ref`` are keyed by
        **position** (DESIGN 5.2), and position is meaningless without the
        list it indexes.  This array states the ``(i,j,k,l)`` quartet of every
        column directly, so a consumer can key by quartet and never has to
        trust a list it was handed:

            q = gt.instance_quartets()
            col = {tuple(r): j for j, r in enumerate(q)}

        The failure mode this exists to close is not hypothetical. A refit
        given a same-length but differently ordered instance list produces
        parameters wrong by tens of kcal/mol while its *training* RMSE barely
        moves -- and permuting only the **non-driven** positions passes the
        shipped keying guard in complete silence (item 6: true full-grid RMSE
        2.37 -> 134.83 kcal/mol on CH3CH2SSCH2OH with the training RMSE
        unchanged to four decimals).
        """
        arrays = self.__dict__.get("arrays") or {}
        if "instance_quartets" not in arrays:
            raise KeyError(
                f"{self.name}: this grid predates instance_quartets; add it "
                "with `python benchmarks/ground_truth/add_instance_quartets.py "
                "--write` (metadata only, no recomputation)"
            )
        return np.asarray(arrays["instance_quartets"], dtype=np.int64).reshape(-1, 4)

    def instance_column(self, quartet: Sequence[int]) -> int:
        """The column of ``angles_instances_*`` holding this quartet's angle.

        Matched up to reversal, since a torsion and its reverse are the same
        dihedral.  Raises rather than guessing.
        """
        want = tuple(int(i) for i in quartet)
        rev = tuple(reversed(want))
        for j, row in enumerate(self.instance_quartets()):
            got = tuple(int(x) for x in row)
            if got in (want, rev):
                return j
        raise KeyError(f"{self.name}: no instance column for quartet {want}")

    # -- the non-driven rotamer invariant ---------------------------------

    def molecule_context(self):
        """Rebuild the grid's :class:`MoleculeContext` from its own metadata.

        Only connectivity is taken from it (which torsions are rotatable), so
        the embedding seed is irrelevant; the atom **order** matters and is
        asserted against the atomic numbers recorded in the grid.
        """
        from parametrizani2.conformers import MoleculeContext

        ctx = MoleculeContext.from_smiles(
            str(self.meta["smiles"]),
            [tuple(int(i) for i in q) for q in self.meta["dihedrals"]],
            [str(s) for s in self.meta.get("dihedral_labels", [])],
            random_seed=0xF00D,
        )
        want = [int(z) for z in self.meta["numbers"]]
        got = [int(z) for z in ctx.numbers]
        if got != want:
            raise ValueError(
                f"{self.name}: the molecule rebuilt from meta['smiles'] has a "
                f"different atom order than the grid.\n  grid: {want}\n  "
                f"rebuilt: {got}"
            )
        return ctx

    def nondriven_rotamer_quartets(self) -> List[tuple]:
        """The rotatable torsions that are **not** driven: the hidden variables.

        A ``d``-dimensional relaxed scan is a projection: everything not
        driven is integrated out by the optimizer, and whichever branch of
        those coordinates the starting geometry happens to be on is the branch
        the scan reports (DESIGN.md 4.1).
        """
        from parametrizani2.conformers import nondriven_rotamer_torsions

        return [
            tuple(int(i) for i in q)
            for q in nondriven_rotamer_torsions(self.molecule_context())
        ]

    def nondriven_rotamer_angles(self, source: str = "ref") -> np.ndarray:
        """``(N, R)`` measured angles of the non-driven rotamers at every node.

        Needs the geometries (``with_geometries=True``).  Failed nodes are
        ``NaN``.
        """
        from parametrizani2.conformers import measure_quartets

        if self.geometries is None:
            raise ValueError(
                "the non-driven rotamer angles are measured on the stored "
                "geometries; load with "
                f"load_ground_truth({self.name!r}, with_geometries=True)"
            )
        key = {"ref": "geom_ref", "mm": "geom_mm"}[source]
        stack = np.asarray(self.geometries[key], dtype=float)
        quartets = self.nondriven_rotamer_quartets()
        out = np.full((stack.shape[0], len(quartets)), np.nan, dtype=float)
        if not quartets:
            return out
        ok = self.mask()
        for i in range(stack.shape[0]):
            if not ok[i] or not np.all(np.isfinite(stack[i])):
                continue
            out[i] = measure_quartets(stack[i], quartets)
        return out

    def nondriven_rotamer_coverage(
        self, source: str = "ref", n_bins: int = 3
    ) -> List[Dict[str, Any]]:
        """Per non-driven rotamer: how much of its own torus the grid visited.

        **This is the integrity check that catches a frozen hidden
        coordinate.**  The single-start grids were generated by twisting *one*
        cached conformer to every node, so the non-driven rotamers never left
        the basin that one embedding happened to land in: on the superseded
        ``butanol`` grid the C-C-O-H rotamer sits in a single basin at every
        one of the 576 nodes, and on ``ccssco`` the S-C-O-H rotamer does the
        same at all 5,832.  A grid built multi-start visits several.

        Returns, per rotamer: the circular mean and circular standard
        deviation in degrees, the fraction of nodes in the most populated of
        ``n_bins`` periodic bins, and how many bins are occupied at all.  It
        needs **no reference calculation**, which is what makes it usable as a
        permanent guard.

        Two things make the *bin occupancy* the statistic to look at rather
        than the raw spread.  First, the value that is frozen is the generator's
        **input**; the reference optimization then relaxes the rotamer within
        whatever basin it was handed, which smears the stored angle over tens
        of degrees and can even hop a basin, so a plain spread or standard
        deviation is a weak detector (superseded butanol: circular sd 26 deg,
        which looks respectable).  Second, the bins are centred on the
        staggered rotamers (``-180, -60, +60`` for ``n_bins = 3``) rather than
        starting at ``-180``, because the minima would otherwise sit exactly on
        the bin edges.  Measure on ``source="ref"``: the restrained MM
        minimization pulls the hydroxyl to one orientation on *any* grid, so
        ``source="mm"`` shows ~99% in one bin whatever the geometry source was.
        """
        angles = self.nondriven_rotamer_angles(source)
        quartets = self.nondriven_rotamer_quartets()
        out: List[Dict[str, Any]] = []
        width = 360.0 / int(n_bins)
        for j, quad in enumerate(quartets):
            col = angles[:, j]
            col = col[np.isfinite(col)]
            if col.size == 0:
                out.append({"quartet": list(quad), "n": 0})
                continue
            rad = np.radians(col)
            # circular mean and the standard circular sd, sqrt(-2 ln R)
            C, S = float(np.mean(np.cos(rad))), float(np.mean(np.sin(rad)))
            R = float(np.hypot(C, S))
            circ_sd = (
                float(np.degrees(np.sqrt(-2.0 * np.log(R)))) if R > 1e-12 else 180.0
            )
            # bins CENTRED on the staggered rotamers (-180, -60, +60 for
            # n_bins = 3), so a minimum does not sit on a bin edge
            bins = np.floor((col + 180.0 + 0.5 * width) / width).astype(int) % int(
                n_bins
            )
            counts = np.bincount(bins, minlength=int(n_bins))
            out.append(
                {
                    "quartet": list(quad),
                    "n": int(col.size),
                    "circular_mean_deg": float(np.degrees(np.arctan2(S, C))),
                    "circular_sd_deg": circ_sd,
                    "resultant_length": R,
                    "n_bins": int(n_bins),
                    "bin_counts": [int(c) for c in counts],
                    "max_bin_fraction": float(np.max(counts) / col.size),
                    "n_bins_occupied": int(np.sum(counts > 0)),
                    "span_deg": float(np.max(col) - np.min(col)),
                }
            )
        return out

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
    name: str,
    root: Optional[str] = None,
    with_geometries: bool = False,
    variant: str = "default",
    zeroing: str = "index",
) -> GroundTruthGrid:
    """Load one grid by name (``butane``, ``butanol``, ``ccssco``).

    Parameters
    ----------
    root
        Directory holding the NPZ files.  Overrides ``variant``.
    variant
        ``"default"`` (equivalently ``"multistart"``) reads the shipped grid;
        ``"singlestart"`` (equivalently ``"legacy"``) reads the superseded
        single-start grid kept in ``singlestart/`` for comparison.  The
        strategy that produced the file you get is always recorded in
        ``meta["geometry"]["strategy"]``.
    zeroing
        Which ``E_MM`` surface to use.  ``"index"`` (default, and what the NPZ
        itself stores) zeroes every torsion on a driven central bond **by atom
        index**, which is what ``generate.OpenMMEngine`` did.  ``"type"``
        substitutes ``e_mm``, ``e_mm_restraint``, ``angles_mm`` and
        ``angles_instances_mm`` from the sidecar
        ``<name>_emm_typelevel.npz``, where the zeroing is at the **atom-type**
        level -- which is ``parametrizani2.mm``'s default and what the exported
        frcmod actually flattens (DESIGN.md 6.1).  The two differ: on butanol
        27 torsions against 18, and a *target-dependent* 0.10 kcal/mol
        mean-centred RMS.  Build the sidecar with
        ``benchmarks/ground_truth/type_level_emm.py``.
    """
    root = _resolve_root(root, variant)
    if str(zeroing) not in ("index", "type"):
        raise ValueError(
            f"zeroing must be 'index' or 'type', got {zeroing!r}"
        )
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
    meta["zeroing"] = "atom_index"

    if str(zeroing) == "type":
        side = os.path.join(root, f"{name}_emm_typelevel.npz")
        if not os.path.exists(side):
            raise FileNotFoundError(
                f"no type-level E_MM sidecar for {name!r} at {side}; build it "
                "with `python benchmarks/ground_truth/type_level_emm.py "
                "--molecule " + name + "`"
            )
        with np.load(side, allow_pickle=True) as z:
            extra = {k: z[k] for k in z.files}
        side_meta = json.loads(str(extra.pop("meta_json").item()))
        if not np.array_equal(
            np.asarray(arrays["point_id"]), np.asarray(extra["point_id"])
        ):
            raise ValueError(
                f"{name}: the type-level sidecar does not line up with the grid "
                "(different point_id order); rebuild it"
            )
        # a node is usable only where BOTH minimizations succeeded, so the
        # substituted surface carries its own failures into ``ok`` rather than
        # inheriting the index-level flag
        arrays["ok"] = np.asarray(arrays["ok"], dtype=bool) & np.asarray(
            extra["ok"], dtype=bool
        )
        for key in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
            arrays[key] = extra[key]
        meta["zeroing"] = "atom_types"
        meta["type_level_emm"] = side_meta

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
