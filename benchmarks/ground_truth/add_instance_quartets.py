#!/usr/bin/env python
"""
Back-fill ``instance_quartets`` into grid NPZs that were exported without it.

``angles_instances_mm`` and ``angles_instances_ref`` are keyed by **position**
in a ``TorsionInstance`` list that the file does not state per column: column
``j`` is instance ``meta["instance_keys"][j]`` of ``meta["instances"]``.  That
indirection is the DESIGN 5.2 failure mode -- a refit handed a same-length but
differently ordered list assigns measured angles to the wrong parameter sets,
and no training diagnostic sees it.  Item 6 measured the residual case:
permuting only the *non-driven* positions passes the shipped guard in silence
while the true full-grid RMSE goes 2.37 -> 134.83 kcal/mol on CH3CH2SSCH2OH.

The information needed to key by quartet instead of by position is already
*derivable* from these files; this script makes it **explicit**, so that the
proper fix is later a pure code change rather than another regeneration:

* ``instance_quartets`` -- ``(n_columns, 4)`` int64, the ``(i,j,k,l)`` atom
  indices of each ``angles_instances_*`` column, in column order;
* ``meta["instance_level"]``, ``meta["n_instances"]``,
  ``meta["instance_zeroing"]`` and a note, so nothing downstream infers the
  convention from a count.

``generate.export_grid`` and ``type_level_emm.py`` write these for every new
file; this script is only for the ones already on disk. **It recomputes no
chemistry** -- the quartets are a property of the topology. It rewrites each
NPZ in place from the arrays it already contains, and is idempotent.

Usage
-----
    python benchmarks/ground_truth/add_instance_quartets.py            # dry run
    python benchmarks/ground_truth/add_instance_quartets.py --write
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("add_instance_quartets")

NOTE_GRID = (
    "instance_quartets[j] is the (i,j,k,l) atom-index quartet of column j of "
    "angles_instances_mm and angles_instances_ref. Key by this array, not by "
    "position in any list you happen to hold."
)
NOTE_SIDE = (
    "instance_quartets[j] is the (i,j,k,l) atom-index quartet of column j of "
    "angles_instances_mm. Key by this array, not by position in any list you "
    "happen to hold."
)


def candidates(root: str) -> List[str]:
    """Every grid NPZ and type-level sidecar under ``root`` and its variants."""
    out: List[str] = []
    for base in (root, os.path.join(root, "singlestart")):
        if not os.path.isdir(base):
            continue
        for fname in sorted(os.listdir(base)):
            if fname.endswith("_grid.npz") or fname.endswith("_emm_typelevel.npz"):
                out.append(os.path.join(base, fname))
    return out


def patch(path: str, write: bool = False) -> Dict[str, Any]:
    """Add the explicit per-column quartet array to one NPZ."""
    with np.load(path, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta_json"].item()))
    declared = [tuple(int(i) for i in q) for q in meta.get("instances", [])]
    is_sidecar = path.endswith("_emm_typelevel.npz")

    col_key = "angles_instances_mm"
    n_cols = (
        int(np.asarray(arrays[col_key]).shape[1]) if col_key in arrays else 0
    )
    if is_sidecar:
        # type_level_emm.py measures instance j as meta["instances"][j]
        order = list(range(len(declared)))
    else:
        keys = [int(k) for k in meta.get("instance_keys", [])]
        order = keys if keys else list(range(len(declared)))

    quartets = [
        declared[k] if 0 <= k < len(declared) else (-1, -1, -1, -1) for k in order
    ]
    arr = np.asarray(
        quartets if quartets else np.zeros((0, 4)), dtype=np.int64
    ).reshape(-1, 4)

    problems: List[str] = []
    if n_cols and arr.shape[0] != n_cols:
        # one legitimate case: a grid with no instances at all stores a single
        # all-NaN column (export_grid uses max(len(inst_keys), 1))
        if not (arr.shape[0] == 0 and n_cols == 1):
            problems.append(
                f"{arr.shape[0]} quartets but {n_cols} angle column(s)"
            )
    if any(q == (-1, -1, -1, -1) for q in quartets):
        problems.append("at least one column has no declared quartet")
    if len({tuple(sorted((q[0], q[3]))) + (q[1], q[2]) for q in quartets}) != len(
        quartets
    ):
        problems.append("duplicate quartets among the columns")

    already = "instance_quartets" in arrays
    existing_ok = already and np.array_equal(
        np.asarray(arrays["instance_quartets"], dtype=np.int64), arr
    )

    info = {
        "path": os.path.relpath(path, REPO),
        "kind": "sidecar" if is_sidecar else "grid",
        "n_columns": n_cols,
        "n_quartets": int(arr.shape[0]),
        "already_present": bool(already),
        "already_identical": bool(existing_ok),
        "problems": problems,
        "written": False,
    }
    if problems:
        logger.error("%s: %s", info["path"], "; ".join(problems))
        return info
    if existing_ok:
        logger.info("%s: already correct, nothing to do", info["path"])
        return info

    arrays["instance_quartets"] = arr
    # ``instance_level`` must be machine-readable: exactly "atom_index" or
    # "atom_types", never prose.  Earlier files put a sentence here, so any
    # such value is moved aside rather than parsed.
    old = str(meta.get("instance_level", ""))
    if old and old not in ("atom_index", "atom_types"):
        meta.setdefault("instance_level_note", old)
    meta["instance_level"] = "atom_index"
    meta["n_instances"] = int(arr.shape[0])
    meta.setdefault(
        "instance_zeroing",
        "atom_index (the convention e_mm was computed with)"
        if not is_sidecar
        else "the instance list is the grid's own atom-INDEX list, measured on "
             "the type-level-zeroed geometry",
    )
    meta["instance_quartets_note"] = NOTE_SIDE if is_sidecar else NOTE_GRID
    arrays["meta_json"] = np.array(json.dumps(meta), dtype=object)

    if write:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
        info["written"] = True
        logger.info(
            "%s: wrote instance_quartets (%d x 4)", info["path"], arr.shape[0]
        )
    else:
        logger.info(
            "%s: would write instance_quartets (%d x 4)", info["path"], arr.shape[0]
        )
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=HERE)
    ap.add_argument(
        "--write", action="store_true", help="actually rewrite the files in place"
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    results = [patch(p, write=args.write) for p in candidates(args.root)]
    bad = [r for r in results if r["problems"]]
    logger.info(
        "%d file(s): %d written, %d already correct, %d with problems",
        len(results),
        sum(1 for r in results if r["written"]),
        sum(1 for r in results if r["already_identical"]),
        len(bad),
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
