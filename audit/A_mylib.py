"""Auditor A: an INDEPENDENT re-implementation of the ParametrizANI2 fitting
engine.  Deliberately imports NOTHING from parametrizani2, from benchmarks or
from tests.  Only numpy + stdlib.

Model (learned from DESIGN.md / parametrizani2/basis.py docstrings, re-derived
here):

    E_ref(phi) ~= c0 + E_MM(phi)
                  + sum_q sum_{n in N_q} [ a_{q,n} * C_{q,n}(phi)
                                         + b_{q,n} * S_{q,n}(phi) ]

    C_{q,n} = sum over torsion instances i carrying parameter set q of
              cos(n * phi_i),   S_{q,n} likewise with sin.

Export to AMBER:  PK = hypot(a, b) >= 0,  PHASE = atan2(b, a) mod 360,
                  E_amber = sum_q sum_i sum_n (PK/IDIVF)*(1 + cos(n phi_i - PHASE))
which differs from the fitted correction by the constant
sum_q n_instances(q) * sum_n PK/IDIVF - c0.  All scoring is mean-centred.

Design modes:
  nominal : one column group per *driven* quartet, one instance each, at the
            driven dihedral's own achieved angle.
  shared  : one column group per quartet appearing in the instance list, the
            column being the sum over every instance carrying it.

Solver: each column divided by its 2-norm, numpy.linalg.lstsq(rcond=1e-10),
coefficients unscaled afterwards; optional Tikhonov ridge implemented by
augmenting the scaled matrix with sqrt(lambda)*I on the non-constant columns.

Model selection: greedy forward stepwise over (quartet, periodicity), scored by
5-fold CV.  Folds: rng = default_rng(0); order = rng.permutation(n);
np.array_split(order, 5); each test fold is one chunk, train = the rest.
A candidate is accepted only if it improves the running best by more than
cv_tol = 1e-4.  Visit order: driven quartets sorted, then the rest sorted.
(That ordering and the strict-improvement rule are the documented tie-break
convention; they have to be matched to land on the same term sets.)
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

GAFF_PERIODICITIES = (1, 2, 3, 4, 6)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
GT = os.path.join(REPO, "benchmarks", "ground_truth")
TOPO = os.path.join(GT, "topology")


# --------------------------------------------------------------------- angles
def wrap_deg(x):
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def dihedral_deg(p: np.ndarray, quartet) -> float:
    """Standard IUPAC dihedral, degrees in [-180, 180).  Written from scratch."""
    i, j, k, l = quartet
    b0 = p[i] - p[j]
    b1 = p[k] - p[j]
    b2 = p[l] - p[k]
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    x = np.dot(v, w)
    y = np.dot(np.cross(b1n, v), w)
    return float(wrap_deg(np.degrees(np.arctan2(y, x))))


def dihedrals_on_stack(stack: np.ndarray, quartets) -> np.ndarray:
    out = np.full((stack.shape[0], len(quartets)), np.nan)
    for r in range(stack.shape[0]):
        p = np.asarray(stack[r], dtype=float)
        if not np.all(np.isfinite(p)):
            continue
        for c, q in enumerate(quartets):
            out[r, c] = dihedral_deg(p, q)
    return out


def canonical_quartet_key(types) -> str:
    fwd = "-".join(str(t) for t in types)
    rev = "-".join(str(t) for t in reversed(list(types)))
    return min(fwd, rev)


def canonical_bond_key(a, b) -> str:
    return "-".join(sorted([str(a), str(b)]))


# ------------------------------------------------------------------ grid I/O
class Grid:
    """Minimal, self-contained reader of the committed ground-truth NPZs."""

    def __init__(self, name: str, zeroing: str = "index", unseen: bool = False):
        root = os.path.join(GT, "unseen") if unseen else GT
        with np.load(os.path.join(root, f"{name}_grid.npz"), allow_pickle=True) as z:
            self.a = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.a.pop("meta_json").item()))
        self.name = name
        self.zeroing = "atom_index"
        self.side_meta = None
        if zeroing == "type":
            with np.load(
                os.path.join(root, f"{name}_emm_typelevel.npz"), allow_pickle=True
            ) as z:
                e = {k: z[k] for k in z.files}
            self.side_meta = json.loads(str(e.pop("meta_json").item()))
            assert np.array_equal(self.a["point_id"], e["point_id"])
            self.a["ok"] = self.a["ok"].astype(bool) & e["ok"].astype(bool)
            for k in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
                self.a[k] = e[k]
            self.zeroing = "atom_types"
        gpath = os.path.join(root, f"{name}_geoms.npz")
        self.geoms = None
        if os.path.exists(gpath):
            with np.load(gpath, allow_pickle=True) as z:
                self.geoms = {"geom_ref": z["geom_ref"], "geom_mm": z["geom_mm"]}

    @property
    def n(self) -> int:
        return int(self.a["target"].shape[0])

    def mask(self) -> np.ndarray:
        return (
            self.a["ok"].astype(bool)
            & np.isfinite(self.a["e_ref"])
            & np.isfinite(self.a["e_mm"])
        )

    @property
    def atom_types(self) -> List[str]:
        return [str(t) for t in self.meta["atom_types"]]

    @property
    def driven(self) -> List[Tuple[int, int, int, int]]:
        return [tuple(int(i) for i in q) for q in self.meta["dihedrals"]]


def centred_rmse(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    da = a[m] - a[m].mean()
    db = b[m] - b[m].mean()
    return float(np.sqrt(np.mean((da - db) ** 2)))


# ------------------------------------------------- instance lists (shipped)
def instances_index_level(g: Grid):
    """(quartets, keys) of the grid's own stored instance columns."""
    at = g.atom_types
    quartets = [tuple(int(i) for i in q) for q in g.meta["instances"]]
    keys = [canonical_quartet_key([at[i] for i in q]) for q in quartets]
    return quartets, keys


def instances_type_level(g: Grid):
    """Every proper torsion whose central ATOM-TYPE bond matches a driven one.

    Derived here from the shipped <name>_instances.json ('type_level'), which
    records exactly that set.  Order: driven first (in the order the grid
    drives them), then by atom-index tuple -- the documented convention.
    """
    path = os.path.join(TOPO, f"{g.name}_instances.json")
    with open(path) as fh:
        d = json.load(fh)
    at = g.atom_types
    assert [str(t) for t in d["atom_types"]] == at, "atom types disagree"
    driven = g.driven
    order = {q: i for i, q in enumerate(driven)}
    driven_set = set(driven) | {tuple(reversed(q)) for q in driven}
    rows = []
    for e in d["type_level"]:
        q = tuple(int(i) for i in e["indices"])
        key = canonical_quartet_key([at[i] for i in q])
        assert key == e["quartet_key"], (key, e["quartet_key"])
        rows.append((q, key, q in driven_set))
    rows.sort(key=lambda r: (order.get(r[0], 10_000), r[0]))
    return [r[0] for r in rows], [r[1] for r in rows]


def instances_type_level_from_mol2(g: Grid):
    """Independent derivation of the same set straight from the shipped mol2.

    Enumerates every proper torsion from the bond graph and keeps those whose
    central bond's atom-TYPE pair matches a driven dihedral's.  Used to check
    the shipped JSON rather than trust it.
    """
    bonds = read_mol2_bonds(os.path.join(TOPO, f"{g.name}.mol2"))
    at = g.atom_types
    nb: Dict[int, List[int]] = {}
    for a, b in bonds:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    tors = set()
    for j, k in bonds:
        for i in nb.get(j, []):
            if i == k:
                continue
            for l in nb.get(k, []):
                if l == j or l == i:
                    continue
                q = (i, j, k, l)
                if tuple(reversed(q)) in tors:
                    continue
                tors.add(q)
    driven = g.driven
    want = {canonical_bond_key(at[q[1]], at[q[2]]) for q in driven}
    driven_set = set(driven) | {tuple(reversed(q)) for q in driven}
    order = {q: i for i, q in enumerate(driven)}
    rows = []
    for q in sorted(tors):
        if canonical_bond_key(at[q[1]], at[q[2]]) not in want:
            continue
        rows.append((q, canonical_quartet_key([at[i] for i in q]), q in driven_set))
    rows.sort(key=lambda r: (order.get(r[0], 10_000), r[0]))
    return [r[0] for r in rows], [r[1] for r in rows]


def read_mol2_bonds(path) -> List[Tuple[int, int]]:
    out = []
    sect = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("@<TRIPOS>"):
                sect = line.strip()
                continue
            if sect == "@<TRIPOS>BOND":
                p = line.split()
                if len(p) >= 4:
                    out.append((int(p[1]) - 1, int(p[2]) - 1))
    return out


# ------------------------------------------------------------------- solver
def solve(A, y, ridge=0.0, rcond=1e-10):
    """Column-scaled least squares; optional Tikhonov on non-constant columns.

    Column 0 is always the constant column here, and it is never penalised.
    Returns (coeffs, cond, rank, sv).
    """
    A = np.asarray(A, float)
    y = np.asarray(y, float).ravel()
    norms = np.sqrt(np.sum(A * A, axis=0))
    biggest = norms.max() if norms.size else 0.0
    zero = norms <= 1e-12 * biggest
    safe = norms.copy()
    safe[zero] = 1.0
    As = A / safe
    As[:, zero] = 0.0
    _s, _r, rank, sv = np.linalg.lstsq(As, y, rcond=rcond)
    cond = float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf")
    if ridge and ridge > 0:
        pen = np.ones(As.shape[1], bool)
        pen[0] = False          # the global constant stays free
        pen[zero] = False
        rows = np.flatnonzero(pen)
        aug = np.zeros((rows.size, As.shape[1]))
        aug[np.arange(rows.size), rows] = math.sqrt(float(ridge))
        sol, *_ = np.linalg.lstsq(
            np.vstack([As, aug]), np.concatenate([y, np.zeros(rows.size)]), rcond=rcond
        )
    else:
        sol = _s
    return sol / safe, cond, int(rank), sv


# --------------------------------------------------------- design + selection
class Problem:
    """Angle blocks + target, with the design-matrix builder and the search."""

    def __init__(self, blocks: Dict[str, np.ndarray], e_ref, e_mm, driven_keys,
                 periodicities=GAFF_PERIODICITIES):
        self.blocks = {k: wrap_deg(np.atleast_2d(v)) for k, v in blocks.items()}
        self.keys = list(blocks)                      # column order
        self.e_ref = np.asarray(e_ref, float)
        self.e_mm = np.asarray(e_mm, float)
        self.y = self.e_ref - self.e_mm
        self.n = self.y.size
        self.driven_keys = [k for k in dict.fromkeys(driven_keys) if k in self.blocks]
        self.per = tuple(periodicities)
        # cache of per-(key, n) cos/sin instance sums
        self._cs: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]] = {}

    def cs(self, key, n):
        got = self._cs.get((key, n))
        if got is None:
            phi = np.radians(n * self.blocks[key])
            got = (np.cos(phi).sum(axis=1), np.sin(phi).sum(axis=1))
            self._cs[(key, n)] = got
        return got

    def columns(self, term_sets):
        cols = [np.ones(self.n)]
        labels = ["const"]
        for k in self.keys:
            for n in sorted(term_sets.get(k, ())):
                c, s = self.cs(k, n)
                cols += [c, s]
                labels += [f"{k}|cos n={n}", f"{k}|sin n={n}"]
        return np.column_stack(cols), labels

    def scan_order(self):
        dk = sorted(self.driven_keys)
        return dk + sorted(k for k in self.keys if k not in set(dk))

    def folds(self, n_folds=5, seed=0):
        rng = np.random.default_rng(seed)
        order = rng.permutation(self.n)
        chunks = np.array_split(order, min(n_folds, self.n))
        out = []
        for i in range(len(chunks)):
            test = np.sort(chunks[i])
            train = np.sort(np.concatenate([chunks[j] for j in range(len(chunks))
                                            if j != i]))
            out.append((train, test))
        return out

    def cv_score(self, term_sets, folds):
        A, _ = self.columns(term_sets)
        sq = 0.0
        cnt = 0
        for train, test in folds:
            if train.size < A.shape[1]:
                return float("inf")
            c, *_ = solve(A[train], self.y[train])
            r = self.y[test] - A[test] @ c
            sq += float(np.sum(r * r))
            cnt += r.size
        return math.sqrt(sq / cnt) if cnt else float("inf")

    def greedy(self, cv_tol=1e-4, n_folds=5, seed=0, verbose=False):
        folds = self.folds(n_folds, seed)
        cur = {k: () for k in self.keys}
        best = self.cv_score(cur, folds)
        n_scored = 1
        while True:
            step = None
            run_best = best
            for k in self.scan_order():
                for n in self.per:
                    if n in cur[k]:
                        continue
                    cand = dict(cur)
                    cand[k] = tuple(sorted(cur[k] + (n,)))
                    s = self.cv_score(cand, folds)
                    n_scored += 1
                    if s < run_best - cv_tol:
                        run_best = s
                        step = (k, n)
            if step is None:
                return cur, best, n_scored
            k, n = step
            cur[k] = tuple(sorted(cur[k] + (n,)))
            best = run_best
            if verbose:
                print("   + %s n=%d  cv=%.6f" % (k, n, best))

    # ----------------------------------------------------------- the fit
    def fit(self, term_sets=None, ridge=0.0, cv_tol=1e-4, seed=0, n_folds=5,
            ridge_auto=False, cancellation_warn=10.0,
            ridge_ladder=(1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)):
        if term_sets is None:
            term_sets, cv, _ = self.greedy(cv_tol, n_folds, seed)
        else:
            cv = None
        A, labels = self.columns(term_sets)
        lam = float(ridge)
        coeffs, cond, rank, sv = solve(A, self.y, ridge=lam)
        if ridge_auto:
            diag = self.diagnostics(term_sets, coeffs, A)
            if diag["cancellation_ratio"] > cancellation_warn:
                for cand in ridge_ladder:
                    if cand <= lam:
                        continue
                    c2, _c, _r, _s = solve(A, self.y, ridge=cand)
                    d2 = self.diagnostics(term_sets, c2, A)
                    if d2["cancellation_ratio"] <= cancellation_warn:
                        coeffs, lam = c2, float(cand)
                        break
        corr = A @ coeffs
        res = self.y - corr
        out = dict(
            term_sets={k: list(v) for k, v in term_sets.items()},
            coeffs=coeffs, labels=labels, A=A, cond=cond, rank=rank,
            n_columns=A.shape[1], sv=sv, ridge_used=lam,
            constant=float(coeffs[0]),
            rmse_train=float(np.sqrt(np.mean(res ** 2))),
            rmse_cv=cv, correction=corr,
        )
        out.update(self.diagnostics(term_sets, coeffs, A))
        out["params"] = self.exported(term_sets, coeffs)
        return out

    def exported(self, term_sets, coeffs, pk_tol=1e-10, idivf=1):
        """{key: [(n, PK, PHASE)]} with PK >= 0, PHASE in [0, 360)."""
        out: Dict[str, List[Tuple[int, float, float]]] = {}
        j = 1
        for k in self.keys:
            terms = []
            for n in sorted(term_sets.get(k, ())):
                a, b = float(coeffs[j]), float(coeffs[j + 1])
                j += 2
                amp = math.hypot(a, b)
                if amp <= pk_tol:
                    continue
                terms.append((int(n), amp * idivf,
                              math.degrees(math.atan2(b, a)) % 360.0))
            out[k] = terms
        return out

    def diagnostics(self, term_sets, coeffs, A):
        params = self.exported(term_sets, coeffs)
        pks = [abs(pk) for ts in params.values() for (_n, pk, _p) in ts]
        corr = A @ coeffs
        rng = float(corr.max() - corr.min())
        s = float(np.sum(pks)) if pks else 0.0
        mx = float(np.max(pks)) if pks else 0.0
        ratio = (s / rng) if rng > 1e-12 else (float("inf") if s > 1e-12 else 0.0)
        return dict(sum_abs_pk=s, max_abs_pk=mx, correction_range=rng,
                    cancellation_ratio=ratio, n_terms=len(pks))

    # ------------------------------------------------------------ scoring
    def amber_correction(self, params, blocks=None):
        blocks = self.blocks if blocks is None else blocks
        tot = np.zeros(next(iter(blocks.values())).shape[0])
        for k, terms in params.items():
            if k not in blocks:
                continue
            b = np.atleast_2d(blocks[k])
            for (n, pk, ph) in terms:
                tot += np.sum(pk * (1.0 + np.cos(np.radians(n * b - ph))), axis=1)
        return tot

    def fitted_correction(self, term_sets, coeffs, blocks=None):
        blocks = self.blocks if blocks is None else blocks
        tot = np.zeros(next(iter(blocks.values())).shape[0]) + float(coeffs[0])
        j = 1
        for k in self.keys:
            b = np.atleast_2d(blocks[k])
            for n in sorted(term_sets.get(k, ())):
                a, bb = float(coeffs[j]), float(coeffs[j + 1])
                j += 2
                tot += a * np.cos(np.radians(n * b)).sum(axis=1)
                tot += bb * np.sin(np.radians(n * b)).sum(axis=1)
        return tot


# ---------------------------------------------------- the five configurations
def make_problem(g: Grid, config: str, instance_source: str = "shipped"):
    """config in {nominal, shared} on whatever zeroing `g` was loaded with;
    config == 'consistent' means shared + type-level instance list + angles
    re-measured on the stored geom_mm."""
    at = g.atom_types
    m = g.mask()
    e_ref = g.a["e_ref"][m]
    e_mm = g.a["e_mm"][m]
    driven = g.driven
    driven_keys = [canonical_quartet_key([at[i] for i in q]) for q in driven]

    if config == "nominal":
        ang = np.asarray(g.a["angles_mm"], float)[m]
        blocks: Dict[str, List[np.ndarray]] = {}
        for i, k in enumerate(driven_keys):
            blocks.setdefault(k, []).append(ang[:, i])
        return Problem({k: np.column_stack(v) for k, v in blocks.items()},
                       e_ref, e_mm, driven_keys), None

    if config == "shared":
        quartets, keys = instances_index_level(g)
        table = np.asarray(g.a["angles_instances_mm"], float)[m]
    elif config == "consistent":
        if instance_source == "mol2":
            quartets, keys = instances_type_level_from_mol2(g)
        else:
            quartets, keys = instances_type_level(g)
        stack = np.asarray(g.geoms["geom_mm"], float)[m]
        table = dihedrals_on_stack(stack, quartets)
    else:
        raise ValueError(config)
    assert table.shape[1] == len(keys), (table.shape, len(keys))
    blocks = {}
    for j, k in enumerate(keys):
        blocks.setdefault(k, []).append(table[:, j])
    return Problem({k: np.column_stack(v) for k, v in blocks.items()},
                   e_ref, e_mm, driven_keys), (quartets, keys)


def score_full_grid(g: Grid, prob: Problem, fit_out) -> float:
    """Mean-centred RMSE of (E_MM + exported AMBER correction) against E_ref."""
    m = g.mask()
    model = prob.e_mm + prob.amber_correction(fit_out["params"])
    return centred_rmse(g.a["e_ref"][m], model)
