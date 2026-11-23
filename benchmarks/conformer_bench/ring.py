"""Is driving torsions inside a ring well posed?

Two experiments.

``ring_coupling_probe``
    Drive **one** endocyclic torsion with a strong restraint and watch what the
    other five ring torsions do.  If they are forced to follow, the ring
    torsions are not independent coordinates and a "2D surface" over two of
    them is a surface over a curve, not over a square.

``ring_grid_study``
    Walk a coarse full grid of two driven torsions and record, at every node,
    whether the target was reached, how much ring strain it cost, and what the
    reference energy was.  Run for

    * ``ring_mixed``  - one exocyclic + one endocyclic torsion, and
    * ``ring_both``   - two adjacent endocyclic torsions in the *same* 6-ring,

    which is the configuration DESIGN section 11.3 suspects is over-constrained.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2.types import wrap_deg

from .geometry import compare_structures, dihedral_deg, fingerprint, potential_stereocenters
from .systems import SYSTEMS, BenchSystem, build_topology

__all__ = ["ring_torsions", "ring_coupling_probe", "ring_manifold_probe",
           "ring_size_scan", "ring_grid_study"]

# v1's ring path was validated on Z-cyclooctene (see
# tests/test_ring_dihedral_scan.py in the v1 clone), which is a floppy
# 8-membered ring.  A 6-ring is a much stiffer object, so that test does not
# establish that the ring path works in general.  This is the ring-size series
# that settles it.
RING_SERIES = (
    ("cyclohexane", "C1CCCCC1"),
    ("cyclohexylmethanol", "OCC1CCCCC1"),
    ("cycloheptane", "C1CCCCCC1"),
    ("Z-cyclooctene (v1's test case)", "C1=CCCCCCC1"),
    ("cyclooctane", "C1CCCCCCC1"),
    ("cyclododecane", "C1CCCCCCCCCCC1"),
)


def ring_size_scan(
    series: Sequence[Tuple[str, str]] = RING_SERIES,
    n_conf: int = 600,
    bin_step: float = 30.0,
    seed: int = 0xF00D,
    energy_window: float = 10.0,
) -> List[Dict[str, object]]:
    """How much of the 2D torus can two *adjacent endocyclic* torsions reach,
    as a function of ring size?

    Unrestrained ETKDG + MMFF ensemble, so this is the geometry of the ring
    talking, not the behaviour of any particular generator.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    nb = int(360 / bin_step)
    out = []
    for label, smi in series:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        rts = ring_torsions(mol)
        pair = []
        for q in rts:
            b = mol.GetBondBetweenAtoms(int(q[1]), int(q[2]))
            if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic():
                pair.append(q)
            if len(pair) == 2:
                break
        ps = AllChem.ETKDGv3()
        ps.randomSeed = int(seed)
        ps.pruneRmsThresh = -1.0
        ps.useRandomCoords = True
        AllChem.EmbedMultipleConfs(mol, numConfs=int(n_conf), params=ps)
        conv = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=5000)
        V, E = [], []
        for c, (nc, e) in zip(mol.GetConformers(), conv):
            if nc:
                continue
            P = c.GetPositions()
            V.append([dihedral_deg(P, q) for q in pair])
            E.append(float(e))
        V = np.asarray(V, float)
        E = np.asarray(E, float)
        idx = ((V + 180.0) // bin_step).astype(int) % nb
        occ = {tuple(r) for r in idx}
        keep = E <= E.min() + energy_window
        occ_w = {tuple(r) for r in idx[keep]}
        out.append(dict(
            label=label, smiles=smi, ring_size=len(rts), n_conf=int(V.shape[0]),
            pair=[list(q) for q in pair],
            mmff_range=float(E.max() - E.min()),
            occupied=len(occ), total=nb ** 2, coverage=len(occ) / nb ** 2,
            occupied_within_window=len(occ_w),
            coverage_within_window=len(occ_w) / nb ** 2,
            energy_window=energy_window, bin_step=bin_step,
        ))
    return out


def ring_torsions(mol) -> List[Tuple[int, int, int, int]]:
    """The endocyclic torsions of the largest ring, in ring order."""
    ri = mol.GetRingInfo()
    ring = max(ri.AtomRings(), key=len)
    n = len(ring)
    return [
        (ring[i], ring[(i + 1) % n], ring[(i + 2) % n], ring[(i + 3) % n])
        for i in range(n)
    ]


# --------------------------------------------------------------------------
# how coupled are the ring torsions?
# --------------------------------------------------------------------------


def ring_coupling_probe(
    system_name: str = "ring_both",
    work_dir: str = "work/ring",
    step: float = 15.0,
    force_constant: float = 1000.0,
) -> Dict[str, object]:
    """Drive torsion 0 of the ring alone; record all ring torsions."""
    from .mm import RestrainedMinimizer

    sys_ = SYSTEMS[system_name]
    top = build_topology(sys_, os.path.join(work_dir, "top"))
    mol = sys_.mol(embed_seed=0xC0FFEE, mmff=True)
    rts = ring_torsions(mol)
    driven = [tuple(int(i) for i in sys_.dihedral_indices[0])]

    mini = RestrainedMinimizer(top.prmtop, driven, zero_driven=False,
                               force_constant=force_constant)
    P = mol.GetConformer().GetPositions()
    start = dihedral_deg(P, driven[0])
    rows = []
    # sweep up and back down, warm-started: that is an adiabatic 1D scan
    sweep = list(np.arange(start, start + 360.0 + step, step))
    for tgt in sweep:
        P2, ang, _ = mini.drive(P, (dihedral_deg(P, driven[0]),), (float(tgt),),
                                max_step_deg=step)
        P = P2
        rows.append(dict(target=float(wrap_deg(tgt)),
                         achieved=[dihedral_deg(P, q) for q in rts],
                         err=float(abs(wrap_deg(ang[0] - tgt)))))
    A = np.array([r["achieved"] for r in rows], float)
    # which column of `rts` is the driven torsion (reversal invariant)
    dcol = 0
    for j, q in enumerate(rts):
        if tuple(q) == driven[0] or tuple(reversed(q)) == driven[0]:
            dcol = j
            break
    corr = []
    for j in range(A.shape[1]):
        c = np.corrcoef(np.sin(np.radians(A[:, dcol])),
                        np.sin(np.radians(A[:, j])))[0, 1]
        corr.append(float(c))
    return dict(system=system_name, ring_torsions=[list(q) for q in rts],
                driven=list(driven[0]), driven_column=dcol,
                rows=rows, corr_with_driven=corr,
                max_target_err=float(max(r["err"] for r in rows)),
                max_abs_corr_other=float(max(abs(c) for j, c in enumerate(corr)
                                             if j != dcol)))


# --------------------------------------------------------------------------
# the accessible set of ring-torsion pairs
# --------------------------------------------------------------------------


def ring_manifold_probe(
    system_name: str = "ring_both", n_conf: int = 600, seed: int = 0
) -> Dict[str, object]:
    """Dimensionality of the *accessible* ring-torsion manifold.

    Sample independent ETKDG + MMFF conformers - no restraints, no driving -
    and look at where the ring torsions actually land.  If the pair the
    ``ring_both`` system wants to drive only ever lands on a thin curve, then
    asking for an arbitrary ``(phi_1, phi_2)`` on the full torus is asking for
    geometries the ring does not have, and no amount of restraint tuning fixes
    that.

    ``coverage_frac`` is the fraction of a 30-degree-binned 2D torus that the
    ensemble ever visits, which is directly comparable with the grid study's
    ``frac_reachable``.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    sys_ = SYSTEMS[system_name]
    base = sys_.mol(embed_seed=None, mmff=False)
    rts = ring_torsions(base)
    driven = [tuple(int(i) for i in q) for q in sys_.dihedral_indices]

    mol = Chem.Mol(base)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = int(seed) if int(seed) else 0xF00D
    ps.pruneRmsThresh = -1.0
    # without useRandomCoords ETKDG returns the *same* embedding n_conf times
    # for a small ring, which would make this probe meaningless
    ps.useRandomCoords = True
    AllChem.EmbedMultipleConfs(mol, numConfs=int(n_conf), params=ps)
    conv = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=5000)

    ring_vals, driven_vals, energies = [], [], []
    for c, (nc, e) in zip(mol.GetConformers(), conv):
        if nc:                       # MMFF did not converge for this conformer
            continue
        P = c.GetPositions()
        ring_vals.append([dihedral_deg(P, q) for q in rts])
        driven_vals.append([dihedral_deg(P, q) for q in driven])
        energies.append(float(e))
    R = np.asarray(ring_vals, float)
    D = np.asarray(driven_vals, float)
    E = np.asarray(energies, float)

    X = np.column_stack([np.cos(np.radians(R)), np.sin(np.radians(R))])
    X = X - X.mean(axis=0)
    sv = np.linalg.svd(X, compute_uv=False)
    var = sv ** 2 / np.sum(sv ** 2)
    cum = np.cumsum(var)

    step = 30.0
    nb = int(360 / step)
    idx = ((D + 180.0) // step).astype(int) % nb
    occupied = {tuple(r) for r in idx}
    # only conformers within 10 kcal/mol of the best are physically relevant
    keep = E <= (E.min() + 10.0) if E.size else np.zeros(0, bool)
    occ10 = {tuple(r) for r in idx[keep]} if E.size else set()
    return dict(
        system=system_name, n_conf=int(R.shape[0]),
        ring_torsions=[list(q) for q in rts], driven=[list(q) for q in driven],
        explained_variance=[float(v) for v in var],
        n_dims_for_95pct=int(np.searchsorted(cum, 0.95) + 1),
        n_dims_for_99pct=int(np.searchsorted(cum, 0.99) + 1),
        driven_values=D.tolist(),
        mmff_energies=E.tolist(),
        mmff_range=float(E.max() - E.min()) if E.size else float("nan"),
        coverage_frac=float(len(occupied)) / (nb ** D.shape[1]),
        occupied_bins=len(occupied), total_bins=nb ** D.shape[1],
        coverage_frac_within_10kcal=float(len(occ10)) / (nb ** D.shape[1]),
        occupied_bins_within_10kcal=len(occ10),
        marginal_bins=[int(len(set(idx[:, j].tolist()))) for j in range(D.shape[1])],
        n_bins_per_axis=nb,
        bin_step=step,
    )


# --------------------------------------------------------------------------
# the coarse full grid
# --------------------------------------------------------------------------

_RW: Dict[str, object] = {}


def _ring_init(payload):
    import torch

    torch.set_num_threads(1)
    _RW["payload"] = payload
    _RW["cache"] = {}


def _ring_ctx(system_name):
    if system_name in _RW["cache"]:
        return _RW["cache"][system_name]
    from .mm import RestrainedMinimizer
    from .reference import ReferenceOptimizer
    from .strategies import RdkitSequential, WarmStart

    pay = _RW["payload"]
    sys_ = SYSTEMS[system_name]
    mol = sys_.mol(embed_seed=0xC0FFEE, mmff=True)
    fp = fingerprint(mol, mol.GetConformer().GetPositions())
    ctx = dict(
        system=sys_, mol=mol, fp=fp,
        stereo=potential_stereocenters(mol),
        rts=ring_torsions(mol),
        numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
        ref=ReferenceOptimizer(sys_.dihedral_indices, fmax=pay["fmax"],
                               steps=pay["steps"], n_threads=1),
        mm_full=RestrainedMinimizer(pay["prmtop"][system_name], sys_.dihedral_indices,
                                    zero_driven=False),
        gen_a=RdkitSequential(sys_, seed=0, rotamer=0),
    )
    ctx["gen_w"] = WarmStart(sys_, ctx["mm_full"], mode="mm", neighbour_rank=0)
    _RW["cache"][system_name] = ctx
    return ctx


def _ring_point(task):
    system_name, which, target, anchors = task
    ctx = _ring_ctx(system_name)
    t0 = time.time()
    row = dict(system=system_name, gen=which, target=list(target))
    if which == "rdkit_ringpath":
        g = ctx["gen_a"](target, None)
    else:
        from .strategies import Anchor

        ancs = [Anchor(tuple(a[0]), np.asarray(a[1], float)) for a in anchors]
        g = ctx["gen_w"](target, ancs)
    row.update(gen_reason=g.reason, gen_max_err=g.max_err)
    if g.positions is None:
        row.update(ok=False, reason=g.reason or "gen_failed", wall_time=time.time() - t0)
        return row
    gd = compare_structures(ctx["mol"], g.positions, ctx["fp"], parity_atoms=ctx["stereo"])
    row.update(gen_ring_strain=gd.max_ring_bond_strain, gen_clash=gd.clash_ratio)
    r = ctx["ref"].run(ctx["numbers"], g.positions, target, mol=ctx["mol"],
                       ref_fingerprint=fingerprint(ctx["mol"], g.positions))
    row.update(ref_reason=r.reason, e_ref=r.e_kcal, ref_max_err=r.max_err,
               ref_steps=r.n_steps, ok=bool(r.ok), reason=r.reason,
               wall_time=time.time() - t0)
    if r.positions is not None:
        row["ring_angles"] = [dihedral_deg(r.positions, q) for q in ctx["rts"]]
        d2 = compare_structures(ctx["mol"], r.positions, ctx["fp"],
                                parity_atoms=ctx["stereo"])
        row.update(ref_ring_strain=d2.max_ring_bond_strain,
                   ref_bond_strain=d2.max_bond_strain,
                   ref_clash=d2.clash_ratio)
    return row


def ring_grid_study(
    system_names: Sequence[str] = ("ring_mixed", "ring_both"),
    work_dir: str = "work/ring",
    grid_step: float = 30.0,
    fmax: float = 0.01,
    steps: int = 500,
    n_workers: Optional[int] = None,
    n_anchors: int = 24,
) -> Dict[str, object]:
    import multiprocessing as mp

    from .bench import build_anchors

    os.makedirs(work_dir, exist_ok=True)
    prmtops = {}
    anchors = {}
    for name in system_names:
        sys_ = SYSTEMS[name]
        top = build_topology(sys_, os.path.join(work_dir, "top_" + name))
        prmtops[name] = top.prmtop
        af = os.path.join(work_dir, f"anchors_{name}.json")
        if os.path.exists(af):
            anchors[name] = json.load(open(af))
        else:
            print(f"  ring anchors for {name} ...")
            a = build_anchors(sys_, top.prmtop, n_anchors=n_anchors,
                              grid_step=grid_step, fmax=fmax, steps=steps)
            anchors[name] = [[x["angles"], x["positions"]] for x in a]
            json.dump(anchors[name], open(af, "w"))

    nodes = np.arange(-180.0, 180.0, grid_step)
    tasks = []
    for name in system_names:
        d = SYSTEMS[name].d
        assert d == 2, "grid study is 2D"
        for a in nodes:
            for b in nodes:
                tasks.append((name, "rdkit_ringpath", (float(a), float(b)), None))
                if anchors[name]:
                    tasks.append((name, "warm_mm", (float(a), float(b)), anchors[name]))

    payload = dict(prmtop=prmtops, fmax=fmax, steps=steps)
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
    t0 = time.time()
    ctxmp = mp.get_context("spawn")
    with ctxmp.Pool(n_workers, initializer=_ring_init, initargs=(payload,)) as pool:
        rows = pool.map(_ring_point, tasks, chunksize=1)
    print(f"  ring grid: {len(rows)} points in {time.time()-t0:.1f}s")
    out = dict(grid_step=grid_step, nodes=[float(x) for x in nodes], rows=rows,
               systems=list(system_names))
    with open(os.path.join(work_dir, "ring_grid.json"), "w") as fh:
        json.dump(out, fh)
    return out


def summarize_ring(out: Dict[str, object]) -> Dict[str, object]:
    res: Dict[str, object] = {}
    for name in out["systems"]:
        for which in ("rdkit_ringpath", "warm_mm"):
            sub = [r for r in out["rows"] if r["system"] == name and r["gen"] == which]
            if not sub:
                continue
            ok = [r for r in sub if r.get("ok")]
            e = np.array([r["e_ref"] for r in ok], float) if ok else np.array([])
            errs = np.array([r["gen_max_err"] for r in sub
                             if r.get("gen_max_err") is not None
                             and np.isfinite(r["gen_max_err"])], float)
            causes: Dict[str, int] = {}
            for r in sub:
                if r.get("ok"):
                    continue
                causes[str(r.get("reason") or "unknown")] = \
                    causes.get(str(r.get("reason") or "unknown"), 0) + 1
            res[f"{name}/{which}"] = dict(
                n=len(sub), n_ok=len(ok), frac_reachable=len(ok) / max(1, len(sub)),
                gen_err_median=float(np.median(errs)) if errs.size else float("nan"),
                gen_err_p95=float(np.percentile(errs, 95)) if errs.size else float("nan"),
                e_range=float(e.max() - e.min()) if e.size else float("nan"),
                e_p95_above_min=float(np.percentile(e - e.min(), 95)) if e.size else float("nan"),
                causes=dict(sorted(causes.items(), key=lambda kv: -kv[1])),
            )
    return res
