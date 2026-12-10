"""Bookkeeping invariances: the class of bug the DESIGN 5.2 keying hazard is in.

Phase 3 found that ``SamplePoint.angles_instances`` is keyed by **position**
in a ``TorsionInstance`` list that nothing carries alongside it, so a refit
handed a same-length but differently ordered list produced parameters wrong by
17 (butanol) and 67 (ccssco) kcal/mol *while the training RMSE went down*.
This module hunts the rest of that family: every place where an answer could
depend on an ordering, a labelling or an index convention that is an accident
of the input rather than a property of the molecule.

Each invariant below is stated as "the fitted parameters and the exported
frcmod are unchanged, **or** the code raises a clear error".  Where a quantity
is legitimately free to change -- a rank-deficient design matrix has many
equivalent parameter splits -- the test asserts the invariant that actually
matters (the energy, or the canonical choice) and says so.

Everything in the first half runs with nothing but NumPy: the molecules are
hand-written mol2 strings.  The AmberTools / OpenMM / ParmEd parts skip
cleanly, and so do the parts that need the committed ground-truth grids.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest

from parametrizani2 import topology as T
from parametrizani2.basis import TorsionBasis
from parametrizani2.fitting import (
    InstanceKeyingError,
    amber_correction,
    build_fit_data,
    constant_offset,
    fit,
    fit_surface,
    fitted_energies,
    preprocess,
    rmse_relative,
    to_frcmod,
)
from parametrizani2.types import (
    DihedralSpec,
    FitSettings,
    FitTerm,
    ParameterSet,
    SamplePoint,
    wrap_deg,
)

# --------------------------------------------------------------------------
# backend gates
# --------------------------------------------------------------------------

HAS_AMBERTOOLS = T.ambertools_available()


def _have(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover
        return False


HAS_OPENMM = _have("openmm")
HAS_PARMED = _have("parmed")

needs_ambertools = pytest.mark.needs_ambertools(
    pytest.mark.skipif(not HAS_AMBERTOOLS, reason="antechamber/parmchk2/tleap absent")
)
needs_openmm = pytest.mark.needs_openmm(
    pytest.mark.skipif(not HAS_OPENMM, reason="OpenMM absent")
)
needs_parmed = pytest.mark.skipif(not HAS_PARMED, reason="ParmEd absent")

GRIDS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks",
    "ground_truth",
)


# --------------------------------------------------------------------------
# hand-written molecules
# --------------------------------------------------------------------------

#: n-butane, GAFF2 types.  Symmetric: the two methyls put 10 instances on the
#: single ``c3-c3-c3-hc`` quartet and 16 on ``hc-c3-c3-hc``, all aliased with
#: the driven ``c3-c3-c3-c3``, which is what makes it the hard case for term
#: selection.
BUTANE_MOL2 = """@<TRIPOS>MOLECULE
BUT
   14    13     1     0     0
SMALL
bcc


@<TRIPOS>ATOM
      1 C1          -1.9300     0.3400     0.0000 c3         1 BUT      -0.094000
      2 C2          -0.6400    -0.4700     0.0000 c3         1 BUT      -0.060000
      3 C3           0.6400     0.4700     0.0000 c3         1 BUT      -0.060000
      4 C4           1.9300    -0.3400     0.0000 c3         1 BUT      -0.094000
      5 H1          -2.0400     0.9700     0.8900 hc         1 BUT       0.031000
      6 H2          -2.0400     0.9700    -0.8900 hc         1 BUT       0.031000
      7 H3          -2.7800    -0.3400     0.0000 hc         1 BUT       0.031000
      8 H4          -0.6300    -1.1300     0.8800 hc         1 BUT       0.030000
      9 H5          -0.6300    -1.1300    -0.8800 hc         1 BUT       0.030000
     10 H6           0.6300     1.1300     0.8800 hc         1 BUT       0.030000
     11 H7           0.6300     1.1300    -0.8800 hc         1 BUT       0.030000
     12 H8           2.0400    -0.9700     0.8900 hc         1 BUT       0.031000
     13 H9           2.0400    -0.9700    -0.8900 hc         1 BUT       0.031000
     14 H10          2.7800     0.3400     0.0000 hc         1 BUT       0.031000
@<TRIPOS>BOND
     1     1     2 1
     2     2     3 1
     3     3     4 1
     4     1     5 1
     5     1     6 1
     6     1     7 1
     7     2     8 1
     8     2     9 1
     9     3    10 1
    10     3    11 1
    11     4    12 1
    12     4    13 1
    13     4    14 1
@<TRIPOS>SUBSTRUCTURE
     1 BUT         1 TEMP              0 ****  ****    0 ROOT
"""

#: N-methylformamide.  Two reasons it is here: its amide bond carries **four
#: distinct type quartets** (``c3-ns-c-o``, ``c3-ns-c-h5``, ``hn-ns-c-o``,
#: ``h5-c-ns-hn``), which is the "several quartets on one central bond" case;
#: and its methyl puts exactly three instances on ``c-ns-c3-h1``.  It also has
#: one-character GAFF types (``o``, ``c``), which stress the 11-column type
#: field.
NMF_MOL2 = """@<TRIPOS>MOLECULE
NMF
    9     8     1     0     0
SMALL
bcc


@<TRIPOS>ATOM
      1 O1           1.3640     1.4110     0.4250 o          1 MOL      -0.606100
      2 C1           1.3310     0.2570     0.0260 c          1 MOL       0.656900
      3 N1           0.2000    -0.4770    -0.2210 ns         1 MOL      -0.588900
      4 C2          -1.1130     0.0540     0.0430 c3         1 MOL       0.072300
      5 H1           2.2470    -0.3230    -0.1790 h5         1 MOL       0.025200
      6 H2           0.2990    -1.4610    -0.4340 hn         1 MOL       0.308500
      7 H3          -1.8350    -0.4780    -0.5800 h1         1 MOL       0.044033
      8 H4          -1.3470    -0.1070     1.0980 h1         1 MOL       0.044033
      9 H5          -1.1460     1.1250    -0.1780 h1         1 MOL       0.044033
@<TRIPOS>BOND
     1     1     2 2
     2     2     3 1
     3     3     4 1
     4     2     5 1
     5     3     6 1
     6     4     7 1
     7     4     8 1
     8     4     9 1
@<TRIPOS>SUBSTRUCTURE
     1 MOL         1 TEMP              0 ****  ****    0 ROOT
"""


# --------------------------------------------------------------------------
# scaffolding: relabel a molecule, and make real geometries
# --------------------------------------------------------------------------


def _permute_mol2(text: str, perm) -> str:
    """The same molecule with its atoms relabelled; ``perm[new] = old``."""
    head, atoms, bonds, tail = [], [], [], []
    where = "head"
    for raw in text.splitlines():
        if raw.startswith("@<TRIPOS>"):
            tag = raw.strip()[len("@<TRIPOS>") :].upper()
            if tag == "ATOM":
                where = "atom"
                head.append(raw)
                continue
            if tag == "BOND":
                where = "bond"
                bonds.append(raw)
                continue
            where = "tail"
            tail.append(raw)
            continue
        {"head": head, "atom": atoms, "bond": bonds, "tail": tail}[where].append(raw)

    real = [l for l in atoms if l.split() and l.split()[0].isdigit()]
    assert len(real) == len(perm)
    new_of = {old: new for new, old in enumerate(perm)}
    out_atoms = []
    for new_idx, old_idx in enumerate(perm):
        p = real[old_idx].split()
        out_atoms.append(
            "%7d %-8s %9s %9s %9s %-10s %s %-8s %9s"
            % (new_idx + 1, p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8])
        )
    out_bonds, n = [], 0
    for l in bonds:
        p = l.split()
        if l.startswith("@<TRIPOS>") or not p or not p[0].isdigit():
            out_bonds.append(l)
            continue
        n += 1
        out_bonds.append(
            "%6d %5d %5d %s"
            % (n, new_of[int(p[1]) - 1] + 1, new_of[int(p[2]) - 1] + 1, p[3])
        )
    return "\n".join(head + out_atoms + out_bonds + tail) + "\n"


def _branch(topology, j, k):
    """Atoms on ``k``'s side when the bond ``j``-``k`` is cut (``k`` included)."""
    adj = topology.neighbors
    seen, out, stack = {j, k}, {k}, [k]
    while stack:
        node = stack.pop()
        for nb in adj[node]:
            if nb in seen:
                continue
            seen.add(nb)
            out.add(nb)
            stack.append(nb)
    return sorted(out)


def _rotate(topology, positions, j, k, degrees):
    """Rigidly rotate the ``k`` side of bond ``j``-``k`` about the bond axis."""
    P = np.array(positions, dtype=float, copy=True)
    axis = P[k] - P[j]
    axis = axis / np.linalg.norm(axis)
    t = math.radians(float(degrees))
    K = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
    )
    R = math.cos(t) * np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * np.outer(
        axis, axis
    )
    for i in _branch(topology, j, k):
        if i == k:
            continue
        P[i] = P[k] + R @ (P[i] - P[k])
    return P


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return T.read_mol2(str(path)), str(path)


#: A planted additive torsion surface, per canonical quartet key.  Deliberately
#: representable in the GAFF basis so that any residual is bookkeeping and not
#: model error.
TRUTH = {
    "c3-c3-c3-c3": {3: (0.45, 0.0), 1: (0.21, -0.13)},
    "c3-c3-c3-hc": {3: (0.07, 0.0)},
    "hc-c3-c3-hc": {3: (0.04, 0.0), 2: (0.02, 0.01)},
    "c3-ns-c-o": {2: (1.30, 0.0), 1: (0.25, 0.11)},
    "c-ns-c3-h1": {3: (0.08, 0.0)},
}
CONSTANT = 7.0


def _geometries(topology, rot_bonds, n=120, seed=0):
    rng = np.random.default_rng(seed)
    base = np.asarray(topology.coords, dtype=float)
    out = []
    for _ in range(n):
        P = base
        for (j, k) in rot_bonds:
            P = _rotate(topology, P, j, k, rng.uniform(-180.0, 180.0))
        out.append(P)
    return out


def _truth_energy(instances, angles):
    e = 0.0
    for pos, inst in enumerate(instances):
        terms = TRUTH.get(inst.quartet_key)
        if not terms:
            continue
        phi = math.radians(float(angles[pos]))
        for n, (a, b) in terms.items():
            e += a * math.cos(n * phi) + b * math.sin(n * phi)
    return e + CONSTANT


def _points(inventory, driven, geoms, *, with_geometry=True):
    """``SamplePoint``s whose ``angles_instances`` really were measured on the
    stored geometry with the stored instance list."""
    quartets = [tuple(i.indices) for i in inventory.instances]
    pts = []
    for i, P in enumerate(geoms):
        inst = T.measure_dihedrals(P, quartets)
        drv = T.measure_dihedrals(P, driven)
        pts.append(
            SamplePoint(
                point_id=i,
                target=tuple(float(x) for x in drv),
                e_ref=_truth_energy(inventory.instances, inst),
                e_mm=0.0,
                angles_mm=tuple(float(x) for x in drv),
                angles_ref=tuple(float(x) for x in drv),
                geom_mm=P.copy() if with_geometry else None,
                geom_ref=P.copy() if with_geometry else None,
                angles_instances={p: float(v) for p, v in enumerate(inst)},
                ok=True,
            )
        )
    return pts


def _system(tmp_path, mol2_text, driven_old, rot_old, perm=None, name="m.mol2"):
    """Build the molecule (optionally relabelled) and everything a fit needs."""
    nat = len([
        l for l in mol2_text.splitlines()
        if l.split() and l.split()[0].isdigit() and len(l.split()) > 8
    ])
    perm = list(range(nat)) if perm is None else list(perm)
    text = mol2_text if perm == list(range(nat)) else _permute_mol2(mol2_text, perm)
    topo, path = _write(tmp_path, name, text)
    new_of = {old: new for new, old in enumerate(perm)}
    driven = [tuple(new_of[i] for i in q) for q in driven_old]
    rot = [(new_of[j], new_of[k]) for j, k in rot_old]
    specs = T.resolve_dihedral_specs(
        topo,
        [DihedralSpec(indices=q, name="d%d" % i) for i, q in enumerate(driven)],
    )
    inv = T.build_torsion_inventory(topo, specs)
    return dict(topo=topo, path=path, specs=specs, inv=inv, driven=driven, rot=rot)


BUTANE_DRIVEN = [(0, 1, 2, 3)]
BUTANE_ROT = [(1, 2), (0, 1), (2, 3)]
NMF_DRIVEN = [(0, 1, 2, 3)]
NMF_ROT = [(1, 2), (2, 3)]

SHARED_FIXED = dict(
    design_mode="shared",
    term_search="none",
    model_selection="fixed",
    periodicities=(1, 2, 3),
    on_rank_deficient="warn",
)


def _param_table(result):
    return {
        key: sorted(
            (t.periodicity, round(t.pk, 10), round(t.phase % 360.0, 8), t.idivf)
            for t in ps.terms
        )
        for key, ps in result.parameter_sets.items()
    }


# ==========================================================================
# 1. a permuted atom order in the input
# ==========================================================================


def test_relabelling_the_atoms_leaves_the_inventory_unchanged(tmp_path):
    """Instance counts, quartet spellings and the zero set are molecular facts.

    They must not depend on the order the atoms happen to be written in.  The
    lists are reported (and compared, by ``mm.py`` and by ``update_frcmod``) so
    their *order* is pinned too, not just their content.
    """
    perm = [11, 10, 7, 6, 4, 1, 12, 3, 8, 0, 2, 9, 5, 13]
    a = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="a.mol2")
    b = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, perm, name="b.mol2")

    ia, ib = a["inv"], b["inv"]
    assert ia.n_instances == ib.n_instances == 27
    assert {k: len(v) for k, v in ia.by_quartet.items()} == {
        k: len(v) for k, v in ib.by_quartet.items()
    }
    assert ia.quartet_atom_types == ib.quartet_atom_types
    assert ia.driven_quartet_keys == ib.driven_quartet_keys
    # the *ordered* lists, not just the sets
    assert ia.type_bond_quartets == ib.type_bond_quartets
    assert ia.zero_targets(ia.driven_quartet_keys) == ib.zero_targets(
        ib.driven_quartet_keys
    )


def test_relabelling_the_atoms_leaves_the_fitted_parameters_unchanged(tmp_path):
    """The headline invariant, in the shipped default configuration.

    Butane is the hard case: its methyl hydrogens make every ``hc`` quartet's
    design column aliased with the driven ``c3-c3-c3-c3`` one, so the greedy
    search faces exact ties and the tie-break decides which quartet carries
    the barrier.  Before ``select_term_sets`` was given a canonical scan order
    this relabelling moved whole terms between quartets -- the driven set came
    out *empty* and 0.25 kcal/mol of its ``n = 1`` amplitude turned up on
    ``c3-c3-c3-hc`` -- for an identical training energy.  A different force
    field for the same molecule, with no diagnostic.
    """
    perm = [11, 10, 7, 6, 4, 1, 12, 3, 8, 0, 2, 9, 5, 13]
    fs = FitSettings(design_mode="shared", random_state=0, on_rank_deficient="warn")

    out = []
    for tag, p in (("a", None), ("b", perm)):
        sysinfo = _system(
            tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, p, name=f"{tag}.mol2"
        )
        geoms = _geometries(sysinfo["topo"], sysinfo["rot"], seed=0)
        pts = _points(sysinfo["inv"], sysinfo["driven"], geoms)
        data = build_fit_data(pts, sysinfo["specs"], sysinfo["inv"].instances, fs)
        out.append((sysinfo, data, fit(data, fs, specs=sysinfo["specs"])))

    (_, data_a, res_a), (_, data_b, res_b) = out
    # the key *order* in the design matrix does change: in shared mode it is
    # the instance order.  That is the input to the bug, not the bug.
    assert list(data_a.angles) != list(data_b.angles)

    assert res_a.term_sets == res_b.term_sets
    assert res_a.n_params == res_b.n_params
    assert res_a.rank == res_b.rank
    ta, tb = _param_table(res_a), _param_table(res_b)
    assert set(ta) == set(tb)
    for key in ta:
        assert len(ta[key]) == len(tb[key]), key
        for x, y in zip(ta[key], tb[key]):
            assert x[0] == y[0]
            assert x[1] == pytest.approx(y[1], abs=1e-9), (key, x, y)
            assert abs(((x[2] - y[2] + 180) % 360) - 180) < 1e-6, (key, x, y)
            assert x[3] == y[3]


def test_relabelling_the_atoms_leaves_the_exported_frcmod_identical(tmp_path):
    """Byte-for-byte on the ``DIHE`` records -- the file that ships."""
    perm = [11, 10, 7, 6, 4, 1, 12, 3, 8, 0, 2, 9, 5, 13]
    fs = FitSettings(design_mode="shared", random_state=0, on_rank_deficient="warn")
    baseline = tmp_path / "base.frcmod"
    baseline.write_text(
        "Remark\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n"
        "X -c3-c3-X    9    1.400         0.000           3.000\n"
        "c3-c3-c3-c3   1    0.520         0.000           3.000\n"
        "\nIMPROPER\n\nNONBON\n\n"
    )

    dihe = []
    for tag, p in (("a", None), ("b", perm)):
        sysinfo = _system(
            tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, p, name=f"{tag}.mol2"
        )
        geoms = _geometries(sysinfo["topo"], sysinfo["rot"], seed=0)
        pts = _points(sysinfo["inv"], sysinfo["driven"], geoms)
        res = fit(
            build_fit_data(pts, sysinfo["specs"], sysinfo["inv"].instances, fs),
            fs,
            specs=sysinfo["specs"],
        )
        out = str(tmp_path / f"{tag}.frcmod")
        report = T.update_frcmod(
            str(baseline), res.parameter_sets, out, inventory=sysinfo["inv"]
        )
        dihe.append(
            (
                sorted(report.fitted_quartets),
                sorted(report.zeroed_quartets),
                [l for l in open(out).read().splitlines() if "-c3" in l or "c3-" in l],
            )
        )
    assert dihe[0] == dihe[1]


def test_the_term_search_scan_order_is_canonical_not_positional():
    """The unit-level regression for the fix, with no chemistry involved.

    Two ``FitData`` objects differing only in the *insertion order* of their
    angle blocks must select the same model.  Tied candidates are decided by
    the first one visited, so without a canonical scan order this is exactly
    how an atom relabelling leaked into the exported parameters.
    """
    rng = np.random.default_rng(0)
    phi = rng.uniform(-180.0, 180.0, size=200)
    # two perfectly aliased columns: the same angle under two keys
    y = 0.6 * np.cos(np.radians(3 * phi)) + 0.2 * np.cos(np.radians(phi))
    angles = np.column_stack([phi, phi])

    first = fit_surface(
        angles, y, keys=["aaa-aaa-aaa-aaa", "zzz-zzz-zzz-zzz"],
        settings=FitSettings(random_state=0, on_rank_deficient="warn"),
    )
    second = fit_surface(
        angles, y, keys=["zzz-zzz-zzz-zzz", "aaa-aaa-aaa-aaa"],
        settings=FitSettings(random_state=0, on_rank_deficient="warn"),
    )
    assert first.term_sets == second.term_sets
    assert _param_table(first) == _param_table(second)


# ==========================================================================
# 2. a reversed dihedral definition: a-b-c-d vs d-c-b-a
# ==========================================================================


def test_measuring_a_dihedral_is_reversal_invariant():
    """``phi(i,j,k,l) == phi(l,k,j,i)`` -- the identity the canonical key
    assumes.  Checked numerically, because the two code paths are different
    arithmetic and only agree to floating point."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        P = rng.normal(size=(4, 3))
        try:
            fwd = T.measure_dihedral(P, 0, 1, 2, 3)
            rev = T.measure_dihedral(P, 3, 2, 1, 0)
        except ValueError:
            continue
        assert abs(float(wrap_deg(fwd - rev))) < 1e-9


def test_a_reversed_driven_dihedral_is_the_same_fit_and_the_same_frcmod(tmp_path):
    """``DihedralSpec.quartet_key`` claims to canonicalise reversal.  This
    checks the claim end to end rather than on the key alone: the resolved
    types, the inventory's ``is_driven`` flags, the fitted parameters and the
    exported ``DIHE`` lines must all be identical."""
    fs = FitSettings(**SHARED_FIXED)
    results = {}
    for tag, q in (("fwd", (0, 1, 2, 3)), ("rev", (3, 2, 1, 0))):
        topo, _ = _write(tmp_path, f"nmf_{tag}.mol2", NMF_MOL2)
        specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=q, name="amide")])
        inv = T.build_torsion_inventory(topo, specs)
        geoms = _geometries(topo, NMF_ROT, n=90, seed=3)
        pts = _points(inv, [q], geoms)
        res = fit(build_fit_data(pts, specs, inv.instances, fs), fs, specs=specs)
        results[tag] = (specs, inv, res, to_frcmod(res))

    (sf, inf, rf, tf), (sr, inr, rr, tr) = results["fwd"], results["rev"]
    assert sf[0].quartet_key == sr[0].quartet_key == "c3-ns-c-o"
    assert tuple(reversed(sr[0].atom_types)) == sf[0].atom_types
    assert [i.is_driven for i in inf.instances] == [i.is_driven for i in inr.instances]
    assert rf.term_sets == rr.term_sets
    assert _param_table(rf) == _param_table(rr)
    assert tf == tr


def test_a_reversed_parameter_set_cannot_be_exported_twice(tmp_path):
    """Two spellings of one reversal-symmetric type are **one** parameter set,
    and ``update_frcmod`` must refuse them rather than write both."""
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    baseline = tmp_path / "b.frcmod"
    baseline.write_text("Remark\nMASS\n\nDIHE\n\nIMPROPER\n\nNONBON\n\n")
    sets = {
        "c3-ns-c-o": ParameterSet(
            "c3-ns-c-o", ("c3", "ns", "c", "o"), [FitTerm(2, 1.0, 180.0)]
        ),
        "o-c-ns-c3": ParameterSet(
            "o-c-ns-c3", ("o", "c", "ns", "c3"), [FitTerm(2, 0.5, 0.0)]
        ),
    }
    with pytest.raises(ValueError, match="same canonical quartet"):
        T.update_frcmod(
            str(baseline), sets, str(tmp_path / "o.frcmod"), inventory=inv
        )


# ==========================================================================
# 3. several instances share one type quartet (a methyl contributes three)
# ==========================================================================


def test_a_methyl_contributes_three_instances_and_shared_mode_sums_them(tmp_path):
    """The ``shared`` design column is the **sum** over the instances.

    Checked against an independently computed sum rather than against another
    call of the same code.
    """
    fs = FitSettings(**SHARED_FIXED)
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    inv = T.build_torsion_inventory(topo, specs)
    methyl = "c-ns-c3-h1"
    assert len(inv.by_quartet[methyl]) == 3

    geoms = _geometries(topo, NMF_ROT, n=40, seed=1)
    pts = _points(inv, [(0, 1, 2, 3)], geoms)
    data = build_fit_data(pts, specs, inv.instances, fs)
    assert data.angles[methyl].shape[1] == 3

    basis = TorsionBasis.fourier({methyl: (3,)}, global_constant=False)
    column = basis.design_matrix({methyl: data.angles[methyl]})[:, 0]
    expected = np.sum(np.cos(np.radians(3 * data.angles[methyl])), axis=1)
    assert np.allclose(column, expected, atol=0, rtol=1e-12)
    # and the three angles really are the three distinct methyl torsions
    assert np.allclose(
        np.sort(np.abs(wrap_deg(np.diff(data.angles[methyl], axis=1)))),
        120.0,
        atol=3.0,
    )


@pytest.mark.parametrize("idivf", [1, 2, 3])
def test_the_exported_pk_idivf_reproduce_the_shared_mode_total(tmp_path, idivf):
    """``IDIVF`` is the place a per-instance factor would hide.

    In ``shared`` mode the design column already sums over instances, so the
    exported series must be applied once per instance with ``PK/IDIVF`` equal
    to the fitted amplitude.  The test compares the exported AMBER energy with
    the fitted correction on relative energies -- the two differ by the
    unexportable constant by construction -- for several ``IDIVF``, which all
    have to give the same physics.
    """
    fs = FitSettings(idivf=idivf, **SHARED_FIXED)
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    inv = T.build_torsion_inventory(topo, specs)
    geoms = _geometries(topo, NMF_ROT, n=90, seed=2)
    pts = _points(inv, [(0, 1, 2, 3)], geoms)
    data = build_fit_data(pts, specs, inv.instances, fs)
    res = fit(data, fs, specs=specs)

    assert {t.idivf for ps in res.parameter_sets.values() for t in ps.terms} == {idivf}
    e_fit = fitted_energies(res, data.angles)
    e_amber = amber_correction(res.parameter_sets, data.angles)
    assert rmse_relative(e_fit, e_amber) < 1e-10
    # a quartet with three instances must contribute three times
    assert res.instances_per_set["c-ns-c3-h1"] == 3


def test_the_stated_constant_offset_counts_instances_not_parameter_sets(tmp_path):
    """Every AMBER term's ``+PK/IDIVF`` lands once **per instance**.

    ``to_frcmod`` used to state ``c0 - sum_q sum_n PK/IDIVF``, which is the
    one-instance-per-set answer and is only right in ``nominal`` mode.  On
    n-butane in ``shared`` mode it claimed 6.1416 kcal/mol against a true
    3.6797 -- a 2.46 kcal/mol misstatement in the line written into the
    shipped frcmod.  Nothing *computed* depended on it (every comparison in
    the package is mean-centred), but the file said the wrong thing.
    """
    fs = FitSettings(**SHARED_FIXED)
    sysinfo = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="b.mol2")
    geoms = _geometries(sysinfo["topo"], sysinfo["rot"], seed=0)
    pts = _points(sysinfo["inv"], sysinfo["driven"], geoms)
    data = build_fit_data(pts, sysinfo["specs"], sysinfo["inv"].instances, fs)
    res = fit(data, fs, specs=sysinfo["specs"])

    assert res.instances_per_set == {
        "c3-c3-c3-c3": 1, "c3-c3-c3-hc": 10, "hc-c3-c3-hc": 16
    }
    measured = float(
        np.mean(
            fitted_energies(res, data.angles)
            - amber_correction(res.parameter_sets, data.angles)
        )
    )
    assert constant_offset(res) == pytest.approx(measured, abs=1e-9)

    naive = res.constant - sum(
        t.pk / t.idivf for ps in res.parameter_sets.values() for t in ps.terms
    )
    assert abs(naive - measured) > 1.0, "butane no longer exposes the misstatement"
    assert f"{constant_offset(res):.6f}" in to_frcmod(res).splitlines()[0]
    assert "instances per set" in to_frcmod(res).splitlines()[0]


# ==========================================================================
# 4. two fitted dihedrals mapping to the same type quartet (tied parameters)
# ==========================================================================


def test_two_driven_dihedrals_on_one_quartet_are_one_parameter_set(tmp_path):
    """DESIGN 3.5.  The count of *parameters* has to reflect the tying too,
    otherwise a report overstates the degrees of freedom that were fitted."""
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    tied = [(1, 2, 3, 6), (1, 2, 3, 7)]        # two methyl hydrogens
    free = [(0, 1, 2, 3), (1, 2, 3, 6)]        # amide + one methyl hydrogen
    for qs, n_keys in ((tied, 1), (free, 2)):
        specs = T.resolve_dihedral_specs(
            topo, [DihedralSpec(indices=q, name="d%d" % i) for i, q in enumerate(qs)]
        )
        inv = T.build_torsion_inventory(topo, specs)
        assert len(inv.driven_quartet_keys) == n_keys
        geoms = _geometries(topo, NMF_ROT, n=60, seed=4)
        pts = _points(inv, qs, geoms)
        fs = FitSettings(
            design_mode="nominal",
            term_search="none",
            model_selection="fixed",
            periodicities=(1, 2, 3),
            on_rank_deficient="warn",
        )
        data = build_fit_data(pts, specs, None, fs)
        res = fit(data, fs, specs=specs)
        assert len(data.angles) == n_keys
        assert len(res.parameter_sets) == n_keys
        # 2 columns per periodicity per set, plus the global constant
        assert res.n_params == 6 * n_keys + 1
        if n_keys == 1:
            key = inv.driven_quartet_keys[0]
            assert data.angles[key].shape[1] == 2, "the tied block must be a sum"


def test_a_tied_pair_is_not_two_free_dihedrals():
    """Repeating a key in ``fit_surface`` ties the two dihedrals, and the
    parameter count halves.  The pure-array route to the same invariant."""
    rng = np.random.default_rng(1)
    angles = rng.uniform(-180.0, 180.0, size=(80, 2))
    y = 0.3 * np.sum(np.cos(np.radians(3 * angles)), axis=1)
    settings = FitSettings(
        term_search="none", model_selection="fixed", periodicities=(1, 2, 3)
    )
    tied = fit_surface(angles, y, keys=["k", "k"], settings=settings)
    free = fit_surface(angles, y, keys=["k1", "k2"], settings=settings)
    assert len(tied.parameter_sets) == 1 and tied.n_params == 7
    assert len(free.parameter_sets) == 2 and free.n_params == 13
    assert tied.rmse_train < 1e-10


# ==========================================================================
# 5. several distinct quartets on one central bond (the zeroing scope)
# ==========================================================================


def test_one_central_bond_carries_several_quartets_and_all_are_zeroed(tmp_path):
    """N-methylformamide's amide bond carries four distinct type quartets.

    Zeroing is at the level of atom **types**, so all four have to be
    neutralised and each needs its own explicit specific line -- a frcmod
    wildcard does not override a specific ``gaff2.dat`` entry.
    """
    topo, path = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    specs = T.resolve_dihedral_specs(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    inv = T.build_torsion_inventory(topo, specs)
    on_bond = inv.quartets_on_type_bond(T.canonical_bond_key("c", "ns"))
    assert len(on_bond) == 4
    assert set(on_bond) == {
        "c3-ns-c-h5", "c3-ns-c-o", "h5-c-ns-hn", "hn-ns-c-o",
    }

    baseline = tmp_path / "b.frcmod"
    baseline.write_text(
        "Remark\nMASS\n\nDIHE\n"
        "X -c -ns-X    4    2.500       180.000           2.000\n"
        "\nIMPROPER\nc3-ns-c -o         10.5          180.0         2.0\n"
        "\nNONBON\n\n"
    )
    out = str(tmp_path / "o.frcmod")
    report = T.update_frcmod(
        str(baseline),
        {"c3-ns-c-o": ParameterSet(
            "c3-ns-c-o", ("c3", "ns", "c", "o"), [FitTerm(2, 1.25, 180.0)]
        )},
        out,
        inventory=inv,
        title=None,
    )
    assert report.fitted_quartets == ["c3-ns-c-o"]
    assert set(report.zeroed_quartets) == {
        "c3-ns-c-h5", "h5-c-ns-hn", "hn-ns-c-o", "X-c-ns-X",
    }
    # one explicit zero line per quartet, exactly once
    sets = T.read_frcmod(out)
    for key in ("c3-ns-c-h5", "h5-c-ns-hn", "hn-ns-c-o"):
        assert [(t.periodicity, t.pk) for t in sets[key].terms] == [(1, 0.0)]
    # the baseline wildcard is zeroed in place, never deleted
    assert [(t.periodicity, t.pk) for t in sets["X-c-ns-X"].terms] == [(1, 0.0)]
    # and the IMPROPER record is left exactly as it was
    assert "c3-ns-c -o         10.5          180.0         2.0" in open(out).read()


def test_an_improper_record_cannot_take_the_place_of_a_proper_zero(tmp_path):
    """AMBER writes impropers with the central atom third, so ``c3-ns-c-o`` is
    simultaneously a legal improper and the canonical spelling of the amide
    proper torsion.  The proper zero must still be written, and the improper
    must not be mistaken for it -- the quartet appears in both sections with
    different numbers."""
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    baseline = tmp_path / "b.frcmod"
    baseline.write_text(
        "Remark\nMASS\n\nDIHE\n"
        "c3-ns-c -o    4    2.500       180.000           2.000\n"
        "\nIMPROPER\nhn-ns-c -o         10.5          180.0         2.0\n"
        "\nNONBON\n\n"
    )
    out = str(tmp_path / "o.frcmod")
    report = T.update_frcmod(
        str(baseline),
        {"c3-ns-c-h5": ParameterSet(
            "c3-ns-c-h5", ("c3", "ns", "c", "h5"), [FitTerm(2, 0.4, 0.0)]
        )},
        out,
        inventory=inv,
        title=None,
    )
    # hn-ns-c-o lives ONLY in IMPROPER, so it is not in the baseline DIHE set
    assert "hn-ns-c-o" in report.added_zero_quartets
    sets = T.read_frcmod(out)
    assert [(t.periodicity, t.pk) for t in sets["hn-ns-c-o"].terms] == [(1, 0.0)]
    text = open(out).read()
    assert "hn-ns-c -o         10.5          180.0         2.0" in text


# ==========================================================================
# 6. periodic duplicates: -180 and +180 are one grid node
# ==========================================================================


def test_plus_and_minus_180_are_the_same_point_and_are_not_double_counted():
    data = _flat_data([[-180.0], [180.0], [0.0], [90.0]], [1.0, 1.0, 2.0, 3.0])
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        out = preprocess(data, FitSettings())
    assert out.n_points == 3
    assert out.n_dropped["periodic_duplicate"] == 1
    assert sorted(out.angles["dih1"].ravel()) == [-180.0, 0.0, 90.0]


def test_the_duplicate_key_is_periodic_at_the_seam():
    """Values a hair either side of the branch cut are the same point.

    ``wrap_deg`` already collapses the two *exact* names of the node, but
    ``+180 - eps`` and ``-180 + eps`` are ``2 eps`` apart on the circle and
    360 apart numerically, so a non-periodic bucket key would count them
    twice.
    """
    eps = 1e-7                      # well inside the 1e-6 default tolerance
    data = _flat_data(
        [[180.0 - eps], [-180.0 + eps], [-180.0], [0.0]], [1.0, 1.0, 1.0, 2.0]
    )
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        out = preprocess(data, FitSettings())
    assert out.n_points == 2
    assert out.n_dropped["periodic_duplicate"] == 2


def test_a_genuine_near_seam_pair_is_still_two_points():
    """The complement: the collapse must not swallow points that differ by
    more than the tolerance just because they sit near the cut."""
    data = _flat_data([[179.0], [-179.0], [0.0]], [1.0, 2.0, 3.0])
    out = preprocess(data, FitSettings())
    assert out.n_points == 3
    assert "periodic_duplicate" not in out.n_dropped


def test_a_duplicated_node_does_not_get_double_weight():
    """"De-duplicated **or** correctly weighted, never double-counted": with
    ``dedup_mode='off'`` the repeated node weighs twice as much in the fit, and
    that is exactly what the default collapse prevents."""
    angles = [[0.0], [90.0], [180.0], [-180.0], [-90.0]]
    energies = [1.0, 2.0, 3.0, 3.0, 4.0]
    kept = preprocess(_flat_data(angles, energies),
                      FitSettings(dedup_mode="off"))
    assert kept.n_points == 5
    _, counts = np.unique(np.round(kept.angles["dih1"].ravel(), 6),
                          return_counts=True)
    assert counts.max() == 2
    with pytest.warns(RuntimeWarning, match="periodic duplicate"):
        collapsed = preprocess(_flat_data(angles, energies), FitSettings())
    _, counts = np.unique(np.round(collapsed.angles["dih1"].ravel(), 6),
                          return_counts=True)
    assert counts.max() == 1


def _flat_data(angles, energies):
    from parametrizani2.fitting import fit_data_from_arrays

    return fit_data_from_arrays(np.asarray(angles, dtype=float), energies)


# ==========================================================================
# 7. index conventions: RDKit / mol2 / prmtop / ASE
# ==========================================================================


def test_mol2_bond_records_are_one_based_and_the_topology_is_zero_based(tmp_path):
    """The only 1-based source in the pipeline.  ``types.py`` documents
    0-based everywhere downstream, so this boundary is where an off-by-one
    would start."""
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    # the file says "1 1 2 2": O1=C1, i.e. atoms 0 and 1 zero-based
    assert (0, 1) in topo.bonds
    assert topo.atom_names[0] == "O1" and topo.atom_types[0] == "o"
    assert topo.atom_names[topo.n_atoms - 1] == "H5"
    assert max(max(b) for b in topo.bonds) == topo.n_atoms - 1
    # and nothing 1-based leaked in: atom n_atoms would be out of range
    assert all(0 <= a < topo.n_atoms and 0 <= b < topo.n_atoms for a, b in topo.bonds)


def test_one_based_dihedral_indices_are_refused_not_silently_shifted(tmp_path):
    """Handing the 1-based spelling of butane's central torsion must fail.

    ``(1,2,3,4)`` is the mol2/AMBER spelling of ``(0,1,2,3)``.  Read as
    0-based it addresses C2-C3-C4-H1, which is not a bonded path, and the
    inventory says so instead of fitting a torsion the caller did not mean.
    """
    topo, _ = _write(tmp_path, "butane.mol2", BUTANE_MOL2)
    with pytest.raises(ValueError, match="0-based"):
        T.build_torsion_inventory(topo, [DihedralSpec(indices=(1, 2, 3, 4))])
    # the 0-based spelling is accepted
    inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    assert inv.driven_quartet_keys == ["c3-c3-c3-c3"]


def test_an_out_of_range_atom_index_is_refused(tmp_path):
    topo, _ = _write(tmp_path, "nmf.mol2", NMF_MOL2)
    with pytest.raises(ValueError, match="outside"):
        T.resolve_dihedral_specs(
            topo, [DihedralSpec(indices=(0, 1, 2, topo.n_atoms))]
        )


@needs_ambertools
@needs_parmed
def test_prmtop_parmed_and_mol2_agree_atom_for_atom(tmp_path):
    """Four conventions meet here: mol2 is 1-based, the prmtop's own index
    arrays are 1-based (and pre-multiplied by 3), ParmEd and OpenMM are
    0-based, and ``types.py`` says everything in this package is 0-based.
    ``read_prmtop_atom_types`` is the reader the type-level zeroing is keyed
    on, so position ``i`` of its output must be position ``i`` of the mol2 and
    of ParmEd's atom list."""
    import parmed

    from parametrizani2.mm import read_prmtop_atom_types

    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    topo = T.read_mol2(str(mol2))
    frcmod = T.run_parmchk2(str(mol2), str(tmp_path / "b.frcmod"))
    built = T.generate_amber(str(mol2), frcmod, str(tmp_path / "amber"))

    from_prmtop = read_prmtop_atom_types(built["prmtop"])
    structure = parmed.load_file(built["prmtop"])
    assert from_prmtop == list(topo.atom_types)
    assert [a.type for a in structure.atoms] == list(topo.atom_types)
    assert [a.idx for a in structure.atoms] == list(range(topo.n_atoms))
    # the bonds survive the trip with the same 0-based numbering
    prmtop_bonds = {
        (min(b.atom1.idx, b.atom2.idx), max(b.atom1.idx, b.atom2.idx))
        for b in structure.bonds
    }
    assert prmtop_bonds == set(topo.bonds)


@needs_ambertools
@needs_openmm
@needs_parmed
def test_a_shifted_atom_order_is_refused_by_the_minimizer(tmp_path):
    """The guard that makes the index conventions safe: an atom order that
    does not match the prmtop's must raise rather than address other atoms."""
    from parametrizani2.mm import MMError, MMSettings, RestrainedMinimizer

    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    topo = T.read_mol2(str(mol2))
    frcmod = T.run_parmchk2(str(mol2), str(tmp_path / "b.frcmod"))
    built = T.generate_amber(str(mol2), frcmod, str(tmp_path / "amber"))
    inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=(0, 1, 2, 3))])

    ok = RestrainedMinimizer(
        built["prmtop"], inventory=inv,
        settings=MMSettings(check_structure=False),
    )
    assert ok.zeroing.checked is True

    shifted = list(topo.atom_types[1:]) + [topo.atom_types[0]]
    with pytest.raises(MMError, match="atom types"):
        RestrainedMinimizer(
            built["prmtop"], inventory=inv, atom_types=shifted,
            settings=MMSettings(check_structure=False),
        )


# ==========================================================================
# 8. wildcard precedence, through tleap, on a molecule gaff2 types specifically
# ==========================================================================


@needs_ambertools
@needs_parmed
def test_zeroing_the_propers_on_a_bond_leaves_the_impropers_alone(tmp_path):
    """The proper/improper namespace collision, through ``parmchk2`` and ``tleap``.

    ``parmchk2 -s gaff2`` really does emit an ``IMPROPER`` section for
    N-methylformamide, and AMBER writes impropers in the same ``i-j-k-l`` field
    as propers (with the central atom third), in the same ``PeriodicTorsionForce``
    once loaded.  So this checks both directions at once: every **proper**
    torsion on the fitted ``c-ns`` bond comes back from ``tleap`` zeroed except
    the fitted quartet, and the two **impropers** keep their full force
    constants -- ``update_frcmod`` only ever reads the ``DIHE`` section, so it
    can neither be fooled by an improper nor destroy one.
    """
    mol2 = tmp_path / "nmf.mol2"
    mol2.write_text(NMF_MOL2)
    topo = T.read_mol2(str(mol2))
    inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    assert "IMPROPER" in open(baseline).read()

    out = str(tmp_path / "new.frcmod")
    report = T.update_frcmod(
        baseline,
        {"c3-ns-c-o": ParameterSet(
            "c3-ns-c-o", ("c3", "ns", "c", "o"), [FitTerm(2, 1.25, 180.0)]
        )},
        out,
        inventory=inv,
    )
    assert set(report.zeroed_quartets) == {
        "c3-ns-c-h5", "h5-c-ns-hn", "hn-ns-c-o"
    }
    built = T.generate_amber(str(mol2), out, str(tmp_path / "amber"))

    propers = T.amber_torsion_parameter_sets(built["prmtop"])
    for key, pset in propers.items():
        if T.canonical_bond_key(*key.split("-")[1:3]) != T.canonical_bond_key(
            "c", "ns"
        ):
            continue
        if key == "c3-ns-c-o":
            assert [(t.periodicity, t.pk) for t in pset.terms] == [
                (2, pytest.approx(1.25, abs=1e-6))
            ]
        else:
            assert all(abs(t.pk) < 1e-12 for t in pset.terms), (key, pset.terms)

    with_impropers = T.amber_torsion_parameter_sets(
        built["prmtop"], include_impropers=True
    )
    improper_only = set(with_impropers) - set(propers)
    assert improper_only, "parmchk2's impropers must still be in the topology"
    for key in improper_only:
        assert any(abs(t.pk) > 0.1 for t in with_impropers[key].terms), key


def _butane_with_a_loud_wildcard(tmp_path, zero_wildcards):
    """Build butane against a baseline carrying ``X -c3-c3-X  9  9.900``.

    Butane is the right molecule for the wildcard question: ``c3-c3-c3-c3``
    and ``hc-c3-c3-hc`` are *specific* entries in ``gaff2.dat``, so the
    wildcard has to fight a specific entry on both sides.
    """
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    topo = T.read_mol2(str(mol2))
    inv = T.build_torsion_inventory(topo, [DihedralSpec(indices=(0, 1, 2, 3))])
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    hacked = str(tmp_path / "hacked.frcmod")
    with open(hacked, "w") as fh:
        fh.write(
            open(baseline).read().replace(
                "DIHE",
                "DIHE\nX -c3-c3-X    9    9.900         0.000           3.000",
                1,
            )
        )
    fitted = {
        "c3-c3-c3-c3": ParameterSet(
            "c3-c3-c3-c3", ("c3", "c3", "c3", "c3"), [FitTerm(3, 0.2, 0.0)]
        )
    }
    out = str(tmp_path / "new.frcmod")
    report = T.update_frcmod(
        hacked, fitted, out, inventory=inv, zero_wildcards=zero_wildcards
    )
    built = T.generate_amber(
        str(mol2), out, str(tmp_path / f"amber{int(zero_wildcards)}")
    )
    return report, out, T.amber_torsion_parameter_sets(built["prmtop"])


@needs_ambertools
@needs_parmed
def test_the_shipped_zeroing_survives_a_loud_nonzero_wildcard(tmp_path):
    """``reports/topology_export.md`` 4.4, checked through ``tleap``.

    An frcmod wildcard does not override a specific ``gaff2.dat`` entry, and a
    wildcard zero can be appended rather than replace one, so the zeroing has
    to rest on explicit specific lines.  With the shipped default the baseline
    wildcard is additionally zeroed in place and nothing leaks: every
    ``c3-c3`` quartet but the fitted one comes back from ``tleap`` with no
    non-zero term at all.
    """
    report, _out, assigned = _butane_with_a_loud_wildcard(tmp_path, True)
    assert "X-c3-c3-X" in report.zeroed_quartets
    assert {"c3-c3-c3-hc", "hc-c3-c3-hc"} <= set(report.zeroed_quartets)
    assert not report.warnings

    for key, pset in assigned.items():
        if T.canonical_bond_key(*key.split("-")[1:3]) != "c3-c3":
            continue
        nonzero = [t for t in pset.terms if abs(t.pk) > 1e-12]
        if key == "c3-c3-c3-c3":
            assert [(t.periodicity, t.pk) for t in nonzero] == [
                (3, pytest.approx(0.2, abs=1e-6))
            ]
        else:
            assert nonzero == [], (key, pset.terms)


@needs_ambertools
@needs_parmed
def test_leaving_the_wildcard_alone_leaks_and_says_so(tmp_path):
    """The latent bug behind ``zero_wildcards``: ``tleap`` resolves
    wildcard-versus-specific by **file order**.

    ``update_frcmod`` writes its specific lines at the top of the ``DIHE``
    section, so a non-zero wildcard further down is *appended* to every
    specific quartet on the bond instead of being overridden by it.  Measured
    here: 1.100 kcal/mol (= 9.900/9) lands on top of the explicit zero of both
    ``c3-c3-c3-hc`` and ``hc-c3-c3-hc``, i.e. on 26 of butane's 27 ``c3-c3``
    torsion terms - GAFF energy that ``E_MM`` had removed.

    So the in-place zeroing of the baseline wildcard is load-bearing and not
    the "second line of defence" the module used to call it.  This test pins
    the leak *and* the warning, so neither can be lost quietly.
    """
    report, out, assigned = _butane_with_a_loud_wildcard(tmp_path, False)
    assert "X-c3-c3-X" not in report.zeroed_quartets
    assert "X -c3-c3-X    9    9.900" in open(out).read()
    assert any("LEAKS" in w for w in report.warnings), report.warnings
    assert any("1.100" in w for w in report.warnings)

    leaked = {}
    for key, pset in assigned.items():
        if T.canonical_bond_key(*key.split("-")[1:3]) != "c3-c3":
            continue
        for t in pset.terms:
            if abs(t.pk) > 1e-12 and key != "c3-c3-c3-c3":
                leaked[key] = t.pk
    assert set(leaked) == {"c3-c3-c3-hc", "hc-c3-c3-hc"}
    for pk in leaked.values():
        assert pk == pytest.approx(9.900 / 9.0, abs=1e-6)


@needs_ambertools
@needs_parmed
def test_an_appended_zero_term_is_not_a_round_trip_failure(tmp_path):
    """The false alarm the wildcard merge used to cause.

    With the wildcard zeroed in place (the shipped default) ``tleap`` still
    *appends* that zero to the fitted quartet's series, so the prmtop carries
    one more term than was fitted.  ``PK`` and ``PHASE`` are both exact, yet
    the round-trip check reported "expected 1 term(s), found 2 - check the PN
    signs": a failure that is not one, blamed on a cause that is not the
    cause.  A wrongly signed series gives *fewer* terms, so ignoring the zeros
    keeps that detection intact -- which the next assertion confirms.
    """
    report, out, _assigned = _butane_with_a_loud_wildcard(tmp_path, True)
    mol2 = tmp_path / "butane.mol2"
    built = T.generate_amber(str(mol2), out, str(tmp_path / "amber_rt"))
    fitted = {
        "c3-c3-c3-c3": ParameterSet(
            "c3-c3-c3-c3", ("c3", "c3", "c3", "c3"), [FitTerm(3, 0.2, 0.0)]
        )
    }
    rt = T.verify_frcmod_round_trip(
        fitted,
        frcmod_file=out,
        prmtop_file=built["prmtop"],
        zeroed_quartets=report.zeroed_quartets,
    )
    assert rt.ok, rt.messages
    assert rt.max_pk_error < 1e-6
    assert any("ignored 1 PK=0 term" in m for m in rt.messages)

    # and a genuinely truncated series is still caught
    truncated = tmp_path / "trunc.frcmod"
    truncated.write_text(
        "Remark\nMASS\n\nDIHE\n"
        "c3-c3-c3-c3   1    0.500         0.000           1.000\n"
        "c3-c3-c3-c3   1    0.200         0.000           3.000\n"
        "\nNONBON\n"
    )
    two = {
        "c3-c3-c3-c3": ParameterSet(
            "c3-c3-c3-c3",
            ("c3", "c3", "c3", "c3"),
            [FitTerm(1, 0.5, 0.0), FitTerm(3, 0.2, 0.0)],
        )
    }
    bad = T.verify_frcmod_round_trip(two, frcmod_file=str(truncated))
    assert not bad.ok
    assert any("PN signs" in m for m in bad.messages)


@needs_ambertools
@needs_parmed
def test_the_order_of_the_dihe_lines_is_what_decides_the_merge(tmp_path):
    """The mechanism, isolated: the same two records in the two orders.

    ``specific`` before ``wildcard`` -> the wildcard is appended (leak);
    ``wildcard`` before ``specific`` -> the specific record wins.  Nothing in
    the frcmod format says so, and nothing warns; it is why the shipped path
    does not rely on it.
    """
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    wild = "X -c3-c3-X    9    9.900         0.000           3.000"
    spec = [
        "c3-c3-c3-c3   1   0.2000        0.0000           3.000",
        "c3-c3-c3-hc   1   0.0000        0.0000           1.000",
        "hc-c3-c3-hc   1   0.0000        0.0000           1.000",
    ]
    got = {}
    for tag, body in (
        ("specific_first", spec + [wild]),
        ("wildcard_first", [wild] + spec),
    ):
        path = tmp_path / f"{tag}.frcmod"
        path.write_text(
            "Remark\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n"
            + "\n".join(body)
            + "\n\nIMPROPER\n\nNONBON\n\n"
        )
        built = T.generate_amber(str(mol2), str(path), str(tmp_path / tag))
        assigned = T.amber_torsion_parameter_sets(built["prmtop"])
        got[tag] = max(
            (abs(t.pk) for t in assigned["c3-c3-c3-hc"].terms), default=0.0
        )
    assert got["specific_first"] == pytest.approx(9.900 / 9.0, abs=1e-6)
    assert got["wildcard_first"] == pytest.approx(0.0, abs=1e-12)


# ==========================================================================
# 9. IDIVF and the shared sum, through the real export path
# ==========================================================================


@needs_ambertools
@needs_parmed
@pytest.mark.parametrize("idivf", [1, 3])
def test_the_rebuilt_prmtop_reproduces_the_shared_mode_total(tmp_path, idivf):
    """The end of the round trip for the ``shared``/``IDIVF`` claim.

    A known parameter set is put on ``c-ns-c3-h1`` -- a quartet with **three**
    instances -- with every other proper torsion in the molecule zeroed, and
    the torsion energy the rebuilt topology assigns is compared with
    ``sum over the three instances of PK/IDIVF (1 + cos(3 phi))``.  Writing
    the same physics as ``PK = A, IDIVF = 1`` and ``PK = 3A, IDIVF = 3`` must
    give the same energy, which is what pins that ``IDIVF`` is applied and not
    double-counted.
    """
    mol2 = tmp_path / "nmf.mol2"
    mol2.write_text(NMF_MOL2)
    topo = T.read_mol2(str(mol2))
    key = "c-ns-c3-h1"
    specs = [DihedralSpec(indices=(1, 2, 3, 6))]
    inv = T.build_torsion_inventory(topo, specs)
    assert len(inv.by_quartet[key]) == 3

    amplitude = 0.37
    pset = ParameterSet(
        key, tuple(key.split("-")),
        [FitTerm(3, amplitude * idivf, 0.0, idivf=idivf)],
    )
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    out = str(tmp_path / "new.frcmod")
    T.update_frcmod(
        baseline, {key: pset}, out, inventory=inv, zero_scope="all"
    )
    built = T.generate_amber(str(mol2), out, str(tmp_path / f"amber{idivf}"))

    positions = np.asarray(topo.coords, dtype=float)
    angles = [positions]
    for shift in (37.0, -83.0, 121.0):
        angles.append(_rotate(topo, positions, 2, 3, shift))

    got, want = [], []
    quartets = [tuple(i.indices) for i in inv.instances_for(key)]
    for P in angles:
        got.append(
            T.analytic_torsion_energy(
                built["prmtop"], P, include_impropers=False
            )
        )
        phis = T.measure_dihedrals(P, quartets)
        want.append(
            float(np.sum(amplitude * (1.0 + np.cos(np.radians(3 * phis)))))
        )
    assert rmse_relative(got, want) < 1e-6
    # absolute too: everything else is zeroed, so there is no hidden constant
    assert np.allclose(got, want, atol=1e-5)


# ==========================================================================
# 10. the instance-keying gap this module's bug class is named after
# ==========================================================================


def _non_driven_permutation(instances, seed=7):
    """A permutation that leaves every driven position exactly in place.

    Rejects the identity and anything that only moves instances *within* one
    quartet key: such a swap really is harmless (those instances enter the
    design matrix as a sum), so a test built on one would prove nothing.  The
    first seed from ``seed`` that moves an instance across keys is used.
    """
    driven = [p for p, i in enumerate(instances) if i.is_driven]
    free = [p for p in range(len(instances)) if p not in driven]
    for s in range(seed, seed + 32):
        perm = [int(x) for x in np.random.default_rng(s).permutation(free)]
        if any(
            instances[a].quartet_key != instances[b].quartet_key
            for a, b in zip(free, perm)
        ):
            out = list(instances)
            for a, b in zip(free, perm):
                out[a] = instances[b]
            return out, driven
    raise AssertionError(
        "no cross-key permutation of the non-driven instances exists; this "
        "molecule cannot expose the gap"
    )


def test_a_non_driven_instance_permutation_is_caught_when_geometry_is_stored(tmp_path):
    """The residual gap the shipped guard documented but did not close.

    Checking only the *driven* positions cannot see a permutation that leaves
    them alone, and such a permutation is not benign.  Re-measuring every
    instance from its own ``(i,j,k,l)`` on the stored geometry needs no
    positional convention at all, so it catches any wrong list.
    """
    fs = FitSettings(**SHARED_FIXED)
    sysinfo = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="b.mol2")
    inv = sysinfo["inv"]
    geoms = _geometries(sysinfo["topo"], sysinfo["rot"], n=40, seed=0)
    pts = _points(inv, sysinfo["driven"], geoms, with_geometry=True)

    scrambled, driven = _non_driven_permutation(inv.instances)
    assert [i.indices for i in scrambled] != [i.indices for i in inv.instances]
    for p in driven:
        assert scrambled[p].indices == inv.instances[p].indices

    # the correct list still passes, with nothing to report
    data = build_fit_data(pts, sysinfo["specs"], inv.instances, fs)
    assert not data.notes

    with pytest.raises(InstanceKeyingError, match="re-measuring every instance"):
        build_fit_data(pts, sysinfo["specs"], scrambled, fs)


def test_without_a_stored_geometry_the_gap_is_reported_not_silent(tmp_path):
    """When the full check cannot run, the fit has to say so.

    It used to say nothing at all: every driven position matched, so the guard
    was satisfied and the run record carried no hint that the rest of the list
    was taken on trust.
    """
    fs = FitSettings(**SHARED_FIXED)
    sysinfo = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="b.mol2")
    inv = sysinfo["inv"]
    geoms = _geometries(sysinfo["topo"], sysinfo["rot"], n=40, seed=0)
    pts = _points(inv, sysinfo["driven"], geoms, with_geometry=False)

    scrambled, _ = _non_driven_permutation(inv.instances)
    data = build_fit_data(pts, sysinfo["specs"], scrambled, fs)
    assert any("PARTIALLY verified" in n for n in data.notes)
    result = fit(data, fs, specs=sysinfo["specs"])
    assert any("PARTIALLY verified" in w for w in result.warnings)


def test_an_instance_list_from_another_molecule_is_caught_by_the_geometry(tmp_path):
    """A list whose atom indices do not even exist in the geometry."""
    from parametrizani2.types import TorsionInstance

    fs = FitSettings(**SHARED_FIXED)
    sysinfo = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="b.mol2")
    inv = sysinfo["inv"]
    geoms = _geometries(sysinfo["topo"], sysinfo["rot"], n=10, seed=0)
    pts = _points(inv, sysinfo["driven"], geoms, with_geometry=True)
    longer = list(inv.instances)
    longer[-1] = TorsionInstance((40, 41, 42, 43), longer[-1].quartet_key)
    with pytest.raises(InstanceKeyingError, match="not this molecule"):
        build_fit_data(pts, sysinfo["specs"], longer, fs)


# ---- angle_source in shared mode -----------------------------------------


def test_shared_mode_refuses_angle_source_target(tmp_path):
    """Only the ``d`` driven torsions have a requested angle; the other
    instances have none, so there is nothing for the design matrix to use.
    This used to be accepted and silently served the MM-measured angles."""
    sysinfo = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="b.mol2")
    geoms = _geometries(sysinfo["topo"], sysinfo["rot"], n=20, seed=0)
    pts = _points(sysinfo["inv"], sysinfo["driven"], geoms)
    fs = FitSettings(angle_source="target", **SHARED_FIXED)
    with pytest.raises(ValueError, match="cannot use angle_source='target'"):
        build_fit_data(pts, sysinfo["specs"], sysinfo["inv"].instances, fs)


def test_shared_mode_measures_reference_instance_angles_on_geom_ref(tmp_path):
    """``angles_instances`` is the MM geometry's.  ``angle_source='ref'`` must
    therefore re-measure on ``geom_ref`` -- which it can, because
    ``TorsionInstance.indices`` says which atoms to measure -- and must refuse
    when that geometry is not there instead of quietly using the MM angles."""
    sysinfo = _system(tmp_path, BUTANE_MOL2, BUTANE_DRIVEN, BUTANE_ROT, name="b.mol2")
    inv = sysinfo["inv"]
    geoms = _geometries(sysinfo["topo"], sysinfo["rot"], n=40, seed=0)
    pts = _points(inv, sysinfo["driven"], geoms, with_geometry=True)
    # make the reference geometry genuinely different from the MM one
    for p in pts:
        p.geom_ref = _rotate(sysinfo["topo"], p.geom_mm, *sysinfo["rot"][0], 25.0)

    fs_ref = FitSettings(angle_source="ref", **SHARED_FIXED)
    fs_mm = FitSettings(angle_source="mm", **SHARED_FIXED)
    d_ref = build_fit_data(pts, sysinfo["specs"], inv.instances, fs_ref)
    d_mm = build_fit_data(pts, sysinfo["specs"], inv.instances, fs_mm)
    key = sysinfo["specs"][0].quartet_key
    assert not np.allclose(d_ref.angles[key], d_mm.angles[key])
    # and they are the angles of geom_ref, measured independently
    expected = np.array([
        T.measure_dihedrals(p.geom_ref, [tuple(i.indices) for i in inv.instances])
        for p in pts
    ])
    for pos, inst in enumerate(inv.instances):
        col = list(inv.by_quartet[inst.quartet_key]).index(pos)
        assert np.allclose(d_ref.angles[inst.quartet_key][:, col], expected[:, pos])

    for p in pts:
        p.geom_ref = None
    with pytest.raises(ValueError, match="needs"):
        build_fit_data(pts, sysinfo["specs"], inv.instances, fs_ref)


# ---- on the committed grids: how much the gap is worth -------------------


def _grid(name, with_geometries=False, superseded_mm_side=False):
    if not os.path.isfile(os.path.join(GRIDS, f"{name}_grid.npz")):
        pytest.skip(f"ground-truth grid {name!r} not in this checkout")
    if with_geometries and not os.path.isfile(
        os.path.join(GRIDS, f"{name}_geoms.npz")
    ):
        pytest.skip(f"geometries for {name!r} not in this checkout")
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth(name, with_geometries=with_geometries)
    if not superseded_mm_side:
        return gt
    # the grid as it was before the MM-side branch-consistency fix of
    # 2026-12-09 (reports/changes/branch_consistent_emm.md). Until the fourth
    # floor change (reports/changes/branch_consistent_eref.md) that meant
    # swapping back only the MM side; the reference side has moved since, so
    # the whole state is rebuilt from the archives, exactly as committed at
    # 2992cff.
    path = os.path.join(
        GRIDS, "superseded", "pre_branch_fix", f"{name}_mm_side.npz"
    )
    if not os.path.isfile(path):
        pytest.skip(f"superseded MM side of {name!r} not in this checkout")
    from benchmarks.ground_truth.branch_consistent_eref import load_superseded_state

    return load_superseded_state(name, "pre_branch_fix",
                                 with_geometries=with_geometries)


def _non_driven_permutation_damage(gt):
    """True and training RMSE of the correct and the permuted fit."""
    from benchmarks.validation.gtfit import (
        angle_blocks,
        instances_from_grid,
        specs_from_grid,
    )

    allp = gt.as_points()
    usable = np.flatnonzero(gt.mask())
    pick = np.random.default_rng(0).choice(
        usable, size=min(160, usable.size), replace=False
    )
    pts = [allp[i] for i in sorted(pick)]
    specs = specs_from_grid(gt)
    inst = instances_from_grid(gt)
    blocks = angle_blocks(gt, "shared", "mm")
    off = FitSettings(
        design_mode="shared", random_state=0, verify_instance_keying="off"
    )

    scrambled, driven = _non_driven_permutation(inst, seed=1)
    good = fit(build_fit_data(pts, specs, inst, off), off)
    bad = fit(build_fit_data(pts, specs, scrambled, off), off)

    def true_rmse(result):
        return float(
            gt.rmse_against_reference(
                np.asarray(gt.e_mm) + amber_correction(result.parameter_sets, blocks)
            )
        )

    return driven, good, bad, true_rmse(good), true_rmse(bad)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name,driven_positions,floor",
    [("butanol", [0, 9], 0.5), ("ccssco", [0, 3, 4], 2.5)],
)
def test_a_non_driven_permutation_is_costly_and_invisible(
    name, driven_positions, floor
):
    """The measurement that justifies the geometry-backed check.

    Only the **non-driven** instance positions are permuted; every driven
    position stays exactly where it was, which is the configuration the
    shipped guard passed in silence.  The *training* RMSE barely moves while
    the true full-grid RMSE goes up by a large factor.  Exactly the signature
    of the DESIGN 5.2 bug.  ccssco has only four non-driven instances, which
    is the point: a small instance list is not a safe one.

    **The magnitude is a property of the reference, not of the bug.**  As first
    measured against the single-start ground-truth grids:

        1-butanol      0.3764 -> 24.1997 kcal/mol, train 0.3387 -> 0.3805
        CH3CH2SSCH2OH  2.3733 -> 134.83  kcal/mol, train 1.4475 -> 1.4475

    Re-measured against the multi-start rebuild (pre-audit item 5), the same
    seeded sample and the same permutation:

        1-butanol      0.2779 ->  1.4544 kcal/mol, train 0.2677 -> 0.2924
        CH3CH2SSCH2OH  see reports/changes/item5_ground_truth.md section 6

    The damage fell from 64x to 5.2x on butanol.  The superseded grids carried
    0.47 (butanol) and 2.14 (ccssco) kcal/mol of target-dependent structure the
    additive torsion basis cannot represent, and an unrepresentable residual in
    the target is exactly what licenses a corrupted fit's large, nearly
    cancelling coefficients.  So "tens of kcal/mol" was partly an artefact of
    the reference.

    This test therefore asserts the **invariant**, not the magnitude, and the
    numbers above carry the magnitude as a record.  The primary assertion is
    the *relative* invisibility bound: the training residual must move by less
    than a tenth of the damage it conceals.  That is the generalisable half of
    the finding, and it holds on both references -- an absolute bound on
    ``d_train`` is what pinned the original test to one grid's contamination.
    The ratio threshold is deliberately 3x rather than anything near the
    measured 5.2x: a test that passes by 4% is a knife edge, and this project
    has already been bitten once by a criterion decided at the third decimal
    place.

    **Re-measured 2026-12-09, and on 1-butanol the "costly" half did not
    survive.**  With every node's ``E_MM`` on the lowest restrained minimum
    (branch-consistency fix, ``reports/changes/branch_consistent_emm.md``),
    the same seeded sample and the same permutation give

        1-butanol      0.2456 ->  0.4686 kcal/mol, train 0.2424 -> 0.2603
        CH3CH2SSCH2OH  1.2314 -> 56.84   kcal/mol, train 1.0693 -> 1.0693

    so the butanol damage fell again, 1.1765 -> **0.2229** kcal/mol, and the
    ratio 5.2x -> **1.9x**: under both the 0.5 kcal/mol and the 3x thresholds
    this test used.  It is the same lesson a second time -- 254 of butanol's
    576 ``E_MM`` values were on a higher MM branch than their neighbours, and
    that unrepresentable structure was again what licensed the corrupted fit.
    What still holds on butanol: the damage is 4.5x the 0.05 kcal/mol
    convergence tolerance, and the training RMSE moves by 0.0179, under a
    tenth of it.  So butanol is now pinned at its measured values with those
    two invariants; the original thresholds are kept for ccssco, where the
    damage is 55.6 kcal/mol, and are still checked on butanol's superseded MM
    side by ``test_the_butanol_permutation_was_costly_on_the_superseded_mm_side``.
    Pins old -> new (butanol): ``damage > 0.5`` and ``ratio > 3`` ->
    ``rmse_good`` 0.2456, ``rmse_bad`` 0.4686, ``damage > 4 * 0.05``.

    Re-pinned 2026-12-10, CV folds keyed on the points instead of their row
    positions (audit items 5/13, ``reports/changes/row_order_invariance.md``;
    provisional: re-derived by the reference-side regeneration): butanol
    ``rmse_good`` 0.2456 -> 0.2478, ``rmse_bad`` 0.4686 -> 0.4714, damage
    0.2229 -> 0.2236, training move 0.0179 -> 0.0074.  Both invariants still
    hold; ccssco did not move.

    Re-derived 2026-12-10 by the reference-side regeneration (the fourth
    floor change, ``reports/changes/branch_consistent_eref.md``; the
    provisional note above is resolved): butanol ``rmse_good`` 0.2478 ->
    0.2473, ``rmse_bad`` 0.4714 -> 0.4712, damage 0.2236 -> 0.2239,
    training move 0.0074 (unchanged).  ccssco: damage 55.67 kcal/mol,
    ``rmse_bad / rmse_good`` 47.0.  Both invariants still hold.
    """
    gt = _grid(name)
    driven, good, bad, rmse_good, rmse_bad = _non_driven_permutation_damage(gt)
    assert driven == driven_positions
    damage = rmse_bad - rmse_good
    assert rmse_good < floor
    if name == "butanol":
        # 2026-12-10 provisional: 0.2478 and 0.4714
        assert rmse_good == pytest.approx(0.2473, abs=1e-3)
        assert rmse_bad == pytest.approx(0.4712, abs=1e-3)
        # still several times anything the loop would accept (DESIGN 5: the
        # convergence tolerance is 0.05 kcal/mol)
        assert damage > 4 * 0.05, (
            f"{name}: the permutation cost only {damage:.4f} kcal/mol"
        )
    else:
        # the damage is far outside anything the loop would accept: the
        # convergence tolerance is 0.05 kcal/mol (DESIGN 5), so an order of
        # magnitude above it is the invariant, whatever the reference
        assert damage > 0.5, (
            f"{name}: the permutation cost only {damage:.4f} kcal/mol"
        )
        assert rmse_bad > 3.0 * rmse_good, (
            f"{name}: permuted {rmse_bad:.4f} vs correct {rmse_good:.4f}"
        )
    # ...and the training RMSE does not reveal it. RELATIVE to the damage,
    # because an absolute bound measures the reference rather than the bug.
    d_train = abs(bad.rmse_train - good.rmse_train)
    assert d_train < 0.1 * damage, (
        f"{name}: the training RMSE moved {d_train:.4f} against {damage:.4f} "
        "of true damage, so an in-fit diagnostic could have caught this"
    )


@pytest.mark.slow
def test_the_butanol_permutation_was_costly_on_the_superseded_mm_side():
    """The record above, reproduced on the data it was measured on.

    The multi-start rebuild's MM side, before the branch-consistency fix of
    2026-12-09, gives exactly the documented 0.2779 -> 1.4544 kcal/mol, and
    meets the thresholds the parametrised test used to apply to butanol
    (damage > 0.5, ratio > 3, training move under a tenth of the damage).
    So the drop on the current grid is the data, not the measurement.

    Re-pinned 2026-12-10 (CV folds keyed on the points, audit items 5/13,
    ``reports/changes/row_order_invariance.md``): 0.2779 -> 0.2823 and
    1.4544 -> 1.4061, ratio 5.2x -> 5.0x.  The documented pair was measured
    with the positional folds, so it is no longer reproduced to 1e-3; the
    thresholds below it all still hold.
    """
    gt = _grid("butanol", superseded_mm_side=True)
    _driven, good, bad, rmse_good, rmse_bad = _non_driven_permutation_damage(gt)
    assert rmse_good == pytest.approx(0.2823, abs=1e-3)
    assert rmse_bad == pytest.approx(1.4061, abs=1e-3)
    damage = rmse_bad - rmse_good
    assert damage > 0.5
    assert rmse_bad > 3.0 * rmse_good
    assert abs(bad.rmse_train - good.rmse_train) < 0.1 * damage


@pytest.mark.slow
def test_the_butanol_permutation_is_caught_once_the_geometries_are_loaded():
    """Same corruption, same data, with the geometries in hand: refused.

    This is the pair of the measurement above: the grid's own instance list
    passes with nothing to report, and the permutation that used to be worth
    24 kcal/mol of silent error is now a hard error.
    """
    from benchmarks.validation.gtfit import instances_from_grid, specs_from_grid

    gt = _grid("butanol", with_geometries=True)
    allp = gt.as_points(include_geometries=True)
    pts = [p for p in allp[:120] if p.ok]
    assert any(p.geom_mm is not None for p in pts), "the grid carries geometries"
    specs = specs_from_grid(gt)
    inst = instances_from_grid(gt)
    fs = FitSettings(design_mode="shared", random_state=0)

    # the grid's own list passes
    data = build_fit_data(pts, specs, inst, fs)
    assert not any("PARTIALLY verified" in n for n in data.notes)

    scrambled, _ = _non_driven_permutation(inst, seed=1)
    with pytest.raises(InstanceKeyingError):
        build_fit_data(pts, specs, scrambled, fs)
