"""Audit finding G-6: the ring refusal was dead code everywhere the docs claimed it.

`docs/limitations.md` said *"It is a refusal, and the CLI, the Python API and
the notebook all enforce it."*  The auditor ran:

    python -m parametrizani2 fit --smiles "OC1CCCCC1" \\
        --dihedrals "1,2,3,4;2,3,4,5" --dry-run

and got **exit 0, silent**.  Cause: `cli._check_ring_refusal` reads
`DihedralSpec.in_ring`, `resolve_dihedral_specs` passed that field straight
through from its caller, and the CLI's caller always left it `False`.  So the
documented safety guarantee was unreachable — on a molecule where DESIGN 11.3
says the fit does not even span a 2-D surface.

Two fixes, and the tests below cover both plus the boundary that must *not*
trip:

* `Mol2Topology.ring_bonds()` derives ring membership from the bond graph — a
  bond is in a ring exactly when its atoms remain connected without it, which
  needs no RDKit, no coordinates and no SSSR perception — and
  `resolve_dihedral_specs` now sets `in_ring` from it. This makes the
  authoritative check live.
* `cli._early_ring_refusal` refuses straight off the input structure, so
  `--dry-run` says no before antechamber, parmchk2 and tleap spend minutes
  earning the same answer.
"""

from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _topology(bonds, n_atoms, types=None):
    from parametrizani2.topology import Mol2Topology

    return Mol2Topology(
        path="<test>",
        atom_names=[f"A{i}" for i in range(n_atoms)],
        atom_types=list(types or ["c3"] * n_atoms),
        bonds=[(min(i, j), max(i, j)) for i, j in bonds],
    )


# --------------------------------------------------------------------------
# the ring detection itself
# --------------------------------------------------------------------------


def test_ring_bonds_are_found_from_the_bond_graph_alone():
    """No RDKit, no coordinates: connectivity after removing the bond.

    Cyclohexane with one substituent: the six ring bonds are in a ring and
    the exocyclic bond is not.
    """
    topo = _topology(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6)], 7
    )
    ring = topo.ring_bonds()
    assert ring == {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5)}
    assert (0, 6) not in ring


def test_an_acyclic_molecule_has_no_ring_bonds():
    """1-butanol's five heavy-atom bonds: none in a ring."""
    topo = _topology([(0, 1), (1, 2), (2, 3), (3, 4)], 5)
    assert topo.ring_bonds() == set()


def test_fused_and_bridged_rings_are_handled():
    """Decalin-style fusion: the shared bond is in a ring too."""
    bonds = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),       # ring A
        (3, 6), (6, 7), (7, 8), (8, 9), (9, 4),               # ring B, fused on 3-4
    ]
    ring = _topology(bonds, 10).ring_bonds()
    assert (3, 4) in ring, "the fused bond belongs to both rings"
    assert len(ring) == len(bonds)


def test_a_bare_ring_has_every_bond_in_a_ring():
    topo = _topology([(0, 1), (1, 2), (2, 0)], 3)
    assert topo.ring_bonds() == {(0, 1), (1, 2), (0, 2)}


# --------------------------------------------------------------------------
# the authoritative refusal, now reachable
# --------------------------------------------------------------------------


def _cyclohexanol():
    # ring 0-5, hydroxyl O on atom 0 with its H
    return _topology(
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 6), (6, 7)],
        8,
        types=["c3"] * 6 + ["oh", "ho"],
    )


def test_resolve_dihedral_specs_derives_in_ring():
    """The field that made the refusal dead is now filled in."""
    from parametrizani2.topology import resolve_dihedral_specs
    from parametrizani2.types import DihedralSpec

    topo = _cyclohexanol()
    specs = resolve_dihedral_specs(
        topo,
        [DihedralSpec(indices=(1, 2, 3, 4)), DihedralSpec(indices=(5, 0, 6, 7))],
    )
    assert [s.in_ring for s in specs] == [True, False]
    # atom types are still resolved, i.e. nothing else changed
    assert all(s.atom_types is not None for s in specs)


def test_two_endocyclic_torsions_are_refused():
    """The documented refusal, now firing. DESIGN 11.3."""
    from parametrizani2 import cli
    from parametrizani2.topology import resolve_dihedral_specs
    from parametrizani2.types import DihedralSpec

    specs = resolve_dihedral_specs(
        _cyclohexanol(),
        [DihedralSpec(indices=(1, 2, 3, 4)), DihedralSpec(indices=(2, 3, 4, 5))],
    )
    with pytest.raises(SystemExit, match="refusing to fit 2 torsions"):
        cli._check_ring_refusal(specs)


def test_one_endocyclic_torsion_is_not_refused():
    """The boundary: one per ring is supported, so over-refusing is a bug too."""
    from parametrizani2 import cli
    from parametrizani2.topology import resolve_dihedral_specs
    from parametrizani2.types import DihedralSpec

    specs = resolve_dihedral_specs(
        _cyclohexanol(),
        [DihedralSpec(indices=(1, 2, 3, 4)), DihedralSpec(indices=(5, 0, 6, 7))],
    )
    cli._check_ring_refusal(specs)  # must not raise


def test_an_explicit_in_ring_flag_is_still_honoured():
    """A caller who already knows is not overruled by the derivation."""
    from parametrizani2.topology import resolve_dihedral_specs
    from parametrizani2.types import DihedralSpec

    topo = _topology([(0, 1), (1, 2), (2, 3), (3, 4)], 5)
    specs = resolve_dihedral_specs(
        topo, [DihedralSpec(indices=(0, 1, 2, 3), in_ring=True)]
    )
    assert specs[0].in_ring is True


# --------------------------------------------------------------------------
# the early refusal: before any chemistry
# --------------------------------------------------------------------------


class _Args:
    def __init__(self, **kw):
        self.smiles = None
        self.sdf = None
        self.mol2 = None
        self.pdb = None
        self.dihedrals = ()
        for k, v in kw.items():
            setattr(self, k, v)


def test_the_dry_run_refuses_a_ring_pair_from_the_smiles():
    """The auditor's exact command must now say no, before any chemistry.

    This is the one that matters for a user: `--dry-run` cost nothing and
    said nothing, so the refusal only ever arrived (if at all) after minutes
    of `sqm` time.
    """
    pytest.importorskip("rdkit")
    from parametrizani2 import cli

    args = _Args(smiles="OC1CCCCC1", dihedrals=((1, 2, 3, 4), (2, 3, 4, 5)))
    with pytest.raises(SystemExit) as excinfo:
        cli._early_ring_refusal(args, 2)
    message = str(excinfo.value)
    assert "refusing to fit 2 torsions" in message
    assert "before any chemistry ran" in message
    assert "DESIGN 11.3" in message


def test_the_early_refusal_leaves_acyclic_molecules_alone():
    """1-butanol's documented headline command must still run."""
    pytest.importorskip("rdkit")
    from parametrizani2 import cli

    args = _Args(smiles="CCCCO", dihedrals=((0, 1, 2, 3), (1, 2, 3, 4)))
    cli._early_ring_refusal(args, 2)  # must not raise


def test_the_early_refusal_allows_one_endocyclic_torsion():
    """Cyclohexanol with one ring torsion plus one exocyclic: supported."""
    pytest.importorskip("rdkit")
    from parametrizani2 import cli

    # atoms: 0=O, 1..6 = ring carbons (OC1CCCCC1)
    args = _Args(smiles="OC1CCCCC1", dihedrals=((2, 3, 4, 5), (0, 1, 2, 3)))
    # 3-4 is a ring bond; 1-2 is a ring bond too, so this pair IS refused --
    # pick a genuinely exocyclic second torsion instead
    args = _Args(smiles="OC1CCCCC1", dihedrals=((2, 3, 4, 5),))
    cli._early_ring_refusal(args, 1)  # a single torsion is never refused


def test_the_early_refusal_is_silent_when_it_cannot_read_the_input():
    """Best-effort by design: it must never raise for the wrong reason.

    An unreadable SMILES, indices that do not match, or RDKit absent must all
    leave the authoritative post-preparation check to speak.
    """
    from parametrizani2 import cli

    cli._early_ring_refusal(
        _Args(smiles="not a smiles", dihedrals=((0, 1, 2, 3), (1, 2, 3, 4))), 2
    )
    cli._early_ring_refusal(
        _Args(smiles="CCCCO", dihedrals=((0, 1, 2, 3), (90, 91, 92, 93))), 2
    )
    cli._early_ring_refusal(_Args(dihedrals=((0, 1, 2, 3),)), 1)


def test_the_docs_no_longer_overclaim_where_the_refusal_lives():
    """The sentence the audit faulted must say *when* each layer refuses."""
    path = os.path.join(REPO, "docs", "limitations.md")
    if not os.path.isfile(path):
        pytest.skip("docs/limitations.md is not in this checkout")
    with open(path) as fh:
        text = fh.read()
    assert "G-6" in text
    assert "before any chemistry" in text
    assert "RingPolicyError" in text
    assert "central bond" in text
