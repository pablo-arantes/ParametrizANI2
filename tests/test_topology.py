"""Tests for :mod:`parametrizani2.topology`.

The pure-format and inventory tests run with nothing but numpy: the molecules
they need are hand-written mol2 strings, so the AMBER DIHE record conventions
and the torsion inventory are tested without AmberTools.  The tests that
genuinely need ``antechamber``/``parmchk2``/``tleap``, OpenMM, ParmEd or RDKit
skip cleanly when those are absent.
"""

from __future__ import annotations

import math
import os
import shutil

import numpy as np
import pytest

from parametrizani2 import topology as T
from parametrizani2.types import DihedralSpec, FitTerm, ParameterSet

# --------------------------------------------------------------------------
# backend availability
# --------------------------------------------------------------------------

HAS_AMBERTOOLS = T.ambertools_available()


def _module_available(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # pragma: no cover
        return False


HAS_PARMED = _module_available("parmed")
HAS_OPENMM = _module_available("openmm")
HAS_RDKIT = _module_available("rdkit")

def _gate(marker_name: str, available: bool, reason: str):
    """Apply the pyproject-declared marker *and* skip when the backend is absent.

    The marker makes ``-m "not needs_ambertools"`` work; the skipif makes the
    suite green on a machine without the backend.
    """
    marker = getattr(pytest.mark, marker_name)
    skip = pytest.mark.skipif(not available, reason=reason)

    def decorator(obj):
        return marker(skip(obj))

    return decorator


needs_ambertools = _gate(
    "needs_ambertools", HAS_AMBERTOOLS, "antechamber/parmchk2/tleap not available"
)
needs_openmm = _gate("needs_openmm", HAS_OPENMM, "OpenMM not available")
needs_rdkit = _gate("needs_rdkit", HAS_RDKIT, "RDKit not available")
# ParmEd has no declared marker; it is part of the same optional `chem` extra
# as OpenMM, so a plain skipif is enough to keep the suite green without it.
needs_parmed = pytest.mark.skipif(not HAS_PARMED, reason="ParmEd not available")


# --------------------------------------------------------------------------
# hand-written molecules
# --------------------------------------------------------------------------

#: n-butane with GAFF2 atom types.  Geometry is a plausible all-anti chain;
#: the inventory tests use connectivity only.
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

#: N-methylformamide, the case with one-character GAFF types (``o``, ``c``).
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

#: A baseline frcmod in the exact layout ``parmchk2`` emits, with content in
#: every section plus a wildcard and a multi-term DIHE type.  Used to prove
#: that nothing outside ``DIHE`` is touched.
BASELINE_FRCMOD = """Remark line goes here
MASS
c3 12.010        0.878
oh 16.000        0.465

BOND
c3-c3  228.89   1.535
c3-oh  285.15   1.424

ANGLE
c3-c3-c3   59.870     112.630
c3-c3-oh   76.790     109.660

DIHE
X -c3-c3-X    9    1.400         0.000           3.000      JCC,7,(1986),230
c3-c3-c3-c3   1    0.520         0.000           3.000      c42-2021
c3-c3-c3-oh   1    0.180         0.000           3.000      p7-2021
oh-c3-c3-oh   1    1.440         0.000          -3.000      x68-2021
oh-c3-c3-oh   1    1.000         0.000           1.000      x68-2021
c3-c3-oh-ho   1    0.060         0.000           3.000      untouched
hc-c3-oh-ho   1    0.123         0.000           3.000      untouched

IMPROPER
c3-c3-c3-oh         1.1         180.0         2.0

NONBON
  c3          1.9069  0.1078
  oh          1.8200  0.0930
"""


@pytest.fixture()
def butane(tmp_path):
    path = tmp_path / "butane.mol2"
    path.write_text(BUTANE_MOL2)
    return T.read_mol2(str(path))


@pytest.fixture()
def nmf(tmp_path):
    path = tmp_path / "nmf.mol2"
    path.write_text(NMF_MOL2)
    return T.read_mol2(str(path))


@pytest.fixture()
def baseline(tmp_path):
    path = tmp_path / "ligand.frcmod"
    path.write_text(BASELINE_FRCMOD)
    return str(path)


def _pset(key, terms, atom_types=None):
    return ParameterSet(
        quartet_key=key,
        atom_types=atom_types or tuple(key.split("-")),
        terms=[FitTerm(*t) if isinstance(t, tuple) else t for t in terms],
    )


# ==========================================================================
# mol2 reading
# ==========================================================================


def test_read_mol2_atoms_bonds_and_neighbors(butane):
    assert butane.n_atoms == 14
    assert butane.atom_types[:4] == ["c3", "c3", "c3", "c3"]
    assert butane.atom_types[4] == "hc"
    assert len(butane.bonds) == 13
    # 0-based and stored once
    assert (0, 1) in butane.bonds and (1, 0) not in butane.bonds
    adj = butane.neighbors
    assert sorted(adj[0]) == [1, 4, 5, 6]
    assert sorted(adj[1]) == [0, 2, 7, 8]
    assert butane.coords.shape == (14, 3)


def test_read_mol2_one_character_types(nmf):
    assert nmf.atom_types == ["o", "c", "ns", "c3", "h5", "hn", "h1", "h1", "h1"]


# ==========================================================================
# AMBER DIHE record format
# ==========================================================================


def test_format_type_field_pads_to_two_characters():
    assert T.format_type_field(("c3", "c3", "c3", "oh")) == "c3-c3-c3-oh"
    assert T.format_type_field(("o", "c", "ns", "c3")) == "o -c -ns-c3"
    assert T.format_type_field(("X", "c3", "c3", "X")) == "X -c3-c3-X "
    for field in (
        T.format_type_field(("c3", "c3", "c3", "oh")),
        T.format_type_field(("o", "c", "ns", "c3")),
        T.format_type_field(("X", "c3", "c3", "X")),
    ):
        assert len(field) == 11


def test_format_type_field_refuses_unrepresentable_types():
    with pytest.raises(T.FrcmodFormatError, match="at most 2"):
        T.format_type_field(("c3", "c3", "c3", "ohx"))
    with pytest.raises(T.FrcmodFormatError, match="empty atom type"):
        T.format_type_field(("c3", "c3", "c3", " "))
    with pytest.raises(T.FrcmodFormatError):
        T.format_type_field(("c3", "c3", "c3"))


def test_dihe_line_columns_match_gaff2_dat():
    """Column ends must land where ``gaff2.dat``/``parmchk2`` put them.

    Reference line, straight out of gaff2.dat::

        c3-c3-c3-c3   1    0.520         0.000           3.000
        |<-- 11 -->|<4>|<- 9 ->|<--- 14 --->|<----- 16 ---->|
    """
    reference = "c3-c3-c3-c3   1    0.520         0.000           3.000"
    line = T.format_dihe_line(
        ("c3", "c3", "c3", "c3"), 1, 0.520, 0.0, 3.0, pk_decimals=3, phase_decimals=3
    )
    assert line == reference
    assert len(line) == 54
    # and with a one-character type / wildcard the fields still line up
    wild = T.format_dihe_line(
        ("X", "c", "na", "X"), 4, 5.8, 180.0, -2.0, pk_decimals=3, phase_decimals=3
    )
    assert wild == "X -c -na-X    4    5.800       180.000          -2.000"


def test_dihe_line_default_precision_is_seven_pk_and_six_phase_decimals():
    """7 / 6 since the owner decision of 2026-12-09 (DESIGN 3.8h).

    Was ``test_dihe_line_default_precision_keeps_the_layout``, which pinned
    4 / 4 and the classic 54-column line.  The wider numbers widen the line by
    one column here; the type field is untouched and everything after it is
    free-format, which ``tleap`` reads back cleanly
    (``benchmarks/validation/export_tleap_roundtrip.py``).
    """
    assert T.DEFAULT_PK_DECIMALS == 7
    assert T.DEFAULT_PHASE_DECIMALS == 6
    line = T.format_dihe_line(("c3", "c3", "c3", "oh"), 1, 0.1234, 30.0, -3.0)
    assert len(line) == 55
    assert line[:11] == "c3-c3-c3-oh"
    assert line.split()[1:] == ["1", "0.1234000", "30.000000", "-3.000"]


def test_dihe_line_at_four_decimals_still_keeps_the_classic_layout():
    """The superseded default is still available explicitly, byte for byte."""
    line = T.format_dihe_line(
        ("c3", "c3", "c3", "oh"), 1, 0.1234, 30.0, -3.0,
        pk_decimals=4, phase_decimals=4,
    )
    assert len(line) == 54
    assert line[:11] == "c3-c3-c3-oh"
    assert line.split()[1:] == ["1", "0.1234", "30.0000", "-3.000"]


def test_dihe_line_refuses_negative_pk_and_zero_pn():
    with pytest.raises(T.FrcmodFormatError, match="PK must be >= 0"):
        T.format_dihe_line(("c3", "c3", "c3", "oh"), 1, -0.1, 0.0, 3.0)
    with pytest.raises(T.FrcmodFormatError, match="PN must be non-zero"):
        T.format_dihe_line(("c3", "c3", "c3", "oh"), 1, 0.1, 0.0, 0.0)
    with pytest.raises(T.FrcmodFormatError, match="IDIVF"):
        T.format_dihe_line(("c3", "c3", "c3", "oh"), 0, 0.1, 0.0, 3.0)
    with pytest.raises(T.FrcmodFormatError, match="SCEE"):
        T.format_dihe_line(
            ("c3", "c3", "c3", "oh"), 1, 0.1, 0.0, 3.0, comment="SCEE= 1.0"
        )


def test_fold_to_positive_pk_preserves_shape_shifts_constant():
    bad = FitTerm(periodicity=2, pk=-0.4, phase=35.0)
    good = T.fold_to_positive_pk(bad)
    assert good.pk == pytest.approx(0.4)
    assert good.phase == pytest.approx(215.0)
    phis = np.linspace(-180, 180, 37)

    def energy(term, phi):
        return (term.pk / term.idivf) * (
            1.0 + np.cos(np.radians(term.periodicity * phi - term.phase))
        )

    diff = energy(good, phis) - energy(bad, phis)
    # identical up to a constant, and the constant is 2*|PK|
    assert np.allclose(diff, diff[0], atol=1e-12)
    assert diff[0] == pytest.approx(2 * 0.4, abs=1e-12)
    # already-positive terms pass through untouched
    ok = FitTerm(periodicity=3, pk=0.2, phase=0.0)
    assert T.fold_to_positive_pk(ok) is ok


# ==========================================================================
# PN sign convention
# ==========================================================================


@pytest.mark.parametrize("n_terms", [1, 2, 3, 5])
def test_pn_sign_convention(n_terms):
    """All but the last term of a type must carry a negative PN."""
    terms = [FitTerm(periodicity=n + 1, pk=0.1 * (n + 1), phase=0.0) for n in range(n_terms)]
    lines = T.parameter_set_lines(_pset("c3-c3-c3-oh", terms))
    assert len(lines) == n_terms
    pns = [float(line.split()[4]) for line in lines]
    assert all(pn < 0 for pn in pns[:-1]), pns
    assert pns[-1] > 0, pns
    assert [abs(pn) for pn in pns] == [float(t.periodicity) for t in terms]


def test_parameter_set_with_no_terms_writes_an_explicit_zero():
    lines = T.parameter_set_lines(_pset("c3-c3-c3-oh", []))
    assert len(lines) == 1
    assert float(lines[0].split()[2]) == 0.0
    assert float(lines[0].split()[4]) > 0


def test_parameter_set_refuses_constant_term():
    with pytest.raises(T.FrcmodFormatError, match="global constant is not exportable"):
        T.parameter_set_lines(_pset("c3-c3-c3-oh", [FitTerm(0, 13.4, 0.0)]))


def test_parameter_set_without_atom_types_cannot_be_written():
    bad = ParameterSet(quartet_key="8-9-10-15", atom_types=None, terms=[FitTerm(3, 0.1, 0.0)])
    with pytest.raises(T.FrcmodFormatError, match="no usable atom-type"):
        T.parameter_set_lines(bad)


# ==========================================================================
# write -> read round trip
# ==========================================================================


def test_write_read_round_trip_is_exact(tmp_path):
    sets = {
        "c3-c3-c3-oh": _pset(
            "c3-c3-c3-oh",
            [
                FitTerm(1, 1.234567, 12.345678),
                FitTerm(2, 0.000000, 180.0),
                FitTerm(3, 0.500000, 299.999999),
                FitTerm(6, 0.012345, 0.0),
            ],
        ),
        # canonical spelling of o-c-ns-c3; IDIVF > 1 next to a 9-character PK
        # is the case that used to run the two fields together
        "c3-ns-c-o": _pset("c3-ns-c-o", [FitTerm(2, 10.0, 180.0, idivf=4)]),
        "X-c3-c3-X": _pset("X-c3-c3-X", [FitTerm(3, 1.4, 0.0, idivf=9)]),
    }
    path = str(tmp_path / "fit.frcmod")
    T.write_frcmod(path, sets, pk_decimals=6, phase_decimals=6)
    back = T.read_frcmod(path)

    assert set(back) == set(sets)
    for key in sets:
        want = sets[key].terms
        have = back[key].terms
        assert len(want) == len(have), key
        for w, h in zip(want, have):
            assert h.periodicity == w.periodicity
            assert h.pk == pytest.approx(w.pk, abs=1e-9)
            assert h.phase == pytest.approx(w.phase, abs=1e-9)
            assert h.idivf == w.idivf
        assert back[key].atom_types == sets[key].atom_types

    # writing what we read reproduces the file byte for byte
    path2 = str(tmp_path / "fit2.frcmod")
    T.write_frcmod(path2, back, pk_decimals=6, phase_decimals=6)
    assert open(path).read() == open(path2).read()


def test_read_frcmod_honours_amber_multiterm_semantics(tmp_path):
    """Negative PN continues a type; a positive PN finishes it and a later
    record for a finished type replaces rather than extends.  Continuation
    lines may omit the type field."""
    text = """Remark
MASS

DIHE
c3-c3-c3-oh   1    0.500         0.000          -1.000
c3-c3-c3-oh   1    0.300       180.000          -2.000
              1    0.200         0.000           3.000
hc-c3-c3-hc   1    9.900         0.000           3.000
hc-c3-c3-hc   1    0.120         0.000           3.000

NONBON
"""
    path = tmp_path / "multi.frcmod"
    path.write_text(text)
    sets = T.read_frcmod(str(path))
    assert [(t.periodicity, t.pk) for t in sets["c3-c3-c3-oh"].terms] == [
        (1, 0.5),
        (2, 0.3),
        (3, 0.2),
    ]
    # the second finished record replaced the first
    assert [(t.periodicity, t.pk) for t in sets["hc-c3-c3-hc"].terms] == [(3, 0.12)]


def test_read_frcmod_canonicalizes_reversed_types(tmp_path):
    text = "Remark\n\nDIHE\noh-c3-c3-c3   1    0.180         0.000           3.000\n\nNONBON\n"
    path = tmp_path / "rev.frcmod"
    path.write_text(text)
    sets = T.read_frcmod(str(path))
    assert list(sets) == ["c3-c3-c3-oh"]


def test_read_frcmod_rejects_garbage(tmp_path):
    path = tmp_path / "bad.frcmod"
    path.write_text("Remark\n\nDIHE\nthis is not a dihedral record\n\nNONBON\n")
    with pytest.raises(T.FrcmodFormatError, match="could not parse DIHE line"):
        T.read_frcmod(str(path))


# ==========================================================================
# torsion inventory
# ==========================================================================


def test_canonical_keys_are_reversal_invariant():
    assert T.canonical_quartet_key(("c3", "c3", "c3", "oh")) == "c3-c3-c3-oh"
    assert T.canonical_quartet_key(("oh", "c3", "c3", "c3")) == "c3-c3-c3-oh"
    assert T.canonical_bond_key("oh", "c3") == T.canonical_bond_key("c3", "oh") == "c3-oh"
    # and the key agrees with DihedralSpec's, which is the shared contract
    spec = DihedralSpec(indices=(1, 2, 3, 4), atom_types=("oh", "c3", "c3", "c3"))
    assert spec.quartet_key == T.canonical_quartet_key(spec.atom_types)


def test_enumerate_torsions_counts_butane(butane):
    quartets = T.enumerate_torsions(butane)
    assert len(quartets) == 27
    # each torsion once, in canonical orientation
    assert len(set(quartets)) == 27
    for i, j, k, l in quartets:
        assert (i, j, k, l) <= (l, k, j, i)
        assert len({i, j, k, l}) == 4


def test_inventory_methyl_contributes_three_instances(butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC")])
    # the C1 methyl, central bond C1-C2 (0-based 0-1): H-C1-C2-C3 x 3
    methyl = [
        inst
        for inst in inv.instances_for("c3-c3-c3-hc")
        if tuple(sorted(inst.indices[1:3])) == (0, 1)
    ]
    assert len(methyl) == 3
    # the three methyl hydrogens, whichever end of the canonical spelling they
    # happen to sit on
    hydrogens = {
        i
        for inst in methyl
        for i in (inst.indices[0], inst.indices[3])
        if butane.atom_types[i] == "hc"
    }
    assert hydrogens == {4, 5, 6}
    # whole-molecule counts
    assert {k: len(v) for k, v in inv.by_quartet.items()} == {
        "c3-c3-c3-c3": 1,
        "c3-c3-c3-hc": 10,
        "hc-c3-c3-hc": 16,
    }
    assert inv.n_instances == 27


def test_inventory_symmetric_molecule_collapses_reversed_spellings(butane):
    """n-butane is symmetric under reversal: the two spellings of the central
    torsion are one instance and one parameter set."""
    fwd = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    rev = T.build_torsion_inventory(butane, [DihedralSpec(indices=(3, 2, 1, 0))])
    assert fwd.driven_quartet_keys == rev.driven_quartet_keys == ["c3-c3-c3-c3"]
    assert sum(i.is_driven for i in fwd.instances) == 1
    assert sum(i.is_driven for i in rev.instances) == 1
    # the two ends are equivalent, so both terminal methyls feed one column,
    # and the distribution over central bonds is mirror-symmetric
    per_bond: dict = {}
    for inst in fwd.instances_for("c3-c3-c3-hc"):
        per_bond[tuple(sorted(inst.indices[1:3]))] = (
            per_bond.get(tuple(sorted(inst.indices[1:3])), 0) + 1
        )
    assert per_bond == {(0, 1): 3, (1, 2): 4, (2, 3): 3}


def test_inventory_reports_quartets_sharing_a_central_bond(nmf):
    """Several distinct quartets share one central bond - the amide C-N bond
    carries four of them."""
    inv = T.build_torsion_inventory(
        nmf,
        [
            DihedralSpec(indices=(0, 1, 2, 3), name="OCNC"),
            DihedralSpec(indices=(1, 2, 3, 6), name="CNCH"),
        ],
    )
    # the amide C-N bond carries four distinct parameter sets
    on_cn = inv.driven_central_bond_quartets[(1, 2)]
    assert set(on_cn) == {"c3-ns-c-o", "hn-ns-c-o", "c3-ns-c-h5", "h5-c-ns-hn"}
    # the N-CH3 bond carries two, and the methyl contributes three instances
    on_nc = inv.driven_central_bond_quartets[(2, 3)]
    assert set(on_nc) == {"c-ns-c3-h1", "h1-c3-ns-hn"}
    assert len(inv.instances_for("c-ns-c3-h1")) == 3
    assert len(inv.instances_for("h1-c3-ns-hn")) == 3
    # type-level zeroing set for the amide bond
    assert set(inv.quartets_on_type_bond("c-ns")) == set(on_cn)
    assert set(inv.zero_targets(["c3-ns-c-o"])) == set(on_cn)


def test_inventory_fills_in_and_validates_atom_types(butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    assert inv.driven[0].atom_types == ("c3", "c3", "c3", "c3")
    with pytest.raises(ValueError, match="declares atom types"):
        T.build_torsion_inventory(
            butane, [DihedralSpec(indices=(0, 1, 2, 3), atom_types=("c3", "c3", "c3", "oh"))]
        )
    with pytest.raises(ValueError, match="outside"):
        T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 99))])
    with pytest.raises(ValueError, match="4 distinct"):
        T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 0))])


def test_inventory_rejects_a_dihedral_that_is_not_a_torsion(butane):
    # 0-1-2 are bonded but 0-4 is not a path, so (4, 0, 1, 2) is fine while
    # (0, 1, 3, 2) is not a chain of bonds
    T.build_torsion_inventory(butane, [DihedralSpec(indices=(4, 0, 1, 2))])
    with pytest.raises(ValueError, match="not proper torsions"):
        T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 3, 2))])


def test_inventory_describe_is_informative(butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3), name="CCCC")])
    text = inv.describe()
    assert "27 proper torsions" in text
    assert "<- driven" in text
    assert "central bond (1, 2)" in text


# ==========================================================================
# geometry
# ==========================================================================


def test_measure_dihedral_known_values():
    # classic eclipsed / anti test geometry around the z axis
    pos = np.array(
        [
            [1.0, 0.0, 0.0],   # i
            [0.0, 0.0, 0.0],   # j
            [0.0, 0.0, 1.0],   # k
            [0.0, 0.0, 2.0],   # l placeholder, replaced below
        ]
    )
    for want in (0.0, 60.0, 120.0, -60.0, -120.0, 179.0):
        rad = math.radians(want)
        pos[3] = [math.cos(rad), math.sin(rad), 1.0]
        got = T.measure_dihedral(pos, 0, 1, 2, 3)
        assert got == pytest.approx(want, abs=1e-9)
    # +180 folds to -180 (types.wrap_deg convention)
    pos[3] = [-1.0, 0.0, 1.0]
    assert T.measure_dihedral(pos, 0, 1, 2, 3) == pytest.approx(-180.0, abs=1e-9)


def test_measure_dihedral_rejects_degenerate_geometry():
    pos = np.zeros((4, 3))
    pos[2] = [0.0, 0.0, 1.0]
    pos[3] = [0.0, 0.0, 2.0]
    with pytest.raises(ValueError, match="collinear"):
        T.measure_dihedral(pos, 0, 1, 2, 3)


@needs_rdkit
def test_measure_dihedral_matches_rdkit_sign_convention(tmp_path):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCO"))
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    assert AllChem.EmbedMolecule(mol, params) == 0
    conf = mol.GetConformer()
    pos = np.array(conf.GetPositions(), dtype=float)
    for quartet in ((0, 1, 2, 3), (1, 2, 3, 4), (3, 2, 1, 0)):
        rd = rdMolTransforms.GetDihedralDeg(conf, *quartet)
        ours = T.measure_dihedral(pos, *quartet)
        # both wrapped to [-180, 180)
        delta = abs(((rd - ours + 180.0) % 360.0) - 180.0)
        assert delta < 1e-6, (quartet, rd, ours)


# ==========================================================================
# update_frcmod
# ==========================================================================


def test_update_frcmod_zeroes_central_bond_and_inserts_fitted(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    fitted = {
        "c3-c3-c3-c3": _pset(
            "c3-c3-c3-c3", [FitTerm(1, 0.5, 0.0), FitTerm(2, 0.25, 180.0), FitTerm(3, 0.125, 0.0)]
        )
    }
    out = str(tmp_path / "new.frcmod")
    report = T.update_frcmod(baseline, fitted, out, inventory=inv)

    assert report.fitted_quartets == ["c3-c3-c3-c3"]
    assert report.central_bonds == ["c3-c3"]
    # everything on the c3-c3 bond, from the molecule AND from the baseline
    assert set(report.zeroed_quartets) >= {"c3-c3-c3-hc", "hc-c3-c3-hc", "c3-c3-c3-oh", "oh-c3-c3-oh"}
    assert report.zeroed_wildcards == ["X-c3-c3-X"]
    # quartets that are in the molecule but were never in the frcmod
    assert set(report.added_zero_quartets) >= {"c3-c3-c3-hc", "hc-c3-c3-hc"}

    sets = T.read_frcmod(out)
    assert [(t.periodicity, t.pk, t.phase) for t in sets["c3-c3-c3-c3"].terms] == [
        (1, 0.5, 0.0),
        (2, 0.25, 180.0),
        (3, 0.125, 0.0),
    ]
    # nothing non-zero is left on the fitted central bond
    for key, pset in sets.items():
        if key == "c3-c3-c3-c3":
            continue
        if T.canonical_bond_key(*key.split("-")[1:3]) == "c3-c3":
            assert all(t.pk == 0.0 for t in pset.terms), (key, pset.terms)
    # a different central bond is left alone
    assert [(t.periodicity, t.pk) for t in sets["c3-c3-oh-ho"].terms] == [(3, 0.06)]
    assert [(t.periodicity, t.pk) for t in sets["hc-c3-oh-ho"].terms] == [(3, 0.123)]


def test_update_frcmod_several_quartets_at_once(baseline, tmp_path, butane):
    """The actual generalization: two fitted parameter sets, one frcmod."""
    inv = T.build_torsion_inventory(
        butane,
        [DihedralSpec(indices=(0, 1, 2, 3)), DihedralSpec(indices=(4, 0, 1, 2))],
    )
    fitted = {
        "c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)]),
        "c3-c3-c3-hc": _pset(
            "c3-c3-c3-hc", [FitTerm(1, 0.4, 90.0), FitTerm(3, 0.1, 0.0)]
        ),
    }
    out = str(tmp_path / "two.frcmod")
    report = T.update_frcmod(baseline, fitted, out, inventory=inv)
    assert report.fitted_quartets == ["c3-c3-c3-c3", "c3-c3-c3-hc"]
    sets = T.read_frcmod(out)
    assert len(sets["c3-c3-c3-c3"].terms) == 1
    assert len(sets["c3-c3-c3-hc"].terms) == 2
    assert all(t.pk == 0.0 for t in sets["hc-c3-c3-hc"].terms)


def test_update_frcmod_leaves_other_sections_byte_for_byte(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    out = str(tmp_path / "new.frcmod")
    T.update_frcmod(
        baseline,
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=inv,
        title=None,  # keep the baseline title so the whole file is comparable
    )

    def split_sections(text):
        out_map, current = {}, None
        for line in text.splitlines():
            name = T._section_of(line)
            if name is not None:
                current = name
                out_map.setdefault(current, [])
                continue
            out_map.setdefault(current, []).append(line)
        return out_map

    before = split_sections(open(baseline).read())
    after = split_sections(open(out).read())
    for section in ("MASS", "BOND", "ANGLE", "IMPROPER", "NONBON"):
        assert after[section] == before[section], section
    # the title line is untouched when title=None
    assert open(out).read().splitlines()[0] == open(baseline).read().splitlines()[0]
    # and the IMPROPER record that happens to spell the fitted quartet survives
    assert any("c3-c3-c3-oh" in line for line in after["IMPROPER"])


def test_update_frcmod_is_idempotent(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    fitted = {
        "c3-c3-c3-c3": _pset(
            "c3-c3-c3-c3", [FitTerm(1, 0.5, 0.0), FitTerm(3, 0.125, 0.0)]
        )
    }
    first = str(tmp_path / "pass1.frcmod")
    second = str(tmp_path / "pass2.frcmod")
    T.update_frcmod(baseline, fitted, first, inventory=inv)
    shutil.copy(first, second)
    T.update_frcmod(second, fitted, second, inventory=inv)
    assert open(first).read() == open(second).read()
    # and a third pass, in place, still changes nothing
    T.update_frcmod(second, fitted, second, inventory=inv)
    assert open(first).read() == open(second).read()


def test_update_frcmod_does_not_zero_the_outer_bond(tmp_path, nmf):
    """v1's ``_contains_central_pattern`` also compared ``types[2]-types[3]``,
    the *outer* bond, so fitting a ``c3-oh`` torsion wrongly zeroed
    ``c3-c3-c3-oh`` whose central bond is ``c3-c3``.  We must not."""
    text = """Remark
MASS

DIHE
c3-c3-c3-oh   1    0.180         0.000           3.000
c3-c3-oh-ho   1    0.060         0.000           3.000
hc-c3-oh-ho   1    0.123         0.000           3.000

NONBON
"""
    baseline = tmp_path / "outer.frcmod"
    baseline.write_text(text)
    out = str(tmp_path / "outer_new.frcmod")
    fitted = {"c3-c3-oh-ho": _pset("c3-c3-oh-ho", [FitTerm(3, 0.3, 0.0)])}
    report = T.update_frcmod(str(baseline), fitted, out)
    assert report.central_bonds == ["c3-oh"]
    # c3-c3-c3-oh has central bond c3-c3 and must be left alone
    assert "c3-c3-c3-oh" not in report.zeroed_quartets
    sets = T.read_frcmod(out)
    assert [(t.periodicity, t.pk) for t in sets["c3-c3-c3-oh"].terms] == [(3, 0.18)]
    assert all(t.pk == 0.0 for t in sets["hc-c3-oh-ho"].terms)


def test_update_frcmod_handles_wildcards_and_one_char_types(tmp_path, nmf):
    text = """Remark
MASS

DIHE
X -c -ns-X    4   10.000       180.000           2.000      same as X -c -n -X
o -c -ns-hn   1    2.500       180.000          -2.000      same as o -c -n -hn
o -c -ns-hn   1    2.000         0.000           1.000      same as o -c -n -hn
h1-c3-ns-c    1    0.000         0.000           1.000

NONBON
"""
    baseline = tmp_path / "nmf.frcmod"
    baseline.write_text(text)
    inv = T.build_torsion_inventory(nmf, [DihedralSpec(indices=(0, 1, 2, 3), name="OCNC")])
    out = str(tmp_path / "nmf_new.frcmod")
    fitted = {
        "c3-ns-c-o": _pset(
            "c3-ns-c-o", [FitTerm(1, 1.5, 0.0), FitTerm(2, 8.0, 180.0)]
        )
    }
    report = T.update_frcmod(str(baseline), fitted, out, inventory=inv)
    assert report.central_bonds == ["c-ns"]
    assert report.zeroed_wildcards == ["X-c-ns-X"]

    written = open(out).read()
    # 2-character padding survives for the 1-char types and the wildcard
    assert "c3-ns-c -o " in written
    assert "X -c -ns-X " in written
    for line in written.splitlines():
        if T._DIHE_RE.match(line):
            assert len(line[:11]) == 11
            assert line[2] == "-" and line[5] == "-" and line[8] == "-"

    sets = T.read_frcmod(out)
    assert len(sets["c3-ns-c-o"].terms) == 2
    for key in ("X-c-ns-X", "c3-ns-c-h5", "h5-c-ns-hn", "hn-ns-c-o"):
        assert all(t.pk == 0.0 for t in sets[key].terms), key
    # the multi-term baseline record for hn-ns-c-o collapsed to one zero line
    assert len(sets["hn-ns-c-o"].terms) == 1
    # the other central bond (c3-ns) is untouched, byte for byte
    assert "h1-c3-ns-c    1    0.000         0.000           1.000" in written


def test_improper_record_does_not_suppress_a_needed_zero(tmp_path, butane):
    """An IMPROPER record spelling a proper quartet must not stop us zeroing it.

    AMBER writes impropers as ``i-j-k-l`` with the central atom third, so the
    improper and proper type namespaces collide: ``parmchk2`` really does emit
    ``c3-ns-c -o`` as an IMPROPER for N-methylacetamide, which is also the
    canonical spelling of that molecule's proper amide torsion.  v1 built its
    "already handled" set from *every* output line, impropers included, so a
    quartet that appears only in IMPROPER got no explicit zero line and kept
    its force-field value while ``mm.py`` had zeroed it.
    """
    text = """Remark
MASS

DIHE
c3-c3-c3-c3   1    0.520         0.000           3.000

IMPROPER
c3-c3-c3-hc         1.1         180.0         2.0

NONBON
"""
    baseline = tmp_path / "improper.frcmod"
    baseline.write_text(text)
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    out = str(tmp_path / "improper_new.frcmod")
    report = T.update_frcmod(
        str(baseline),
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=inv,
        title=None,
    )
    assert "c3-c3-c3-hc" in report.added_zero_quartets
    sets = T.read_frcmod(out)
    assert [(t.periodicity, t.pk) for t in sets["c3-c3-c3-hc"].terms] == [(1, 0.0)]
    # and the IMPROPER record itself is untouched
    assert "c3-c3-c3-hc         1.1         180.0         2.0" in open(out).read()


def test_update_frcmod_quartet_scope_leaves_the_bond_alone(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    out = str(tmp_path / "quartet.frcmod")
    report = T.update_frcmod(
        baseline,
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=inv,
        zero_scope="quartet",
    )
    assert report.zeroed_quartets == []
    sets = T.read_frcmod(out)
    assert [(t.periodicity, t.pk) for t in sets["c3-c3-c3-oh"].terms] == [(3, 0.18)]
    assert [(t.periodicity, t.pk) for t in sets["X-c3-c3-X"].terms] == [(3, 1.4)]


def test_update_frcmod_all_scope_zeroes_everything_else(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    out = str(tmp_path / "all.frcmod")
    report = T.update_frcmod(
        baseline,
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=inv,
        zero_scope="all",
    )
    # every quartet on a central bond the molecule has, whether it came from
    # the molecule or from the baseline frcmod
    assert set(report.zeroed_quartets) == {
        "c3-c3-c3-hc",
        "hc-c3-c3-hc",
        "c3-c3-c3-oh",
        "oh-c3-c3-oh",
        "X-c3-c3-X",
    }
    sets = T.read_frcmod(out)
    # every torsion type the molecule actually has is zeroed except the fitted
    # one; baseline records for bonds this molecule does not contain (c3-oh)
    # are irrelevant to it and are left alone
    for key in inv.by_quartet:
        if key == "c3-c3-c3-c3":
            assert [(t.periodicity, t.pk) for t in sets[key].terms] == [(3, 0.2)]
        else:
            assert all(t.pk == 0.0 for t in sets[key].terms), key
    assert [(t.periodicity, t.pk) for t in sets["c3-c3-oh-ho"].terms] == [(3, 0.06)]


def test_update_frcmod_emits_exactly_one_zero_line_per_quartet(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    out = str(tmp_path / "once.frcmod")
    report = T.update_frcmod(
        baseline,
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=inv,
    )
    assert report.zeroed_wildcards == ["X-c3-c3-X"]
    # the wildcard is both a baseline record on the fitted bond and a wildcard;
    # it must not be emitted twice
    keys = [
        T.parse_dihe_line(line).quartet_key
        for line in open(out).read().splitlines()
        if T._DIHE_RE.match(line)
    ]
    assert keys.count("X-c3-c3-X") == 1
    for key in report.zeroed_quartets:
        assert keys.count(key) == 1, key


def test_update_frcmod_can_leave_wildcards_alone(baseline, tmp_path, butane):
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    out = str(tmp_path / "keepwild.frcmod")
    report = T.update_frcmod(
        baseline,
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=inv,
        zero_wildcards=False,
        title=None,
    )
    assert report.zeroed_wildcards == []
    assert "X-c3-c3-X" not in report.zeroed_quartets
    # the baseline wildcard record survives byte for byte
    assert (
        "X -c3-c3-X    9    1.400         0.000           3.000      JCC,7,(1986),230"
        in open(out).read()
    )
    # and the specific quartets are still zeroed, which is what actually matters
    sets = T.read_frcmod(out)
    assert all(t.pk == 0.0 for t in sets["hc-c3-c3-hc"].terms)


def test_update_frcmod_without_inventory_warns_loudly(baseline, tmp_path):
    out = str(tmp_path / "noinv.frcmod")
    report = T.update_frcmod(
        baseline, {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])}, out
    )
    assert report.warnings
    assert "wildcard does not override" in report.warnings[0]
    # it still zeroes what it can see in the frcmod itself
    assert "c3-c3-c3-oh" in report.zeroed_quartets


def test_update_frcmod_rejects_two_sets_for_one_canonical_quartet(baseline, tmp_path):
    out = str(tmp_path / "dup.frcmod")
    with pytest.raises(ValueError, match="same canonical quartet"):
        T.update_frcmod(
            baseline,
            {
                "c3-c3-c3-oh": _pset("c3-c3-c3-oh", [FitTerm(3, 0.1, 0.0)]),
                "oh-c3-c3-c3": _pset("oh-c3-c3-c3", [FitTerm(3, 0.2, 0.0)]),
            },
            out,
        )


def test_update_frcmod_rejects_bad_zero_scope(baseline, tmp_path):
    with pytest.raises(ValueError, match="zero_scope"):
        T.update_frcmod(baseline, {}, str(tmp_path / "x.frcmod"), zero_scope="nope")


def test_update_frcmod_appends_a_dihe_section_when_missing(tmp_path, butane):
    baseline = tmp_path / "nodihe.frcmod"
    baseline.write_text("Remark\nMASS\n\nBOND\n\nNONBON\n")
    out = str(tmp_path / "added.frcmod")
    report = T.update_frcmod(
        str(baseline),
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))]),
    )
    assert any("no DIHE section" in w for w in report.warnings)
    assert "c3-c3-c3-c3" in T.read_frcmod(out)


# ==========================================================================
# the file documents its own caveat
# ==========================================================================


def test_frcmod_carries_the_constant_offset_remark(baseline, tmp_path, butane):
    out = str(tmp_path / "remark.frcmod")
    T.update_frcmod(
        baseline,
        {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])},
        out,
        inventory=T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))]),
    )
    first = open(out).read().splitlines()[0]
    assert first.startswith("Remark")
    assert "GLOBAL CONSTANT is NOT" in first
    assert "RELATIVE energies only" in first
    # and the module itself says so, loudly
    assert "THE FITTED GLOBAL CONSTANT IS NOT EXPORTABLE" in T.__doc__
    assert "RELATIVE ENERGIES ONLY" in T.__doc__
    assert "GLOBAL CONSTANT is NOT" in T.CONSTANT_OFFSET_REMARK


# ==========================================================================
# ParmEd must read back every term we wrote
# ==========================================================================


@needs_parmed
@pytest.mark.parametrize("n_terms", [1, 2, 3, 5])
def test_parmed_reads_back_every_term(tmp_path, n_terms):
    """ParmEd truncates a multi-term type whose non-final terms carry a
    positive PN - and ParmEd is what the GROMACS/OpenMM exports go through.
    This is the regression test for the PN sign."""
    import parmed

    terms = [
        FitTerm(periodicity=n + 1, pk=0.1 * (n + 1), phase=30.0 * n) for n in range(n_terms)
    ]
    path = str(tmp_path / "terms.frcmod")
    T.write_frcmod(path, {"c3-c3-c3-oh": _pset("c3-c3-c3-oh", terms)})
    params = parmed.amber.AmberParameterSet(path)
    got = params.dihedral_types[("c3", "c3", "c3", "oh")]
    assert len(got) == n_terms
    assert sorted(int(t.per) for t in got) == sorted(t.periodicity for t in terms)
    for want in terms:
        have = next(t for t in got if int(t.per) == want.periodicity)
        assert have.phi_k == pytest.approx(want.pk / want.idivf, abs=1e-6)
        assert have.phase == pytest.approx(want.phase, abs=1e-6)


@needs_parmed
def test_parmed_would_truncate_a_wrongly_signed_series(tmp_path):
    """Pin the failure mode down, so the sign convention is not 'probably fine'."""
    import parmed

    good = tmp_path / "good.frcmod"
    bad = tmp_path / "bad.frcmod"
    header = "Remark\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n"
    rows = [
        ("c3-c3-c3-oh   1    0.500         0.000", -1.0),
        ("c3-c3-c3-oh   1    0.300       180.000", -2.0),
        ("c3-c3-c3-oh   1    0.200         0.000", 3.0),
    ]
    good.write_text(
        header + "".join(f"{row}{pn:16.3f}\n" for row, pn in rows) + "\nNONBON\n"
    )
    bad.write_text(
        header + "".join(f"{row}{abs(pn):16.3f}\n" for row, pn in rows) + "\nNONBON\n"
    )
    n_good = len(parmed.amber.AmberParameterSet(str(good)).dihedral_types[("c3", "c3", "c3", "oh")])
    n_bad = len(parmed.amber.AmberParameterSet(str(bad)).dihedral_types[("c3", "c3", "c3", "oh")])
    assert n_good == 3
    assert n_bad == 1, "if this ever becomes 3, ParmEd changed its semantics"
    # our writer always produces the good form
    ours = str(tmp_path / "ours.frcmod")
    T.write_frcmod(
        ours,
        {
            "c3-c3-c3-oh": _pset(
                "c3-c3-c3-oh", [FitTerm(1, 0.5, 0.0), FitTerm(2, 0.3, 180.0), FitTerm(3, 0.2, 0.0)]
            )
        },
    )
    assert (
        len(parmed.amber.AmberParameterSet(ours).dihedral_types[("c3", "c3", "c3", "oh")]) == 3
    )


# ==========================================================================
# external-tool failures must raise, never return half a topology
# ==========================================================================


def test_amber_executable_missing_raises():
    with pytest.raises(T.ExternalToolError, match="not found in PATH"):
        T.amber_executable("definitely-not-an-amber-tool-xyz")


@needs_ambertools
def test_antechamber_failure_raises_with_captured_output(tmp_path):
    garbage = tmp_path / "garbage.sdf"
    garbage.write_text("this is not a molfile\n")
    with pytest.raises(T.ExternalToolError) as excinfo:
        T.run_antechamber(str(garbage), str(tmp_path / "out.mol2"))
    err = excinfo.value
    assert err.tool == "antechamber"
    assert err.stdout or err.stderr
    assert not os.path.exists(str(tmp_path / "out.mol2")) or os.path.getsize(
        str(tmp_path / "out.mol2")
    ) == 0


@needs_ambertools
def test_tleap_failure_raises_with_captured_output(tmp_path, butane):
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    bad_frcmod = tmp_path / "bad.frcmod"
    # a syntactically fine frcmod that refers to a type the molecule does not
    # have is harmless; instead point tleap at a missing mol2
    bad_frcmod.write_text("Remark\nMASS\n\nNONBON\n")
    with pytest.raises(FileNotFoundError):
        T.generate_amber(str(tmp_path / "nope.mol2"), str(bad_frcmod), str(tmp_path / "amber"))
    with pytest.raises(T.ExternalToolError) as excinfo:
        T.generate_amber(
            str(mol2),
            str(bad_frcmod),
            str(tmp_path / "amber2"),
            force_field="not_a_force_field",
        )
    assert "tleap" == excinfo.value.tool


def test_run_tleap_log_check_catches_fatal_error_with_zero_exit():
    """``tleap`` has been observed to exit 0 after a Fatal Error, so the log
    banner has to be checked too."""
    import subprocess

    proc = subprocess.CompletedProcess(
        args=["tleap"],
        returncode=0,
        stdout="Fatal Error!\nExiting LEaP: Errors = 1; Warnings = 0; Notes = 0.\n",
        stderr="",
    )
    with pytest.raises(T.ExternalToolError, match="Fatal Error"):
        T._check_tleap_log(["tleap"], proc, [])


# ==========================================================================
# end to end
# ==========================================================================


@needs_ambertools
@needs_rdkit
def test_prepare_molecule_from_smiles(tmp_path):
    prep = T.prepare_molecule("CCCCO", str(tmp_path / "work"), build_topology=False)
    assert prep.topology.n_atoms == 15
    assert prep.topology.atom_types.count("c3") == 4
    assert "oh" in prep.topology.atom_types
    assert prep.net_charge == 0
    assert os.path.getsize(prep.mol2) > 0
    assert os.path.getsize(prep.frcmod) > 0
    # GAFF2 already covers 1-butanol, so the baseline frcmod has no DIHE
    # records at all - which is exactly why explicit zero lines are needed
    assert T.read_frcmod(prep.frcmod) == {}


@needs_ambertools
@needs_parmed
def test_tleap_reads_back_every_term_we_wrote(tmp_path, butane):
    """Count the terms that survive frcmod -> tleap -> prmtop."""
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    terms = [
        FitTerm(1, 0.5, 0.0),
        FitTerm(2, 0.25, 180.0),
        FitTerm(3, 0.125, 0.0),
        FitTerm(4, 0.0625, 90.0),
        FitTerm(6, 0.03125, 0.0),
    ]
    fitted = {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", terms)}
    new = str(tmp_path / "new.frcmod")
    # 0.03125 is not representable at the default 4 decimals, so ask for 6 and
    # keep the comparison exact rather than loosening the tolerance
    report = T.update_frcmod(baseline, fitted, new, inventory=inv, pk_decimals=6)
    built = T.generate_amber(str(mol2), new, str(tmp_path / "amber"))

    assigned = T.amber_torsion_parameter_sets(built["prmtop"])
    got = assigned["c3-c3-c3-c3"].terms
    assert len(got) == len(terms), [(t.periodicity, t.pk) for t in got]
    for want in terms:
        have = next(t for t in got if t.periodicity == want.periodicity)
        assert have.pk == pytest.approx(want.pk, abs=1e-6)
        assert have.phase == pytest.approx(want.phase, abs=1e-3)

    rt = T.verify_frcmod_round_trip(
        fitted,
        frcmod_file=new,
        prmtop_file=built["prmtop"],
        zeroed_quartets=report.zeroed_quartets,
    )
    assert rt.ok, rt.messages
    assert rt.max_pk_error < 1e-6
    assert rt.max_phase_error_deg < 1e-3


@needs_ambertools
@needs_parmed
def test_no_residual_nonzero_torsion_after_update(tmp_path, butane):
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    inv = T.build_torsion_inventory(butane, [DihedralSpec(indices=(0, 1, 2, 3))])
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    fitted = {"c3-c3-c3-c3": _pset("c3-c3-c3-c3", [FitTerm(3, 0.2, 0.0)])}
    new = str(tmp_path / "new.frcmod")
    report = T.update_frcmod(baseline, fitted, new, inventory=inv)
    built = T.generate_amber(str(mol2), new, str(tmp_path / "amber"))

    assigned = T.amber_torsion_parameter_sets(built["prmtop"])
    for key, pset in assigned.items():
        bond = T.canonical_bond_key(*key.split("-")[1:3])
        if bond != "c3-c3":
            continue
        if key == "c3-c3-c3-c3":
            assert [(t.periodicity, t.pk) for t in pset.terms] == [(3, pytest.approx(0.2))]
        else:
            assert all(abs(t.pk) < 1e-12 for t in pset.terms), (key, pset.terms)
    assert set(report.zeroed_quartets) == {"c3-c3-c3-hc", "hc-c3-c3-hc"}


def _rotate_about_bond(positions, j, k, moving, degrees):
    """Rigidly rotate ``moving`` about the ``j``-``k`` axis.  Test scaffolding."""
    pos = np.array(positions, dtype=float, copy=True)
    axis = pos[k] - pos[j]
    axis = axis / np.linalg.norm(axis)
    theta = math.radians(degrees)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    cross = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    rot = cos_t * np.eye(3) + sin_t * cross + (1.0 - cos_t) * np.outer(axis, axis)
    for idx in moving:
        pos[idx] = pos[j] + rot @ (pos[idx] - pos[j])
    return pos


def _branch_atoms(topology, j, k):
    """Atoms on ``k``'s side when the bond ``j``-``k`` is cut."""
    adj = topology.neighbors
    seen = {j, k}
    stack = [k]
    out = {k}
    while stack:
        node = stack.pop()
        for nb in adj[node]:
            if nb in seen:
                continue
            seen.add(nb)
            out.add(nb)
            stack.append(nb)
    return sorted(out)


@needs_ambertools
@needs_openmm
@needs_parmed
@needs_rdkit
def test_end_to_end_butanol_torsion_energy(tmp_path):
    """The headline check.

    1-butanol -> antechamber -> parmchk2 -> inject a known synthetic parameter
    set on ``c3-c3-c3-oh`` with everything else zeroed -> tleap -> OpenMM.  At
    several C-C-C-O angles, the torsion energy OpenMM computes must equal the
    analytic ``sum PK (1 + cos(n phi - phase))`` to ~1e-4 kcal/mol, on relative
    energies (the fitted constant is not exportable).
    """
    prep = T.prepare_molecule("CCCCO", str(tmp_path / "work"), build_topology=False)
    topo = prep.topology
    # heavy-atom skeleton is C1 C2 C3 C4 O1 in antechamber's ordering
    assert topo.atom_types[:5] == ["c3", "c3", "c3", "c3", "oh"]
    spec = DihedralSpec(indices=(1, 2, 3, 4), name="CCCO")
    inv = T.build_torsion_inventory(topo, [spec])
    assert len(inv.instances_for("c3-c3-c3-oh")) == 1, "one instance keeps the test exact"

    terms = [FitTerm(1, 0.75, 30.0), FitTerm(2, 0.5, 180.0), FitTerm(3, 0.25, 0.0)]
    fitted = {"c3-c3-c3-oh": _pset("c3-c3-c3-oh", terms)}
    new = str(tmp_path / "work" / "fitted.frcmod")
    # zero_scope='all' leaves c3-c3-c3-oh as the only non-zero torsion type, so
    # the total torsion energy IS the fitted series
    report = T.update_frcmod(prep.frcmod, fitted, new, inventory=inv, zero_scope="all")
    assert report.added_zero_quartets

    built = T.generate_all(
        prep.mol2, new, str(tmp_path / "work" / "export"), formats=("amber", "gromacs", "openmm")
    )
    prmtop = built["amber"]["prmtop"]
    inpcrd = built["amber"]["inpcrd"]

    rt = T.verify_frcmod_round_trip(
        fitted, frcmod_file=new, prmtop_file=prmtop, zeroed_quartets=report.zeroed_quartets
    )
    assert rt.ok, rt.messages

    import parmed

    structure = parmed.load_file(prmtop, xyz=inpcrd)
    assert not any(d.improper for d in structure.dihedrals), "butanol has no impropers"
    base = np.array(structure.coordinates, dtype=float)

    moving = _branch_atoms(topo, 2, 3)
    expected_set = T.read_frcmod(new)["c3-c3-c3-oh"]

    omm, analytic = [], []
    for delta in (0.0, 37.0, 95.0, 151.0, -64.0, -128.0):
        pos = _rotate_about_bond(base, 2, 3, moving, delta)
        phi = T.measure_dihedral(pos, *spec.indices)
        e_omm = T.prmtop_torsion_energy(prmtop, pos)
        e_series = float(expected_set.energy(np.array([phi]))[0])
        # OpenMM against the analytic series, absolutely (the only non-zero
        # torsion type is the fitted one, so there is no offset to subtract)
        assert e_omm == pytest.approx(e_series, abs=1e-5), (delta, phi, e_omm, e_series)
        # and the independent ParmEd-side sum over every prmtop instance
        assert T.analytic_torsion_energy(prmtop, pos) == pytest.approx(e_omm, abs=1e-8)
        # the per-quartet read-back helper agrees too
        assert T.torsion_energy_at_angles(prmtop, "c3-c3-c3-oh", [phi])[0] == pytest.approx(
            e_series, abs=1e-5
        )
        omm.append(e_omm)
        analytic.append(e_series)

    # the contract the project actually relies on: RELATIVE energies
    omm = np.array(omm) - omm[0]
    analytic = np.array(analytic) - analytic[0]
    assert np.max(np.abs(omm - analytic)) < 1e-4

    # the GROMACS and OpenMM exports exist and are non-trivial
    assert os.path.getsize(built["gromacs"]["top"]) > 0
    assert os.path.getsize(built["openmm"]["xml"]) > 0
    assert "PeriodicTorsionForce" in open(built["openmm"]["xml"]).read()


@needs_ambertools
@needs_openmm
@needs_parmed
def test_openmm_and_parmed_torsion_energies_agree(tmp_path, butane):
    """Cross-check the two independent evaluators, which also validates
    :func:`measure_dihedral`'s sign convention against OpenMM over every
    torsion in the molecule."""
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    built = T.generate_amber(str(mol2), baseline, str(tmp_path / "amber"))
    e_omm = T.prmtop_torsion_energy(built["prmtop"], inpcrd_file=built["inpcrd"])
    e_parmed = T.analytic_torsion_energy(built["prmtop"], inpcrd_file=built["inpcrd"])
    assert e_omm == pytest.approx(e_parmed, abs=1e-9)
    assert e_omm > 0.0


@needs_ambertools
@needs_parmed
def test_torsion_energy_at_angles_raises_for_a_missing_quartet(tmp_path, butane):
    mol2 = tmp_path / "butane.mol2"
    mol2.write_text(BUTANE_MOL2)
    baseline = T.run_parmchk2(str(mol2), str(tmp_path / "base.frcmod"))
    built = T.generate_amber(str(mol2), baseline, str(tmp_path / "amber"))
    with pytest.raises(KeyError, match="not in"):
        T.torsion_energy_at_angles(built["prmtop"], "c3-c3-oh-ho", [0.0])


@needs_parmed
def test_verify_round_trip_flags_a_truncated_series(tmp_path):
    """A wrongly signed series must be *reported*, not quietly accepted."""
    terms = [FitTerm(1, 0.5, 0.0), FitTerm(3, 0.2, 0.0)]
    fitted = {"c3-c3-c3-oh": _pset("c3-c3-c3-oh", terms)}
    truncated = tmp_path / "trunc.frcmod"
    truncated.write_text(
        "Remark\nMASS\n\nDIHE\n"
        "c3-c3-c3-oh   1    0.500         0.000           1.000\n"
        "c3-c3-c3-oh   1    0.200         0.000           3.000\n"
        "\nNONBON\n"
    )
    report = T.verify_frcmod_round_trip(fitted, frcmod_file=str(truncated))
    assert not report.ok
    assert report.term_count_mismatch
    assert any("PN signs" in m for m in report.messages)


def test_verify_round_trip_needs_a_target():
    with pytest.raises(ValueError, match="frcmod_file and/or prmtop_file"):
        T.verify_frcmod_round_trip({})
