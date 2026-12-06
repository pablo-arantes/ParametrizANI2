"""Audit findings 2 and 3, closed on the auditor's own molecule.

Finding 11's fix (A) -- the CLI fits
``TorsionInventory.instances_on_driven_type_bonds`` rather than the whole
inventory -- was proved on **acetanilide** (7 undriven quartets -> 0).  The
auditor's numbers, and the two findings a referee would hit first, were
measured on **guaiacol**:

* **9** exported-but-never-zeroed quartets including ``ca-ca-ca-ca``
* an export unfaithful by **0.1801 kcal/mol** against a 0.05 target
* a benzene ring puckered **56.97 deg** out of plane, releasing 11.2
  kcal/mol under plain minimisation, while every shipped diagnostic
  reported healthy (cancellation 8.71, full rank)

Closing a finding on a different molecule from the one it was raised on is
how a fix gets believed without being checked, so this pins it on guaiacol.
The inputs are the auditor's own: ``audit/G_runs/gua_default/prep/`` holds
the ``ligand.mol2`` and ``ligand.frcmod`` from the run that produced the
numbers above, and the driven pair is read off that run's recorded ``argv``
(``--smiles COc1ccccc1O --dihedrals 0,1,2,7;2,7,8,16``).

**Scope, stated rather than implied.** This closes the *structural* claim --
which quartets the export writes over.  It does **not** re-measure 0.1801 or
56.97 deg, which need a fresh grid and fit on guaiacol.  It does not have
to: ``ca-ca-ca-ca`` is the record that made the planar ring a point of
maximum torque, and after the fix that record is not written at all.
"""

from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

GUA = os.path.join(REPO, "audit", "G_runs", "gua_default", "prep")
MOL2 = os.path.join(GUA, "ligand.mol2")
FRCMOD = os.path.join(GUA, "ligand.frcmod")

#: the auditor's count, findings_G.md section 3.3
AUDITOR_UNDRIVEN = 9
#: `fit --smiles COc1ccccc1O --dihedrals 0,1,2,7;2,7,8,16`, from the run's argv
DRIVEN = [(0, 1, 2, 7), (2, 7, 8, 16)]


def _inventory():
    pytest.importorskip("rdkit")
    for path in (MOL2, FRCMOD):
        if not os.path.isfile(path):
            pytest.skip(f"{os.path.basename(path)} is not in this checkout")
    from parametrizani2.topology import build_torsion_inventory
    from parametrizani2.types import DihedralSpec

    specs = [DihedralSpec(indices=q) for q in DRIVEN]
    return build_torsion_inventory(MOL2, specs)


def _sets(instances):
    from parametrizani2.types import FitTerm, ParameterSet

    keys = sorted({i.quartet_key for i in instances})
    return {
        k: ParameterSet(
            quartet_key=k,
            atom_types=tuple(k.split("-")),
            terms=[FitTerm(periodicity=2, pk=1.0, phase=180.0, idivf=1)],
        )
        for k in keys
    }


def _update(sets_, tmp_path, inv):
    from parametrizani2.topology import update_frcmod

    out = os.path.join(str(tmp_path), "gua.frcmod")
    return update_frcmod(FRCMOD, sets_, out, inventory=inv)


def test_the_auditors_nine_reproduce_from_the_whole_inventory(tmp_path):
    """The old behaviour, and the auditor's count, on the auditor's inputs."""
    inv = _inventory()
    before = _update(_sets(inv.instances), tmp_path, inv)
    assert len(before.undriven_quartets) == AUDITOR_UNDRIVEN, (
        f"expected the auditor's {AUDITOR_UNDRIVEN}, got "
        f"{before.undriven_quartets}"
    )
    # the record that made the planar ring a point of maximum torque
    assert "ca-ca-ca-ca" in before.undriven_quartets
    assert sorted(before.undriven_bonds) == ["c3-os", "ca-ca"]


def test_the_fix_drives_it_to_zero_on_guaiacol(tmp_path):
    """Findings 2 and 3, closed: nothing un-zeroed is exported."""
    inv = _inventory()
    at = list(inv.topology.atom_types)
    consistent = inv.instances_on_driven_type_bonds(DRIVEN, at)
    after = _update(_sets(consistent), tmp_path, inv)
    assert after.undriven_quartets == [], (
        f"fix (A) must write nothing mm.py did not zero; got "
        f"{after.undriven_quartets}"
    )
    assert after.undriven_bonds == []


def test_no_ring_torsion_type_is_exported_after_the_fix(tmp_path):
    """The mechanism, not just the count.

    The 57 deg pucker came from `ca-ca-ca-ca` reaching the prmtop at phases
    of 90 and 270 deg. After the fix no aromatic-aromatic central bond is
    written at all, so the ring keeps its GAFF2 surface.
    """
    inv = _inventory()
    at = list(inv.topology.atom_types)
    consistent = inv.instances_on_driven_type_bonds(DRIVEN, at)
    after = _update(_sets(consistent), tmp_path, inv)
    for key in after.fitted_quartets:
        parts = key.split("-")
        assert not (parts[1] == "ca" and parts[2] == "ca"), (
            f"{key} puts a fitted record on an aromatic ring bond"
        )
    assert len(after.fitted_quartets) == 2


def test_the_reduction_is_what_shrinks_the_exported_set(tmp_path):
    """31 instances -> 4, and 11 exported quartets -> 2."""
    inv = _inventory()
    at = list(inv.topology.atom_types)
    consistent = inv.instances_on_driven_type_bonds(DRIVEN, at)
    assert len(inv.instances) == 31
    assert len(consistent) == 4
    # the driven torsions come first, in the order driven
    assert tuple(consistent[0].indices) == DRIVEN[0]
    assert tuple(consistent[1].indices) == DRIVEN[1]
    before = _update(_sets(inv.instances), tmp_path, inv)
    after = _update(_sets(consistent), tmp_path, inv)
    assert len(before.fitted_quartets) == 11
    assert len(after.fitted_quartets) == 2
