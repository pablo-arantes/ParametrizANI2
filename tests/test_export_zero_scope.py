"""Audit finding 11: `shared` exported torsions `mm.py` never zeroed.

**The mechanism, in one paragraph.** A frcmod `DIHE` record *replaces* the
`gaff2.dat` value, so every central type bond the export touches has its GAFF
torsion surface removed from the exported force field.  `mm.py` removes the
GAFF energy only on the **driven** central type bonds.  Any bond in the first
set and not the second was fitted against an `E_MM` that still contained its
torsion and exported without it — which is DESIGN 6.1's stated failure mode,
verbatim.

`update_frcmod` grows the first set beyond the driven bonds whenever
`parameter_sets` carries a quartet whose central bond is not driven, and
`design_mode="shared"` over the whole `TorsionInventory` — what the CLI fits —
produces exactly that.

**What the auditor measured.** On guaiacol (11 inventory quartets, 2
`zero_targets`, **9** exported-but-never-zeroed including `ca-ca-ca-ca`): an
export unfaithful by **0.1801 kcal/mol** against a 0.05 target, a benzene ring
puckered **56.97 deg** out of plane releasing 11.2 kcal/mol under plain
minimisation, **32.5 kcal/mol** of `PK*|sin PHASE|` across 29 terms — and a
cancellation ratio of 8.71, *inside* the healthy band, so every shipped
diagnostic reported a clean force field.

**What this project already carries.** acetanilide has the same defect: 13
inventory quartets, 6 `zero_targets`, **7** exported but never zeroed,
including `ca-ca-ca-ca`.  It is reproduced here through the documented `fit`
command, and the counts below were derived independently of the auditor's
script and agree with it exactly.

The fix in this commit is a **guard, not a change of what is fitted**:
`update_frcmod` now computes the mismatch, records it on `FrcmodUpdate`, warns
by default and refuses under `on_unzeroed="raise"`.  Changing *what the CLI
fits* moves published `shared` numbers on butanol and ccssco too, so it is a
cross-item decision and is not taken here.
"""

from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TOPOLOGY = os.path.join(REPO, "benchmarks", "ground_truth", "topology")

#: the auditor's count for acetanilide (findings_G.md section 3.3)
ACETANILIDE_UNDRIVEN = 7
ACETANILIDE_INVENTORY_QUARTETS = 13
ACETANILIDE_ZERO_TARGETS = 6


def _acetanilide_system(name="acetanilide24s8"):
    pytest.importorskip("rdkit")
    if not os.path.isfile(os.path.join(TOPOLOGY, f"{name}.prmtop")):
        pytest.skip(f"{name} topology is not in this checkout")
    from benchmarks.unseen.export_grid import unseen_system

    return unseen_system(name)


def _one_term_set(key):
    from parametrizani2.types import FitTerm, ParameterSet

    return ParameterSet(
        quartet_key=key,
        atom_types=tuple(key.split("-")),
        terms=[FitTerm(periodicity=2, pk=1.0, phase=180.0, idivf=1)],
    )


# --------------------------------------------------------------------------
# the inconsistency itself
# --------------------------------------------------------------------------


def test_acetanilide_has_the_mismatch_the_auditor_counted():
    """13 inventory quartets, 6 on driven type bonds, **7** neither.

    Derived from the shipped topology rather than from the auditor's script,
    and it agrees exactly.  The seven include every benzene-ring torsion
    type, which is why the consequence is a flat ring rather than a small
    energy error.
    """
    sysinfo = _acetanilide_system()
    inv = sysinfo.inventory
    driven_keys = sorted({
        ins.quartet_key for ins in inv.instances if ins.is_driven
    })
    zero_targets = set(inv.zero_targets(driven_keys))
    everything = set(inv.by_quartet)
    undriven = sorted(everything - zero_targets)

    assert len(everything) == ACETANILIDE_INVENTORY_QUARTETS
    assert len(zero_targets) == ACETANILIDE_ZERO_TARGETS
    assert len(undriven) == ACETANILIDE_UNDRIVEN
    assert "ca-ca-ca-ca" in undriven, (
        "the benzene ring's own torsion type must be in the mismatch; if it "
        "is not, the shape of finding 11 has changed"
    )
    # and the ring is most of it
    assert sum(1 for k in undriven if "ca-ca" in k) >= 5


# --------------------------------------------------------------------------
# the guard
# --------------------------------------------------------------------------


@pytest.mark.needs_ambertools
def test_the_guard_fires_on_a_whole_inventory_export():
    """Fitting every inventory quartet must be reported, not written silently.

    This is the CLI's configuration, reduced to its essentials: a parameter
    set per inventory quartet.  The guard has to name the undriven central
    bonds (`c-c3`, `ca-ca`) and the quartets responsible.
    """
    from parametrizani2.topology import update_frcmod

    sysinfo = _acetanilide_system()
    out = os.path.join(REPO, "work", "logs", "g11_test_cli.frcmod")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    whole = {k: _one_term_set(k) for k in sorted(sysinfo.inventory.by_quartet)}

    upd = update_frcmod(
        sysinfo.frcmod, whole, out,
        inventory=sysinfo.inventory, zero_scope="central_bond",
    )
    assert upd.undriven_bonds, "the guard did not notice the mismatch"
    assert set(upd.undriven_bonds) == {"c-c3", "ca-ca"}
    assert len(upd.undriven_quartets) == ACETANILIDE_UNDRIVEN
    assert "ca-ca-ca-ca" in upd.undriven_quartets
    # and it says so in the report, in words a reader can act on
    assert upd.warnings
    joined = " ".join(upd.warnings)
    assert "NOT" in joined and "DESIGN 6.1" in joined


@pytest.mark.needs_ambertools
def test_the_guard_is_silent_on_the_consistent_export():
    """The benchmark harness's own path must stay clean, or the guard is noise.

    ``forcefield._export`` fits the consistent type-level instance list --
    every proper torsion on a driven central type bond and nothing else -- so
    by construction there is no mismatch.  This is what makes the MD legs of
    item 9c immune, and it is the configuration the fix recommends.
    """
    from parametrizani2.topology import update_frcmod

    sysinfo = _acetanilide_system()
    driven_keys = sorted({
        ins.quartet_key for ins in sysinfo.inventory.instances if ins.is_driven
    })
    consistent = {
        k: _one_term_set(k) for k in sysinfo.inventory.zero_targets(driven_keys)
    }
    out = os.path.join(REPO, "work", "logs", "g11_test_clean.frcmod")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    upd = update_frcmod(
        sysinfo.frcmod, consistent, out,
        inventory=sysinfo.inventory, zero_scope="central_bond",
    )
    assert upd.undriven_bonds == []
    assert upd.undriven_quartets == []
    assert not [w for w in upd.warnings if "NOT driven" in w]


@pytest.mark.needs_ambertools
def test_the_export_can_be_made_to_refuse():
    """``on_unzeroed='raise'`` for anyone who wants the hard stop.

    Default is ``"warn"`` so the documented workflow keeps running -- the
    fitted numbers of four committed molecules depend on it -- but there is
    deliberately no ``"ignore"``, the same convention
    ``sampling.check_identifiable`` uses for aliasing.
    """
    from parametrizani2.topology import update_frcmod

    sysinfo = _acetanilide_system()
    out = os.path.join(REPO, "work", "logs", "g11_test_raise.frcmod")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    whole = {k: _one_term_set(k) for k in sorted(sysinfo.inventory.by_quartet)}

    with pytest.raises(ValueError, match="NOT driven"):
        update_frcmod(
            sysinfo.frcmod, whole, out,
            inventory=sysinfo.inventory, on_unzeroed="raise",
        )
    with pytest.raises(ValueError, match="on_unzeroed must be"):
        update_frcmod(
            sysinfo.frcmod, whole, out,
            inventory=sysinfo.inventory, on_unzeroed="ignore",
        )


def test_the_guard_needs_no_ambertools_to_be_wired_up():
    """The parameter and the report fields exist whatever is installed.

    Keeps the contract checkable on a bare checkout: the tests above need
    AmberTools only because they write a real frcmod from a real baseline.
    """
    import inspect

    from parametrizani2.topology import FrcmodUpdate, update_frcmod

    params = inspect.signature(update_frcmod).parameters
    assert "on_unzeroed" in params
    assert params["on_unzeroed"].default == "warn"
    rec = FrcmodUpdate(path="x", baseline="y")
    assert rec.undriven_bonds == []
    assert rec.undriven_quartets == []
