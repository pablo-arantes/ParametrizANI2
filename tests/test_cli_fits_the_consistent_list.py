"""Audit finding 11, fix (A): the CLI now fits the set `mm.py` actually zeroes.

The repair, and the proof it worked.

**What was wrong.**  A frcmod `DIHE` record *replaces* the `gaff2.dat` value,
so every central type bond the export touches loses its GAFF torsions, while
`mm.py` removes the GAFF energy only on the **driven** central type bonds.
The benchmark harness has always fitted the consistent set — every published
floor comes from `gtfit.instances_on_zeroed_type_bonds` — but the **CLI**
fitted whatever instance list it had, which on a fresh `fit` run is the whole
inventory.  Measured: 2 extra quartets on 1-butanol, 4 on CH3CH2SSCH2OH, and
**7 on acetanilide including every benzene-ring torsion type**, i.e. a flat
benzene ring in the exported force field.

**Why (A) rather than narrowing the export.**  Narrowing the export would
have created `E_fit != E_exported`, a fourth instance of the error this audit
already found three times (`nominal` converging while `shared` ships;
`cv_rmse` scored without the ridge the fit uses; index-level zeroing against a
type-level design matrix).  Fitting the consistent set instead makes the fit
and the export describe the same torsions, and *reduces* the number of
distinct configurations in the project.

**The subtlety that caught the first attempt.**
`SamplePoint.angles_instances` is keyed by **position in the instance list**
(DESIGN 5.2), relative to the list the MM engine was built with.  Truncating
the list alone makes the fit assign the wrong measured angle to each
parameter set — and `build_fit_data` refuses the length mismatch rather than
guessing, which is how it was caught.  `cli._points_rekeyed_to` re-keys the
columns, and returns `None` rather than a partially-remapped point when it
cannot.

**The numbers that moved**, on the acetanilide 24 deg / 8-start store, which
is a fresh `fit` run's own store:

===================== ============== ==============
quantity              before         after
===================== ============== ==============
parameter sets fitted 13             **6**
undriven quartets     **7** (5 ring) **0**
training RMSE         0.7281         **1.1969**
CV RMSE               0.8945         1.4720
===================== ============== ==============

The RMSE gets **worse**, and that is the correct direction: the old fit had
seven extra parameter sets whose GAFF energy was still in `E_MM`, so it was
fitting energy it had no business fitting and exporting a broken force field
to do it.  This is the item 5 argument — specification, not score.

`refit --ground-truth` is **unchanged** (butanol 0.2660 / 0.2832, ccssco
1.6886 / 1.6990): a grid's own stored list is already the consistent set, and
where the inventory carries no topology the reduction cannot run and the
stored list is kept.  **No published floor moves**, because the floors already
used this set.
"""

from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

TOPOLOGY = os.path.join(REPO, "benchmarks", "ground_truth", "topology")


def _acetanilide_inventory(name="acetanilide"):
    pytest.importorskip("rdkit")
    mol2 = os.path.join(TOPOLOGY, f"{name}.mol2")
    if not os.path.isfile(mol2):
        pytest.skip(f"{name}.mol2 is not in this checkout")
    from parametrizani2.topology import build_torsion_inventory
    from parametrizani2.types import DihedralSpec

    dihedrals = [(0, 1, 3, 4), (1, 3, 4, 5)]
    specs = [DihedralSpec(indices=q) for q in dihedrals]
    return build_torsion_inventory(mol2, specs), dihedrals


# --------------------------------------------------------------------------
# the reduction
# --------------------------------------------------------------------------


def test_the_package_can_name_the_set_mm_zeroes():
    """`instances_on_driven_type_bonds` is now in the package, not only the harness.

    One definition shared by the CLI and the benchmarks is the repair; two
    definitions is what produced the defect.
    """
    inv, dihedrals = _acetanilide_inventory()
    at = list(inv.topology.atom_types)
    consistent = inv.instances_on_driven_type_bonds(dihedrals, at)
    assert len(inv.instances) == 38
    assert len(consistent) == 8
    # the driven torsions come first, in the order they are driven
    assert tuple(consistent[0].indices) == dihedrals[0]
    assert tuple(consistent[1].indices) == dihedrals[1]
    assert consistent[0].is_driven and consistent[1].is_driven
    # and it agrees with the harness's own definition
    from benchmarks.unseen.export_grid import unseen_system
    from benchmarks.validation.gtfit import instances_on_zeroed_type_bonds
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.unseen.molecules import UNSEEN_DIR

    gt = load_ground_truth(
        "acetanilide", root=UNSEEN_DIR, zeroing="type", with_geometries=True
    )
    harness = instances_on_zeroed_type_bonds(gt, unseen_system("acetanilide"))
    assert [tuple(i.indices) for i in consistent] == [
        tuple(i.indices) for i in harness
    ]


@pytest.mark.needs_ambertools
def test_the_guard_is_silent_on_the_consistent_set_and_fires_on_the_inventory():
    """**The proof the repair worked** (and the guard is still armed).

    The coordinator's condition: fix (A) should make the finding-11 guard
    *silent*, not remove the need for it. So both halves are asserted here —
    0 undriven quartets from the reduced set, and 7 (including 5 ring
    torsions) from the whole inventory, which is what the CLI used to fit.
    """
    from parametrizani2.topology import update_frcmod
    from parametrizani2.types import FitTerm, ParameterSet

    inv, dihedrals = _acetanilide_inventory()
    at = list(inv.topology.atom_types)
    consistent = inv.instances_on_driven_type_bonds(dihedrals, at)
    frcmod = os.path.join(TOPOLOGY, "acetanilide.frcmod")
    if not os.path.isfile(frcmod):
        pytest.skip("acetanilide.frcmod is not in this checkout")
    out = os.path.join(REPO, "work", "logs", "f11_fixA.frcmod")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def sets(instances):
        keys = sorted({i.quartet_key for i in instances})
        return {
            k: ParameterSet(
                quartet_key=k, atom_types=tuple(k.split("-")),
                terms=[FitTerm(periodicity=2, pk=1.0, phase=180.0, idivf=1)],
            )
            for k in keys
        }

    after = update_frcmod(frcmod, sets(consistent), out, inventory=inv)
    assert after.undriven_quartets == [], (
        "fix (A) must leave the guard silent; it reports "
        f"{after.undriven_quartets}"
    )
    assert after.undriven_bonds == []
    assert len(after.fitted_quartets) == 6

    before = update_frcmod(frcmod, sets(inv.instances), out, inventory=inv)
    assert len(before.undriven_quartets) == 7, (
        "the guard must still fire on the old behaviour, or it is no longer "
        "protecting anything"
    )
    assert "ca-ca-ca-ca" in before.undriven_quartets
    assert sum(1 for q in before.undriven_quartets if "ca-ca" in q) == 5


# --------------------------------------------------------------------------
# the column re-keying the reduction requires
# --------------------------------------------------------------------------


class _Point:
    def __init__(self, angles_instances):
        self.angles_instances = dict(angles_instances)
        self.meta = {}


class _Ins:
    def __init__(self, indices):
        self.indices = tuple(indices)


def test_the_instance_angles_are_rekeyed_not_truncated():
    """DESIGN 5.2: the columns are keyed by position, so they must be remapped.

    Truncating the list alone assigns the wrong measured angle to each
    parameter set. The remap must pick the *stored* position of each wanted
    instance and renumber from zero.
    """
    from parametrizani2 import cli

    stored = [_Ins((0, 1, 2, 3)), _Ins((4, 5, 6, 7)), _Ins((8, 9, 10, 11))]
    wanted = [_Ins((8, 9, 10, 11)), _Ins((0, 1, 2, 3))]
    points = [_Point({0: 10.0, 1: 20.0, 2: 30.0})]
    out = cli._points_rekeyed_to(points, stored, wanted)
    assert out is not None
    assert out[0].angles_instances == {0: 30.0, 1: 10.0}
    # the caller's point is untouched
    assert points[0].angles_instances == {0: 10.0, 1: 20.0, 2: 30.0}


def test_a_reversed_quartet_is_matched():
    """AMBER torsions are reversal-symmetric, so the lookup must be too."""
    from parametrizani2 import cli

    stored = [_Ins((0, 1, 2, 3))]
    wanted = [_Ins((3, 2, 1, 0))]
    out = cli._points_rekeyed_to([_Point({0: 7.0})], stored, wanted)
    assert out is not None
    assert out[0].angles_instances == {0: 7.0}


def test_the_remap_refuses_rather_than_guessing():
    """`None`, never a partially-remapped point.

    A wanted instance missing from the stored order, or a point missing one of
    the picked columns, must abandon the reduction -- the caller then keeps the
    stored list and `update_frcmod`'s guard reports any unfaithful export.
    """
    from parametrizani2 import cli

    stored = [_Ins((0, 1, 2, 3))]
    # a wanted instance that is not stored at all
    assert cli._points_rekeyed_to(
        [_Point({0: 1.0})], stored, [_Ins((9, 9, 9, 9))]
    ) is None
    # a point missing a picked column
    assert cli._points_rekeyed_to(
        [_Point({})], stored, [_Ins((0, 1, 2, 3))]
    ) is None
    # nothing to work with
    assert cli._points_rekeyed_to([], stored, [_Ins((0, 1, 2, 3))]) is None
    assert cli._points_rekeyed_to([_Point({0: 1.0})], [], []) is None


def test_the_cli_prefers_the_consistent_list():
    """The wiring, asserted on the source so the intent cannot drift silently."""
    import inspect

    from parametrizani2 import cli

    src = inspect.getsource(cli._final_fit)
    assert "instances_on_driven_type_bonds" in src
    assert "_points_rekeyed_to" in src
    # and the fallback is still there, with the guard named as the backstop
    assert "audit finding 11" in src
