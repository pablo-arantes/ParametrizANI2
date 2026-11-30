"""Audit finding G-4: `nominal` exported a silently wrong force field.

A frcmod `DIHE` record applies to **every** torsion instance of its atom-type
quartet.  A `nominal` fit saw each driven torsion exactly **once**.  So for any
fitted quartet the molecule contains more than once, the exported energy of
that term is multiplied by the instance count — and the training RMSE cannot
show it, because the fit was scored on the single driven angle.

The auditor measured an export **2.3502 kcal/mol** away from its own fit with
`warnings: []`, against the project's claim that "nothing fails silently".

**Why the project never saw it:** on all three development molecules every
driven quartet has exactly one instance (butanol `c3-c3-c3-c3` and
`c3-c3-c3-oh`; ccssco's three), so the multiplier is 1 and the bug is
invisible.  It is *not* invisible on the project's own unseen molecule:
acetanilide's driven `c-ns-ca-ca` has **2** instances, so a nominal fit of it
exports that term at twice its fitted size.

The fix does not change what `nominal` fits — it makes the export say so.
`fitting.nominal_multiplicity_warning` reports the quartets and the
multiplier; `cli._final_fit` attaches it to the result's warnings and the log,
so it reaches `run.json` as well as the terminal.
"""

from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _inventory(name):
    pytest.importorskip("rdkit")
    if name == "acetanilide":
        topo = os.path.join(
            REPO, "benchmarks", "ground_truth", "topology", "acetanilide.prmtop"
        )
        if not os.path.isfile(topo):
            pytest.skip("the acetanilide topology is not in this checkout")
        from benchmarks.unseen.export_grid import unseen_system

        return unseen_system(name).inventory
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip(f"no cached {name} topology in this checkout")
    return sysinfo.inventory


def test_the_warning_fires_when_a_nominal_parameter_is_applied_twice():
    """acetanilide's `c-ns-ca-ca` has two instances, so nominal doubles it."""
    from parametrizani2.fitting import nominal_multiplicity_warning

    inv = _inventory("acetanilide")
    assert len(inv.by_quartet.get("c-ns-ca-ca", ())) == 2, (
        "this test needs a quartet with more than one instance"
    )
    message = nominal_multiplicity_warning(
        {"c-ns-ca-ca": None, "c3-c-ns-ca": None}, inv, "nominal"
    )
    assert message is not None, "a doubled nominal parameter must not be silent"
    assert "c-ns-ca-ca x2" in message
    assert "2x too large" in message
    assert "G-4" in message
    assert "shared" in message, "the message must name the remedy"


def test_shared_mode_is_not_warned_about():
    """`shared` sums the instances, so it already fits the per-instance value.

    Warning about it would be noise, and worse, would teach readers to ignore
    the warning that matters.
    """
    from parametrizani2.fitting import nominal_multiplicity_warning

    inv = _inventory("acetanilide")
    assert nominal_multiplicity_warning(
        {"c-ns-ca-ca": None, "c3-c-ns-ca": None}, inv, "shared"
    ) is None


@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_the_development_molecules_are_the_reason_this_was_missed(name):
    """Every driven quartet has exactly one instance, so the multiplier is 1.

    This is why the defect survived: on the three molecules the project
    develops against, `nominal` happens to be correct. Pinning it explains the
    blind spot and catches a topology change that would quietly create one.
    """
    from parametrizani2.fitting import nominal_multiplicity_warning
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(name)
    if sysinfo is None:
        pytest.skip(f"no cached {name} topology in this checkout")
    driven = {s.quartet_key for s in sysinfo.specs}
    for key in driven:
        assert len(sysinfo.inventory.by_quartet.get(key, ())) == 1, (
            f"{name}: {key} no longer has exactly one instance, so nominal "
            "mode is now wrong on a development molecule too"
        )
    assert nominal_multiplicity_warning(
        {k: None for k in driven}, sysinfo.inventory, "nominal"
    ) is None


def test_the_warning_degrades_quietly_without_an_inventory():
    """No inventory means no instance counts; it must not raise."""
    from parametrizani2.fitting import nominal_multiplicity_warning

    assert nominal_multiplicity_warning({"a-b-c-d": None}, None, "nominal") is None

    class _Empty:
        by_quartet: dict = {}

    assert nominal_multiplicity_warning(
        {"a-b-c-d": None}, _Empty(), "nominal"
    ) is None


def test_the_cli_attaches_the_warning_to_the_result():
    """It has to reach `run.json`, not just the terminal.

    `_final_fit` is where the inventory and the design mode are both known, so
    that is where the warning is attached; a user reading the run report must
    see it without having kept the console output.
    """
    import inspect

    from parametrizani2 import cli

    src = inspect.getsource(cli._final_fit)
    assert "nominal_multiplicity_warning" in src
    assert "notes.append(multiplicity)" in src
