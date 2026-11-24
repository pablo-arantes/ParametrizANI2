"""The three chemistry-stage factories the CLI discovers (pre-audit item 7).

Before this, `parametrizani2 fit` -- the documented headline command -- could
not run at all in a complete checkout: `cli.STAGE_MODULES` looks for a factory
by name in `conformers`, `reference` and `mm`, and none of the three modules
defined **any** of the names `docs/api/cli.md` promises, so every run stopped
at "the following are not usable yet" with all three stages reported MISSING
even though all three modules were present, importable and complete.

A second defect sat behind it: the factory object the CLI ships to its worker
processes was a class defined *inside* `_build_computer_factory`, which cannot
be pickled.  `--workers 1` (the default) worked because that path never
pickles; any parallel run died with `Can't get local object
'_build_computer_factory.<locals>._Factory'` at the first batch.

These tests pin both, plus the three places where a CLI spelling and a module's
own spelling disagree and the factory has to translate or refuse.  Nothing here
runs a reference calculation; the two that need OpenMM build a system from the
committed butane prmtop fixture.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys

import pytest

from parametrizani2 import cli

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUTANE_PRMTOP = os.path.join(
    REPO, "benchmarks", "ground_truth", "work", "butane", "butane.prmtop"
)


# --------------------------------------------------------------------------
# discovery: the contract in docs/api/cli.md
# --------------------------------------------------------------------------


def test_every_stage_resolves_to_a_factory():
    """All three stages must be usable in a complete checkout.

    This is the whole of item 7's first finding. If this fails, `fit` is dead
    on arrival however good the rest of the package is.
    """
    status = cli._stage_status()
    missing = {n: i for n, i in status.items() if not i.get("factory")}
    assert not missing, (
        "the CLI cannot find a factory for: "
        + "; ".join(f"{n}: {i.get('reason')}" for n, i in missing.items())
    )


@pytest.mark.parametrize(
    "module_name,factory_name",
    [
        ("conformers", "make_geometry_source"),
        ("reference", "make_reference_engine"),
        ("mm", "make_mm_engine"),
    ],
)
def test_factory_is_named_as_the_docs_promise(module_name, factory_name):
    """The name must be one `STAGE_MODULES` looks for, and exported."""
    import importlib

    module = importlib.import_module(f"parametrizani2.{module_name}")
    assert callable(getattr(module, factory_name, None))
    assert factory_name in cli.STAGE_MODULES[module_name]["factories"]
    assert factory_name in getattr(module, "__all__", ())


@pytest.mark.parametrize("module_name", ["conformers", "reference", "mm"])
def test_factory_accepts_the_whole_offered_context(module_name):
    """`_call_with_supported` must not refuse on a required argument.

    The CLI offers a fixed context and stops the run when a factory declares a
    required parameter outside it. Accepting `**kwargs` is what the contract
    allows, and all three do, so this check is a signature check only -- it
    calls nothing.
    """
    import importlib
    import inspect

    module = importlib.import_module(f"parametrizani2.{module_name}")
    factory = cli._resolve_factory(
        module, cli.STAGE_MODULES[module_name]["factories"]
    )[0]
    sig = inspect.signature(factory)
    required = [
        name
        for name, p in sig.parameters.items()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                       inspect.Parameter.KEYWORD_ONLY)
    ]
    assert required == [], f"{module_name}: required argument(s) {required}"


# --------------------------------------------------------------------------
# the pickling bug that broke every parallel run
# --------------------------------------------------------------------------


def test_the_stage_factory_is_picklable():
    """`--workers > 1` ships this object to each worker process."""
    factory = cli._StageFactory({"d": 1, "strategy": "multistart"})
    again = pickle.loads(pickle.dumps(factory))
    assert again.context == factory.context
    # a class defined inside a function is what used to be here, and it fails
    # exactly this round trip
    assert type(factory).__qualname__ == "_StageFactory"


def test_build_computer_factory_returns_the_picklable_object():
    args = cli.build_parser().parse_args(
        ["fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3"]
    )
    factory = cli._build_computer_factory(args, {"d": 1})
    assert isinstance(factory, cli._StageFactory)
    assert pickle.loads(pickle.dumps(factory)).context == {"d": 1}


# --------------------------------------------------------------------------
# `python -m parametrizani2`
# --------------------------------------------------------------------------


def test_module_entry_point_runs():
    """A checkout that was never `pip install`-ed still has an entry point."""
    out = subprocess.run(
        [sys.executable, "-m", "parametrizani2", "info"],
        cwd=REPO, capture_output=True, text=True, timeout=300,
    )
    assert out.returncode == 0, out.stderr
    assert "chemistry stages" in out.stdout


# --------------------------------------------------------------------------
# where a CLI spelling and a module spelling disagree
# --------------------------------------------------------------------------


def test_mm_mode_spelling_is_translated():
    """The CLI says `relax`; `MMSettings` says `relaxed`."""
    from parametrizani2.mm import _CLI_MM_MODES

    args = cli.build_parser().parse_args(
        ["fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3"]
    )
    assert args.mm_mode in _CLI_MM_MODES
    assert _CLI_MM_MODES[args.mm_mode] == "relaxed"
    # and every CLI choice is covered, so a new one cannot slip through
    choices = {
        a.choices for a in cli.build_parser()._subparsers._group_actions[0]
        .choices["fit"]._actions if a.dest == "mm_mode"
    }
    assert set(next(iter(choices))) <= set(_CLI_MM_MODES)


def test_zero_scope_exact_is_refused_not_approximated():
    """`--zero-scope exact` has no implementation; it must not be silently mapped."""
    from parametrizani2.mm import MMConfigurationError, make_mm_engine

    with pytest.raises(MMConfigurationError, match="zero_scope"):
        make_mm_engine(prmtop=BUTANE_PRMTOP, dihedrals=[(0, 1, 2, 3)],
                       zero_scope="exact")


def test_position_constraints_is_refused_with_an_explanation():
    """The flag is documented as an MM-side knob that mm.py does not have."""
    from parametrizani2.mm import MMConfigurationError, make_mm_engine

    with pytest.raises(MMConfigurationError, match="position_constraints"):
        make_mm_engine(prmtop=BUTANE_PRMTOP, dihedrals=[(0, 1, 2, 3)],
                       position_constraints=True)


def test_mm_engine_without_a_prmtop_says_so():
    from parametrizani2.mm import MMConfigurationError, make_mm_engine

    with pytest.raises(MMConfigurationError, match="prmtop"):
        make_mm_engine(dihedrals=[(0, 1, 2, 3)])


# --------------------------------------------------------------------------
# the shared reference optimizer: one model and one memo per worker
# --------------------------------------------------------------------------


def test_shared_reference_optimizer_is_shared_and_keyed():
    """The conformer selector and the reference engine must get one object.

    Without this the winning start's constrained optimization is run twice and
    a point costs `n_starts + 1` reference optimizations instead of
    `n_starts`.  No model is loaded here: the optimizer builds its calculator
    lazily.
    """
    pytest.importorskip("rdkit")
    from parametrizani2.conformers import MoleculeContext
    from parametrizani2.reference import shared_reference_optimizer

    ctx = MoleculeContext.from_smiles("CCCC", [(0, 1, 2, 3)], ["C-C-C-C"])
    a = shared_reference_optimizer(ctx, instances=(), n_starts=4)
    b = shared_reference_optimizer(ctx, instances=(), n_starts=4)
    assert a is b
    # the memo must be big enough that the winner is not recomputed
    assert a.settings.cache_size >= 2 * 4
    # a different configuration is a different object
    c = shared_reference_optimizer(ctx, instances=(), n_starts=4, fmax=0.05)
    assert c is not a


def test_context_from_prep_refuses_without_bond_orders():
    """A tleap PDB is not accepted, and the error says what to pass instead."""
    pytest.importorskip("rdkit")
    from parametrizani2.conformers import context_from_prep

    class _Prep:
        structure_file = "/nonexistent/thing.pdb"
        source = "/nonexistent/thing.pdb"

    with pytest.raises(ValueError, match="bond orders"):
        context_from_prep(_Prep(), dihedrals=[(0, 1, 2, 3)])


def test_context_from_prep_needs_the_torsions():
    pytest.importorskip("rdkit")
    from parametrizani2.conformers import context_from_prep

    with pytest.raises(ValueError, match="specs|dihedrals"):
        context_from_prep(None)
