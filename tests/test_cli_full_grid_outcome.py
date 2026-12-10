"""A default ``d = 1`` run says "full grid computed", not just "not converged".

At ``d = 1`` the CLI defaults are a 15 deg grid (24 nodes) and ``n_min = 22``
(``n_min_factor`` 2 x 11 free parameters), so a default ``fit`` computes the
whole grid with a single fit at the end: the convergence rule, which needs a
window of refits, is never tested, and the run used to end with
``converged: False`` and "sampler exhausted" -- which a user reads as a
failure.  **No default changes** (asserted below); the CLI now says what
happened, in the printed report and in ``run.json``.

Runs on the analytic surface of ``driver.SyntheticSurface``: no chemistry.
Everything is written under ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2 import cli  # noqa: E402


def _default_loop(d: int, **over):
    from dataclasses import replace

    from parametrizani2.driver import (ActiveLoop, make_fitter,
                                       synthetic_computer_factory)
    from parametrizani2.sampling import Sampler

    fs, ss, ls, cs = cli._defaults()
    ss = replace(ss, **{k: v for k, v in over.items() if hasattr(ss, k)})
    ls = replace(ls, **{k: v for k, v in over.items() if hasattr(ls, k)})
    keys = [f"q{i}" for i in range(d)]
    fac = synthetic_computer_factory(d=d)
    loop = ActiveLoop(d, fitter=make_fitter(d, quartet_keys=keys, settings=fs,
                                            prefer="production"),
                      computer_factory=fac, computer=fac(),
                      sampler=Sampler(d, ss), store=None, settings=ls,
                      convergence=cs)
    return loop, loop.run()


def test_the_defaults_are_unchanged_and_exhaust_the_d1_grid():
    """The premise, pinned: nothing about the defaults moved."""
    loop, result = _default_loop(1)
    assert loop.n_min == 22
    assert result.sampler_state["n_nodes"] == 24
    assert result.sampler_state["remaining"] == 0
    assert result.converged is False
    assert result.stop_reason.startswith("sampler exhausted")


def test_the_outcome_says_full_grid_computed_and_convergence_not_tested():
    _loop, result = _default_loop(1)
    out = cli._loop_outcome(result)
    assert out["full_grid_computed"] is True
    assert out["convergence_tested"] is False
    assert out["outcome"].startswith("full grid computed")
    assert "convergence not tested" in out["outcome"]
    assert "all 24 nodes of the 15 deg grid" in out["outcome"]
    assert "Not a failure" in out["outcome"]


def test_tested_means_the_window_was_full_not_merely_started():
    """10 deg: four refits, three changes of a five-change window -- untested.

    7.5 deg leaves room for the window, and on this surface the rule fires.
    """
    _loop, ten = _default_loop(1, grid_step_deg=10.0)
    out = cli._loop_outcome(ten)
    assert ten.final_convergence.n_fits == 4
    assert out["full_grid_computed"] is True
    assert out["convergence_tested"] is False
    _loop, fine = _default_loop(1, grid_step_deg=7.5)
    out = cli._loop_outcome(fine)
    assert out["convergence_tested"] is True
    assert fine.converged is True and out["outcome"] == "converged"


def test_a_run_that_stops_short_of_the_grid_is_still_called_not_converged():
    """The new words are for the exhausted grid only, never a softer failure."""
    _loop, result = _default_loop(2, max_points=30)
    assert result.sampler_state["remaining"] > 0
    out = cli._loop_outcome(result)
    assert out["full_grid_computed"] is False
    if not result.converged:
        assert out["outcome"].startswith("not converged: ")
        assert result.stop_reason in out["outcome"]


def test_run_json_and_the_printed_report_carry_it(tmp_path, capsys):
    from parametrizani2.types import DihedralSpec

    _loop, result = _default_loop(1)
    out = tmp_path / "run"
    args = cli.build_parser().parse_args([
        "fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3", "--no-plots",
        "--no-export", "--out", str(out), "--log-level", "ERROR",
    ])
    os.makedirs(out, exist_ok=True)
    fs = cli._fit_settings(args)
    specs = [DihedralSpec(indices=(0, 1, 2, 3), atom_types=("q0",) * 4)]
    for p in result.points:
        p.angles_instances = None
    assert cli._finish(args, str(out), fs, specs, None, result.points,
                       loop_result=result, prep=None, labels=["phi"],
                       settings_payload={}) == 0
    printed = capsys.readouterr().out
    assert "full grid computed (all 24 nodes" in printed
    assert "convergence not tested" in printed
    loop = json.loads((out / "run.json").read_text())["loop"]
    assert loop["converged"] is False            # unchanged, and true
    assert loop["full_grid_computed"] is True
    assert loop["convergence_tested"] is False
    assert loop["outcome"].startswith("full grid computed")
