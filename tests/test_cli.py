"""The command line interface: help, parsing, defaults and dry-run paths.

No test here runs chemistry.  The expensive stages (``conformers``,
``reference``, ``mm``) are not importable yet by design, and the tests that
touch a real fit do it on an already-computed benchmark grid, which is pure
linear algebra.  Tests that need the repository's ``benchmarks/`` tree skip
cleanly when it is not importable (an installed wheel does not ship it).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pytest

from parametrizani2 import cli
from parametrizani2.types import DihedralSpec

SUBCOMMANDS = ("fit", "refit", "ground-truth", "plot", "info")


def _has_benchmarks() -> bool:
    try:
        import benchmarks.ground_truth.loader  # noqa: F401
    except Exception:
        return False
    return True


def _has_grid(name: str) -> bool:
    if not _has_benchmarks():
        return False
    from benchmarks.ground_truth.loader import available

    return name in available()


needs_benchmarks = pytest.mark.skipif(
    not _has_benchmarks(),
    reason="benchmarks/ground_truth is not importable (not shipped in a wheel)",
)
needs_butanol = pytest.mark.skipif(
    not _has_grid("butanol"),
    reason="the butanol ground-truth grid is not on disk",
)


# --------------------------------------------------------------------------
# --help for everything
# --------------------------------------------------------------------------


def test_top_level_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in SUBCOMMANDS:
        assert name in out
    assert "RELATIVE" in out, "the energy convention belongs in the help"
    assert "Hopkins" in out, "the sampling idea must be credited"
    assert "10.1021/acs.jcim.5c01957" in out, "v1 must be cited"


@pytest.mark.parametrize("name", SUBCOMMANDS)
def test_subcommand_help(capsys, name):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args([name, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert out.strip(), f"{name} --help printed nothing"
    assert f"usage: parametrizani2 {name}" in out


def test_fit_help_documents_every_scientific_knob(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["fit", "--help"])
    out = capsys.readouterr().out
    for flag in (
        "--dihedrals", "--basis", "--periodicities", "--phase-mode",
        "--design-mode", "--angle-source", "--weight-mode", "--energy-cap",
        "--term-search", "--cv-tol", "--mode", "--grid-step", "--seed",
        "--n-min", "--max-points", "--conv-tol", "--conv-window",
        "--conv-grid-step", "--n-starts", "--reference", "--fmax",
        "--mm-force-constant", "--zero-scope", "--formats", "--dry-run",
        "--resume", "--on-alias", "--rcond", "--idivf",
    ):
        assert flag in out, f"{flag} is not in `fit --help`"


def test_fit_help_states_the_defaults_and_their_reasons(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["fit", "--help"])
    out = capsys.readouterr().out
    # the numbers DESIGN.md fixes, visible where the user looks for them
    assert "15 deg is alias-free" in out
    assert "24 deg" in out          # the identifiability floor
    assert "2*d*nmax" in out or "30*d*nmax" in out
    assert "0.05" in out            # the cv_tol finding of DESIGN 5.1
    assert "1.33" in out or "1 kcal/mol" in out   # the nominal-mode hazard


def test_fit_help_shows_the_headline_example(capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["fit", "--help"])
    out = capsys.readouterr().out
    assert '--smiles "CCCCO"' in out
    assert '--dihedrals "0,1,2,3;1,2,3,4"' in out


def test_no_command_prints_help_and_fails(capsys):
    assert cli.main([]) == 2
    assert "usage" in capsys.readouterr().out


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["--version"])
    assert exc.value.code == 0
    assert "parametrizani2" in capsys.readouterr().out


# --------------------------------------------------------------------------
# --dihedrals parsing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("0,1,2,3", [(0, 1, 2, 3)]),
        ("0,1,2,3;1,2,3,4", [(0, 1, 2, 3), (1, 2, 3, 4)]),
        ("8-9-10-15", [(8, 9, 10, 15)]),
        ("8-9-10-15 9-10-15-16", [(8, 9, 10, 15), (9, 10, 15, 16)]),
        ("0 1 2 3", [(0, 1, 2, 3)]),
        ("0,1,2,3;1,2,3,4;2,3,4,5", [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]),
        (" 0, 1 , 2,3 ", [(0, 1, 2, 3)]),
    ],
)
def test_parse_dihedrals_accepts(text, expected):
    assert cli.parse_dihedrals(text) == expected


@pytest.mark.parametrize(
    "text,message",
    [
        ("0,1,2", "needs 4"),
        ("0,1,2,3,4", "needs 4"),
        ("0,1,2,a", "must be integers"),
        ("0,1,2,-3", "0-based"),
        ("0,1,1,2", "distinct"),
        ("", "no dihedrals"),
        (";", "no dihedrals"),
    ],
)
def test_parse_dihedrals_rejects(text, message):
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        cli.parse_dihedrals(text)


def test_dihedrals_is_required_for_fit():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["fit", "--smiles", "CCCCO"])


def test_exactly_one_molecule_input():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["fit", "--dihedrals", "0,1,2,3"])
    with pytest.raises(SystemExit):
        parser.parse_args(["fit", "--smiles", "CC", "--pdb", "x.pdb",
                           "--dihedrals", "0,1,2,3"])


# --------------------------------------------------------------------------
# the defaults must come from the dataclasses, not be retyped
# --------------------------------------------------------------------------


def test_fit_defaults_match_the_owning_dataclasses():
    from parametrizani2.driver import ActiveLoopSettings, ConvergenceSettings
    from parametrizani2.sampling import SamplingSettings
    from parametrizani2.types import FitSettings

    args = cli.build_parser().parse_args(
        ["fit", "--smiles", "CCCCO", "--dihedrals", "0,1,2,3;1,2,3,4"])
    fs, ss, ls, cs = FitSettings(), SamplingSettings(), \
        ActiveLoopSettings(), ConvergenceSettings()
    assert args.basis == fs.basis
    assert args.phase_mode == fs.phase_mode
    assert args.design_mode == fs.design_mode == "shared"
    assert args.angle_source == fs.angle_source == "mm"
    assert args.term_search == fs.term_search == "greedy"
    assert args.cv_tol == fs.cv_tol
    assert args.n_folds == fs.n_folds
    assert args.rcond == fs.rcond
    assert args.idivf == fs.idivf
    # pre-audit item 8 changed this default from "grid-random" to "sobol";
    # the literal is updated with the decision, the equality to ss.mode -- the
    # point of the test -- is untouched.
    assert args.mode == ss.mode == "sobol"
    assert args.grid_step == ss.grid_step_deg == 15.0
    assert args.batch_size == ss.batch_size == 4
    assert args.on_alias == ss.on_alias == "warn"
    assert args.n_min_factor == ls.n_min_factor
    assert args.nmax == ls.nmax == 5
    assert args.workers == ls.n_workers
    assert args.use_warm_start_hint is ls.use_warm_start_hint is False
    assert args.conv_tol == cs.tol_kcal == 0.05
    assert args.conv_window == cs.window == 5
    assert args.conv_grid_step == cs.grid_step_deg == 5.0
    assert args.reset_window_on_term_switch is cs.reset_window_on_term_switch


def test_fit_settings_are_built_from_the_flags():
    args = cli.build_parser().parse_args([
        "fit", "--smiles", "CCCCO", "--dihedrals", "0,1,2,3;1,2,3,4",
        "--basis", "hopkins", "--phase-mode", "symmetric",
        "--design-mode", "nominal", "--angle-source", "ref",
        "--term-search", "none", "--cv-tol", "0.05", "--energy-cap", "25",
        "--idivf", "3",
    ])
    fs = cli._fit_settings(args)
    assert fs.basis == "hopkins"
    assert fs.periodicities == (1, 2, 3, 4, 5)
    assert fs.phase_mode == "symmetric"
    assert fs.design_mode == "nominal"
    assert fs.angle_source == "ref"
    assert fs.term_search == "none"
    assert fs.cv_tol == 0.05
    assert fs.energy_cap == 25.0
    assert fs.idivf == 3


def test_explicit_periodicities_override_the_basis():
    args = cli.build_parser().parse_args([
        "fit", "--smiles", "CC", "--dihedrals", "0,1,2,3",
        "--periodicities", "1,3",
    ])
    assert cli._fit_settings(args).periodicities == (1, 3)


def test_sampling_settings_carry_the_basis_periodicities():
    args = cli.build_parser().parse_args([
        "fit", "--smiles", "CC", "--dihedrals", "0,1,2,3",
        "--grid-step", "20", "--mode", "sobol", "--on-alias", "raise",
    ])
    fs = cli._fit_settings(args)
    ss = cli._sampling_settings(args, fs.periodicities)
    assert ss.grid_step_deg == 20.0
    assert ss.mode == "sobol"
    assert ss.on_alias == "raise"
    assert ss.basis_periodicities == fs.periodicities


def test_no_global_constant_flag():
    args = cli.build_parser().parse_args([
        "fit", "--smiles", "CC", "--dihedrals", "0,1,2,3",
        "--no-global-constant"])
    assert cli._fit_settings(args).global_constant is False


def test_loop_and_convergence_settings_from_flags():
    args = cli.build_parser().parse_args([
        "fit", "--smiles", "CC", "--dihedrals", "0,1,2,3",
        "--n-min", "42", "--max-points", "99", "--workers", "3",
        "--conv-tol", "0.1", "--no-require-cv", "--corr-statistic", "median",
        "--no-window-reset",
    ])
    ls = cli._loop_settings(args)
    cs = cli._convergence_settings(args, (1, 2, 3))
    assert (ls.n_min, ls.max_points, ls.n_workers) == (42, 99, 3)
    assert cs.tol_kcal == 0.1
    assert cs.require_cv is False
    assert cs.corr_statistic == "median"
    assert cs.reset_window_on_term_switch is False


@pytest.mark.parametrize("flag,value", [
    ("--basis", "nope"),
    ("--term-search", "nope"),
    ("--design-mode", "nope"),
    ("--mode", "nope"),
    ("--on-alias", "silent"),
])
def test_invalid_choices_are_rejected(flag, value):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([
            "fit", "--smiles", "CC", "--dihedrals", "0,1,2,3", flag, value])


def test_there_is_no_silent_alias_option(capsys):
    """DESIGN 3.9: a step that aliases the basis warns or raises, never hides."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["fit", "--help"])
    out = capsys.readouterr().out
    assert "no silent option" in out


# --------------------------------------------------------------------------
# degrading when the chemistry stages are absent
# --------------------------------------------------------------------------


def test_stage_table_lists_what_each_module_is_for():
    for name, info in cli.STAGE_MODULES.items():
        assert info["what"], name
        assert info["factories"], name


def test_missing_stage_message_names_what_it_looked_for():
    status = {
        name: {"importable": False, "reason": "ModuleNotFoundError"}
        for name in cli.STAGE_MODULES
    }
    text = cli._missing_stage_message(status)
    for name, info in cli.STAGE_MODULES.items():
        assert f"parametrizani2.{name}" in text
        assert info["factories"][0] in text
    # and it must say what still works
    assert "--dry-run" in text
    assert "refit" in text and "plot" in text


def test_build_computer_factory_refuses_without_the_stages():
    args = cli.build_parser().parse_args(
        ["fit", "--smiles", "CCCCO", "--dihedrals", "0,1,2,3;1,2,3,4"])
    missing = [n for n, i in cli._stage_status().items() if not i.get("factory")]
    if not missing:
        pytest.skip("the chemistry stages are available in this checkout")
    with pytest.raises(SystemExit) as exc:
        cli._build_computer_factory(args, {})
    assert "chemistry stages" in str(exc.value)


def test_load_optional_reports_the_reason():
    module, reason = cli._load_optional("definitely_not_a_module")
    assert module is None
    assert "Error" in reason or "No module" in reason


def test_resolve_factory_picks_the_first_callable():
    class Fake:
        pass

    fake = Fake()
    fake.second = lambda: 1
    found, name = cli._resolve_factory(fake, ("first", "second", "third"))
    assert name == "second" and found is fake.second
    assert cli._resolve_factory(fake, ("nope",)) == (None, "")


def test_call_with_supported_filters_unknown_kwargs():
    def factory(prep, device="cpu"):
        return (prep, device)

    assert cli._call_with_supported(
        factory, prep="P", device="cuda", nonsense=1) == ("P", "cuda")


def test_call_with_supported_passes_everything_to_var_keyword():
    def factory(**kwargs):
        return sorted(kwargs)

    assert cli._call_with_supported(factory, a=1, b=2) == ["a", "b"]


def test_call_with_supported_fails_loudly_on_a_required_argument():
    def factory(something_unexpected):
        return something_unexpected

    with pytest.raises(SystemExit) as exc:
        cli._call_with_supported(factory, prep="P")
    assert "something_unexpected" in str(exc.value)


# --------------------------------------------------------------------------
# fit --dry-run: resolves everything, computes nothing
# --------------------------------------------------------------------------


def test_dry_run_computes_no_chemistry(tmp_path, monkeypatch, capsys):
    from parametrizani2 import topology

    def boom(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("--dry-run called prepare_molecule")

    monkeypatch.setattr(topology, "prepare_molecule", boom)
    code = cli.main([
        "fit", "--smiles", "CCCCO", "--dihedrals", "0,1,2,3;1,2,3,4",
        "--out", str(tmp_path / "run"), "--dry-run", "--log-level", "ERROR",
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "dry run: nothing was computed" in out
    assert "576 full-grid nodes" in out
    assert "alias-free" in out
    assert "2*d*nmax = 20" in out and "6*d*nmax = 60" in out


def test_dry_run_writes_the_resolved_settings(tmp_path):
    out = tmp_path / "run"
    cli.main(["fit", "--smiles", "CCCCO", "--dihedrals", "0,1,2,3;1,2,3,4",
              "--out", str(out), "--dry-run", "--log-level", "ERROR"])
    payload = json.loads((out / "settings.json").read_text())
    assert payload["command"] == "fit"
    assert payload["d"] == 2
    assert payload["dihedrals"] == [[0, 1, 2, 3], [1, 2, 3, 4]]
    # every scientific group is recorded, not just the command line
    for key in ("fit_settings", "sampling_settings", "loop_settings",
                "convergence_settings", "guidelines", "alias_report",
                "environment", "flags"):
        assert key in payload, key
    assert payload["fit_settings"]["design_mode"] == "shared"
    assert payload["sampling_settings"]["grid_step_deg"] == 15.0
    assert payload["guidelines"]["4*d*nmax"] == 40
    assert payload["alias_report"]["clean"] is True
    assert payload["argv"], "the exact command line must be recorded"


def test_dry_run_reports_an_aliased_grid(tmp_path, capsys):
    cli.main(["fit", "--smiles", "CCCCO", "--dihedrals", "0,1,2,3;1,2,3,4",
              "--grid-step", "30", "--out", str(tmp_path / "r"), "--dry-run",
              "--log-level", "ERROR"])
    out = capsys.readouterr().out
    assert "ALIASED" in out
    assert "n=6" in out or "sin(6*phi)" in out
    payload = json.loads((tmp_path / "r" / "settings.json").read_text())
    assert payload["alias_report"]["clean"] is False


def test_dry_run_at_d3_scales_the_guidelines(tmp_path, capsys):
    cli.main(["fit", "--smiles", "CCSSCO",
              "--dihedrals", "0,1,2,3;1,2,3,4;2,3,4,5",
              "--out", str(tmp_path / "r"), "--dry-run", "--log-level", "ERROR"])
    out = capsys.readouterr().out
    assert "fit, d = 3" in out
    assert "2*d*nmax = 30" in out and "6*d*nmax = 90" in out
    assert "13824 full-grid nodes" in out


# --------------------------------------------------------------------------
# the ring refusal
# --------------------------------------------------------------------------


def test_ring_refusal_for_two_ring_torsions():
    specs = [
        DihedralSpec(indices=(0, 1, 2, 3), in_ring=True),
        DihedralSpec(indices=(1, 2, 3, 4), in_ring=True),
    ]
    with pytest.raises(SystemExit) as exc:
        cli._check_ring_refusal(specs)
    text = str(exc.value)
    assert "refusing" in text
    assert "ONE endocyclic torsion" in text
    assert "energy-cap" in text


def test_one_ring_torsion_is_allowed():
    cli._check_ring_refusal([
        DihedralSpec(indices=(0, 1, 2, 3), in_ring=True),
        DihedralSpec(indices=(4, 5, 6, 7), in_ring=False),
    ])


# --------------------------------------------------------------------------
# metadata round-trip used by refit
# --------------------------------------------------------------------------


def test_specs_from_per_atom_atom_types():
    meta = {
        "atom_types": ["c3", "c3", "c3", "c3", "oh"],
        "quartet_keys": ["c3-c3-c3-c3", "c3-c3-c3-oh"],
        "instances": [[0, 1, 2, 3], [1, 2, 3, 4]],
    }
    specs, instances = cli._specs_and_instances_from_meta(
        meta, [(0, 1, 2, 3), (1, 2, 3, 4)], ["a", "b"], 1)
    assert [s.atom_types for s in specs] == [
        ("c3", "c3", "c3", "c3"), ("c3", "c3", "c3", "oh")]
    assert [i.quartet_key for i in instances] == [
        "c3-c3-c3-c3", "c3-c3-c3-oh"]
    assert all(i.is_driven for i in instances)


def test_specs_from_quartet_keyed_atom_types():
    meta = {
        "atom_types": {"c3-c3-c3-oh": ["c3", "c3", "c3", "oh"]},
        "quartet_keys": ["c3-c3-c3-oh"],
        "instances": [[1, 2, 3, 4], [5, 2, 3, 4]],
        "instance_quartets": ["c3-c3-c3-oh", "c3-c3-c3-oh"],
    }
    specs, instances = cli._specs_and_instances_from_meta(
        meta, [(1, 2, 3, 4)], [], 1)
    assert specs[0].atom_types == ("c3", "c3", "c3", "oh")
    assert len(instances) == 2
    assert [i.is_driven for i in instances] == [True, False]


def test_specs_without_types_still_parse():
    specs, instances = cli._specs_and_instances_from_meta(
        {}, [(0, 1, 2, 3)], [], 1)
    assert specs[0].atom_types is None
    assert instances == []


def test_inventory_view_exposes_what_the_fit_needs():
    from parametrizani2.types import TorsionInstance

    inst = [TorsionInstance(indices=(0, 1, 2, 3), quartet_key="a"),
            TorsionInstance(indices=(1, 2, 3, 4), quartet_key="b")]
    view = cli._InventoryView(inst)
    assert view.n_instances == 2
    assert view.instances_for("a") == [inst[0]]


# --------------------------------------------------------------------------
# info
# --------------------------------------------------------------------------


def test_info_runs(capsys):
    assert cli.main(["info"]) == 0
    out = capsys.readouterr().out
    assert "parametrizani2" in out
    assert "chemistry stages" in out
    assert "numpy" in out


def test_info_json_is_valid(capsys):
    assert cli.main(["info", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "environment" in payload
    assert set(payload["environment"]["stages"]) == set(cli.STAGE_MODULES)


def test_info_defaults_dump(capsys):
    assert cli.main(["info", "--json", "--defaults"]) == 0
    payload = json.loads(capsys.readouterr().out)
    groups = payload["defaults"]
    assert any("FitSettings" in g for g in groups)
    assert any("conformers" in g for g in groups)
    fit = next(v for k, v in groups.items() if "FitSettings" in k)
    assert fit["design_mode"] == "shared"
    conf = next(v for k, v in groups.items() if "conformers" in k)
    assert conf["n_starts"] == 4


# --------------------------------------------------------------------------
# ground-truth
# --------------------------------------------------------------------------


@needs_benchmarks
def test_ground_truth_list(capsys):
    assert cli.main(["ground-truth", "--list"]) == 0
    out = capsys.readouterr().out
    assert "ground-truth grids" in out or "no ground-truth grids" in out


@needs_butanol
def test_ground_truth_info(capsys):
    assert cli.main(["ground-truth", "--info", "butanol"]) == 0
    out = capsys.readouterr().out
    assert "butanol" in out
    assert "GAFF2 baseline RMSE" in out
    assert "RELATIVE" in out, "the energy convention must be stated"


@needs_benchmarks
def test_ground_truth_info_unknown_grid():
    with pytest.raises(SystemExit) as exc:
        cli.main(["ground-truth", "--info", "not_a_molecule"])
    assert "not_a_molecule" in str(exc.value)


def test_ground_truth_requires_an_action():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["ground-truth"])


def test_ground_truth_actions_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["ground-truth", "--list", "--info", "butanol"])


# --------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------


def test_plot_needs_an_input():
    with pytest.raises(SystemExit) as exc:
        cli.main(["plot", "--out", "unused"])
    assert "--store" in str(exc.value)


def test_plot_from_a_convergence_json(tmp_path, capsys):
    pytest.importorskip("matplotlib")
    study = {
        "molecule": "butanol", "d": 2, "nmax": 5, "runs": 5,
        "n_grid_nodes": 576,
        "rmse_full_grid_fit": 0.3951, "rmse_gaff2_baseline": 0.7538,
        "guidelines": {"2*d*nmax": 20, "4*d*nmax": 40, "6*d*nmax": 60},
        "modes": {
            "grid-random": {"n": [20, 30, 40],
                            "rmse_mean": [0.70, 0.55, 0.48],
                            "rmse_sd": [0.08, 0.05, 0.03]},
            "sobol": {"n": [20, 30, 40],
                      "rmse_mean": [0.66, 0.52, 0.47],
                      "rmse_sd": [0.07, 0.04, 0.03]},
        },
    }
    path = tmp_path / "study.json"
    path.write_text(json.dumps(study))
    out = tmp_path / "figs"
    assert cli.main(["plot", "--convergence", str(path), "--which",
                     "convergence", "--out", str(out), "--dpi", "70"]) == 0
    assert (out / "convergence.png").stat().st_size > 1000
    assert "convergence" in capsys.readouterr().out
    assert json.loads((out / "settings.json").read_text())["figures"]


@needs_butanol
@pytest.mark.slow
def test_plot_from_a_ground_truth_grid(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "figs"
    assert cli.main(["plot", "--ground-truth", "butanol", "--out", str(out),
                     "--term-search", "none", "--dpi", "70",
                     "--log-level", "ERROR"]) == 0
    for name in ("surfaces.png", "sampled.png", "parameters.png",
                 "surface3d.png"):
        assert (out / name).stat().st_size > 1000
    assert not (out / "slices.png").exists(), "d=2 has no slices figure"


@needs_butanol
def test_plot_rejects_an_impossible_selection(tmp_path):
    with pytest.raises(SystemExit) as exc:
        cli.main(["plot", "--ground-truth", "butanol", "--which", "slices",
                  "--out", str(tmp_path / "f"), "--term-search", "none",
                  "--log-level", "ERROR"])
    assert "nothing to plot" in str(exc.value)


# --------------------------------------------------------------------------
# refit: a real fit, but no chemistry
# --------------------------------------------------------------------------


def test_refit_needs_a_source():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["refit"])


def test_refit_sources_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(
            ["refit", "--store", "a", "--ground-truth", "butanol"])


@needs_butanol
@pytest.mark.slow
def test_refit_from_a_ground_truth_grid(tmp_path, capsys):
    out = tmp_path / "refit"
    code = cli.main([
        "refit", "--ground-truth", "butanol", "--out", str(out),
        "--term-search", "none", "--no-plots", "--no-export",
        "--log-level", "ERROR",
    ])
    assert code == 0
    text = capsys.readouterr().out
    assert "no chemistry is repeated" in text
    assert "shared design mode" in text, \
        "the stored instance list should make shared mode possible"
    assert "NOT exportable" in text, "DESIGN 3.3 must be stated"

    report = json.loads((out / "run.json").read_text())
    assert report["fit"]["design_mode"] == "shared"
    assert report["fit"]["n_points"] == 576
    assert report["fit"]["rmse_train_kcal_relative"] < 1.0
    assert "RELATIVE" in report["energy_convention"]
    assert report["fit"]["parameters"], "no parameters were exported"
    for params in report["fit"]["parameters"].values():
        assert "sum_pk_over_idivf_not_exportable" in params
        for term in params["terms"]:
            assert term["pk"] >= 0.0, "PK must be positive by construction"
    assert (out / "fitted.frcmod").stat().st_size > 0
    assert "DIHE" in (out / "fitted.frcmod").read_text()
    assert (out / "settings.json").exists()


@needs_butanol
@pytest.mark.slow
def test_refit_nominal_mode_is_available_and_differs(tmp_path):
    out = tmp_path / "refit_nominal"
    assert cli.main([
        "refit", "--ground-truth", "butanol", "--out", str(out),
        "--design-mode", "nominal", "--term-search", "none",
        "--no-plots", "--no-export", "--log-level", "ERROR",
    ]) == 0
    report = json.loads((out / "run.json").read_text())
    assert report["fit"]["design_mode"] == "nominal"
    # nominal only sees the two driven quartets; shared sees every instance
    assert len(report["fit"]["parameters"]) == 2


# --------------------------------------------------------------------------
# small utilities
# --------------------------------------------------------------------------


def test_jsonable_handles_numpy_and_nesting():
    np = pytest.importorskip("numpy")
    payload = cli._jsonable({
        "i": np.int64(3), "f": np.float64(1.5), "a": np.arange(3),
        "t": (1, 2), "s": {"x"}, "o": object(),
    })
    json.dumps(payload)
    assert payload["i"] == 3 and payload["f"] == 1.5
    assert payload["a"] == [0, 1, 2] and payload["t"] == [1, 2]


def test_write_json_creates_directories(tmp_path):
    path = tmp_path / "a" / "b" / "c.json"
    cli._write_json(str(path), {"x": 1})
    assert json.loads(path.read_text()) == {"x": 1}


def test_env_report_shape():
    env = cli._env_report()
    assert set(env) >= {"parametrizani2", "python", "packages", "stages",
                        "ambertools"}
    assert set(env["stages"]) == set(cli.STAGE_MODULES)


def test_str_list_and_int_tuple():
    assert cli._str_list("amber, gromacs openmm") == \
        ("amber", "gromacs", "openmm")
    assert cli._int_tuple("1, 2 3") == (1, 2, 3)
    with pytest.raises(argparse.ArgumentTypeError):
        cli._int_tuple("1,x")


def test_unhandled_errors_become_exit_code_1(monkeypatch, capsys):
    def boom(args):
        raise RuntimeError("kaboom")

    parser = cli.build_parser()

    def fake_parser():
        p = parser
        for action in p._subparsers._group_actions:
            action.choices["info"].set_defaults(func=boom)
        return p

    monkeypatch.setattr(cli, "build_parser", fake_parser)
    assert cli.main(["info"]) == 1
    err = capsys.readouterr().err
    assert "RuntimeError: kaboom" in err
    assert "--log-level DEBUG" in err


def test_console_script_entry_point_is_wired():
    """pyproject declares parametrizani2 = parametrizani2.cli:main."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))
    text = open(os.path.join(root, "pyproject.toml")).read()
    assert 'parametrizani2 = "parametrizani2.cli:main"' in text
    assert callable(cli.main)


def test_main_is_importable_as_a_module():
    assert sys.modules["parametrizani2.cli"].main is cli.main
