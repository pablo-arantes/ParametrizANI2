"""``--ridge`` and ``--no-ridge-auto`` (audit H-8, owner decision).

Both flags only set existing :class:`~parametrizani2.types.FitSettings`
fields. The rule tying them together: an explicit ``--ridge LAMBDA`` is a
fixed penalty and therefore implies ``ridge_auto=False``.

The first test is the important one: with neither flag the resolved
settings are the dataclass defaults exactly, so adding the flags changed
nothing for anyone who does not use them.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2 import cli  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

BASE = {
    "fit": ["fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3"],
    "refit": ["refit", "--ground-truth", "butanol"],
    "plot": ["plot", "--ground-truth", "butanol"],
}


def _settings(argv):
    return cli._fit_settings(cli.build_parser().parse_args(argv))


def _has_butanol() -> bool:
    try:
        cli._ensure_benchmarks_importable()
        from benchmarks.ground_truth.loader import available

        return "butanol" in available()
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.parametrize("command", sorted(BASE))
def test_without_the_flags_the_settings_are_the_defaults_exactly(command):
    fs = _settings(BASE[command])
    assert asdict(fs) == asdict(FitSettings())
    # and the two fields the flags touch, literally
    assert fs.ridge == 0.0
    assert fs.ridge_auto is True
    # byte for byte in the form settings.json records them
    assert json.dumps(cli._jsonable(asdict(fs)), sort_keys=True) == json.dumps(
        cli._jsonable(asdict(FitSettings())), sort_keys=True)


@pytest.mark.parametrize("command", sorted(BASE))
def test_no_ridge_auto_turns_the_escalation_off_and_leaves_ridge_at_zero(command):
    fs = _settings(BASE[command] + ["--no-ridge-auto"])
    assert fs.ridge_auto is False
    assert fs.ridge == 0.0
    # nothing else moved
    rest = {k: v for k, v in asdict(fs).items() if k != "ridge_auto"}
    want = {k: v for k, v in asdict(FitSettings()).items() if k != "ridge_auto"}
    assert rest == want


@pytest.mark.parametrize("extra", [["--ridge", "1e-4"],
                                   ["--ridge", "1e-4", "--no-ridge-auto"],
                                   ["--no-ridge-auto", "--ridge", "0.0001"]])
def test_an_explicit_ridge_is_fixed_and_implies_no_auto(extra):
    fs = _settings(BASE["fit"] + extra)
    assert fs.ridge == pytest.approx(1e-4)
    assert fs.ridge_auto is False


def test_ridge_zero_is_plain_least_squares():
    fs = _settings(BASE["fit"] + ["--ridge", "0"])
    assert fs.ridge == 0.0 and fs.ridge_auto is False


@pytest.mark.parametrize("bad", ["-1e-4", "nan", "inf", "abc"])
def test_a_negative_or_non_finite_ridge_is_refused(bad, capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(BASE["fit"] + ["--ridge", bad])


def test_dry_run_records_what_was_used(tmp_path):
    out = tmp_path / "run"
    assert cli.main(BASE["fit"] + ["--ridge", "1e-3", "--out", str(out),
                                   "--dry-run", "--log-level", "ERROR"]) == 0
    payload = json.loads((out / "settings.json").read_text())
    assert payload["fit_settings"]["ridge"] == pytest.approx(1e-3)
    assert payload["fit_settings"]["ridge_auto"] is False
    assert payload["flags"]["ridge"] == pytest.approx(1e-3)


def test_the_cli_hint_is_added_to_the_python_only_advice():
    text = "ridge=0.0001 was selected automatically ... Set ridge_auto=False to disable"
    hinted = cli._cli_message(text)
    assert hinted.startswith(text)
    assert "--no-ridge-auto" in hinted and "--ridge LAMBDA" in hinted
    # idempotent, and other messages are untouched
    assert cli._cli_message(hinted) == hinted
    assert cli._cli_message("ill-conditioned design matrix") == \
        "ill-conditioned design matrix"


@pytest.mark.skipif(not _has_butanol(), reason="butanol grid not on disk")
def test_the_flags_change_the_fit_they_claim_to(tmp_path, capsys):
    """Default selects a penalty on butanol; the two flags override it."""
    def run(tag, *extra):
        out = tmp_path / tag
        assert cli.main(["refit", "--ground-truth", "butanol", "--out",
                         str(out), "--no-plots", "--log-level", "ERROR",
                         *extra]) == 0
        return json.loads((out / "run.json").read_text())["fit"]

    default = run("default")
    assert default["ridge_auto"] is True
    assert default["ridge_used"] > 0.0          # 1e-4 on this grid today
    printed = capsys.readouterr().out
    assert "--no-ridge-auto" in printed         # the CLI spelling is printed

    off = run("off", "--no-ridge-auto")
    assert off["ridge_auto"] is False
    assert off["ridge_used"] == 0.0
    # no penalty means a lower training residual, and a worse ratio
    assert off["rmse_train_kcal_relative"] <= default["rmse_train_kcal_relative"]
    assert off["cancellation_ratio"] > default["cancellation_ratio"]

    fixed = run("fixed", "--ridge", "1e-3")
    assert fixed["ridge_auto"] is False
    assert fixed["ridge_used"] == pytest.approx(1e-3)
