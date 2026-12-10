"""Audit H-5 to H-12: the CLI's own guidance was wrong in eight ways.

These were all "should fix" items about the command line and the pages that
describe it. Four needed code, four needed the docs, and the docs here are
the ones this branch owns (`docs/`, not `reports/`).

======  ==============================================================
H-5     the dry-run banner labelled thesis rules of thumb "hard
        minimum / beats GAFF / reliable" -- contradicted by the
        project's own measurements *and* by the `n_min` the same run
        prints two lines later
H-6a    `--reference bogus` passed `--dry-run` with "stage reference
        ok" and failed only after antechamber, parmchk2 and tleap
H-6b    `--dry-run` said nothing about a ring pair (closed earlier by
        `_early_ring_refusal`; see `tests/test_ring_refusal.py`)
H-7     `methods.md` claimed it "cannot drift from the code" and gave
        `cond_warn` as `1e8` against the real `1000.0`
H-8     `ridge_auto` changes the shipped parameters and appeared in no
        `docs/` page
H-9     quickstart's output tree promised GROMACS and OpenMM
        topologies the default `--formats` does not write
H-10    the `convergence` figure was unreachable: no documented
        command produces the study JSON it needs
H-11    the figure table said `parameters`; the token is `params`, and
        `--which` had no validation, so the wrong spelling exited 1
        with advice to add a flag that was already supplied
H-12    three places named reference backends and all three disagreed
======  ==============================================================

The H-12 fix is worth a word on method: rather than re-synchronising three
hand-written lists, `--help` is now **generated** from
`reference.SUPPORTED_BACKENDS`, which removes one source. `methods.md` is
still hand-written, so it is pinned against the same dict below -- a list
that cannot be checked is how these drifted apart in the first place.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

PY = sys.executable
DOCS = os.path.join(REPO, "docs")


def _doc(name: str) -> str:
    path = os.path.join(DOCS, name)
    if not os.path.exists(path):
        pytest.skip(f"docs/{name} not present")
    with open(path) as fh:
        return fh.read()


def _run(*argv, timeout=120):
    """Drive the real CLI, writing any output under a temp directory.

    `fit` defaults `--out` to `./pani2_fit`, so without an explicit `--out`
    these tests would leave a directory in the repo every time the suite
    ran.
    """
    with tempfile.TemporaryDirectory() as tmp:
        extra = () if "--help" in argv else ("--out", os.path.join(tmp, "o"))
        return subprocess.run(
            [PY, "-m", "parametrizani2.cli", *argv, *extra],
            cwd=REPO, capture_output=True, text=True, timeout=timeout,
        )


# --------------------------------------------------------------------------
# H-12 / H-6a -- the backend list, in one place
# --------------------------------------------------------------------------


def test_the_help_text_is_generated_from_the_supported_dict():
    from parametrizani2.cli import _supported_backends_text
    from parametrizani2.reference import SUPPORTED_BACKENDS

    text = _supported_backends_text()
    assert text == ", ".join(sorted(SUPPORTED_BACKENDS))
    # the three the old hand-written help omitted
    for name in ("gfn2xtb", "torchani", "ani_mbis"):
        assert name in text


def test_the_fallback_matches_the_supported_dict():
    """The fallback is only used if `reference` will not import.

    It is hand-written, so it is pinned; an unpinned fallback is how a list
    goes stale unnoticed.
    """
    from parametrizani2.cli import _BACKENDS_FALLBACK
    from parametrizani2.reference import SUPPORTED_BACKENDS

    assert _BACKENDS_FALLBACK == ", ".join(sorted(SUPPORTED_BACKENDS))


def test_methods_md_lists_every_supported_backend():
    """H-12: `methods.md` named four the help lacked and lacked three more."""
    from parametrizani2.reference import SUPPORTED_BACKENDS

    text = _doc("methods.md")
    # the table is in the reference-side section; look for each name as a
    # backticked value somewhere on the page
    missing = [n for n in sorted(SUPPORTED_BACKENDS) if f"`{n}`" not in text]
    assert not missing, f"methods.md does not name {missing}"


def test_an_unknown_backend_is_refused_before_any_chemistry():
    """H-6a: this used to exit 0 under --dry-run and cost a tleap run.

    The promise in quickstart and installation is that "a configuration
    error costs a second rather than an hour".
    """
    res = _run("fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3",
               "--reference", "totally_bogus_backend", "--dry-run")
    assert res.returncode == 1, res.stdout + res.stderr
    combined = res.stdout + res.stderr
    assert "unsupported reference backend" in combined
    assert "totally_bogus_backend" in combined
    # and it names what is supported, so the fix is actionable
    assert "ani2x" in combined
    # nothing was prepared: no antechamber, no tleap
    assert "antechamber" not in combined.lower()
    assert "tleap" not in combined.lower()


def test_a_good_backend_name_still_passes_the_dry_run():
    """The guard must not refuse the valid spellings, including aliases."""
    from parametrizani2.reference import normalize_backend

    assert normalize_backend("ANI-2x") == "ani2x"
    assert normalize_backend("ani2x") == "ani2x"
    res = _run("fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3",
               "--reference", "ANI-2x", "--dry-run")
    assert res.returncode == 0, res.stdout + res.stderr


# --------------------------------------------------------------------------
# H-11 -- --which validation and the token the docs printed
# --------------------------------------------------------------------------


def test_an_unknown_figure_name_says_so():
    from parametrizani2.cli import _validated_figure_names

    with pytest.raises(SystemExit) as exc:
        _validated_figure_names(["bogus_figure"])
    msg = str(exc.value)
    assert "unknown figure name" in msg
    assert "bogus_figure" in msg
    # and it lists the real tokens rather than leaving the user guessing
    for token in ("surfaces", "params", "convergence"):
        assert token in msg


def test_the_spelling_the_docs_printed_is_accepted_as_an_alias():
    """H-11: `--which parameters` exited 1 with irrelevant advice.

    The token is `params` but the *file* is `parameters.png`, which is how
    the doc went wrong; accepting both costs nothing and the doc is fixed
    too.
    """
    from parametrizani2.cli import _validated_figure_names

    assert _validated_figure_names(["parameters"]) == {"params"}
    assert _validated_figure_names(["params"]) == {"params"}
    assert _validated_figure_names(["all"]) == {"all"}
    assert _validated_figure_names(["surfaces", "params"]) == {
        "surfaces", "params"
    }


def test_the_figure_names_are_the_tokens_the_dispatch_tests():
    """A list that cannot be checked drifts; this is the check."""
    import re

    from parametrizani2.cli import FIGURE_NAMES

    with open(os.path.join(REPO, "parametrizani2", "cli.py")) as fh:
        src = fh.read()
    dispatched = set(re.findall(r'wanted\("([a-z0-9_]+)"\)', src))
    assert dispatched, "the dispatch no longer uses wanted(\"...\")"
    assert dispatched <= set(FIGURE_NAMES)
    # "all" is accepted but never dispatched on
    assert set(FIGURE_NAMES) - dispatched == {"all"}


def test_the_quickstart_figure_table_uses_the_real_token():
    text = _doc("quickstart.md")
    assert "| `params` |" in text
    assert "| `parameters` |" not in text


# --------------------------------------------------------------------------
# H-5 -- the banner
# --------------------------------------------------------------------------


def test_the_banner_no_longer_asserts_the_contradicted_guidance():
    res = _run("fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3",
               "--dry-run")
    assert res.returncode == 0, res.stdout + res.stderr
    out = res.stdout
    assert "guidelines" in out
    assert "hard minimum / beats GAFF / reliable" not in out
    assert "thesis rules of thumb, not measured here" in out
    # and it reports what this project actually measured, at this d, and
    # which cell and definition that is (re-pointed 2026-12-10: it printed
    # "a median of 12 points at d=1", the superseded nominal cell)
    assert "beat default GAFF2 at a median of 15 points at d=1" in out
    assert "shipped design, first passage" in out


def test_the_printed_medians_are_the_measured_ones():
    """The banner must not become a third, separate set of numbers.

    Re-pointed 2026-12-10 from the superseded ``linearity_*.json``
    (``gaff``/``nominal``/sobol, single-start grids) to the re-measurement
    on the current grids: the banner prints the shipped design's
    first-passage median, the ``consistent|shared|sobol`` cell of
    ``reports/data/remeasure_crossing_*.json``.  The expected values are
    read from those records, never from a copy of the constant, and every
    record must be present.
    """
    import json

    from parametrizani2.cli import MEASURED_CROSSING_MEDIAN

    expected = {}
    for name, d in (("butane", 1), ("butanol", 2), ("ccssco", 3)):
        path = os.path.join(
            REPO, "reports", "data", f"remeasure_crossing_{name}.json"
        )
        assert os.path.exists(path), f"missing record {path}"
        with open(path) as fh:
            blob = json.load(fh)
        cell = blob["cells"]["consistent|shared|sobol"]
        assert cell["design_mode"] == "shared"
        assert cell["sampling"] == "sobol"
        expected[d] = float(cell["first_passage"]["median"])
    assert MEASURED_CROSSING_MEDIAN == expected


# --------------------------------------------------------------------------
# H-7, H-8, H-9, H-10 -- the pages
# --------------------------------------------------------------------------


def test_methods_md_no_longer_claims_it_cannot_drift():
    """H-7: it did drift, by five orders of magnitude on `cond_warn`."""
    text = " ".join(_doc("methods.md").split())
    assert "cannot drift from the code" not in text
    assert "this page is hand-written Markdown and can drift" in text.replace(
        "**", ""
    )
    assert "info --defaults` reads the dataclasses at runtime" in text


def test_methods_md_gives_the_real_cond_warn():
    from parametrizani2.types import FitSettings

    text = _doc("methods.md")
    assert FitSettings().cond_warn == 1000.0
    assert "| `cond_warn` | `1000.0` |" in text
    assert "| `cond_warn` | `1e8` |" not in text


def test_the_ridge_knobs_are_documented_with_their_real_defaults():
    """H-8: "ridge" appeared nowhere in docs/, and it changes what ships."""
    from parametrizani2.types import FitSettings

    text = _doc("methods.md")
    fs = FitSettings()
    assert "## Regularisation and amplitude health" in text
    assert fs.ridge_auto is True
    for knob in ("ridge", "ridge_auto", "ridge_ladder", "cancellation_warn",
                 "cancellation_severe", "instance_keying_tol_deg",
                 "verify_instance_keying", "term_priority", "v1_max_terms"):
        assert f"`{knob}`" in text, knob
    assert "| `cancellation_warn` | `10.0` |" in text
    assert "| `cancellation_severe` | `100.0` |" in text
    assert "| `verify_instance_keying` | `raise` |" in text
    # H-8 is now closed: the doc names both CLI flags and the rule that ties
    # them together, and no longer claims they do not exist
    assert "no `--ridge` or `--ridge-auto` CLI flag" not in text
    assert "`--no-ridge-auto`" in text
    assert "`--ridge LAMBDA`" in text
    assert "implies `--no-ridge-auto`" in text


def test_the_ridge_cli_flags_exist_and_are_documented_in_help():
    """Replaces ``test_there_really_is_no_ridge_cli_flag`` (owner decision).

    That test pinned the *absence* of the flags while audit H-8 was open. The
    flags were then added on purpose, so the pin is inverted rather than
    deleted: every command that fits must offer both. That they actually
    change the fit is tested in ``tests/test_cli_ridge_flags.py``.
    """
    for command in ("fit", "refit", "plot"):
        res = _run(command, "--help")
        assert res.returncode == 0, res.stderr
        assert "--ridge LAMBDA" in res.stdout, command
        assert "--no-ridge-auto" in res.stdout, command


def test_the_quickstart_tree_does_not_promise_undefaulted_formats():
    """H-9: default `--formats` is amber only."""
    from parametrizani2.cli import build_parser

    text = _doc("quickstart.md")
    assert "rebuilt AMBER / GROMACS / OpenMM topologies" not in text
    assert "--formats amber,gromacs,openmm" in text

    parser = build_parser()
    args = parser.parse_args(
        ["fit", "--smiles", "CCCC", "--dihedrals", "0,1,2,3"]
    )
    assert tuple(args.formats) == ("amber",)


def test_the_convergence_figure_names_the_command_that_feeds_it():
    """H-10: the study JSON came from nothing any doc mentioned."""
    text = " ".join(_doc("quickstart.md").split())
    assert "benchmarks/preliminary_convergence.py --json" in text
    # and that producer exists, with that flag
    producer = os.path.join(REPO, "benchmarks", "preliminary_convergence.py")
    assert os.path.exists(producer)
    with open(producer) as fh:
        assert '"--json"' in fh.read()
