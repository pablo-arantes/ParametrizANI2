"""The Colab notebook: valid JSON, well-formed cells, no leaked local paths.

These tests never execute the notebook -- that needs a Colab runtime with
AmberTools, OpenMM and a reference potential.  They check the things that can
be checked statically and that a hand-edited notebook silently breaks: that it
is valid JSON that ``nbformat`` accepts, that every cell has a type, that the
code parses as Python once IPython magics are stripped, that no path from the
machine it was written on leaked in, and that the ``#@title`` form style the v1
notebooks use is applied to every user-facing parameter.
"""

from __future__ import annotations

import ast
import json
import os
import re

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTEBOOK = os.path.join(REPO, "notebooks", "ParametrizANI2.ipynb")

pytestmark = pytest.mark.skipif(
    not os.path.exists(NOTEBOOK), reason=f"{NOTEBOOK} is not in this checkout"
)


@pytest.fixture(scope="module")
def raw() -> dict:
    with open(NOTEBOOK) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def code_cells(raw) -> list:
    return [c for c in raw["cells"] if c["cell_type"] == "code"]


@pytest.fixture(scope="module")
def all_source(raw) -> str:
    return "\n".join("".join(c["source"]) for c in raw["cells"])


def _source(cell) -> str:
    return "".join(cell["source"])


def _strip_magics(source: str) -> str:
    """Drop IPython shell/line magics so the rest can be parsed as Python."""
    out = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            out.append("pass  # magic")
        else:
            out.append(line)
    return "\n".join(out)


# --------------------------------------------------------------------------
# it is a notebook
# --------------------------------------------------------------------------


def test_is_valid_json(raw):
    assert isinstance(raw, dict)
    assert raw["nbformat"] == 4
    assert raw["nbformat_minor"] >= 4


def test_nbformat_reads_and_validates():
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)            # raises on a malformed notebook
    assert len(nb.cells) > 20, "the end-to-end flow needs more than a few cells"


def test_every_cell_has_a_type_and_a_source(raw):
    for i, cell in enumerate(raw["cells"]):
        assert cell.get("cell_type") in ("code", "markdown", "raw"), i
        assert isinstance(cell.get("source"), list), i
        assert _source(cell).strip(), f"cell {i} is empty"
        assert isinstance(cell.get("metadata"), dict), i
        assert cell.get("id"), f"cell {i} has no id (nbformat 4.5 needs one)"


def test_cell_ids_are_unique(raw):
    ids = [c["id"] for c in raw["cells"]]
    assert len(ids) == len(set(ids))


def test_code_cells_carry_no_stored_output(code_cells):
    """A committed notebook with outputs is unreviewable and bloats the repo."""
    for cell in code_cells:
        assert cell.get("outputs") == [], _source(cell)[:60]
        assert cell.get("execution_count") is None


def test_kernel_metadata_is_present(raw):
    meta = raw["metadata"]
    assert meta["kernelspec"]["name"] == "python3"
    assert "colab" in meta, "this is a Colab notebook"


# --------------------------------------------------------------------------
# the code is code
# --------------------------------------------------------------------------


def test_every_code_cell_parses_as_python(code_cells):
    errors = []
    for i, cell in enumerate(code_cells):
        try:
            ast.parse(_strip_magics(_source(cell)))
        except SyntaxError as exc:
            errors.append(f"code cell {i}: {exc}")
    assert not errors, "\n".join(errors)


def test_magics_only_appear_in_the_install_cells(code_cells):
    for i, cell in enumerate(code_cells):
        source = _source(cell)
        has_magic = any(line.lstrip().startswith(("!", "%"))
                        for line in source.splitlines())
        if has_magic:
            assert "Install" in source or "install" in source, \
                f"code cell {i} shells out but is not an install cell"


# --------------------------------------------------------------------------
# nothing from the machine it was written on
# --------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", [
    r"/Users/",
    r"/home/(?!runner)",
    r"[A-Za-z]:\\\\",
    r"miniforge",
    r"conda/envs",
    r"parametrizani_package",
    r"\.claude/worktrees",
    r"Downloads/ParametrizANI2",
])
def test_no_local_paths_leaked(all_source, pattern):
    hits = re.findall(pattern, all_source)
    assert not hits, f"{pattern!r} leaked into the notebook: {hits[:3]}"


def test_no_absolute_paths_outside_content(all_source):
    """Colab paths (/content/...) are fine; anything else absolute is not."""
    suspicious = []
    for match in re.finditer(r"[\"'](/[A-Za-z][\w./-]*)[\"']", all_source):
        path = match.group(1)
        if path.startswith("/content"):
            continue
        suspicious.append(path)
    assert not suspicious, suspicious


def test_working_directory_is_a_colab_path(all_source):
    assert 'workDir = "/content/' in all_source


# --------------------------------------------------------------------------
# the v1 form style
# --------------------------------------------------------------------------


def test_every_parameter_cell_has_a_title(code_cells):
    for i, cell in enumerate(code_cells):
        source = _source(cell)
        if "#@param" in source:
            assert "#@title" in source, \
                f"code cell {i} has form fields but no #@title"


def test_parameter_cells_are_marked_as_forms(code_cells):
    for i, cell in enumerate(code_cells):
        source = _source(cell)
        if "#@param" in source or "#@title" in source:
            assert cell["metadata"].get("cellView") == "form", \
                f"code cell {i} is a form cell but cellView is not 'form'"


def test_the_form_fields_cover_the_whole_workflow(all_source):
    """Every user-facing parameter of DESIGN 2 reaches a form field."""
    for field in (
        "smiles_or_filename", "charge_method", "force_field",
        "n_dihedrals", "d1_a", "d2_a", "d3_a",
        "mode =", "grid_step_deg", "seed =", "batch_size", "n_min_factor",
        "max_points", "n_workers", "on_alias",
        "conv_tol_kcal", "conv_window", "conv_grid_step_deg", "require_cv",
        "reference_model", "device =", "fmax =", "opt_steps",
        "mm_force_constant", "mm_tolerance", "mm_mode",
        "position_constraints", "zero_scope",
        "n_starts", "conformer_strategy", "warm_step_deg",
        "basis_name", "phase_mode", "design_mode", "angle_source",
        "term_search", "cv_tol", "weight_mode", "energy_cap", "idivf",
        "export_formats", "figure_format",
    ):
        assert field in all_source, f"no form field for {field!r}"


def test_param_fields_use_the_colab_syntax(code_cells):
    """Each #@param line must actually be an assignment Colab can parse."""
    pattern = re.compile(r"^\s*(\w+)\s*=\s*.+#@param")
    for i, cell in enumerate(code_cells):
        for line in _source(cell).splitlines():
            if "#@param" in line:
                assert pattern.match(line), \
                    f"code cell {i}: not a Colab form field: {line.strip()!r}"


# --------------------------------------------------------------------------
# the workflow and the things that must be said
# --------------------------------------------------------------------------


def test_the_end_to_end_flow_is_covered(all_source):
    for step in (
        "condacolab",                       # install
        "prepare_molecule",                 # topology
        "build_torsion_inventory",          # the inventory shared mode needs
        "alias_report",                     # the grid identifiability check
        "SamplingSettings",
        "ActiveLoop",                       # the sparse sampling loop
        "PointStore",                       # checkpoint / resume
        "build_fit_data",                   # the final fit
        "fitting.fit(",
        "surface_panels",                   # the figures
        "parameter_series",
        "sampled_points",
        "to_frcmod",                        # export
        "update_frcmod",
        "generate_all",
        "zipfile",                          # download
    ):
        assert step in all_source, f"the notebook never calls {step}"


def test_exports_all_three_formats(all_source):
    for fmt in ("amber", "gromacs", "openmm"):
        assert fmt in all_source


def test_the_relative_energy_convention_is_stated(all_source):
    assert "RELATIVE" in all_source
    assert "not exportable" in all_source or "NOT exportable" in all_source
    # and it is stated in the first cell, not buried at the end
    with open(NOTEBOOK) as fh:
        first = "".join(json.load(fh)["cells"][0]["source"])
    assert "relative" in first.lower()


def test_credits_are_present(all_source):
    assert "Hopkins" in all_source
    assert "Rotational Profiler" in all_source or "Rusu" in all_source
    assert "10.1021/acs.jcim.5c01957" in all_source


def test_limitations_are_stated(all_source):
    for topic in (
        "ring",             # two ring torsions refused
        "n_starts",         # not validated at d = 3
        "certif",           # reached vs certified point counts
        "Charges are not refitted",
    ):
        assert topic.lower() in all_source.lower(), \
            f"the limitation about {topic!r} is not stated"


def test_it_degrades_without_the_chemistry_stages(all_source):
    """The notebook must stay runnable while conformers/reference/mm land."""
    assert "STAGES_READY" in all_source
    assert "fall_back_to_benchmark" in all_source
    assert "load_ground_truth" in all_source


def test_the_zeroing_invariant_is_checked_not_assumed(all_source):
    """DESIGN 6.1: the MM side and the frcmod must zero the same set."""
    assert "zero_targets" in all_source
    assert "zeroed_quartets" in all_source
    assert "ZEROING INVARIANT VIOLATED" in all_source


def test_no_plt_show(all_source):
    """Figures are displayed, not shown: plt.show() does nothing in a form."""
    assert "plt.show()" not in all_source
    assert "display(fig)" in all_source
