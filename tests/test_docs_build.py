"""The documentation must build with ``mkdocs build --strict``.

``mkdocs build --strict`` failed with 13 griffe warnings, all from one
docstring pattern in ``parametrizani2/plots.py``: a prose paragraph written
straight after a numpy-style ``Parameters`` section, with no heading of its
own. The numpy parser reads such a paragraph as more parameters ("Parameter
'Works' does not appear in the function signature"), and strict mode turns
every one of those into a failure. The fix was to put the prose under a
``Notes`` heading.

Two guards, so the build cannot quietly break again:

* :func:`test_mkdocs_strict_build` runs the real build. It needs the docs
  dependencies (``pip install -r docs/requirements.txt``) and **skips
  cleanly** without them -- the project environment does not carry them, and
  the CI ``docs`` job does.
* :func:`test_no_prose_directly_after_a_numpy_section` is the same rule,
  checked from the source with the standard library only, so it runs in every
  environment, including this one.

The equivalent command, for a person: ``pip install -r docs/requirements.txt``
then ``mkdocs build --strict`` (``docs/installation.md``, "Building these
docs").
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(REPO, "parametrizani2")

#: numpy-docstring sections in which griffe reads a stray paragraph as more
#: parameters and *warns* -- which ``--strict`` turns into a failure.  The
#: other list sections (``Returns``, ``Raises``, ...) mis-render such a
#: paragraph silently rather than failing the build, so they are not checked
#: here (``conformers.check_ring_policy`` has one, under ``Raises``).
LIST_SECTIONS = {"Parameters", "Other Parameters"}


def _have_docs_stack() -> bool:
    return all(importlib.util.find_spec(m) is not None
               for m in ("mkdocs", "mkdocstrings", "material"))


@pytest.mark.skipif(not _have_docs_stack(),
                    reason="docs dependencies not installed "
                           "(pip install -r docs/requirements.txt)")
def test_mkdocs_strict_build(tmp_path):
    res = subprocess.run(
        [sys.executable, "-m", "mkdocs", "build", "--strict",
         "-d", str(tmp_path / "site")],
        cwd=REPO, capture_output=True, text=True, timeout=600,
        env={**os.environ, "NO_MKDOCS_2_WARNING": "1"},
    )
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]


def _docstrings():
    for name in sorted(os.listdir(PACKAGE)):
        if not name.endswith(".py"):
            continue
        path = os.path.join(PACKAGE, name)
        with open(path) as fh:
            tree = ast.parse(fh.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                 ast.ClassDef, ast.Module)):
                doc = ast.get_docstring(node, clean=True)
                if doc:
                    where = getattr(node, "name", "<module>")
                    yield f"{name}:{where}", doc


def _stray_paragraphs(doc: str):
    """Paragraphs at section indentation that follow a list section unheaded.

    Inside a list section every entry starts at column 0 (after
    ``inspect.cleandoc``) and its description is indented. After a **blank**
    line, a column-0 line that is not a new section heading is legal only if
    it is a parameter *name*, i.e. its next line is indented. A sentence
    followed by another column-0 line, or by nothing, is the pattern griffe
    rejects.
    """
    lines = doc.splitlines()
    out = []
    section = None
    i = 0
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line and not line[0].isspace() and re.fullmatch(r"-{3,}", nxt.strip()):
            section = line.strip()
            i += 2
            continue
        if (section in LIST_SECTIONS and line and not line[0].isspace()
                and i > 0 and not lines[i - 1].strip()):
            follows_indented = bool(nxt) and nxt[0].isspace()
            if not follows_indented:
                out.append(line.strip()[:70])
        i += 1
    return out


def test_no_prose_directly_after_a_numpy_section():
    bad = {}
    for where, doc in _docstrings():
        stray = _stray_paragraphs(doc)
        if stray:
            bad[where] = stray
    assert not bad, (
        "prose written straight after a numpy list section is parsed as "
        "parameters and fails `mkdocs build --strict`; put it under a "
        f"'Notes' heading: {bad}"
    )


def test_the_lint_catches_the_pattern_that_broke_the_build():
    """The guard above is only worth something if it fails on the defect."""
    broken = (
        "Summary.\n\nParameters\n----------\nx\n    An input.\n\n"
        "Works for d = 1 and d >= 2; the extra dihedrals are\n"
        "projected (DESIGN 3.3).\n"
    )
    fixed = broken.replace("Works for", "Notes\n-----\nWorks for")
    assert _stray_paragraphs(broken)
    assert not _stray_paragraphs(fixed)
