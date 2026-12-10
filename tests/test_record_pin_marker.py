"""Audit item 9(b): the record pins are labelled, and the label is checked.

The audit (`audit/findings_F.md` §4.2) found that 63 of the 928 tests then in
the suite could not fail from any change to the code: they read a committed
record under `reports/data/` and assert that it still says the published
number. `tests/test_acetanilide_24deg.py` failed under 0 of 17 mutants. Those
tests are kept -- they catch a hand-edited or regenerated record -- but they
were counted in suite totals a reader would take for code coverage.

They now carry `@pytest.mark.record_pin` (or a module-level `pytestmark`), so
`pytest -m "not record_pin"` runs the tests that can see a code change and
`pytest -m record_pin` runs the record checks. `docs/testing.md` explains the
split.

This file keeps the label honest, statically and cheaply:

* the marker is registered (so `--strict-markers` accepts it);
* some tests carry it;
* every test that carries it really is a record reader: it reads a committed
  file and reaches no `parametrizani2` / `benchmarks` code, so a test that
  starts exercising code has to lose the label.

It does not prove the converse (that every unlabelled test exercises code);
the classification that placed the labels was the audit's own static detector
(`audit/F_vacuous.py`) checked by hand, and is described in `docs/testing.md`.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Dict, List, Set, Tuple

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(REPO, "tests")
PKG_ROOTS = ("parametrizani2", "benchmarks")
#: a committed record is reached through one of these path fragments
RECORD_FRAGMENTS = re.compile(
    r"reports|\.json|\.npz|frcmod|exported|ground_truth|_JSON\b"
)


def _is_record_pin_mark(node: ast.AST) -> bool:
    return ast.unparse(node).replace(" ", "") in (
        "pytest.mark.record_pin",
        "pytest.mark.record_pin()",
    )


def _module_defs(tree: ast.Module) -> Dict[str, ast.AST]:
    out: Dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name):
                        out[n.id] = node
    return out


def _package_bound(tree: ast.Module) -> Set[str]:
    """Module-level names bound from a parametrizani2/benchmarks import."""
    out: Set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in PKG_ROOTS:
                    out.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in PKG_ROOTS or node.level:
                for a in node.names:
                    out.add(a.asname or a.name)
    return out


def _module_marked(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in node.targets
        ):
            values = (
                node.value.elts
                if isinstance(node.value, (ast.List, ast.Tuple))
                else [node.value]
            )
            if any(_is_record_pin_mark(v) for v in values):
                return True
    return False


def _record_pins() -> List[Tuple[str, ast.FunctionDef, ast.Module]]:
    found = []
    for fname in sorted(os.listdir(TESTS)):
        if not (fname.startswith("test_") and fname.endswith(".py")):
            continue
        with open(os.path.join(TESTS, fname)) as fh:
            tree = ast.parse(fh.read())
        whole = _module_marked(tree)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                if whole or any(_is_record_pin_mark(d) for d in node.decorator_list):
                    found.append((fname, node, tree))
    return found


def _closure(fn: ast.FunctionDef, tree: ast.Module, conf: ast.Module) -> List[ast.AST]:
    """The test plus every module/conftest definition it reaches by name."""
    defs = _module_defs(tree)
    conf_defs = _module_defs(conf)
    seen: Set[int] = set()
    out: List[ast.AST] = []
    stack: List[ast.AST] = [fn]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        out.append(node)
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if isinstance(node, ast.FunctionDef):
            names |= {a.arg for a in node.args.args}
        for nm in names:
            if nm in defs:
                stack.append(defs[nm])
            elif nm in conf_defs:
                stack.append(conf_defs[nm])
    return out


def _docstring_nodes(nodes: List[ast.AST]) -> Set[int]:
    ids: Set[int] = set()
    for node in nodes:
        for n in ast.walk(node):
            body = getattr(n, "body", None)
            if (
                isinstance(body, list)
                and body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def _reaches_code(nodes: List[ast.AST], bound: Set[str]) -> List[str]:
    why: List[str] = []
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and n.id in bound:
                why.append(f"uses package-bound name {n.id!r}")
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [getattr(n, "module", None) or ""] + [a.name for a in n.names]
                if any(m.split(".")[0] in PKG_ROOTS for m in mods):
                    why.append(f"imports {ast.unparse(n)!r}")
            elif isinstance(n, ast.Call):
                func = ast.unparse(n.func)
                if func.endswith(("importorskip", "import_module", "__import__")) and (
                    n.args
                    and isinstance(n.args[0], ast.Constant)
                    and str(n.args[0].value).split(".")[0] in PKG_ROOTS
                ):
                    why.append(f"loads {n.args[0].value!r}")
                if "subprocess" in func:
                    why.append("runs a subprocess")
    return why


def test_the_marker_is_registered():
    """`--strict-markers` must accept it; an unregistered mark only warns."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = pytest.importorskip("tomli")
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as fh:
        cfg = tomllib.load(fh)
    markers = cfg["tool"]["pytest"]["ini_options"]["markers"]
    assert any(m.split(":", 1)[0].strip() == "record_pin" for m in markers)


def test_some_tests_are_labelled_record_pins():
    """The label is in use, in more than one module."""
    pins = _record_pins()
    assert pins, "no test carries the record_pin marker"
    assert len({f for f, _, _ in pins}) > 1


def test_every_record_pin_reads_a_committed_record_and_no_package_code():
    """A labelled test must be what the label says.

    It reaches a committed record (a path under `reports/`, a `.json`, a grid
    `.npz` or an exported frcmod) and no `parametrizani2` / `benchmarks` code:
    no package-bound name, no package import, no `importorskip` of a package
    module, no subprocess. A test that starts exercising code fails here until
    its label is removed, so the code-guarding count (`-m "not record_pin"`)
    cannot be understated by a stale label.
    """
    with open(os.path.join(TESTS, "conftest.py")) as fh:
        conf = ast.parse(fh.read())
    conf_bound = _package_bound(conf)
    problems = []
    for fname, fn, tree in _record_pins():
        nodes = _closure(fn, tree, conf)
        why = _reaches_code(nodes, _package_bound(tree) | conf_bound)
        if why:
            problems.append(f"{fname}::{fn.name} reaches code: {sorted(set(why))}")
        docs = _docstring_nodes(nodes)
        strings = [
            n.value
            for node in nodes
            for n in ast.walk(node)
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and id(n) not in docs
        ]
        names = [
            n.id for node in nodes for n in ast.walk(node) if isinstance(n, ast.Name)
        ]
        if not any(RECORD_FRAGMENTS.search(s) for s in strings + names):
            problems.append(f"{fname}::{fn.name} reads no committed record")
    assert not problems, "\n".join(problems)
