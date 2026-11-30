#!/usr/bin/env python
"""Auditor F -- F2: which shipped tests cannot fail when the code changes.

Static analysis only (``coverage`` is not in the audit env and must not be
installed).  For every collected test it asks:

1.  Does the test -- directly, through a same-file helper, or through a
    fixture defined in the module or in ``tests/conftest.py`` -- reference any
    name bound to ``parametrizani2`` or to a ``benchmarks`` harness module?
    If not, nothing in ``parametrizani2/`` can make it fail.  Those are
    "data pins": they assert that a committed JSON/report/frcmod still says
    what it said.

2.  Does it contain an early ``return`` guard (an ``if`` whose body is a bare
    ``return``), which silently turns the rest of the assertions off?

3.  Does it assert only inside a ``for`` loop whose collection is never
    checked to be non-empty?

4.  What numeric tolerances does it compare against (to find tolerances so
    loose they cannot fail)?

Parametrized tests are weighted by the product of their ``parametrize``
cardinalities so the totals are comparable with pytest's own count.

Usage: python audit/F_vacuous.py [tests_dir] [out.json]
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO = Path(__file__).resolve().parents[1]
PKG_ROOTS = ("parametrizani2", "benchmarks")


# ---------------------------------------------------------------- imports


def package_bound_names(tree: ast.Module) -> Set[str]:
    """Module-level names that came from parametrizani2/benchmarks."""
    out: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in PKG_ROOTS:
                    out.add((a.asname or a.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "")
            if mod.split(".")[0] in PKG_ROOTS or node.level:
                for a in node.names:
                    out.add(a.asname or a.name)
        elif isinstance(node, ast.Call):
            # importlib / __import__ style loading of a benchmark script
            f = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
            if "import_module" in f or "spec_from_file_location" in f:
                out.add("__dynamic_import__")
    return out


def defs_of(tree: ast.Module) -> Dict[str, ast.FunctionDef]:
    out: Dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out.setdefault(sub.name, sub)
    return out


def fixtures_of(tree: ast.Module) -> Dict[str, ast.FunctionDef]:
    out: Dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                s = ast.unparse(d)
                if "fixture" in s:
                    out[node.name] = node
    return out


# ------------------------------------------------------- reference walking


def names_used(fn: ast.AST) -> Set[str]:
    out: Set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            base = node
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                out.add(base.id)
    return out


def touches_package(
    fn: ast.FunctionDef,
    pkg_names: Set[str],
    helpers: Dict[str, ast.FunctionDef],
    fixtures: Dict[str, ast.FunctionDef],
    seen: Set[str],
) -> bool:
    used = names_used(fn)
    if used & pkg_names:
        return True
    # fixtures requested as arguments
    for arg in [a.arg for a in fn.args.args]:
        if arg in fixtures and arg not in seen:
            seen.add(arg)
            if touches_package(fixtures[arg], pkg_names, helpers, fixtures, seen):
                return True
    for name in used:
        if name in helpers and name not in seen:
            seen.add(name)
            if touches_package(helpers[name], pkg_names, helpers, fixtures, seen):
                return True
    return False


# -------------------------------------------------------------- smells


def module_sequences(tree: ast.Module) -> Dict[str, int]:
    """Module-level ``NAME = [...]`` lengths, so parametrize over a constant
    list of molecules can be weighted."""
    out: Dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            val = node.value
            if isinstance(val, (ast.List, ast.Tuple, ast.Set)):
                for t in targets:
                    if isinstance(t, ast.Name):
                        out[t.id] = len(val.elts)
            elif isinstance(val, ast.Dict):
                for t in targets:
                    if isinstance(t, ast.Name):
                        out[t.id] = len(val.keys)
    return out


def parametrize_weight(fn: ast.FunctionDef, seqs: Dict[str, int]) -> int:
    w = 1
    for d in fn.decorator_list:
        s = ast.unparse(d)
        if "parametrize" not in s:
            continue
        if not isinstance(d, ast.Call) or len(d.args) < 2:
            continue
        arg = d.args[1]
        if isinstance(arg, (ast.List, ast.Tuple, ast.Set)):
            w *= max(1, len(arg.elts))
        elif isinstance(arg, ast.Name) and arg.id in seqs:
            w *= max(1, seqs[arg.id])
        elif isinstance(arg, ast.Call):
            inner = ast.unparse(arg)
            for name, n in seqs.items():
                if f"{name}" in inner:
                    w *= max(1, n)
                    break
    return w


def early_return_guards(fn: ast.FunctionDef) -> List[str]:
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.If):
            body = [s for s in node.body if not isinstance(s, ast.Pass)]
            if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is None:
                out.append(ast.unparse(node.test)[:120])
    return out


def assert_positions(fn: ast.FunctionDef) -> Tuple[int, int, bool]:
    """(n_asserts, n_asserts_inside_for, guards_nonempty)."""
    total = 0
    in_loop = 0
    guards = False

    def walk(node, depth):
        nonlocal total, in_loop, guards
        for child in ast.iter_child_nodes(node):
            is_assert = isinstance(child, ast.Assert)
            if not is_assert and isinstance(child, (ast.With, ast.Expr)):
                txt = ast.unparse(child)
                if ("pytest.raises" in txt or "pytest.warns" in txt
                        or "np.testing.assert" in txt or "assert_allclose" in txt
                        or "assert_array" in txt or ".skip(" in txt):
                    is_assert = True
            if is_assert:
                total += 1
                if depth:
                    in_loop += 1
                s = ast.unparse(child.test) if isinstance(child, ast.Assert) else ""
                if ("len(" in s or "size" in s or ".shape" in s
                        or "n_" in s or "count" in s or "any(" in s):
                    guards = True
            if isinstance(child, (ast.For, ast.AsyncFor)):
                walk(child, depth + 1)
            else:
                walk(child, depth)

    walk(fn, 0)
    return total, in_loop, guards


def tolerances(fn: ast.FunctionDef) -> List[Tuple[str, float]]:
    out = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Compare):
            s = ast.unparse(node)
            for part in ast.walk(node):
                if isinstance(part, ast.Constant) and isinstance(part.value, (int, float)) \
                        and not isinstance(part.value, bool):
                    out.append((s[:140], float(part.value)))
                    break
    return out


# ---------------------------------------------------------------- driver


def main() -> None:
    tests_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "tests"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (
        REPO / "audit" / "data" / "F_vacuous.json")

    conf = ast.parse((tests_dir / "conftest.py").read_text())
    conf_pkg = package_bound_names(conf)
    conf_fixtures = fixtures_of(conf)
    conf_helpers = defs_of(conf)

    rows = []
    for path in sorted(tests_dir.glob("test_*.py")):
        tree = ast.parse(path.read_text())
        pkg = package_bound_names(tree) | conf_pkg
        helpers = {**conf_helpers, **defs_of(tree)}
        seqs = module_sequences(tree)
        fixtures = {**conf_fixtures, **fixtures_of(tree)}
        for name, fn in sorted(defs_of(tree).items()):
            if not name.startswith("test_"):
                continue
            w = parametrize_weight(fn, seqs)
            touch = touches_package(fn, pkg, helpers, fixtures, {name})
            n_assert, n_loop_assert, guards = assert_positions(fn)
            rows.append({
                "file": path.name,
                "test": name,
                "weight": w,
                "touches_package": touch,
                "n_asserts": n_assert,
                "asserts_only_in_loop": bool(n_assert and n_assert == n_loop_assert),
                "loop_nonempty_guard": guards,
                "early_return_guards": early_return_guards(fn),
                "tolerances": tolerances(fn)[:12],
            })

    total = sum(r["weight"] for r in rows)
    data_pins = [r for r in rows if not r["touches_package"]]
    loop_only = [r for r in rows
                 if r["asserts_only_in_loop"] and not r["loop_nonempty_guard"]]
    guarded = [r for r in rows if r["early_return_guards"]]
    no_assert = [r for r in rows if r["n_asserts"] == 0]

    by_file: Dict[str, Dict[str, int]] = {}
    for r in rows:
        d = by_file.setdefault(r["file"], {"tests": 0, "data_pins": 0})
        d["tests"] += r["weight"]
        if not r["touches_package"]:
            d["data_pins"] += r["weight"]

    summary = {
        "n_test_functions": len(rows),
        "n_tests_weighted": total,
        "data_pin_functions": len(data_pins),
        "data_pin_weighted": sum(r["weight"] for r in data_pins),
        "asserts_only_in_unguarded_loop_functions": len(loop_only),
        "asserts_only_in_unguarded_loop_weighted": sum(r["weight"] for r in loop_only),
        "functions_with_early_return_guard": len(guarded),
        "early_return_guard_weighted": sum(r["weight"] for r in guarded),
        "functions_with_no_assert": len(no_assert),
        "no_assert_weighted": sum(r["weight"] for r in no_assert),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "summary": summary,
        "by_file": dict(sorted(by_file.items())),
        "data_pins": [{k: r[k] for k in ("file", "test", "weight", "n_asserts")}
                      for r in data_pins],
        "loop_only": [{k: r[k] for k in ("file", "test", "weight", "n_asserts")}
                      for r in loop_only],
        "early_return_guards": [
            {k: r[k] for k in ("file", "test", "weight", "early_return_guards")}
            for r in guarded],
        "no_assert": [{k: r[k] for k in ("file", "test", "weight")} for r in no_assert],
        "rows": rows,
    }, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nper-file data pins (tests / of which data-only):")
    for f, d in sorted(by_file.items(), key=lambda kv: -kv[1]["data_pins"]):
        if d["data_pins"]:
            print(f"  {f:<42s} {d['tests']:4d} / {d['data_pins']:4d}")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
