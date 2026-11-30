#!/usr/bin/env python
"""Auditor F -- F2: assertions whose BOTH sides come from the code under test.

Heuristic, deliberately over-inclusive: it flags ``assert a <op> b`` where both
sides derive from a package-bound name or from a local variable assigned from
one.  Many hits are legitimate cross-checks of two independent computations, so
the number is an upper bound on tautology, not a count of it.  Output is for
hand inspection.

Run from the repository root:
    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/F_selfref.py
"""

from __future__ import annotations

import ast
import collections
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import F_vacuous as V  # noqa: E402

repo = pathlib.Path(__file__).resolve().parents[1]
tests = repo / "tests"
conf = ast.parse((tests / "conftest.py").read_text())
cpkg = V.package_bound_names(conf)

hits = []
for p in sorted(tests.glob("test_*.py")):
    tree = ast.parse(p.read_text())
    pkg = V.package_bound_names(tree) | cpkg
    for fn in V.defs_of(tree).values():
        if not fn.name.startswith("test_"):
            continue
        pkgvars = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Assign) and isinstance(
                n.value, (ast.Call, ast.Subscript, ast.Attribute)
            ):
                s = ast.unparse(n.value)
                if any(f"{k}." in s or f"{k}(" in s for k in pkg):
                    for t in n.targets:
                        if isinstance(t, ast.Name):
                            pkgvars.add(t.id)
        for n in ast.walk(fn):
            if not (isinstance(n, ast.Assert) and isinstance(n.test, ast.Compare)):
                continue
            left = ast.unparse(n.test.left)
            rights = [ast.unparse(c) for c in n.test.comparators]

            def tainted(s):
                return (any(f"{k}." in s or f"{k}(" in s for k in pkg)
                        or any(v in s for v in pkgvars))

            if tainted(left) and all(tainted(r) for r in rights) \
                    and "approx" not in (left + "".join(rights)):
                hits.append((p.name, fn.name, ast.unparse(n.test)[:150]))

print(f"assertions where both sides derive from the code under test: {len(hits)}")
for f, n in collections.Counter(h[0] for h in hits).most_common():
    print(f"  {f:<38s} {n}")
out = repo / "audit" / "data" / "F_tautologies.json"
out.write_text(json.dumps(
    [{"file": a, "test": b, "assert": c} for a, b, c in hits], indent=2))
print(f"\nwrote {out}")
