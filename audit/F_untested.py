#!/usr/bin/env python
"""Auditor F -- F3: package symbols whose NAME appears nowhere in tests/.

A crude but cheap lower bound on untested surface (``coverage`` is not in the
audit env and must not be installed, so line coverage could not be measured).
A symbol can still be exercised transitively, so read the output as "no test
names this, therefore no test asserts anything about it directly".

Run from the repository root:
    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/F_untested.py
"""

from __future__ import annotations

import ast
import collections
import json
import pathlib
import re

repo = pathlib.Path(__file__).resolve().parents[1]
tests = " ".join(p.read_text() for p in sorted((repo / "tests").glob("*.py")))
bench = " ".join(p.read_text() for p in sorted((repo / "benchmarks").rglob("*.py")))

rows = []
for f in sorted((repo / "parametrizani2").glob("*.py")):
    tree = ast.parse(f.read_text())
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rows.append((f.name, n.name, n.name))
        elif isinstance(n, ast.ClassDef):
            rows.append((f.name, n.name, n.name))
            for s in n.body:
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    rows.append((f.name, f"{n.name}.{s.name}", s.name))

never_tests, never_any = [], []
for mod, qual, name in rows:
    if name.startswith("__"):
        continue
    pat = re.compile(r"\b" + re.escape(name) + r"\b")
    in_t = bool(pat.search(tests))
    in_b = bool(pat.search(bench))
    if not in_t:
        never_tests.append((mod, qual, in_b))
    if not in_t and not in_b:
        never_any.append((mod, qual))

print(f"total defs: {len(rows)}")
print(f"name never appears in tests/: {len(never_tests)}")
print(f"name never appears in tests/ or benchmarks/: {len(never_any)}")
for m, n in collections.Counter(m for m, _ in never_any).most_common():
    print(f"  {m:<16s} {n}")

out = repo / "audit" / "data" / "F_untested_names.json"
out.write_text(json.dumps({
    "never_in_tests": [{"module": m, "name": q, "in_benchmarks": b}
                       for m, q, b in never_tests],
    "never_anywhere": [{"module": m, "name": q} for m, q in never_any],
}, indent=2))
print(f"\nwrote {out}")
