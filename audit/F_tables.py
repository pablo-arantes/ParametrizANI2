#!/usr/bin/env python
"""Auditor F -- render the mutation tables for findings_F.md from the raw JSON."""

from __future__ import annotations

import json
import pathlib
from pathlib import Path

D = Path(__file__).resolve().parent / "data"


def load(name):
    p = D / name
    return json.loads(p.read_text())["mutants"] if p.is_file() else []


def row(m):
    files = m["failed_by_file"]
    top = ", ".join(
        f"`{f.replace('tests/', '')}` ({n})" for f, n in list(files.items())[:3]
    ) or "-"
    caught = "**yes**" if m["caught"] else "**NO (survivor)**"
    nfail = m["counts"].get("failed", 0) + m["counts"].get("error", 0)
    return (f"| {m['id']} | `{m['module'].split('/')[-1]}` : `{m['function']}` | "
            f"{m['why'].split(':')[0][:60]} | {caught} | {nfail} | {top} | "
            f"{m['wall_s']} |")


def table(mutants, title):
    print(f"\n### {title}\n")
    print("| id | function | bug | caught | n failed | which tests caught it | wall s |")
    print("|---|---|---|---|---|---|---|")
    for m in mutants:
        print(row(m))


def main():
    main_m = load("F_mutations.json")
    extra = load("F_mutations_extra.json")
    pkg_extra = [m for m in extra if m["id"].startswith("M")]
    glue = [m for m in extra if m["id"].startswith("G")]
    revert = [m for m in extra if m["id"].startswith("R")]

    table(main_m + pkg_extra, "Package mutants")
    table(revert, "Reverted fix")
    table(glue, "Glue mutants (benchmarks/validation/gtfit.py)")

    allm = main_m + pkg_extra + revert + glue
    pkg = main_m + pkg_extra
    def rate(xs):
        if not xs:
            return "n/a"
        c = sum(1 for m in xs if m["caught"])
        return f"{c}/{len(xs)} = {100*c/len(xs):.0f}%"
    print(f"\ncatch rate, package mutants: {rate(pkg)}")
    print(f"catch rate, glue mutants:    {rate(glue)}")
    print(f"catch rate, reverted fix:    {rate(revert)}")
    print(f"catch rate, all:             {rate(allm)}")

    # which test files never failed under ANY mutant
    import collections
    seen = collections.Counter()
    for m in allm:
        for f in m["failed_by_file"]:
            seen[f] += 1
    # actual pytest-collected counts per module
    coll = pathlib.Path("/tmp/pani2_mut/collected.txt")
    counts = {}
    if coll.is_file():
        for line in coll.read_text().splitlines():
            f = line.strip().split("::")[0].split("/")[-1]
            counts[f] = {"tests": counts.get(f, {"tests": 0})["tests"] + 1}
    else:
        counts = json.loads((D / "F_vacuous.json").read_text())["by_file"]
    print("\n### Test files that no mutant could make fail\n")
    print("| test module | tests collected | failed under any of "
          f"{len(allm)} mutants |")
    print("|---|---|---|")
    for f in sorted(counts):
        if f"tests/{f}" not in seen:
            print(f"| `{f}` | {counts[f]['tests']} | 0 |")
    print("\n### Test files that caught at least one mutant\n")
    for f, n in seen.most_common():
        print(f"- `{f}`: caught {n} of {len(allm)}")


if __name__ == "__main__":
    main()
