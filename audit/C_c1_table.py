#!/usr/bin/env python
"""Auditor C: render the C1 results as the markdown tables used in findings_C.md."""
from __future__ import annotations
import json, os, glob

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "audit", "data")
ORDER = ["butane", "butanol", "acetanilide", "acetanilide24", "glycol", "ccssco",
         "butanol_s8", "ccssco_s8"]


def f(x, n=6):
    if x is None:
        return "-"
    if abs(x) >= 1e-4 or x == 0:
        return f"{x:.{n}g}"
    return f"{x:.2e}"


rows = []
for tag in ORDER:
    p = os.path.join(D, f"C_c1_{tag}.json")
    if not os.path.exists(p):
        continue
    r = json.load(open(p))
    rows.append((tag, r))

print("### C1 spread (max - min of E_ref over 3 fresh independent starts)\n")
print("| grid | d | nodes sampled | % | spread median | spread RMS | spread max | "
      "frac > 0.05 | frac > 0.5 | frac > claimed floor |")
print("|---|---|---|---|---|---|---|---|---|---|")
for tag, r in rows:
    s = r["distributions"]["spread"]
    print("| `%s`%s | %d | %d / %d | %.1f%% | %s | %s | %s | %.0f%% | %.0f%% | %.0f%% (floor %s) |" % (
        r["molecule"], " (8 starts)" if tag.endswith("_s8") else "", r["d"],
        r["n_sampled"], r["n_grid_points"], 100 * r["fraction_actual"],
        f(s["median"]), f(s["rms"]), f(s["max"]),
        100 * s["frac_above_0.05"], 100 * s["frac_above_0.5"],
        100 * s.get("frac_above_claimed_floor", 0), f(s.get("claimed_floor"))))

print("\n### C1 stored_bias (stored grid E_ref - min over my fresh starts; "
      "positive = the committed node is above a branch my starts found)\n")
print("| grid | starts (mine vs grid) | median | max (+) | min (-) | "
      "**RMS of the positive part** | n with bias > +0.05 | n with bias > +1e-07 | "
      "frac on the best branch |")
print("|---|---|---|---|---|---|---|---|---|")
for tag, r in rows:
    b = r["distributions"]["stored_bias"]
    rowsd = r["rows"]
    pos = [max(x["stored_bias"], 0.0) for x in rowsd if x["stored_bias"] is not None]
    rms_pos = (sum(v * v for v in pos) / len(pos)) ** 0.5 if pos else None
    npos05 = sum(1 for x in rowsd if x["stored_bias"] is not None and x["stored_bias"] > 0.05)
    npos7 = sum(1 for x in rowsd if x["stored_bias"] is not None and x["stored_bias"] > 1e-07)
    print("| `%s` | %d vs %s | %s | %s | %s | **%s** | %d | %d | %.1f%% |" % (
        r["molecule"], r["n_starts"], r["grid_n_starts"],
        f(b["median"]), f(b["max"]), f(b["min"]), f(rms_pos),
        npos05, npos7, 100 * r["frac_stored_on_best_branch"]))

print("\n### C1 worst nodes by spread\n")
for tag, r in rows:
    w = r["worst_by_spread"][:3]
    print("* `%s`: " % r["molecule"] + "; ".join(
        "target %s spread %s (stored_bias %s)" % (
            [round(x, 1) for x in x_["target"]], f(x_["spread"]), f(x_["stored_bias"]))
        for x_ in w))

print("\n### C1 worst nodes by stored_bias (the committed node above a better branch)\n")
for tag, r in rows:
    w = [x for x in r["worst_by_stored_bias"][:3] if x["stored_bias"] and x["stored_bias"] > 1e-7]
    if not w:
        print("* `%s` (%d starts): none - no sampled node is more than 1e-07 above "
              "the best of my starts" % (r["molecule"], r["n_starts"]))
        continue
    print("* `%s` (%d starts): " % (r["molecule"], r["n_starts"]) + "; ".join(
        "target %s bias %s" % ([round(x, 1) for x in x_["target"]], f(x_["stored_bias"]))
        for x_ in w))

print("\n### runtime\n")
for tag, r in rows:
    print("* `%s`: %d nodes x %d starts, %.0f s wall at 2 workers, %.0f CPU-s" % (
        tag, r["n_sampled"], r["n_starts"], r["wall_time"], r["cpu_seconds"]))
