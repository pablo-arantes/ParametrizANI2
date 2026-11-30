#!/usr/bin/env python
"""Auditor F -- F1 mutation harness.

Applies ONE deliberate bug to a scratch copy of the package, runs the FULL
test suite, records which tests failed, then restores the file.

The scratch copy is made outside the repository; this script never writes to
/Users/pabloarantes/Downloads/ParametrizANI2 except under audit/.

Usage
-----
    PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
    $PY audit/F_mutate.py            # run every mutant
    $PY audit/F_mutate.py M03 M07    # run selected mutants

Scratch layout
--------------
    /tmp/pani2_mut/wt        pristine copy of the repo working tree (base)
    /tmp/pani2_mut/m         the mutant workspace (file restored between runs)
    /tmp/pani2_mut/logs      one pytest log per mutant
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

PY = "/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python"
BASE = Path("/tmp/pani2_mut/wt")      # pristine working-tree copy
MUT = Path("/tmp/pani2_mut/m")        # mutant workspace
LOGS = Path("/tmp/pani2_mut/logs")
OUT = Path("/Users/pabloarantes/Downloads/ParametrizANI2/audit/data/F_mutations.json")

# (id, module, function, one-line justification, old, new)
MUTANTS = [
    (
        "M01", "parametrizani2/basis.py", "BasisColumn.evaluate",
        "sign flip on the sine column: every fitted b coefficient and hence "
        "every exported PHASE depends on it (claim: the frcmod reproduces the fit)",
        "            return np.sum(np.sin(np.radians(self.periodicity * phi)), axis=1)",
        "            return -np.sum(np.sin(np.radians(self.periodicity * phi)), axis=1)",
    ),
    (
        "M02", "parametrizani2/types.py", "wrap_deg",
        "boundary off-by-one: +180 no longer collapses onto -180, which the "
        "docstring says is what makes periodic de-duplication well defined",
        "    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0",
        "    _y = (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0\n"
        "    return np.where(_y == -180.0, 180.0, _y)",
    ),
    (
        "M03", "parametrizani2/fitting.py", "solve_lls",
        "wrong power on the weights (w instead of sqrt(w)) -- exactly the v1 "
        "error the docstring claims to have fixed; it minimises sum w^2 r^2",
        "    sw = np.sqrt(w)",
        "    sw = w.copy()",
    ),
    (
        "M04", "parametrizani2/fitting.py", "amber_terms_from_coefficients",
        "swapped argument pair in atan2: the phase/PK export arithmetic, which "
        "the round-trip and frcmod claims rest on",
        "        phase = math.degrees(math.atan2(b, a)) % 360.0",
        "        phase = math.degrees(math.atan2(a, b)) % 360.0",
    ),
    (
        "M05", "parametrizani2/fitting.py", "_fold_indices",
        "CV fold assignment leaks: the training set now includes the test fold, "
        "so cv_rmse becomes a training RMSE (model selection + stopping rule)",
        "        train = np.concatenate([folds[j] for j in range(k) if j != i])",
        "        train = np.concatenate([folds[j] for j in range(k)])",
    ),
    (
        "M06", "parametrizani2/topology.py", "_quartet_key_central_bond",
        "off-by-one on the central bond (parts 0,1 instead of 1,2): decides which "
        "sibling terms get zeroed, i.e. the DESIGN 6.1 invariant",
        "    return canonical_bond_key(parts[1], parts[2])",
        "    return canonical_bond_key(parts[0], parts[1])",
    ),
    (
        "M07", "parametrizani2/topology.py", "phase_in_range",
        "< for <=: reintroduces pre-audit bug 8, PHASE rendering as 360.0000 "
        "outside the documented [0, 360)",
        "    if rounded >= 360.0:",
        "    if rounded > 360.0:",
    ),
    (
        "M08", "parametrizani2/sampling.py", "grid_axis",
        "off-by-one on the node index: the canonical grid shifts one step and "
        "ends at +180 instead of starting at -180 (sampler + every grid claim)",
        "    return -180.0 + float(step_deg) * np.arange(n, dtype=float)",
        "    return -180.0 + float(step_deg) * np.arange(1, n + 1, dtype=float)",
    ),
    (
        "M09", "parametrizani2/driver.py", "HeldOutMonitor.update",
        "comparison flip in the shipped stopping rule: it now stops when the "
        "held-out RMSE is still improving (claim: fires 8/8 at d=3)",
        "            state.ok = bool(state.improvement <= float(s.tol_kcal))",
        "            state.ok = bool(state.improvement >= float(s.tol_kcal))",
    ),
    (
        "M10", "parametrizani2/mm.py", "RestrainedMMEngine.set_targets",
        "degrees/radians confusion: the OpenMM torsion restraint is retargeted in "
        "degrees, so E_MM is computed at the wrong geometry",
        "                [math.radians(value)],",
        "                [value],",
    ),
    (
        "M11", "parametrizani2/conformers.py", "angle_errors",
        "drops the periodic wrap: -179 vs +179 reads as a 358 deg error, so the "
        "generated-geometry acceptance check is wrong on the branch cut",
        "    return np.abs(\n"
        "        wrap_deg(np.asarray(achieved, dtype=float) - np.asarray(target, dtype=float))\n"
        "    )",
        "    return np.abs(\n"
        "        np.asarray(achieved, dtype=float) - np.asarray(target, dtype=float)\n"
        "    )",
    ),
    (
        "M12", "parametrizani2/store.py", "PointStore._target_key",
        "drops the periodic wrap from the de-dup bucket key: reintroduces "
        "pre-audit bug 7 (+180-1e-7 and -180 become two points)",
        "        arr = wrap_deg(np.asarray(target, dtype=float))",
        "        arr = np.asarray(target, dtype=float)",
    ),
]

FAIL_RE = re.compile(r"^(FAILED|ERROR) (\S+)", re.M)
TAIL_RE = re.compile(
    r"(?P<passed>\d+) passed"
    r"(?:, (?P<skipped>\d+) skipped)?"
)
COUNT_RE = re.compile(r"(\d+) (passed|failed|error|errors|skipped|xfailed|xpassed)")


def ensure_workspace() -> None:
    if not BASE.is_dir():
        sys.exit(f"missing pristine base {BASE}; create it first")
    LOGS.mkdir(parents=True, exist_ok=True)
    if not MUT.is_dir():
        subprocess.run(
            ["rsync", "-a", "--delete", f"{BASE}/", f"{MUT}/"], check=True
        )


def restore(rel: str) -> None:
    shutil.copy2(BASE / rel, MUT / rel)


def apply_bug(rel: str, old: str, new: str) -> None:
    path = MUT / rel
    text = path.read_text()
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{rel}: pattern occurs {n} times, expected exactly 1")
    path.write_text(text.replace(old, new, 1))


def run_suite(tag: str) -> dict:
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENMM_CPU_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    log = LOGS / f"F1_{tag}.log"
    t0 = time.time()
    proc = subprocess.run(
        [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "-rf"],
        cwd=str(MUT), env=env, capture_output=True, text=True, timeout=3600,
    )
    wall = time.time() - t0
    text = proc.stdout + proc.stderr
    log.write_text(text)
    counts = {}
    for line in text.splitlines():
        if (" passed" in line or " failed" in line) and line.strip().endswith(")") \
                or re.search(r"=+ .*(passed|failed|error).* =+", line):
            pass
    # the final summary line is the last one mentioning "passed" or "failed"
    summary = ""
    for line in text.splitlines():
        if re.search(r"\d+ (passed|failed|error)", line):
            summary = line.strip()
    for n, what in COUNT_RE.findall(summary):
        counts[what] = int(n)
    failed_nodes = sorted({m.group(2) for m in FAIL_RE.finditer(text)})
    failed_files = {}
    for node in failed_nodes:
        f = node.split("::")[0]
        failed_files[f] = failed_files.get(f, 0) + 1
    return {
        "tag": tag,
        "exit": proc.returncode,
        "wall_s": round(wall, 1),
        "summary_line": summary,
        "counts": counts,
        "n_failed_nodes": len(failed_nodes),
        "failed_by_file": dict(sorted(failed_files.items(), key=lambda kv: -kv[1])),
        "failed_nodes": failed_nodes[:400],
        "log": str(log),
    }


def main() -> None:
    ensure_workspace()
    want = set(sys.argv[1:])
    results = []
    if OUT.is_file():
        results = json.loads(OUT.read_text()).get("mutants", [])
    by_id = {r["id"]: r for r in results}
    for mid, rel, func, why, old, new in MUTANTS:
        if want and mid not in want:
            continue
        print(f"=== {mid} {rel}:{func}", flush=True)
        restore(rel)
        apply_bug(rel, old, new)
        try:
            res = run_suite(mid)
        finally:
            restore(rel)
        res.update(id=mid, module=rel, function=func, why=why,
                   old=old.strip(), new=new.strip())
        res["caught"] = bool(res["counts"].get("failed") or res["counts"].get("error"))
        by_id[mid] = res
        print(f"    {res['summary_line']}  ({res['wall_s']}s)  "
              f"caught={res['caught']}", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(
            {"interpreter": PY, "base": str(BASE), "mutant_dir": str(MUT),
             "mutants": [by_id[k] for k in sorted(by_id)]}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
