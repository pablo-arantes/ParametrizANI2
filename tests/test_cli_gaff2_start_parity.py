"""``E_GAFF2`` is minimised from exactly the starts ``E_MM`` was (2026-12-09).

**The defect.**  ``cli._gaff2_twin`` rebuilds the run's ``E_MM`` minimizer
with ``zero_driven=False`` and so inherits ``MMSettings.mm_starts``, but
``cli._compute_gaff2_baseline`` called it with **one** start (the point's
``geom_mm``).  Under ``mm_starts = "all_available"`` ``E_MM`` is the lowest of
several starts -- the generator's, the reference-relaxed geometry and every
usable candidate -- so ``E_GAFF2`` did not get the branch selection ``E_MM``
got, and "improvement over GAFF2" was biased upward.

**The repair.**  Those starts exist only while a point is computed, so under
``"all_available"`` the stage factory wraps the ``E_MM`` engine
(``cli._MMWithGaff2Twin``) and runs the twin **in the same call, on the same
arguments** -- ``RestrainedMinimizer.run(target, positions,
extra_starts=...)``, the code path ``E_MM`` takes -- and the baseline reads
that record.  The production default ``mm_starts = "single"`` is untouched
(owner decision): the engine is not wrapped and ``E_GAFF2`` keeps its
documented protocol.

Tiny case: three butane nodes, each with the generator start plus the
reference geometry and two candidates, so ``E_MM`` tries several starts.
Needs OpenMM; nothing is written outside ``tmp_path``.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2 import cli  # noqa: E402


def _have_openmm() -> bool:
    try:
        import openmm  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def _butane():
    try:
        cli._ensure_benchmarks_importable()
        from benchmarks.ground_truth.loader import load_ground_truth, prmtop_path

        gt = load_ground_truth("butane", with_geometries=True)
        return gt, prmtop_path("butane")
    except Exception:  # noqa: BLE001
        return None, None


pytestmark = [
    pytest.mark.needs_openmm,
    pytest.mark.skipif(not _have_openmm(), reason="needs OpenMM"),
]


def _ctx(prmtop, gt, mm_starts):
    ctx = {"prmtop": prmtop,
           "dihedrals": [tuple(int(i) for i in q) for q in gt.meta["dihedrals"]]}
    if mm_starts is not None:
        ctx["mm_starts"] = mm_starts
    return ctx


def _engine(ctx):
    module, _ = cli._load_optional("mm")
    factory, _ = cli._resolve_factory(module, cli.STAGE_MODULES["mm"]["factories"])
    return cli._call_with_supported(factory, **ctx)


class _Geometry:
    """A generator that returns one stored geometry and offers candidates."""

    name = "stub"

    def __init__(self, start, candidates):
        self.start = start
        self.last_result = SimpleNamespace(candidates=[
            SimpleNamespace(ok=True, positions=P, start_label=label)
            for label, P in candidates
        ])

    def geometry_at(self, target, hint=None):
        return np.array(self.start, dtype=float)


class _Reference:
    name = "stub"

    def __init__(self, positions):
        self.positions = positions

    def optimize(self, target, positions):
        from parametrizani2.driver import ReferenceOutcome

        return ReferenceOutcome(ok=True, e_ref=0.0,
                                positions=np.array(self.positions, dtype=float),
                                angles=tuple(float(x) for x in target))


#: (node, candidate nodes): a target and two other nodes' MM geometries,
#: which the restraint drives to the target -- different starts, one target
CASES = ((6, (12, 30)), (18, (0, 24)), (24, (6, 33)))


def _compute(computer_mm, gt, node, others):
    from parametrizani2.driver import PointComputer

    geoms = gt.geometries
    geometry = _Geometry(geoms["geom_mm"][node],
                         [(f"n{j}", geoms["geom_mm"][j]) for j in others])
    pc = PointComputer(geometry, _Reference(geoms["geom_ref"][node]), computer_mm)
    target = tuple(float(x) for x in gt.arrays["target"][node])
    return pc.compute(int(gt.arrays["point_id"][node]), target), geometry


def test_all_available_gives_e_gaff2_the_starts_and_the_selection_of_e_mm():
    gt, prmtop = _butane()
    if gt is None:
        pytest.skip("butane grid or topology not in this checkout")
    ctx = _ctx(prmtop, gt, "all_available")
    zeroed = _engine(ctx)
    assert zeroed.accepts_extra_starts
    wrapped = cli._with_gaff2_twin(zeroed)
    assert isinstance(wrapped, cli._MMWithGaff2Twin)
    twin, reason = cli._twin_of(zeroed)
    assert twin is not None, reason
    assert twin.settings.mm_starts == "all_available"

    points = []
    multi = 0
    for node, others in CASES:
        point, geometry = _compute(wrapped, gt, node, others)
        assert point.ok, point.reason
        rec = point.meta["mm_" + cli.GAFF2_POINT_META_KEY]
        mm_labels = sorted(point.meta["mm_start_objectives"])
        # the same starts, by label, and as many of them
        assert rec["start_labels"] == mm_labels
        assert rec["n_starts_tried"] == point.meta["mm_n_starts_tried"]
        multi += int(rec["n_starts_tried"] > 1)

        # ... and the same call: an independent run on the same arguments
        target = point.target
        extra = [("reference", np.array(gt.geometries["geom_ref"][node], float))]
        extra += [(f"candidate:{c.start_label}", np.asarray(c.positions, float))
                  for c in geometry.last_result.candidates]
        again = twin.run(target, np.array(gt.geometries["geom_mm"][node], float),
                         extra_starts=extra)
        assert rec["e_gaff2"] == pytest.approx(float(again.e_mm), abs=1e-9)

        # ... which is the LOWEST restrained objective over those starts,
        # each minimised on its own: the selection E_MM gets
        singles = {}
        for label, P in [("generator", gt.geometries["geom_mm"][node])] + extra:
            r = twin.run(target, np.array(P, float))
            if r.ok and np.isfinite(r.e_total):
                singles[label] = r
        best = min(singles.values(), key=lambda r: r.e_total)
        assert rec["e_gaff2"] == pytest.approx(float(best.e_mm), abs=1e-6)
        points.append(point)
    assert multi == len(CASES), "the tiny case must actually multi-start"

    # the baseline reads exactly those records
    out = cli._compute_gaff2_baseline(points, ctx)
    assert out["protocol"] == cli.GAFF2_PROTOCOL_ALL_STARTS
    assert out["mm_starts"] == "all_available"
    assert not out["failed"]
    for p in points:
        assert out["by_point_id"][str(p.point_id)] == pytest.approx(
            p.meta["mm_gaff2"]["e_gaff2"], abs=0.0)


def test_a_point_without_the_same_start_record_fails_loudly():
    """Never a silent single-start fallback under ``all_available``."""
    gt, prmtop = _butane()
    if gt is None:
        pytest.skip("butane grid or topology not in this checkout")
    pts = gt.as_points(include_geometries=True)[:2]
    out = cli._compute_gaff2_baseline(pts, _ctx(prmtop, gt, "all_available"))
    assert not out["by_point_id"]
    assert len(out["failed"]) == 2
    assert all("no E_GAFF2 from the same starts" in r for r in out["failed"].values())


def test_the_single_start_default_is_unchanged():
    """``mm_starts = "single"`` (the default): no wrapper, the old protocol."""
    gt, prmtop = _butane()
    if gt is None:
        pytest.skip("butane grid or topology not in this checkout")
    ctx = _ctx(prmtop, gt, None)
    zeroed = _engine(ctx)
    assert zeroed.settings.mm_starts == "single"
    assert cli._with_gaff2_twin(zeroed) is zeroed
    pts = gt.as_points(include_geometries=True)[:2]
    out = cli._compute_gaff2_baseline(pts, ctx)
    assert out["protocol"] == cli.GAFF2_PROTOCOL
    assert "mm_starts" not in out
    twin, _ = cli._twin_of(zeroed)
    for p in pts:
        single = twin.run(p.target, np.asarray(p.geom_mm, float))
        assert out["by_point_id"][str(p.point_id)] == pytest.approx(
            float(single.e_mm), abs=1e-9)
