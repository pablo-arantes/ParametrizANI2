"""``mm.MMSettings.mm_starts``: which starts the relaxed MM side is minimised from.

Production minimised the MM side of every point from **one** start: the
geometry the multi-start generator chose for its *reference* energy
(``driver.PointComputer.compute``).  The other generator candidates and the
reference-relaxed geometry were computed and thrown away, so wherever a
coordinate nothing drives has two MM basins the point could keep the higher
one -- the defect ``benchmarks/ground_truth/branch_consistent_emm.py`` fixed
on the grids.  ``mm_starts = "all_available"`` minimises from every one of
those starts and keeps the lowest restrained objective.

What is pinned here:

* the default is still ``"single"``, and on that path the driver hands the
  engine exactly what it handed it before and the engine records nothing new;
* ``"all_available"`` returns **exactly** the lowest of the per-start
  minimisations (same OpenMM CPU context, so each start reproduces bit for
  bit), with ties going to the generator's start;
* ``"single_point_at_reference"`` ignores extra starts, since it minimises
  nothing;
* the driver passes the reference-relaxed geometry and every usable
  generator candidate, labelled, and only to an engine that asks for them.

The measurement that decides the default is
``benchmarks/validation/mm_starts_production.py`` ->
``reports/data/mm_starts_production.json``.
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


def test_the_default_is_single_and_the_choices_are_closed():
    from parametrizani2.mm import DEFAULT_MM_STARTS, MM_STARTS_CHOICES, MMSettings

    assert DEFAULT_MM_STARTS == "single"
    assert MMSettings().mm_starts == "single"
    assert MM_STARTS_CHOICES == ("single", "all_available")
    with pytest.raises(ValueError, match="mm_starts"):
        MMSettings(mm_starts="lowest")


# --------------------------------------------------------------------------
# the engine, on the committed 1-butanol system
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def butanol():
    pytest.importorskip("openmm")
    pytest.importorskip("rdkit")
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("the cached 1-butanol topology is not in this checkout")
    gt = load_ground_truth("butanol", with_geometries=True)
    return sysinfo, gt


def _minimizer(sysinfo, gt, **kw):
    from parametrizani2.mm import MMSettings, RestrainedMinimizer

    return RestrainedMinimizer(
        sysinfo.prmtop, inventory=sysinfo.inventory, ctx=gt.molecule_context(),
        settings=MMSettings(**kw),
    )


def _hydroxyl_flipped(gt, P, by_deg):
    """``P`` with the C-C-O-H rotamer turned by ``by_deg`` (another basin)."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
    from rdkit.Geometry import Point3D

    mol = Chem.Mol(gt.molecule_context().mol)
    conf = mol.GetConformer()
    for a in range(P.shape[0]):
        conf.SetAtomPosition(a, Point3D(*[float(x) for x in P[a]]))
    # C2-C3-O4-H: the hydroxyl hydrogen is the last atom bonded to O4
    o = mol.GetAtomWithIdx(4)
    h = [n.GetIdx() for n in o.GetNeighbors() if n.GetSymbol() == "H"][0]
    q = (2, 3, 4, h)
    rdMolTransforms.SetDihedralDeg(
        conf, *q, rdMolTransforms.GetDihedralDeg(conf, *q) + by_deg)
    return np.asarray(conf.GetPositions(), dtype=float)


#: grid nodes to try; each gives three genuinely different starts
NODES = (0, 100, 250, 400)


@pytest.mark.parametrize("node", NODES)
def test_all_available_returns_exactly_the_lowest_start(butanol, node):
    sysinfo, gt = butanol
    tgt = tuple(float(x) for x in gt.arrays["target"][node])
    P = np.asarray(gt.geometries["geom_mm"][node], dtype=float)
    starts = [("generator", P),
              ("flip+120", _hydroxyl_flipped(gt, P, 120.0)),
              ("flip-120", _hydroxyl_flipped(gt, P, -120.0))]

    single = _minimizer(sysinfo, gt)
    one = {lab: single.run(tgt, Q) for lab, Q in starts}
    assert all(r.ok for r in one.values())
    # the default path takes no notice of extra starts beyond saying so
    ignored = single.run(tgt, P, extra_starts=starts[1:])
    assert ignored.e_total == one["generator"].e_total
    assert ignored.meta["n_extra_starts_ignored"] == 2
    assert "mm_starts" not in one["generator"].meta  # nothing new by default

    multi = _minimizer(sysinfo, gt, mm_starts="all_available")
    assert multi.accepts_extra_starts and not single.accepts_extra_starts
    best = multi.run(tgt, P, extra_starts=starts[1:])
    lowest = min(one.items(), key=lambda kv: (kv[1].e_total,
                                              [s[0] for s in starts].index(kv[0])))
    assert best.ok
    assert best.e_total == lowest[1].e_total
    assert best.e_mm == lowest[1].e_mm
    assert best.meta["selected_start"] == lowest[0]
    assert best.meta["n_starts_tried"] == 3
    assert best.meta["objective_gain_over_generator"] == pytest.approx(
        one["generator"].e_total - lowest[1].e_total, abs=0.0)
    assert best.e_total <= one["generator"].e_total


def test_identical_extra_starts_are_not_minimised_twice(butanol):
    sysinfo, gt = butanol
    P = np.asarray(gt.geometries["geom_mm"][0], dtype=float)
    tgt = tuple(float(x) for x in gt.arrays["target"][0])
    multi = _minimizer(sysinfo, gt, mm_starts="all_available")
    res = multi.run(tgt, P, extra_starts=[("same", P.copy()), ("none", None)])
    assert res.meta["n_starts_tried"] == 1
    assert res.meta["selected_start"] == "generator"


def test_single_point_at_reference_ignores_extra_starts(butanol):
    sysinfo, gt = butanol
    P = np.asarray(gt.geometries["geom_ref"][0], dtype=float)
    tgt = tuple(float(x) for x in gt.arrays["target"][0])
    sp = _minimizer(sysinfo, gt, mm_mode="single_point_at_reference",
                    mm_starts="all_available")
    assert not sp.accepts_extra_starts
    res = sp.run(tgt, P, reference_positions=P,
                 extra_starts=[("x", _hydroxyl_flipped(gt, P, 120.0))])
    assert res.meta["n_starts_tried"] == 1
    assert res.meta["n_extra_starts_ignored"] == 1
    # the geometry that comes back is the one that went in (to the A->nm->A
    # unit round trip)
    np.testing.assert_allclose(res.positions, P, rtol=0, atol=1e-12)


# --------------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------------


class _Geometry:
    name = "fake-multistart"

    def __init__(self):
        a = np.zeros((3, 3))
        b = np.ones((3, 3))
        bad = SimpleNamespace(ok=False, positions=None, start_label="bad")
        self.last_result = SimpleNamespace(
            meta={}, candidates=[
                SimpleNamespace(ok=True, positions=a, start_label="s0"),
                bad,
                SimpleNamespace(ok=True, positions=b, start_label="s2"),
            ])
        self._chosen = a

    def geometry_at(self, target, hint=None):
        return self._chosen


class _Reference:
    name = "fake-ref"

    def optimize(self, target, positions):
        from parametrizani2.driver import ReferenceOutcome

        return ReferenceOutcome(ok=True, e_ref=-1.0, angles=tuple(target),
                                positions=np.full((3, 3), 2.0))


class _MM:
    name = "fake-mm"

    def __init__(self, accepts):
        self.accepts = accepts
        self.calls = []

    @property
    def accepts_extra_starts(self):
        return self.accepts

    def minimize(self, target, positions, **kw):
        from parametrizani2.driver import MMOutcome

        self.calls.append(kw)
        return MMOutcome(ok=True, e_mm=0.0, e_restraint=0.0, positions=positions,
                         angles=tuple(target))


class _MMNoAttribute:
    """The old protocol: no attribute, two positional arguments, no kwargs."""

    name = "fake-mm-old"

    def minimize(self, target, positions):
        from parametrizani2.driver import MMOutcome

        return MMOutcome(ok=True, e_mm=0.0, e_restraint=0.0, positions=positions,
                         angles=tuple(target))


def test_the_driver_passes_every_available_start_when_asked():
    from parametrizani2.driver import PointComputer

    mm = _MM(accepts=True)
    p = PointComputer(_Geometry(), _Reference(), mm).compute(0, (10.0, 20.0))
    assert p.ok
    (kw,) = mm.calls
    labels = [lab for lab, _P in kw["extra_starts"]]
    assert labels == ["reference", "candidate:s0", "candidate:s2"]
    np.testing.assert_array_equal(kw["extra_starts"][0][1], np.full((3, 3), 2.0))


def test_the_driver_passes_nothing_new_by_default():
    from parametrizani2.driver import PointComputer

    mm = _MM(accepts=False)
    assert PointComputer(_Geometry(), _Reference(), mm).compute(0, (10.0, 20.0)).ok
    assert mm.calls == [{}]
    # and an engine that predates the attribute is called exactly as before
    old = PointComputer(_Geometry(), _Reference(), _MMNoAttribute())
    assert old.compute(0, (10.0, 20.0)).ok
