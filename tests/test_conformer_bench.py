"""Unit tests for the conformer-generation benchmark.

Backend-dependent tests are marked so they skip cleanly:
``needs_rdkit``, ``needs_openmm``, ``needs_ambertools``, ``needs_ml``.
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")


def _have(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


HAVE_RDKIT = _have("rdkit")
HAVE_OPENMM = _have("openmm")
HAVE_ML = _have("torchani") and _have("ase")


def _amber_bin():
    if shutil.which("antechamber"):
        return os.path.dirname(shutil.which("antechamber"))
    cand = os.path.dirname(sys.executable)
    return cand if os.path.exists(os.path.join(cand, "antechamber")) else None


HAVE_AMBER = _amber_bin() is not None

needs_rdkit = pytest.mark.skipif(not HAVE_RDKIT, reason="RDKit not available")
needs_openmm = pytest.mark.skipif(not HAVE_OPENMM, reason="OpenMM not available")
needs_ml = pytest.mark.skipif(not HAVE_ML, reason="TorchANI/ASE not available")
needs_amber = pytest.mark.skipif(not HAVE_AMBER, reason="AmberTools not available")


# --------------------------------------------------------------------------
# geometry: pure numpy
# --------------------------------------------------------------------------


def test_dihedral_of_a_known_geometry():
    from benchmarks.conformer_bench.geometry import dihedral_deg

    # cis (0 deg) and trans (180 deg) arrangements about the y axis
    P = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert abs(dihedral_deg(P, (0, 1, 2, 3)) - 0.0) < 1e-9
    P[3] = [-1.0, 0.0, 0.0]
    assert abs(abs(dihedral_deg(P, (0, 1, 2, 3))) - 180.0) < 1e-9
    P[3] = [0.0, 0.0, 1.0]
    assert abs(abs(dihedral_deg(P, (0, 1, 2, 3))) - 90.0) < 1e-9


def test_angle_error_wraps_across_the_branch_cut():
    from benchmarks.conformer_bench.geometry import angle_error, max_angle_error

    assert max_angle_error((179.0,), (-179.0,)) == pytest.approx(2.0)
    assert np.allclose(angle_error((-180.0, 0.0), (180.0, 0.0)), [0.0, 0.0])


def test_nan_angles_are_not_silently_accepted():
    """A diverging FixInternals SHAKE iteration leaves NaN coordinates without
    raising, and ``nan > tol`` is False.  The guard must reject such a point."""
    from benchmarks.conformer_bench.geometry import dihedral_deg, max_angle_error

    P = np.array([[np.nan, 0.0, 0.0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 0, 0]])
    assert math.isnan(dihedral_deg(P, (0, 1, 2, 3)))
    assert math.isnan(max_angle_error((float("nan"),), (0.0,)))
    assert not (max_angle_error((float("nan"),), (0.0,)) > 1.0)


def test_nearest_neighbour_distance_grows_with_d():
    from benchmarks.conformer_bench.probes import nearest_neighbour_distances

    r1 = nearest_neighbour_distances(1, n_points=(60,), n_rep=200, seed=1)[0]
    r3 = nearest_neighbour_distances(3, n_points=(60,), n_rep=200, seed=1)[0]
    # this is the whole reason the 1D adiabatic scan does not transfer to n-D
    assert r3["maxcomp_mean"] > 5.0 * r1["maxcomp_mean"]


# --------------------------------------------------------------------------
# the SetDihedralDeg question
# --------------------------------------------------------------------------


@needs_rdkit
def test_dihedral_measurement_agrees_with_rdkit():
    from rdkit.Chem import rdMolTransforms

    from benchmarks.conformer_bench.geometry import dihedral_deg
    from benchmarks.conformer_bench.systems import SYSTEMS

    m = SYSTEMS["butanol"].mol(embed_seed=11)
    conf = m.GetConformer()
    P = conf.GetPositions()
    for q in SYSTEMS["butanol"].dihedral_indices:
        assert dihedral_deg(P, q) == pytest.approx(
            rdMolTransforms.GetDihedralDeg(conf, *q), abs=1e-9
        )


@needs_rdkit
def test_set_dihedral_leaves_other_acyclic_torsions_untouched():
    """The claim DESIGN section 4 says must be verified rather than assumed."""
    from benchmarks.conformer_bench.probes import verify_set_dihedral
    from benchmarks.conformer_bench.systems import SYSTEMS

    rep = verify_set_dihedral(SYSTEMS["ssdisulfide"], n_trials=3, seed=5)
    assert rep.max_change_other_bond_acyclic < 1e-9
    assert rep.max_change_other_driven < 1e-9
    assert rep.max_bond_length_change < 1e-9
    assert rep.max_target_error < 1e-9
    # torsions sharing the central bond are rigidly coupled and *must* move
    assert rep.max_change_same_bond > 1.0
    # and the sequential application is order independent
    assert rep.max_order_spread_angle < 1e-9


@needs_rdkit
def test_set_dihedral_refuses_ring_bonds():
    from benchmarks.conformer_bench.probes import verify_set_dihedral
    from benchmarks.conformer_bench.systems import SYSTEMS

    rep = verify_set_dihedral(SYSTEMS["ring_both"], n_trials=1, seed=0)
    assert rep.ring_exceptions
    assert any("must not belong to a ring" in m for m in rep.ring_exceptions)


# --------------------------------------------------------------------------
# strategies
# --------------------------------------------------------------------------


@needs_rdkit
def test_rdkit_sequential_hits_the_target():
    from benchmarks.conformer_bench.strategies import RdkitSequential
    from benchmarks.conformer_bench.systems import SYSTEMS

    s = SYSTEMS["ssdisulfide"]
    g = RdkitSequential(s, seed=3)
    r = g((-75.0, 95.0, -30.0))
    assert r.ok, r.reason
    assert r.max_err_after_set < 1e-9      # exact before MMFF
    assert r.max_err < 1.0                 # held by the MMFF torsion constraints


@needs_rdkit
def test_ring_systems_are_flagged_as_ring_torsions():
    from benchmarks.conformer_bench.systems import SYSTEMS

    specs = SYSTEMS["ring_mixed"].specs()
    assert [sp.in_ring for sp in specs] == [False, True]
    assert all(sp.in_ring for sp in SYSTEMS["ring_both"].specs())


@needs_rdkit
def test_stereocentre_restriction_avoids_false_chirality_alarms():
    """Independent ETKDG embeddings legitimately disagree on the handedness of
    a methyl group; only genuine stereocentres may be compared."""
    from benchmarks.conformer_bench.geometry import (compare_structures, fingerprint,
                                                     potential_stereocenters)
    from benchmarks.conformer_bench.systems import SYSTEMS

    s = SYSTEMS["butanol"]
    a = s.mol(embed_seed=1)
    b = s.mol(embed_seed=12345)
    fp = fingerprint(a, a.GetConformer().GetPositions())
    stereo = potential_stereocenters(a)
    assert stereo == set()                 # 1-butanol has none
    d = compare_structures(a, b.GetConformer().GetPositions(), fp, parity_atoms=stereo)
    assert "chirality_inversion" not in d.problems


# --------------------------------------------------------------------------
# reference optimization
# --------------------------------------------------------------------------


@needs_ml
@needs_rdkit
@pytest.mark.slow
def test_fixinternals_holds_all_d_dihedrals():
    from rdkit.Chem import rdMolTransforms

    from benchmarks.conformer_bench.geometry import dihedrals_deg
    from benchmarks.conformer_bench.reference import ReferenceOptimizer
    from benchmarks.conformer_bench.systems import SYSTEMS

    s = SYSTEMS["butanol"]
    m = s.mol(embed_seed=7)
    conf = m.GetConformer()
    target = (-75.0, 95.0)
    for q, t in zip(s.dihedral_indices, target):
        rdMolTransforms.SetDihedralDeg(conf, *q, float(t))
    ro = ReferenceOptimizer(s.dihedral_indices, n_threads=2)
    r = ro.run([a.GetAtomicNum() for a in m.GetAtoms()], conf.GetPositions(), target)
    assert r.ok, r.reason
    assert r.max_err < 1e-6                # FixInternals is exact when it converges
    assert len(r.angles) == 2


@needs_ml
@needs_rdkit
@pytest.mark.slow
def test_reference_optimizer_cannot_drive_a_far_target():
    """Documents the constraint that forces a real conformer generator: the
    reference optimizer must be *handed* a geometry already at the target."""
    from benchmarks.conformer_bench.geometry import dihedrals_deg
    from benchmarks.conformer_bench.reference import ReferenceOptimizer
    from benchmarks.conformer_bench.systems import SYSTEMS
    from parametrizani2.types import wrap_deg

    s = SYSTEMS["butanol"]
    m = s.mol(embed_seed=7)
    P = m.GetConformer().GetPositions()
    start = dihedrals_deg(P, s.dihedral_indices)
    # 150 deg away from where the geometry actually is, in every torsion
    far = tuple(float(x) for x in wrap_deg(np.asarray(start) + 150.0))
    ro = ReferenceOptimizer(s.dihedral_indices, n_threads=2)
    r = ro.run([a.GetAtomicNum() for a in m.GetAtoms()], P, far)
    assert not r.ok, f"expected failure, got {r.angles} for target {far}"
    assert r.reason in ("constraint_shake_failed", "ref_not_converged",
                        "target_not_reached", "ref_geometry_not_finite",
                        "ref_angle_undefined")


# --------------------------------------------------------------------------
# MM side
# --------------------------------------------------------------------------


@needs_openmm
@needs_amber
@needs_rdkit
@pytest.mark.slow
def test_mm_subtracts_the_restraint_energy_and_zeroes_all_central_bonds(tmp_path):
    from rdkit.Chem import rdMolTransforms

    from benchmarks.conformer_bench.mm import RestrainedMinimizer
    from benchmarks.conformer_bench.systems import SYSTEMS, build_topology

    s = SYSTEMS["butanol"]
    top = build_topology(s, str(tmp_path / "top"))
    m = s.mol(embed_seed=11)
    conf = m.GetConformer()
    target = (-75.0, 95.0)
    for q, t in zip(s.dihedral_indices, target):
        rdMolTransforms.SetDihedralDeg(conf, *q, float(t))

    mz = RestrainedMinimizer(top.prmtop, s.dihedral_indices, zero_driven=True)
    # both central bonds carry several torsion terms, all must be zeroed
    assert mz.n_zeroed >= 9
    r = mz.minimize(conf.GetPositions(), target, tol_deg=5.0)
    assert r.ok, r.reason
    # deviation 1 from v1: the restraint penalty is removed from E_MM
    assert r.e_restraint_kcal >= 0.0
    assert r.e_kcal == pytest.approx(r.e_total_kcal - r.e_restraint_kcal, abs=1e-9)

    mf = RestrainedMinimizer(top.prmtop, s.dihedral_indices, zero_driven=False)
    assert mf.n_zeroed == 0
    # zeroing the driven torsions must change the energy of the same geometry
    rf = mf.minimize(conf.GetPositions(), target, tol_deg=5.0)
    assert abs(rf.e_kcal - r.e_kcal) > 1e-3


@needs_openmm
@needs_amber
@needs_rdkit
@pytest.mark.slow
def test_mm_system_has_no_constraints(tmp_path):
    """Deviation 2 from v1: constraints=None, not HBonds."""
    from benchmarks.conformer_bench.mm import RestrainedMinimizer
    from benchmarks.conformer_bench.systems import SYSTEMS, build_topology

    s = SYSTEMS["butanol"]
    top = build_topology(s, str(tmp_path / "top"))
    mz = RestrainedMinimizer(top.prmtop, s.dihedral_indices)
    assert mz.simulation.system.getNumConstraints() == 0


@needs_openmm
@needs_amber
@needs_rdkit
@pytest.mark.slow
def test_drive_takes_small_steps(tmp_path):
    from benchmarks.conformer_bench.mm import RestrainedMinimizer
    from benchmarks.conformer_bench.geometry import dihedrals_deg, max_angle_error
    from benchmarks.conformer_bench.systems import SYSTEMS, build_topology

    s = SYSTEMS["butanol"]
    top = build_topology(s, str(tmp_path / "top"))
    m = s.mol(embed_seed=11)
    P = m.GetConformer().GetPositions()
    start = dihedrals_deg(P, s.dihedral_indices)
    mf = RestrainedMinimizer(top.prmtop, s.dihedral_indices, zero_driven=False)
    target = (float(start[0]) + 90.0, float(start[1]) - 45.0)
    P2, ang, nsteps = mf.drive(P, start, target, max_step_deg=15.0)
    assert nsteps == math.ceil(90.0 / 15.0)
    assert max_angle_error(ang, target) < 5.0


# --------------------------------------------------------------------------
# topology consistency: the thing that silently ruins everything
# --------------------------------------------------------------------------


@needs_amber
@needs_rdkit
@pytest.mark.slow
def test_topology_preserves_rdkit_atom_order(tmp_path):
    from benchmarks.conformer_bench.systems import SYSTEMS, build_topology

    for name in ("butanol", "ssdisulfide"):
        s = SYSTEMS[name]
        top = build_topology(s, str(tmp_path / name))
        rd = tuple(a.GetSymbol() for a in s.mol(embed_seed=None, mmff=False).GetAtoms())
        assert top.elements == rd
        assert len(top.atom_types) == len(rd)
