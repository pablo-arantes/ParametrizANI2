"""
Tests for the production chemistry layer: ``conformers``, ``reference``, ``mm``.

Backend-dependent tests carry both the ``needs_*`` marker and a skip condition,
so they select with ``-m needs_ml`` and skip cleanly when a backend is absent.

The two failure modes DESIGN.md 6 calls out - a diverging SHAKE leaving NaN
coordinates without raising, and a non-converged optimization returning a
plausible geometry with a wrong energy - are *constructed*, not mocked: a tiny
ASE calculator with NaN or with permanently large forces reproduces both
exactly, and needs no ML potential.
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


def _have(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # pragma: no cover
        return False


def _amber_bin():
    found = shutil.which("antechamber")
    if found:
        return os.path.dirname(found)
    candidate = os.path.dirname(sys.executable)
    return candidate if os.path.exists(os.path.join(candidate, "antechamber")) else None


HAVE = {
    "rdkit": _have("rdkit"),
    "openmm": _have("openmm"),
    "ase": _have("ase"),
    "ml": _have("torchani") and _have("ase"),
    "ambertools": _amber_bin() is not None,
}


#: the markers registered in ``pyproject.toml``; anything else gets the skip
#: condition only, so no test is silently mis-selected
REGISTERED_MARKERS = frozenset({"rdkit", "openmm", "ambertools", "ml"})


def chem(*names: str):
    """Apply the ``needs_<name>`` markers and their skip conditions."""
    marks = []
    for name in names:
        if name in REGISTERED_MARKERS:
            marks.append(getattr(pytest.mark, f"needs_{name}"))
        marks.append(
            pytest.mark.skipif(not HAVE[name], reason=f"{name} not available")
        )

    def decorate(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn

    return decorate


# --------------------------------------------------------------------------
# the benchmark-derived fixture: 1-butanol, d = 2
# --------------------------------------------------------------------------

#: the Phase 1 benchmark's headline system and its driven torsions
BUTANOL_SMILES = "CCCCO"
BUTANOL_DIHEDRALS = ((0, 1, 2, 3), (1, 2, 3, 4))
#: nodes of the benchmark's 15 deg grid, mutually >= 20 deg apart
BUTANOL_TARGETS = ((-75.0, 95.0), (60.0, -60.0), (165.0, 15.0))

#: one exocyclic + one endocyclic torsion of cyclohexylmethanol
RING_MIXED = ("OCC1CCCCC1", ((0, 1, 2, 3), (1, 2, 3, 4)))
#: two *adjacent endocyclic* torsions of the same 6-ring - the refused case
RING_BOTH = ("OCC1CCCCC1", ((2, 3, 4, 5), (3, 4, 5, 6)))


@pytest.fixture(scope="session")
def butanol_ctx():
    from parametrizani2.conformers import MoleculeContext
    from parametrizani2.types import DihedralSpec

    specs = [
        DihedralSpec(indices=BUTANOL_DIHEDRALS[0], name="C-C-C-C"),
        DihedralSpec(indices=BUTANOL_DIHEDRALS[1], name="C-C-C-O"),
    ]
    return MoleculeContext.from_specs(BUTANOL_SMILES, specs)


@pytest.fixture(scope="session")
def ring_mixed_setup(tmp_path_factory):
    """``(ctx, prep, inventory)`` for one exocyclic + one endocyclic torsion."""
    from parametrizani2 import topology as topo
    from parametrizani2.conformers import MoleculeContext
    from parametrizani2.types import DihedralSpec

    smiles, dihedrals = RING_MIXED
    specs = [
        DihedralSpec(indices=dihedrals[0], name="O-C-C-C(exo)"),
        DihedralSpec(indices=dihedrals[1], name="C-C-C-C(endo)"),
    ]
    work = tmp_path_factory.mktemp("ring_mixed_topology")
    prep = topo.prepare_molecule(smiles, str(work))
    inventory = topo.build_torsion_inventory(prep.topology, specs)
    return MoleculeContext.from_specs(smiles, specs), prep, inventory


@pytest.fixture(scope="session")
def butanol_topology(tmp_path_factory):
    """``(prep, inventory)`` from antechamber/parmchk2/tleap, built once."""
    from parametrizani2 import topology as topo
    from parametrizani2.types import DihedralSpec

    work = tmp_path_factory.mktemp("butanol_topology")
    prep = topo.prepare_molecule(BUTANOL_SMILES, str(work))
    specs = [
        DihedralSpec(indices=BUTANOL_DIHEDRALS[0], name="C-C-C-C"),
        DihedralSpec(indices=BUTANOL_DIHEDRALS[1], name="C-C-C-O"),
    ]
    inventory = topo.build_torsion_inventory(prep.topology, specs)
    return prep, inventory


# --------------------------------------------------------------------------
# tiny ASE calculators that construct the two silent-failure modes
# --------------------------------------------------------------------------


def _pathological_calculator(kind: str):
    """``'nan_forces'``, ``'nan_energy'`` or ``'stuck'``.

    ``'stuck'`` returns *per-atom varying* forces on purpose.  A uniform force
    is a rigid translation, which ``FixInternals`` projects away completely
    (measured: fmax 3e-15), so the optimizer would report convergence; varying
    forces survive the projection and nothing ever converges.
    """
    from ase.calculators.calculator import Calculator, all_changes

    class _Pathological(Calculator):
        implemented_properties = ["energy", "forces", "free_energy"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=None):
            super().calculate(
                atoms, list(properties), system_changes or all_changes
            )
            n = len(self.atoms)
            forces = np.zeros((n, 3))
            energy = 0.0
            if kind == "nan_forces":
                forces[:] = np.nan
            elif kind == "nan_energy":
                energy = float("nan")
            elif kind == "stuck":
                forces[:, 0] = np.arange(1, n + 1) * 1.0
                forces[:, 1] = -np.arange(1, n + 1) * 0.5
            else:  # pragma: no cover
                raise ValueError(kind)
            self.results["energy"] = energy
            self.results["free_energy"] = energy
            self.results["forces"] = forces

    return _Pathological


class _DivergingOptimizer:
    """An "optimizer" that reports success and leaves NaN coordinates behind.

    This is the DESIGN.md 6 silent-failure class, reproduced at its seam.  A
    diverging ``FixInternals`` SHAKE iteration does not raise: ASE emits
    ``RuntimeWarning: overflow encountered in square`` and carries on, the
    coordinates come back non-finite, and because ``nan > tol`` is ``False``
    the optimizer reports success.  Whether a given ASE build reaches that
    state through an overflow or through its ``did not converge`` branch is an
    ASE implementation detail; what must hold here is that *this* state - an
    apparently successful optimization with NaN coordinates - never produces an
    ``ok`` point.
    """

    def __init__(self, atoms):
        self.atoms = atoms

    def run(self, fmax=0.05, steps=None):
        positions = self.atoms.get_positions()
        positions[0] = np.nan
        self.atoms.set_positions(positions, apply_constraint=False)
        return True

    def get_number_of_steps(self):
        return 1


# ==========================================================================
# conformers.py
# ==========================================================================


@chem("rdkit")
def test_set_dihedral_leaves_the_other_torsions_alone(butanol_ctx):
    """DESIGN.md 4: setting one torsion must not move any other.

    The Phase 1 benchmark measured <= 1.1e-13 deg on every other bond, acyclic
    or in a ring, and <= 1.3e-15 A on bond lengths.  Torsions sharing the
    *same central bond* do move, by up to 180 deg, and must - which is why the
    ``shared`` design matrix's sibling columns are determined rather than free.
    """
    from rdkit.Chem import rdMolTransforms

    from parametrizani2.conformers import measure_quartets

    mol = butanol_ctx.mol
    quartets = []
    for bond in mol.GetBonds():
        j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        for i in (a.GetIdx() for a in mol.GetAtomWithIdx(j).GetNeighbors()):
            if i == k:
                continue
            for l in (a.GetIdx() for a in mol.GetAtomWithIdx(k).GetNeighbors()):
                if l in (j, i):
                    continue
                quartets.append((i, j, k, l))

    driven_bonds = {
        tuple(sorted((q[1], q[2]))) for q in butanol_ctx.dihedrals
    }
    before_positions = butanol_ctx.template_positions
    before = measure_quartets(before_positions, quartets)
    bonds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
    ]
    lengths_before = np.array(
        [np.linalg.norm(before_positions[i] - before_positions[j]) for i, j in bonds]
    )

    import rdkit.Chem as Chem

    work = Chem.Mol(mol)
    conf = work.GetConformer()
    rng = np.random.default_rng(7)
    targets = rng.uniform(-180, 180, size=len(butanol_ctx.dihedrals))
    for q, value in zip(butanol_ctx.dihedrals, targets):
        rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in q], float(value))

    after_positions = np.asarray(conf.GetPositions(), dtype=float)
    after = measure_quartets(after_positions, quartets)
    assert np.allclose(
        measure_quartets(after_positions, butanol_ctx.dihedrals), targets, atol=1e-9
    )

    moved_other_bond = 0.0
    for quartet, b, a in zip(quartets, before, after):
        if tuple(sorted((quartet[1], quartet[2]))) in driven_bonds:
            continue  # same central bond: these are *determined*, not free
        moved_other_bond = max(
            moved_other_bond, abs(float((a - b + 180.0) % 360.0 - 180.0))
        )
    assert moved_other_bond < 1e-9, f"other torsions moved by {moved_other_bond} deg"

    lengths_after = np.array(
        [np.linalg.norm(after_positions[i] - after_positions[j]) for i, j in bonds]
    )
    assert np.max(np.abs(lengths_after - lengths_before)) < 1e-12


@chem("rdkit")
def test_set_dihedral_refuses_a_ring_central_bond():
    """The fact v1's ring branch exists to work around."""
    from rdkit.Chem import rdMolTransforms

    from parametrizani2.conformers import MoleculeContext

    smiles, dihedrals = RING_MIXED
    ctx = MoleculeContext.from_smiles(smiles, dihedrals)
    assert ctx.ring_bond_flags == (False, True)
    conf = ctx.mol.GetConformer()
    with pytest.raises(Exception, match="ring"):
        rdMolTransforms.SetDihedralDeg(
            conf, *[int(i) for i in ctx.dihedrals[1]], 42.0
        )


@chem("rdkit")
def test_two_fitted_torsions_in_one_ring_are_refused():
    """DESIGN.md 11.3, confirmed on four independent lines of evidence."""
    from parametrizani2.conformers import (
        MoleculeContext,
        RingPolicyError,
        check_ring_policy,
        driven_ring_memberships,
        make_generator,
    )

    smiles, dihedrals = RING_BOTH
    ctx = MoleculeContext.from_smiles(smiles, dihedrals)
    assert ctx.ring_bond_flags == (True, True)
    memberships = driven_ring_memberships(ctx)
    assert any(len(v) >= 2 for v in memberships.values())

    with pytest.raises(RingPolicyError, match="two or more fitted torsions"):
        check_ring_policy(ctx)
    # strict=False never downgrades this one
    with pytest.raises(RingPolicyError):
        check_ring_policy(ctx, strict=False)
    # and the factory refuses before any compute is spent
    with pytest.raises(RingPolicyError):
        make_generator(ctx, settings=None, scorer=lambda t, p: 0.0)


@chem("rdkit")
def test_one_endocyclic_torsion_requires_warm_start_and_an_energy_cap():
    from parametrizani2.conformers import (
        MoleculeContext,
        RingPolicyError,
        check_ring_policy,
    )

    smiles, dihedrals = RING_MIXED
    ctx = MoleculeContext.from_smiles(smiles, dihedrals)
    with pytest.raises(RingPolicyError, match="warm-start"):
        check_ring_policy(ctx, has_warm_start=False, energy_cap=30.0)
    with pytest.raises(RingPolicyError, match="energy_cap"):
        check_ring_policy(ctx, has_warm_start=True, energy_cap=None)
    policy = check_ring_policy(ctx, has_warm_start=True, energy_cap=30.0)
    assert policy.endocyclic == (1,)
    assert policy.requires_warm_start and policy.requires_energy_cap
    assert policy.requires_prescan


@chem("rdkit")
def test_rotamer_discovery_reproduces_the_benchmark_choices(butanol_ctx):
    """The hidden variables, found rather than hand-listed.

    A methyl rotor's 120 deg period makes three of the four presets identical,
    so it is excluded by default; what remains is exactly the torsion the
    benchmark preset by hand on each system.
    """
    from parametrizani2.conformers import (
        MoleculeContext,
        discover_rotamers,
        nondriven_rotamer_torsions,
        recommended_n_starts,
    )

    assert nondriven_rotamer_torsions(butanol_ctx) == [(2, 3, 4, 14)]
    symmetric = [r for r in discover_rotamers(butanol_ctx) if r.symmetric]
    assert [r.indices for r in symmetric] == [(5, 0, 1, 2)]
    assert symmetric[0].period_deg == pytest.approx(120.0)

    ssd = MoleculeContext.from_smiles(
        "CCSSCO", ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5))
    )
    assert nondriven_rotamer_torsions(ssd) == [(3, 4, 5, 13)]

    assert recommended_n_starts(0) == 4
    assert recommended_n_starts(1) == 4
    assert recommended_n_starts(2) == 16
    assert recommended_n_starts(3, cap=8) == 8


@chem("rdkit")
def test_starts_differ_in_both_the_seed_and_the_rotamer_preset(butanol_ctx):
    from parametrizani2.conformers import (
        DEFAULT_N_STARTS,
        ROTAMER_PRESETS,
        build_starts,
        nondriven_rotamer_torsions,
    )

    rotamers = nondriven_rotamer_torsions(butanol_ctx)
    starts = build_starts(DEFAULT_N_STARTS, len(rotamers))
    assert len({s.seed for s in starts}) == DEFAULT_N_STARTS
    assert [s.presets[0] for s in starts] == list(ROTAMER_PRESETS)
    with pytest.raises(ValueError):
        build_starts(0, 1)


@chem("rdkit")
def test_the_generator_reaches_its_target_and_verifies_it(butanol_ctx):
    from parametrizani2.conformers import (
        ConformerSettings,
        RDKitSequentialGenerator,
        build_starts,
        nondriven_rotamer_torsions,
    )

    rotamers = nondriven_rotamer_torsions(butanol_ctx)
    settings = ConformerSettings()
    start = build_starts(1, len(rotamers))[0]
    gen = RDKitSequentialGenerator(butanol_ctx, start, settings, rotamers=rotamers)
    for target in BUTANOL_TARGETS:
        res = gen.generate(target)
        assert res.ok, res.reason
        assert res.max_err <= settings.resolved_tol_deg(butanol_ctx)
        # SetDihedralDeg itself is exact; only MMFF introduces any error
        assert res.max_err_after_set < 1e-6
        assert np.all(np.isfinite(res.positions))


@chem("rdkit")
def test_position_constraints_are_off_for_acyclic_and_on_for_rings(butanol_ctx):
    """v1's position constraints measurably hurt acyclic systems."""
    from parametrizani2.conformers import ConformerSettings, MoleculeContext

    settings = ConformerSettings()
    assert settings.resolved_position_constraints(butanol_ctx) == "off"
    smiles, dihedrals = RING_MIXED
    ring = MoleculeContext.from_smiles(smiles, dihedrals)
    assert settings.resolved_position_constraints(ring) == "ring_relaxed"
    with pytest.raises(ValueError):
        ConformerSettings(position_constraints="sometimes").resolved_position_constraints(
            butanol_ctx
        )


@chem("rdkit")
def test_multi_start_beats_single_start_and_picks_the_lowest_branch(butanol_ctx):
    """The decision of DESIGN.md 4.1, on the benchmark's own system.

    Scored on MMFF so the test needs no ML potential; the mechanism is the one
    the benchmark measured with ``E_ref`` - the non-driven hydroxyl rotamer is
    a hidden variable, so different starts land on different branches and a
    single start takes whichever it was handed.
    """
    from parametrizani2.conformers import (
        ConformerSettings,
        MultiStartGenerator,
        RDKitSequentialGenerator,
        build_starts,
        nondriven_rotamer_torsions,
    )

    settings = ConformerSettings(selection="mmff")
    rotamers = nondriven_rotamer_torsions(butanol_ctx)
    starts = build_starts(settings.n_starts, len(rotamers))
    members = [
        RDKitSequentialGenerator(butanol_ctx, s, settings, rotamers=rotamers)
        for s in starts
    ]
    multi = MultiStartGenerator(butanol_ctx, members, settings)

    spreads = []
    for target in BUTANOL_TARGETS:
        best = multi.generate(target)
        assert best.ok, best.reason
        singles = [m.generate(target) for m in members]
        scores = [
            multi.score_candidate(target, s.positions) for s in singles if s.ok
        ]
        assert scores, "no single start succeeded"
        # the multi-start result is the lowest branch any start found
        assert best.score == pytest.approx(min(scores), abs=1e-9)
        # and a single start is, in general, strictly worse
        assert best.score <= max(scores) + 1e-12
        spreads.append(max(scores) - min(scores))
        assert best.meta["n_usable"] == len(scores)

    # the whole point: the branch spread is larger than the 0.05 kcal/mol fit
    # tolerance, so which branch a single start happens to find matters
    assert max(spreads) > 0.05, (
        f"branch spreads {spreads} - the starts are not genuinely different"
    )


@chem("rdkit")
def test_multi_start_refuses_to_select_without_a_reference_scorer(butanol_ctx):
    """``selection='e_ref'`` is the validated policy and needs a scorer."""
    from parametrizani2.conformers import (
        ConformerSettings,
        MultiStartGenerator,
        RDKitSequentialGenerator,
        build_starts,
    )

    settings = ConformerSettings()
    member = RDKitSequentialGenerator(butanol_ctx, build_starts(1, 0)[0], settings)
    with pytest.raises(ValueError, match="scorer"):
        MultiStartGenerator(butanol_ctx, [member], settings, scorer=None)


@chem("rdkit")
def test_a_failed_generation_is_data_and_geometry_at_raises(butanol_ctx):
    """DESIGN.md 4.1 fallback 4: a logged ``ok=False``, never a retry loop."""
    from parametrizani2.conformers import (
        ConformerSettings,
        GeneratorFailure,
        MultiStartGenerator,
        RDKitSequentialGenerator,
        build_starts,
    )

    # an impossible tolerance makes every start fail for a knowable reason
    settings = ConformerSettings(selection="mmff", tol_deg=0.0)
    member = RDKitSequentialGenerator(butanol_ctx, build_starts(1, 0)[0], settings)
    res = member.generate(BUTANOL_TARGETS[0])
    assert not res.ok
    assert res.reason.startswith("gen_target_not_reached")
    with pytest.raises(GeneratorFailure) as excinfo:
        member.geometry_at(BUTANOL_TARGETS[0])
    assert excinfo.value.reason == res.reason

    multi = MultiStartGenerator(butanol_ctx, [member], settings)
    out = multi.generate(BUTANOL_TARGETS[0])
    assert not out.ok
    assert out.reason.startswith("gen_all_starts_failed")
    assert len(out.candidates) == 1


@chem("rdkit")
def test_chirality_is_compared_only_at_real_stereocentres_across_embeddings():
    """The trap that flagged 100% of points in the benchmark's first run.

    ETKDG may place a methyl's three hydrogens in either handedness, so the
    signed volume at a CH3 or CH2 carbon legitimately differs between
    independent embeddings.  Within one embedding every 4-coordinate atom is
    comparable, and that is what catches genuine umbrella inversion.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from parametrizani2.conformers import (
        MoleculeContext,
        compare_structures,
        fingerprint,
        potential_stereocenters,
    )

    ctx = MoleculeContext.from_smiles(BUTANOL_SMILES, BUTANOL_DIHEDRALS)
    assert potential_stereocenters(ctx.mol) == set(), "butanol has no stereocentre"

    flagged_all, flagged_stereo = 0, 0
    for seed in (11, 23, 37, 101, 211):
        other = Chem.Mol(ctx.mol)
        other.RemoveAllConformers()
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        assert AllChem.EmbedMolecule(other, params) == 0
        AllChem.MMFFOptimizeMolecule(other, maxIters=2000)
        positions = np.asarray(other.GetConformer().GetPositions(), dtype=float)
        if compare_structures(
            ctx.mol, positions, ctx.template_fingerprint, parity_atoms=None
        ).n_parity_flips:
            flagged_all += 1
        if "chirality_inversion" in ctx.check(positions).problems:
            flagged_stereo += 1
    assert flagged_all > 0, "the trap did not trigger; the test proves nothing"
    assert flagged_stereo == 0

    # the positive control: a mirrored geometry of a real stereocentre *is*
    # detected, so "no flips observed" is a meaningful statement
    chiral = MoleculeContext.from_smiles("C[C@@H](O)CC", ((0, 1, 3, 4),))
    assert chiral.stereocenters, "(R)-2-butanol should have a stereocentre"
    mirrored = chiral.template_positions * np.array([-1.0, 1.0, 1.0])
    diff = chiral.check(mirrored)
    assert diff.problems, "a mirror image must be flagged"


@chem("rdkit")
def test_ring_reachability_prescan_reports_the_unreachable_fraction():
    """Mandatory for endocyclic torsions; 8 of 24 points were unreachable."""
    from parametrizani2.conformers import (
        ConformerSettings,
        MoleculeContext,
        RDKitSequentialGenerator,
        build_starts,
        nondriven_rotamer_torsions,
        ring_reachability_prescan,
    )

    smiles, dihedrals = RING_MIXED
    ctx = MoleculeContext.from_smiles(smiles, dihedrals)
    settings = ConformerSettings(selection="mmff")
    rotamers = nondriven_rotamer_torsions(ctx)
    gen = RDKitSequentialGenerator(
        ctx, build_starts(1, len(rotamers))[0], settings, rotamers=rotamers
    )
    targets = [(a, b) for a in (-150.0, -30.0, 90.0) for b in (-120.0, 0.0, 120.0)]
    report = ring_reachability_prescan(gen, ctx, targets)
    assert report["n"] == len(targets)
    assert 0.0 <= report["fraction"] <= 1.0
    assert len(report["per_target"]) == len(targets)
    # a 6-ring is not reachable everywhere, and the reasons are named
    if report["n_reachable"] < report["n"]:
        assert report["reasons"]


# ==========================================================================
# reference.py
# ==========================================================================


@chem("ase")
def test_the_nan_tolerance_trap_itself():
    """``nan > tol`` is ``False``, so a tolerance test alone accepts NaN."""
    from parametrizani2.conformers import max_angle_error

    err = max_angle_error((float("nan"), 0.0), (0.0, 0.0))
    assert math.isnan(err)
    assert not (err > 1.0), "this is the trap: the comparison reads as success"
    assert not np.isfinite(err), "which is why the guard must test finiteness"


@chem("ase", "rdkit")
def test_non_finite_coordinates_fail_the_point(butanol_ctx):
    """A diverging SHAKE does not raise - it leaves NaN behind (DESIGN.md 6).

    The guard, at its seam: the optimization reports success and the
    coordinates are NaN.  Without the finiteness assertion the point would
    arrive with ``ok=True`` and a NaN energy, because ``nan > tol`` is
    ``False``.
    """
    from parametrizani2.reference import ReferenceOptimizer

    ref = ReferenceOptimizer(
        butanol_ctx,
        calculator_factory=_pathological_calculator("nan_energy"),
        check_structure=False,
        steps=3,
    )
    ref._build_optimizer = _DivergingOptimizer  # type: ignore[method-assign]
    start = butanol_ctx.template_positions
    target = butanol_ctx.measure(start)
    res = ref.run(target, start)
    assert not res.ok
    assert res.reason == "ref_geometry_not_finite", res.reason
    assert not math.isfinite(res.e_ref)


@chem("ase", "rdkit")
def test_nan_forces_never_produce_an_ok_point(butanol_ctx):
    """Whatever ASE does with NaN forces, the point must not come back ok."""
    from parametrizani2.reference import ReferenceOptimizer

    ref = ReferenceOptimizer(
        butanol_ctx,
        calculator_factory=_pathological_calculator("nan_forces"),
        check_structure=False,
        steps=3,
    )
    start = butanol_ctx.template_positions
    res = ref.run(butanol_ctx.measure(start), start)
    assert not res.ok
    assert res.reason.startswith("ref_"), res.reason
    assert not (math.isfinite(res.e_ref) and res.ok)


@chem("ase", "rdkit")
def test_non_finite_energy_fails_the_point(butanol_ctx):
    from parametrizani2.reference import ReferenceOptimizer

    ref = ReferenceOptimizer(
        butanol_ctx,
        calculator_factory=_pathological_calculator("nan_energy"),
        check_structure=False,
        steps=2,
    )
    start = butanol_ctx.template_positions
    res = ref.run(butanol_ctx.measure(start), start)
    assert not res.ok
    assert res.reason in ("ref_energy_not_finite", "ref_geometry_not_finite"), res.reason


@chem("ase", "rdkit")
def test_non_convergence_is_a_hard_failure(butanol_ctx):
    """At 45 deg on d=3 this exact condition hid an energy 62 kcal/mol too high.

    The geometry and the dihedrals were fine; only ``opt.run()`` returning
    ``False`` caught it, so a non-converged optimization can never be a usable
    point - not even with a warning.
    """
    from parametrizani2.reference import ReferenceOptimizer

    ref = ReferenceOptimizer(
        butanol_ctx,
        calculator_factory=_pathological_calculator("stuck"),
        check_structure=False,
        steps=2,
        fmax=0.01,
    )
    start = butanol_ctx.template_positions
    res = ref.run(butanol_ctx.measure(start), start)
    assert not res.ok
    assert res.reason.startswith("ref_not_converged"), res.reason
    assert res.converged is False
    # the trap: the dihedrals and the energy are perfectly plausible
    assert np.all(np.isfinite(res.positions))
    assert res.max_err < 1.0
    assert math.isfinite(res.e_ref)


@chem("ase", "rdkit")
def test_the_optimizer_refuses_to_pull(butanol_ctx):
    """``FixInternals`` cannot drive: the generator must land on the target."""
    from parametrizani2.reference import (
        DEFAULT_INPUT_TOL_DEG,
        ReferenceOptimizer,
        ReferencePullRangeError,
        pull_range_deg,
    )

    assert pull_range_deg(1) == 45.0
    assert pull_range_deg(2) == 45.0
    assert pull_range_deg(3) == 30.0
    assert pull_range_deg(5) == 30.0

    ref = ReferenceOptimizer(
        butanol_ctx,
        calculator_factory=_pathological_calculator("stuck"),
        check_structure=False,
        steps=1,
    )
    start = butanol_ctx.template_positions
    here = np.asarray(butanol_ctx.measure(start), dtype=float)

    # far outside the pull range: a contract violation, so it raises
    with pytest.raises(ReferencePullRangeError, match="pull range"):
        ref.run(here + 90.0, start)

    # inside the pull range but outside the generator's contract: a failed
    # point with a reason, because the generator did not land on the target
    offset = 0.5 * (DEFAULT_INPUT_TOL_DEG + pull_range_deg(2))
    res = ref.run(here + offset, start)
    assert not res.ok
    assert res.reason.startswith("ref_input_off_target"), res.reason
    assert res.input_offset_deg == pytest.approx(offset, abs=1e-6)

    # and a tolerance above the measured pull range is refused outright
    with pytest.raises(ValueError, match="pull range"):
        ReferenceOptimizer(butanol_ctx, input_tol_deg=60.0)


@chem("ase", "rdkit")
def test_the_reference_memo_makes_multi_start_cost_n_starts(butanol_ctx):
    from parametrizani2.reference import ReferenceOptimizer

    ref = ReferenceOptimizer(
        butanol_ctx,
        calculator_factory=_pathological_calculator("stuck"),
        check_structure=False,
        steps=1,
    )
    start = butanol_ctx.template_positions
    target = butanol_ctx.measure(start)
    assert ref.cached_result(target, start) is None
    first = ref.run(target, start)
    assert ref.cached_result(target, start) is first
    assert ref.run(target, start) is first
    # a different geometry is a different key
    assert ref.cached_result(target, start + 0.01) is None


def test_backend_selection_follows_v1():
    from parametrizani2.reference import (
        SUPPORTED_BACKENDS,
        TORCHANI_MODELS,
        normalize_backend,
    )

    # v1's own method strings and aliases
    assert normalize_backend("torchani") == "torchani"
    assert normalize_backend("ani2x") == "ani2x"
    assert normalize_backend("GFN2xTB") == "gfn2xtb"
    assert normalize_backend("wb97m-d3") == "wb97m_d3"
    assert normalize_backend("MACE") == "mace"
    assert TORCHANI_MODELS["torchani"] == "ANI2x"
    for name in ("aimnet2", "b97_3c", "mace", "xtb", "gfn2xtb"):
        assert name in SUPPORTED_BACKENDS
    with pytest.raises(ValueError, match="unsupported reference backend"):
        normalize_backend("dft")


@chem("ml", "rdkit")
@pytest.mark.slow
def test_ani2x_constrained_optimization_holds_all_d_and_records_instances(
    butanol_ctx, butanol_topology
):
    """The real backend: energy, achieved angles, and *every* instance angle."""
    from parametrizani2.conformers import (
        ConformerSettings,
        RDKitSequentialGenerator,
        build_starts,
    )
    from parametrizani2.reference import ReferenceOptimizer

    _prep, inventory = butanol_topology
    instances = [i.indices for i in inventory.instances]
    ref = ReferenceOptimizer(butanol_ctx, instances=instances)
    gen = RDKitSequentialGenerator(
        butanol_ctx, build_starts(1, 0)[0], ConformerSettings()
    )
    target = BUTANOL_TARGETS[0]
    start = gen.geometry_at(target)
    res = ref.run(target, start)
    assert res.ok, res.reason
    assert res.converged
    # when FixInternals converges it holds every dihedral to ~1e-8 deg
    assert res.max_err < 1e-5
    assert math.isfinite(res.e_ref)
    assert len(res.angles_instances) == len(instances)
    assert all(math.isfinite(v) for v in res.angles_instances.values())
    assert res.backend == "ani2x"


# ==========================================================================
# mm.py
# ==========================================================================


@chem("openmm", "ambertools", "rdkit")
def test_the_zeroed_set_equals_topology_zero_targets(butanol_ctx, butanol_topology):
    """DESIGN.md 6.1: the most important invariant in the project.

    ``mm.py`` must zero exactly what ``topology.update_frcmod`` will zero, or
    ``E_MM`` is missing energy the force field still contains and the fitted
    series silently absorbs the difference.
    """
    from parametrizani2.mm import RestrainedMinimizer

    prep, inventory = butanol_topology
    mm = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)

    expected = set(inventory.zero_targets(inventory.driven_quartet_keys))
    assert set(mm.zeroed_quartet_keys) == expected
    assert set(mm.expected_zero_targets()) == expected
    assert mm.zeroing.checked
    # stated per term, not per key: both central bonds are c3-c3, so every
    # torsion about any c3-c3 bond goes, and only the three about the c3-oh
    # bond survive
    assert mm.zeroing.n_zeroed_terms == mm.zeroing.n_terms_on_zero_targets
    assert mm.zeroing.n_zeroed_terms < mm.zeroing.n_torsion_terms
    assert mm.zeroing.driven_bond_keys == ("c3-c3",)
    assert not mm.zeroing.missing_from_force_field


@chem("openmm", "ambertools", "rdkit")
def test_index_level_zeroing_is_detected_as_a_mismatch(butanol_ctx, butanol_topology):
    """v1's narrower behaviour cannot satisfy the invariant, and says so.

    Index-level zeroing happens to hit the same *quartet keys* on 1-butanol,
    which is why the check is stated per term: the torsions about the
    ``C0-C1`` bond carry zeroed keys and keep their GAFF terms.
    """
    from parametrizani2.mm import RestrainedMinimizer, ZeroingMismatchError

    prep, inventory = butanol_topology
    with pytest.raises(ZeroingMismatchError, match="DESIGN.md 6.1"):
        RestrainedMinimizer(
            prep.prmtop, inventory=inventory, ctx=butanol_ctx, zeroing="atom_indices"
        )
    warned = RestrainedMinimizer(
        prep.prmtop,
        inventory=inventory,
        ctx=butanol_ctx,
        zeroing="atom_indices",
        on_zeroing_mismatch="warn",
    )
    assert warned.zeroing.n_zeroed_terms < warned.zeroing.n_terms_on_zero_targets


@chem("openmm", "ambertools", "rdkit")
def test_the_system_has_no_constraints(butanol_ctx, butanol_topology):
    """Deviation 2 from v1: ``constraints=None``, not ``HBonds``."""
    from parametrizani2.mm import RestrainedMinimizer

    prep, inventory = butanol_topology
    mm = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)
    assert mm.simulation.system.getNumConstraints() == 0


@chem("openmm", "ambertools", "rdkit")
def test_the_restraint_energy_is_excluded_from_e_mm(butanol_ctx, butanol_topology):
    """Deviation 1 from v1, verified against the analytic restraint energy."""
    from parametrizani2.conformers import (
        ConformerSettings,
        RDKitSequentialGenerator,
        build_starts,
    )
    from parametrizani2.mm import KJ_PER_KCAL, RestrainedMinimizer

    prep, inventory = butanol_topology
    mm = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)
    gen = RDKitSequentialGenerator(
        butanol_ctx, build_starts(1, 0)[0], ConformerSettings()
    )

    saw_a_penalty = False
    for target in BUTANOL_TARGETS:
        start = gen.geometry_at(target)
        res = mm.run(target, start)
        assert res.ok, res.reason
        assert res.e_mm == pytest.approx(res.e_total - res.e_restraint, abs=1e-9)
        assert res.e_restraint >= -1e-12

        # the restraint is k*(1-cos(theta-theta0)) on each driven torsion;
        # recomputing it from the achieved angles proves the force group
        # bookkeeping, not just the subtraction
        analytic = sum(
            mm.settings.force_constant_kj
            * (1.0 - math.cos(math.radians(float(a) - float(t))))
            for a, t in zip(res.angles, target)
        ) / KJ_PER_KCAL
        assert res.e_restraint == pytest.approx(analytic, abs=1e-6)
        saw_a_penalty = saw_a_penalty or res.e_restraint > 1e-6
    assert saw_a_penalty, "no point was strained; the test proves nothing"


@chem("openmm", "ambertools", "rdkit")
def test_zeroing_changes_the_energy_and_the_full_surface_is_available(
    butanol_ctx, butanol_topology
):
    from parametrizani2.conformers import (
        ConformerSettings,
        RDKitSequentialGenerator,
        build_starts,
    )
    from parametrizani2.mm import MMConfigurationError, RestrainedMinimizer

    prep, inventory = butanol_topology
    zeroed = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)
    full = RestrainedMinimizer(
        prep.prmtop, inventory=inventory, ctx=butanol_ctx, zero_driven=False
    )
    assert full.zeroing.n_zeroed_terms == 0
    gen = RDKitSequentialGenerator(
        butanol_ctx, build_starts(1, 0)[0], ConformerSettings()
    )
    target = BUTANOL_TARGETS[1]
    start = gen.geometry_at(target)
    a = zeroed.run(target, start)
    b = full.run(target, start)
    assert a.ok and b.ok
    assert abs(a.e_mm - b.e_mm) > 1e-3

    # driving must happen on the full surface, never on the flattened one
    with pytest.raises(MMConfigurationError, match="full GAFF surface"):
        zeroed.drive(start, a.angles, target)
    positions, angles, n_steps = full.drive(
        start, a.angles, (float(target[0]) + 45.0, float(target[1])), max_step_deg=15.0
    )
    assert n_steps == 3
    assert np.all(np.isfinite(positions))
    assert len(angles) == 2


@chem("openmm", "ambertools", "rdkit")
def test_achieved_angles_are_recorded_for_every_instance(
    butanol_ctx, butanol_topology
):
    """``angle_source='mm'`` needs the angle the MM energy was evaluated at."""
    from parametrizani2.conformers import (
        ConformerSettings,
        RDKitSequentialGenerator,
        build_starts,
    )
    from parametrizani2.mm import RestrainedMinimizer

    prep, inventory = butanol_topology
    mm = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)
    gen = RDKitSequentialGenerator(
        butanol_ctx, build_starts(1, 0)[0], ConformerSettings()
    )
    target = BUTANOL_TARGETS[0]
    res = mm.run(target, gen.geometry_at(target))
    assert res.ok, res.reason
    assert len(res.angles_instances) == len(inventory.instances)
    assert all(math.isfinite(v) for v in res.angles_instances.values())

    # the driven instances' recorded angles must equal the driven angles
    for k, quartet in enumerate(butanol_ctx.dihedrals):
        canonical = min(tuple(quartet), tuple(reversed(tuple(quartet))))
        matches = [
            i
            for i, inst in enumerate(inventory.instances)
            if min(inst.indices, tuple(reversed(inst.indices))) == canonical
        ]
        assert matches
        recorded = res.angles_instances[matches[0]]
        assert abs(abs(recorded) - abs(res.angles[k])) < 1e-6

    # and the restrained minimum does NOT sit on the requested angle: the
    # measured median miss is 0.17-0.36 deg, which is why a 1 deg tolerance
    # would reject correct points
    assert res.max_err > 0.0
    assert res.max_err <= mm.settings.angle_tol_deg


@chem("openmm", "ambertools", "rdkit")
def test_the_mm_angle_tolerance_is_not_one_degree():
    from parametrizani2.mm import DEFAULT_ANGLE_TOL_DEG, MMSettings

    assert DEFAULT_ANGLE_TOL_DEG > 4.7, (
        "the ring p95 miss is 4.7 deg and every one of those points is correct"
    )
    assert MMSettings().angle_tol_deg == DEFAULT_ANGLE_TOL_DEG
    with pytest.raises(ValueError, match="mm_mode"):
        MMSettings(mm_mode="single-point")
    with pytest.raises(ValueError, match="zeroing"):
        MMSettings(zeroing="types")


@chem("ml", "openmm", "ambertools", "rdkit")
@pytest.mark.slow
def test_single_point_at_reference_mode(butanol_ctx, butanol_topology):
    """DESIGN.md 11.1 option (ii): implemented, documented, not the default."""
    from parametrizani2.conformers import (
        ConformerSettings,
        RDKitSequentialGenerator,
        build_starts,
    )
    from parametrizani2.mm import MMConfigurationError, RestrainedMinimizer
    from parametrizani2.reference import ReferenceOptimizer

    prep, inventory = butanol_topology
    instances = [i.indices for i in inventory.instances]
    ref = ReferenceOptimizer(butanol_ctx, instances=instances)
    relaxed = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)
    single = RestrainedMinimizer(
        prep.prmtop,
        inventory=inventory,
        ctx=butanol_ctx,
        mm_mode="single_point_at_reference",
        reference=ref,
    )
    gen = RDKitSequentialGenerator(
        butanol_ctx, build_starts(1, 0)[0], ConformerSettings()
    )
    target = BUTANOL_TARGETS[0]
    start = gen.geometry_at(target)

    # without the reference result there is nothing to evaluate at, and the
    # minimizer says so instead of using the wrong geometry
    with pytest.raises(MMConfigurationError, match="no memoized result"):
        single.run(target, start)

    ref_res = ref.run(target, start)
    assert ref_res.ok, ref_res.reason
    out = single.run(target, start)
    assert out.ok, out.reason
    assert np.allclose(out.positions, ref_res.positions, atol=1e-6)
    relaxed_out = relaxed.run(target, start)
    assert relaxed_out.ok
    # off an MM minimum, so strictly higher
    assert out.e_mm > relaxed_out.e_mm
    assert single.settings.mm_mode == "single_point_at_reference"
    assert relaxed.settings.mm_mode == "relaxed"


@chem("openmm", "ambertools", "rdkit")
def test_a_reordered_topology_is_refused(butanol_ctx, butanol_topology):
    from parametrizani2.mm import MMError, RestrainedMinimizer, read_prmtop_atom_types

    prep, inventory = butanol_topology
    types = read_prmtop_atom_types(prep.prmtop)
    assert types == list(inventory.topology.atom_types)
    scrambled = list(reversed(types))
    with pytest.raises(MMError, match="atom types"):
        RestrainedMinimizer(
            prep.prmtop,
            inventory=inventory,
            ctx=butanol_ctx,
            atom_types=scrambled,
        )


# ==========================================================================
# the ring path: warm start as an extra member
# ==========================================================================


@chem("openmm", "ambertools", "rdkit")
def test_the_zeroing_invariant_also_holds_on_a_ring_molecule(ring_mixed_setup):
    from parametrizani2.mm import RestrainedMinimizer

    ctx, prep, inventory = ring_mixed_setup
    mm = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=ctx)
    assert set(mm.zeroed_quartet_keys) == set(
        inventory.zero_targets(inventory.driven_quartet_keys)
    )
    # two distinct central type bonds here (c3-c6 exocyclic, c6-c6 endocyclic)
    assert len(mm.zeroing.driven_bond_keys) == 2
    assert mm.zeroing.n_zeroed_terms == mm.zeroing.n_terms_on_zero_targets


@chem("openmm", "ambertools", "rdkit")
def test_warm_start_is_an_extra_member_never_a_replacement(ring_mixed_setup):
    """DESIGN.md 4.1 fallback 3, and the mandatory ring requirements."""
    from parametrizani2.conformers import ConformerSettings, make_generator
    from parametrizani2.mm import RestrainedMinimizer

    ctx, prep, inventory = ring_mixed_setup
    full = RestrainedMinimizer(
        prep.prmtop, inventory=inventory, ctx=ctx, zero_driven=False
    )
    settings = ConformerSettings(selection="mmff", energy_cap=30.0)
    gen = make_generator(ctx, settings=settings, mm_driver=full)

    # the warm start is appended to the RDKit set, not substituted for it
    assert len(gen.members) == settings.n_starts + 1
    assert gen.members[-1].name.startswith("warm-start")
    assert all(m.name.startswith("rdkit") for m in gen.members[:-1])

    class _Hint:
        def __init__(self, target, positions):
            self.target = target
            self.positions = positions

    start = ctx.template_positions
    hint = _Hint(tuple(ctx.measure(start)), start)
    target = (90.0, 60.0)

    with_hint = gen.generate(target, hint)
    assert with_hint.ok, with_hint.reason
    assert with_hint.meta["n_usable"] == len(gen.members)

    # with no neighbour to depart from, the warm member fails and the point
    # still succeeds from the fresh embeddings
    without = gen.generate(target, None)
    assert without.ok, without.reason
    assert "gen_no_anchor" in without.meta["member_reasons"]
    assert without.meta["n_usable"] == settings.n_starts


@chem("openmm", "ambertools", "rdkit")
def test_the_two_twist_modes_agree_and_v1s_ase_bug_is_not_reproduced(ring_mixed_setup):
    """The benchmark found ``mm`` and ``rdkit`` indistinguishable (0.001-0.01).

    v1's third variant - ``ase.Atoms.set_dihedral`` with no ``mask``, which
    moves **only atom 4** and leaves its substituents behind, stretching bonds
    by 5-31% - is a bug and is deliberately not a supported mode.
    """
    from parametrizani2.conformers import ConformerSettings, WarmStartGenerator
    from parametrizani2.mm import RestrainedMinimizer

    ctx, prep, inventory = ring_mixed_setup
    full = RestrainedMinimizer(
        prep.prmtop, inventory=inventory, ctx=ctx, zero_driven=False
    )

    class _Hint:
        def __init__(self, target, positions):
            self.target = target
            self.positions = positions

    start = ctx.template_positions
    hint = _Hint(tuple(ctx.measure(start)), start)
    target = (90.0, 60.0)
    errors = {}
    for mode in ("mm", "rdkit"):
        settings = ConformerSettings(selection="mmff", twist_mode=mode)
        res = WarmStartGenerator(ctx, full, settings).generate(target, hint)
        assert res.ok, res.reason
        # 15 deg steps from 145 deg away
        assert res.meta["n_twist_steps"] >= 8
        errors[mode] = res.max_err
    assert abs(errors["mm"] - errors["rdkit"]) < 1.0

    with pytest.raises(ValueError, match="ase_a4"):
        WarmStartGenerator(ctx, full, ConformerSettings(twist_mode="ase_a4"))


# ==========================================================================
# the three stages together
# ==========================================================================


@chem("ml", "openmm", "ambertools", "rdkit")
@pytest.mark.slow
def test_a_complete_point_end_to_end_on_butanol_d2(
    butanol_ctx, butanol_topology, tmp_path
):
    """generate -> constrained reference opt -> restrained MM, via the driver.

    This is the whole chemistry layer wired the way a production run wires it:
    the multi-start generator selects on the reference energy, the reference
    optimizer memoizes so the point costs ``n_starts`` optimizations rather
    than ``n_starts + 1``, and the MM side zeroes exactly
    ``topology.zero_targets``.
    """
    from parametrizani2.conformers import make_generator
    from parametrizani2.driver import PointComputer
    from parametrizani2.mm import RestrainedMinimizer
    from parametrizani2.reference import ReferenceOptimizer

    prep, inventory = butanol_topology
    instances = [i.indices for i in inventory.instances]
    ref = ReferenceOptimizer(butanol_ctx, instances=instances)
    generator = make_generator(butanol_ctx, scorer=ref.score)
    mm = RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=butanol_ctx)
    computer = PointComputer(generator, ref, mm)

    n_optimizations = {"n": 0}
    original = ref.run

    def counting_run(target, positions, **kwargs):
        if ref.cached_result(target, positions) is None:
            n_optimizations["n"] += 1
        return original(target, positions, **kwargs)

    ref.run = counting_run  # type: ignore[method-assign]

    point = computer.compute(0, BUTANOL_TARGETS[0])
    assert point.ok, point.reason
    assert point.e_ref is not None and math.isfinite(point.e_ref)
    assert point.e_mm is not None and math.isfinite(point.e_mm)
    assert point.delta is not None
    assert point.e_mm_restraint is not None and point.e_mm_restraint >= 0.0
    assert point.geom_ref is not None and np.all(np.isfinite(point.geom_ref))
    assert point.geom_mm is not None and np.all(np.isfinite(point.geom_mm))

    # the driven angles are held to ~1e-8 on the reference side and a few
    # tenths of a degree off on the MM side, by construction
    assert np.max(np.abs(np.asarray(point.angles_ref) - np.asarray(BUTANOL_TARGETS[0]))) < 1e-5
    mm_err = np.max(
        np.abs(np.asarray(point.angles_mm) - np.asarray(BUTANOL_TARGETS[0]))
    )
    assert 0.0 < mm_err < mm.settings.angle_tol_deg

    # every torsion instance, which is what the shared design matrix consumes
    assert point.angles_instances is not None
    assert len(point.angles_instances) == len(inventory.instances)
    assert set(point.angles_instances) == set(range(len(inventory.instances)))
    assert all(math.isfinite(v) for v in point.angles_instances.values())
    # the reference side's instance angles travel in meta, because
    # driver.ReferenceOutcome has no field for them and driver.py is frozen
    assert len(point.meta["ref_angles_instances"]) == len(inventory.instances)

    assert n_optimizations["n"] == generator.settings.n_starts, (
        "the memo should make a multi-start point cost exactly n_starts "
        "reference optimizations"
    )
    assert point.meta["mm_zeroing_checked"] is True
    assert set(point.meta["mm_zeroed_quartet_keys"]) == set(
        inventory.zero_targets(inventory.driven_quartet_keys)
    )

    # and it survives the store, which is where the fit reads it from.
    # ``meta`` is JSON-encoded with stringified dict keys, so the reference
    # side's instance angles are a list keyed by position.
    from parametrizani2.store import PointStore

    store = PointStore.create(
        str(tmp_path / "store"), natoms=len(butanol_ctx.numbers)
    )
    store.append(point)
    reloaded = PointStore.open(str(tmp_path / "store")).points[0]
    assert reloaded.ok
    assert set(reloaded.angles_instances) == set(range(len(inventory.instances)))
    assert isinstance(reloaded.meta["ref_angles_instances"], list)
    assert len(reloaded.meta["ref_angles_instances"]) == len(inventory.instances)
    assert reloaded.e_mm == pytest.approx(point.e_mm)
