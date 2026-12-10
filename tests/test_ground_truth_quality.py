"""Ground-truth grid quality invariants (pre-audit item 5).

Four families of check, all cheap and all free of any reference calculation,
so they can run on every commit:

**indexing / periodicity** -- the stored rows are exactly the ``n**d`` nodes
of the torus, each once, in C order, with nothing at ``+180``; and the
surface is not discontinuous across the ``+-180`` seam.

**the non-driven rotamer invariant** -- the one that would have caught the
defect this item exists for.  A ``d``-dimensional relaxed scan integrates out
every torsion it does not drive, so the branch of those *hidden* coordinates
is decided by the starting geometry.  The superseded grids were produced by
twisting **one** cached conformer to every node, which froze the hydroxyl
rotamer at a single value across the whole grid (butanol C-C-O-H at -59.9 deg
at all 576 nodes, ccssco S-C-O-H at -175.8 deg at all 5,832) and biased every
stored ``E_ref`` upward by a target-dependent amount larger than the
full-grid-fit floor those grids are used to measure.  The invariant needs no
energy: *the measured non-driven torsions must not be confined to one basin.*

**loader integrity** -- the shipped topology exists, its GAFF2 atom types
match the ones recorded inside the grid, and both torsion-instance lists
(atom-index level, which the NPZ stores, and atom-type level, which the force
field zeroes) are shipped and self-consistent.

**provenance** -- the shipped grid records a multi-start strategy and its
``n_starts``, and the superseded single-start grid is still present for
comparison.

Everything skips cleanly when the optional pieces are missing: the grids
themselves are committed, but RDKit is needed for the rotamer invariant and
the legacy grids are only there after the rebuild.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

GT_DIR = os.path.join(REPO, "benchmarks", "ground_truth")
LEGACY_DIR = os.path.join(GT_DIR, "singlestart")
TOPOLOGY_DIR = os.path.join(GT_DIR, "topology")

pytestmark = pytest.mark.skipif(
    not os.path.isdir(GT_DIR),
    reason="benchmarks/ground_truth is not importable (not shipped in a wheel)",
)


def _grids():
    from benchmarks.ground_truth.loader import available

    return available(GT_DIR)


def _rdkit_or_skip():
    pytest.importorskip("rdkit", reason="the rotamer invariant needs RDKit")


def _load(name, **kw):
    from benchmarks.ground_truth.loader import load_ground_truth

    return load_ground_truth(name, root=GT_DIR, **kw)


# ==========================================================================
# indexing and periodicity
# ==========================================================================


@pytest.mark.parametrize("name", _grids())
def test_grid_is_a_complete_torus(name):
    """Every node of ``n**d`` present exactly once, nothing at +180."""
    from benchmarks.ground_truth.surface_checks import grid_index

    gt = _load(name)
    idx = grid_index(gt)
    assert idx["stored_rows"] == idx["expected_nodes"]
    assert idx["n_distinct_nodes"] == idx["expected_nodes"]
    assert idx["n_duplicated_nodes"] == 0
    assert idx["n_missing_nodes"] == 0
    assert idx["complete"] is True
    # the grid stops at 180 - step because +180 IS -180; a node at +180 would
    # be a duplicate of the first one under wrapping
    assert idx["any_node_at_plus_180"] is False
    # every stored angle sits exactly on a node
    assert idx["max_offset_from_node_deg"] == pytest.approx(0.0, abs=1e-9)
    # the reshape used by every slice plot and by the smoothness check
    assert idx["rows_in_c_order"] is True


@pytest.mark.parametrize("name", _grids())
def test_surface_is_periodic_at_the_seam(name):
    """The wrap seam is no rougher than the interior of the same surface.

    The torus is closed by construction, so this is a continuity test: if the
    scan were not actually periodic, the ``n-1 -> 0`` step would stand out
    against the ``n-1`` interior steps.  Allowing the seam up to 3x the
    interior p95 is generous; measured ratios are 0.2-0.6.
    """
    from benchmarks.ground_truth.surface_checks import (
        as_cube,
        grid_index,
        neighbour_differences,
    )

    gt = _load(name)
    idx = grid_index(gt)
    for key in ("e_ref", "e_mm", "delta"):
        nd = neighbour_differences(as_cube(gt, key, idx))
        bulk_p95 = nd["bulk"]["p95"]
        seam_max = nd["seam"]["max"]
        assert np.isfinite(bulk_p95) and bulk_p95 > 0
        assert seam_max <= 3.0 * bulk_p95, (
            f"{name}/{key}: the +-180 seam jumps {seam_max:.3f} kcal/mol, more "
            f"than 3x the interior p95 of {bulk_p95:.3f} -- the surface is not "
            "periodic"
        )


#: ``E(-phi) = E(phi)`` must hold to this RMS, in kcal/mol, OR to this
#: fraction of the surface's own energy range, whichever is larger.  Measured:
#: butane 0.0000 (exact), multi-start butanol 0.0075; the superseded
#: single-start grids give 0.80 (butanol) and 1.27 (ccssco).
MIRROR_RMS_LIMIT_KCAL = 0.15
MIRROR_RMS_LIMIT_FRACTION = 0.01


@pytest.mark.parametrize("name", _grids())
def test_surface_respects_the_mirror_symmetry(name):
    """``E(-phi_1..-phi_d) == E(phi_1..phi_d)`` on an achiral molecule.

    All three grid molecules are achiral with no stereocentre, so reflecting
    every driven dihedral maps the molecule to its mirror image: a different
    conformer with *exactly* the same energy.  A relaxed scan must therefore
    be mirror-symmetric, and this holds node-for-node on the grid because the
    mirror of node ``k`` is node ``(n - k) mod n``.

    This is the cheapest possible detector for a **frozen hidden coordinate**:
    a non-driven rotamer pinned at one value is not reflected when the driven
    angles are, so the projected surface loses the symmetry.  It uses nothing
    but the stored energies -- no geometries, no RDKit, no reference
    calculation.  The test is skipped if the molecule has a stereocentre,
    where the symmetry does not apply.
    """
    from benchmarks.ground_truth.surface_checks import (
        as_cube,
        grid_index,
        mirror_symmetry,
    )

    pytest.importorskip("rdkit", reason="the stereocentre guard needs RDKit")
    from parametrizani2.conformers import potential_stereocenters

    gt = _load(name)
    if potential_stereocenters(gt.molecule_context().mol):
        pytest.skip(f"{name} has a stereocentre; the mirror symmetry does not apply")
    idx = grid_index(gt)
    ms = mirror_symmetry(as_cube(gt, "e_ref", idx))
    limit = max(
        MIRROR_RMS_LIMIT_KCAL, MIRROR_RMS_LIMIT_FRACTION * ms["energy_range"]
    )
    assert ms["rms"] <= limit, (
        f"{name}: E_ref breaks the mirror symmetry of an achiral molecule by "
        f"{ms['rms']:.4f} kcal/mol RMS (max {ms['max_abs']:.3f}, limit "
        f"{limit:.4f}). The usual cause is a non-driven rotamer frozen across "
        "the grid: the driven angles get reflected but the hidden one does "
        "not. See pre-audit item 5."
    )


@pytest.mark.skipif(
    not os.path.isdir(LEGACY_DIR),
    reason="the superseded single-start grids are not in this checkout",
)
@pytest.mark.parametrize("name", ["butanol", "ccssco"])
def test_the_mirror_guard_fails_on_the_old_grids(name):
    """The mirror guard must reject the grids it was written to reject."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.surface_checks import (
        as_cube,
        grid_index,
        mirror_symmetry,
    )

    old = load_ground_truth(name, variant="singlestart")
    idx = grid_index(old)
    ms = mirror_symmetry(as_cube(old, "e_ref", idx))
    limit = max(
        MIRROR_RMS_LIMIT_KCAL, MIRROR_RMS_LIMIT_FRACTION * ms["energy_range"]
    )
    assert ms["rms"] > limit, (
        f"the single-start {name} grid was expected to break the mirror "
        f"symmetry, but its RMS is {ms['rms']:.4f} against a limit of {limit:.4f}"
    )


def test_mirror_symmetry_is_exact_for_a_symmetric_surface():
    """A unit check of the estimator itself, independent of any grid."""
    from benchmarks.ground_truth.surface_checks import mirror_symmetry

    n = 12
    phi = np.radians(-180.0 + np.arange(n) * (360.0 / n))
    # a pure cosine series is mirror symmetric by construction
    sym = np.add.outer(np.cos(3 * phi), 0.5 * np.cos(phi))
    assert mirror_symmetry(sym)["rms"] == pytest.approx(0.0, abs=1e-12)
    # adding any sine content breaks it, and the estimator must see that
    asym = sym + np.add.outer(np.sin(phi), np.zeros(n))
    assert mirror_symmetry(asym)["rms"] > 0.5


# ==========================================================================
# the non-driven rotamer invariant
# ==========================================================================

#: A hidden rotamer that stays in one basin across the whole grid means the
#: grid was built by twisting a single cached conformer.  The limit is loose
#: on purpose, and this guard is **weaker than the mirror-symmetry one above**:
#: see :func:`test_rotamer_coverage_guard_power_is_limited` for its measured
#: power, which is real on butanol (0.938) and absent on ccssco (0.655).
MAX_BIN_FRACTION_LIMIT = 0.90


@pytest.mark.parametrize("name", _grids())
def test_nondriven_rotamers_are_not_confined_to_one_basin(name):
    """The hidden coordinates must not sit in one basin across the whole grid.

    The second guard for pre-audit item 5, and like the first it needs no
    reference calculation -- only torsions measured on the geometries the grid
    already ships.
    """
    _rdkit_or_skip()
    gt = _load(name, with_geometries=True)
    coverage = gt.nondriven_rotamer_coverage(source="ref", n_bins=3)
    if not coverage:
        pytest.skip(f"{name} has no non-driven rotamer to freeze")
    for row in coverage:
        assert row["n"] > 0
        assert row["n_bins_occupied"] >= 2
        assert row["max_bin_fraction"] <= MAX_BIN_FRACTION_LIMIT, (
            f"{name}: non-driven rotamer {tuple(row['quartet'])} is in one "
            f"basin at {100 * row['max_bin_fraction']:.1f}% of nodes "
            f"(bins {row['bin_counts']}). The grid was probably built by "
            "twisting a single cached conformer, which freezes the hidden "
            "coordinate and biases E_ref upward by a target-dependent amount. "
            "Generate with conformers.make_generator (multi-start)."
        )


@pytest.mark.skipif(
    not os.path.isdir(LEGACY_DIR),
    reason="the superseded single-start grids are not in this checkout",
)
def test_the_rotamer_guard_fails_on_the_old_butanol_grid():
    """The guard above must reject at least the grid it was written for."""
    _rdkit_or_skip()
    from benchmarks.ground_truth.loader import load_ground_truth

    old = load_ground_truth("butanol", variant="singlestart", with_geometries=True)
    coverage = old.nondriven_rotamer_coverage(source="ref", n_bins=3)
    assert coverage
    assert any(
        row["max_bin_fraction"] > MAX_BIN_FRACTION_LIMIT for row in coverage
    ), (
        "the single-start butanol grid was expected to show a confined hidden "
        f"rotamer, but the coverage is {coverage}"
    )


@pytest.mark.skipif(
    not os.path.isdir(LEGACY_DIR),
    reason="the superseded single-start grids are not in this checkout",
)
def test_rotamer_coverage_guard_power_is_limited():
    """Record, as a test, that this guard is the weaker of the two.

    The frozen quantity is the generator's *input*; the reference
    optimization then relaxes the rotamer and can hop a basin, which masks
    the freeze.  Measured on the superseded grids: butanol ends up 93.8% in
    one basin (caught), but ccssco only 65.5% (**not** caught) even though
    ccssco is by far the more biased grid -- its steep surface pushes the
    hydroxyl around.  The mirror-symmetry guard catches both (0.80 and 1.27
    kcal/mol RMS), which is why it is the primary one.  This test pins the
    limitation so nobody later mistakes this guard for sufficient.
    """
    _rdkit_or_skip()
    from benchmarks.ground_truth.loader import load_ground_truth

    old = load_ground_truth("ccssco", variant="singlestart", with_geometries=True)
    coverage = old.nondriven_rotamer_coverage(source="ref", n_bins=3)
    assert coverage
    assert all(
        row["max_bin_fraction"] <= MAX_BIN_FRACTION_LIMIT for row in coverage
    ), (
        "the ccssco rotamer coverage now exceeds the limit; if that is a real "
        "improvement in the estimator, update this test and say so -- but do "
        "not quietly rely on this guard for d=3"
    )


# ==========================================================================
# loader integrity: the shipped topology and the two instance lists
# ==========================================================================


@pytest.mark.parametrize("name", _grids())
def test_grid_ships_its_topology(name):
    """``E_MM`` is a GAFF2 energy; without the prmtop it is unverifiable."""
    from benchmarks.ground_truth.loader import prmtop_path, topology_paths

    path = prmtop_path(name)
    assert os.path.isfile(path) and os.path.getsize(path) > 0
    paths = topology_paths(name)
    assert {"prmtop", "mol2", "frcmod"} <= set(paths)


@pytest.mark.parametrize("name", _grids())
def test_shipped_topology_matches_the_grid(name):
    """The shipped prmtop must be the one the grid's energies were computed on."""
    from parametrizani2.mm import read_prmtop_atom_types

    from benchmarks.ground_truth.loader import prmtop_path

    gt = _load(name)
    got = [str(t) for t in read_prmtop_atom_types(prmtop_path(name))]
    want = [str(t) for t in gt.meta["atom_types"]]
    assert got == want, (
        f"{name}: the shipped prmtop's GAFF2 atom types differ from the ones "
        f"recorded in the grid.\n  grid  : {want}\n  prmtop: {got}"
    )


@pytest.mark.parametrize("name", _grids())
def test_both_instance_lists_are_shipped_and_consistent(name):
    """Index-level (what the NPZ stores) and type-level (what gets zeroed).

    ``reports/SUMMARY.md`` limitation 6: the two differ (27 vs 18 torsions on
    butanol), and the NPZ only carried the smaller one.  Both are shipped now,
    and the index-level list must be exactly what the NPZ stores.
    """
    from benchmarks.ground_truth.loader import instance_lists

    gt = _load(name)
    info = instance_lists(name)
    stored = [tuple(int(i) for i in q) for q in gt.meta["instances"]]
    shipped = [tuple(int(i) for i in q) for q in info["index_level"]]
    assert shipped == stored
    assert info["n_index_level"] == len(stored)
    # the type-level set can only be larger or equal: it is the index-level
    # set plus the instances that share the central *type* bond
    assert info["n_type_level"] >= info["n_index_level"]
    assert info["n_type_level"] <= info["n_all_proper_torsions"]
    # every index-level instance is also a type-level one
    type_level = {
        tuple(int(i) for i in row["indices"]) for row in info["type_level"]
    }
    for q in stored:
        assert q in type_level or tuple(reversed(q)) in type_level
    assert info["atom_types"] == [str(t) for t in gt.meta["atom_types"]]


def test_butanol_reproduces_the_known_instance_count_mismatch():
    """The documented 18 vs 27 on butanol, as a pinned number."""
    from benchmarks.ground_truth.loader import instance_lists

    if "butanol" not in _grids():
        pytest.skip("no butanol grid")
    info = instance_lists("butanol")
    assert info["n_index_level"] == 18
    assert info["n_type_level"] == 27
    assert info["n_type_level_not_in_index_level"] == 9
    # all nine extras are methyl torsions on the non-driven terminal C-C bond,
    # which is why the defect was harmless: a 3-fold symmetric methyl's terms
    # sum to a constant
    extra = [r for r in info["type_level"] if not r["in_index_level"]]
    assert len(extra) == 9
    assert all(r["quartet_key"] in ("c3-c3-c3-hc", "hc-c3-c3-hc") for r in extra)


# ==========================================================================
# instance keying: the columns must say which quartet they are
# ==========================================================================


@pytest.mark.parametrize("name", _grids())
def test_grid_states_the_quartet_of_every_instance_column(name):
    """``instance_quartets`` exists, is well formed, and matches the columns."""
    gt = _load(name)
    q = gt.instance_quartets()
    assert q.ndim == 2 and q.shape[1] == 4
    n_cols = int(np.asarray(gt.arrays["angles_instances_mm"]).shape[1])
    assert q.shape[0] == n_cols
    assert q.shape[0] == len(gt.meta["instances"])
    assert int(gt.meta["n_instances"]) == q.shape[0]
    assert gt.meta["instance_level"] == "atom_index"
    natoms = int(gt.meta["natoms"])
    for row in q:
        assert len(set(int(x) for x in row)) == 4
        assert all(0 <= int(x) < natoms for x in row)
    # no two columns are the same dihedral, up to reversal
    canon = {min(tuple(int(x) for x in r), tuple(reversed([int(x) for x in r]))) for r in q}
    assert len(canon) == q.shape[0]
    # and every driven dihedral is addressable by quartet
    for quad in gt.meta["dihedrals"]:
        assert 0 <= gt.instance_column(quad) < n_cols


@pytest.mark.parametrize("name", _grids())
def test_instance_quartets_reproduce_the_stored_angles(name):
    """The pairing is **correct**, not merely present.

    This is the test that matters. Measuring the quartet named in column ``j``
    on the stored ``geom_mm`` must give back the angle stored in column ``j``.
    A permuted or mislabelled instance list -- the DESIGN 5.2 failure mode,
    which raises the true full-grid RMSE by tens of kcal/mol while leaving the
    training RMSE untouched -- fails here immediately, because the geometry
    cannot be permuted along with the labels.
    """
    _rdkit_or_skip()
    from parametrizani2.topology import measure_dihedrals

    gt = _load(name, with_geometries=True)
    q = [tuple(int(x) for x in row) for row in gt.instance_quartets()]
    stored = np.asarray(gt.arrays["angles_instances_mm"], dtype=float)
    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    usable = np.flatnonzero(gt.mask())
    assert usable.size > 0
    # a seeded handful of nodes is enough: a keying error is global, not local
    rng = np.random.default_rng(20261124)
    pick = rng.choice(usable, size=min(12, usable.size), replace=False)
    worst = 0.0
    for i in pick:
        measured = measure_dihedrals(geoms[i], q)
        for j, (m, s) in enumerate(zip(measured, stored[i])):
            if not (np.isfinite(m) and np.isfinite(s)):
                continue
            err = abs((m - s + 180.0) % 360.0 - 180.0)
            worst = max(worst, err)
            assert err < 0.5, (
                f"{name}: instance column {j} is labelled {q[j]}, but that "
                f"quartet measures {m:.3f} deg on the stored geometry of node "
                f"{i} while the column holds {s:.3f} deg. The instance keying "
                "is wrong (DESIGN 5.2)."
            )
    assert worst < 0.5


@pytest.mark.skipif(
    not os.path.isfile(
        os.path.join(GT_DIR, "butanol_emm_typelevel.npz")
    ),
    reason="the type-level E_MM sidecar is not in this checkout",
)
@pytest.mark.parametrize("name", _grids())
def test_type_level_sidecar_columns_line_up_with_the_grid(name):
    """The sidecar's instance columns must mean the same thing as the grid's."""
    from benchmarks.ground_truth.loader import load_ground_truth

    side_path = os.path.join(GT_DIR, f"{name}_emm_typelevel.npz")
    if not os.path.isfile(side_path):
        pytest.skip(f"no sidecar for {name}")
    base = load_ground_truth(name, root=GT_DIR)
    typed = load_ground_truth(name, root=GT_DIR, zeroing="type")
    assert np.array_equal(base.instance_quartets(), typed.instance_quartets())
    assert typed.meta["zeroing"] == "atom_types"
    assert base.meta["zeroing"] == "atom_index"
    # the substituted surface carries its own failures rather than inheriting
    assert int(np.sum(typed.mask())) <= int(np.sum(base.mask()))


# ==========================================================================
# provenance
# ==========================================================================


@pytest.mark.parametrize("name", _grids())
def test_grid_records_its_geometry_strategy(name):
    """Whoever reads a grid must be able to tell how its geometries were made."""
    gt = _load(name)
    geom = gt.meta.get("geometry") or {}
    assert geom.get("strategy"), f"{name} does not record a geometry strategy"


@pytest.mark.skipif(
    not os.path.isdir(LEGACY_DIR),
    reason="the superseded single-start grids are not in this checkout",
)
@pytest.mark.parametrize("name", _grids())
def test_shipped_grid_is_multi_start_and_the_old_one_is_kept(name):
    """After the rebuild: the default variant is multi-start, legacy preserved."""
    from benchmarks.ground_truth.loader import load_ground_truth

    new = load_ground_truth(name, variant="default")
    old = load_ground_truth(name, variant="singlestart")
    assert "multi-start" in str(new.meta["geometry"]["strategy"])
    assert int(new.meta["geometry"]["n_starts"]) >= 2
    assert "multi-start" not in str(old.meta["geometry"]["strategy"])
    # a paired comparison must be possible: same nodes, same order
    assert np.allclose(
        np.asarray(new.arrays["target"], float),
        np.asarray(old.arrays["target"], float),
    )


@pytest.mark.record_pin
@pytest.mark.skipif(
    not os.path.isfile(
        os.path.join(REPO, "reports", "data", "hysteresis_ground_truth.json")
    ),
    reason="the hysteresis measurement has not been run in this checkout",
)
def test_hysteresis_record_is_self_describing():
    """The committed measurement must carry its seed, its starts and its grid."""
    path = os.path.join(REPO, "reports", "data", "hysteresis_ground_truth.json")
    with open(path) as fh:
        data = json.load(fh)
    assert data["generated_by"].endswith("hysteresis.py")
    assert int(data["sample_seed"]) > 0
    assert int(data["n_starts"]) >= 2
    for name, grid in data["grids"].items():
        assert grid["n_sampled"] >= 1
        assert 0.0 < grid["fraction"] <= 1.0
        for key in ("spread", "stored_bias", "replica_bias"):
            assert key in grid["distributions"]
        # the quantity the reports quote has to be present and finite
        cr = grid["distributions"]["stored_bias"].get("centred_rms")
        assert cr is not None and np.isfinite(float(cr))


@pytest.mark.parametrize("name", _grids())
def test_loader_variant_round_trip(name):
    """``variant`` and ``root`` must agree, and an unknown variant must raise."""
    from benchmarks.ground_truth.loader import load_ground_truth

    a = load_ground_truth(name, root=GT_DIR)
    b = load_ground_truth(name, variant="default")
    assert a.n_points == b.n_points
    assert np.allclose(
        np.asarray(a.arrays["e_ref"], float),
        np.asarray(b.arrays["e_ref"], float),
        equal_nan=True,
    )
    with pytest.raises(ValueError, match="unknown grid variant"):
        load_ground_truth(name, variant="not-a-variant")
