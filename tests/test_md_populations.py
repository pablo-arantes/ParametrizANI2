"""Pre-audit item 9: the invariants the MD population check rests on.

Three groups, deliberately separated by what they need:

1. **Pure numerics** -- the histogram binning and the two distances.  No
   backend, never skipped.  These are the definitions every reported number
   in ``reports/changes/item9_md_populations.md`` is computed with, so a
   change to them has to break a test.
2. **The near-degeneracy of the reference `shared` fit** -- it needs only the
   committed grid and the committed cached topology, no OpenMM and no
   AmberTools.  This is the item's headline finding and it is pinned as a
   numbered invariant: the exported ``PK`` magnitudes are three orders of
   magnitude larger than the correction they produce, while the ``nominal``
   fit's are not.
3. **The integrator** -- needs OpenMM and AmberTools, skips cleanly without
   them through the existing markers.  Pins that the thermostat is *not*
   ASE's deprecated ``fixcm=True`` path, that the gas-phase nonbonded
   settings are what the report says they are, and that
   ``engine.run_replica`` reports an unintegrable potential as a failure
   rather than returning 30 ps of noise.
"""

from __future__ import annotations

import numpy as np
import pytest

needs_openmm = pytest.mark.needs_openmm
needs_ambertools = pytest.mark.needs_ambertools
needs_rdkit = pytest.mark.needs_rdkit

from benchmarks.md_populations import analyze  # noqa: E402


# ==========================================================================
# 1. the histogram and the distances
# ==========================================================================


def test_bin_centres_land_on_the_grid_nodes():
    """15 deg bins whose centres are the butanol grid's own nodes.

    The population maps and the energy surfaces are put side by side in the
    report, so they must share a binning.  ``-180, -165, ... , 165``.
    """
    c = analyze.bin_centres()
    assert c.size == 24
    assert c[0] == pytest.approx(-180.0)
    assert c[-1] == pytest.approx(165.0)
    assert np.allclose(np.diff(c), 15.0)


@pytest.mark.parametrize(
    "angle,centre",
    [
        (0.0, 0.0),
        (7.4, 0.0),
        (7.6, 15.0),
        (-7.4, 0.0),
        (-7.6, -15.0),
        (180.0, -180.0),
        (-180.0, -180.0),
        (179.0, -180.0),
        (172.6, -180.0),
        (172.4, 165.0),
    ],
)
def test_binning_is_periodic_and_centred(angle, centre):
    """A bin is centred on its node and ``+180`` is the same bin as ``-180``.

    The second half matters: a non-periodic bucket key is bug 7 in
    ``reports/CHANGES_PRE_AUDIT.md``, and the anti well sits exactly on the
    wrap, so getting it wrong would split the most populated well in two.
    """
    H = analyze.histogram2d(np.array([[angle, 0.0]]))
    row, col = np.unravel_index(int(np.argmax(H)), H.shape)
    assert analyze.bin_centres()[col] == pytest.approx(centre)


def test_histogram_axes_are_not_transposed():
    """Row index is the second torsion, column index the first.

    ``plots.grid_from_points`` returns ``Z[y, x]``; a transposed map would
    plot and compare a *different* molecule's conformers and nothing else
    would notice, because both axes have the same length.
    """
    H = analyze.histogram2d(np.array([[90.0, -90.0]]), normalize=False)
    row, col = np.unravel_index(int(np.argmax(H)), H.shape)
    c = analyze.bin_centres()
    assert c[col] == pytest.approx(90.0)
    assert c[row] == pytest.approx(-90.0)


def test_marginal_picks_the_right_torsion():
    """The axis that collapses to the *first* torsion is axis 0, not axis 1.

    This had the axis inverted when first written.  It is exactly the class
    of bug nothing else catches: both axes have 24 bins, so a swapped
    marginal is a perfectly well-formed distribution of the wrong torsion,
    and only its *value* is wrong.
    """
    # phi_0 spread over two bins, phi_1 pinned at one
    angles = np.array([[0.0, 90.0], [45.0, 90.0]])
    H = analyze.histogram2d(angles)
    c = analyze.bin_centres()
    m0 = analyze.marginal(H, 0)
    m1 = analyze.marginal(H, 1)
    assert m0.sum() == pytest.approx(1.0)
    assert m1.sum() == pytest.approx(1.0)
    # torsion 0 occupies two bins, 0 and 45 deg
    assert np.count_nonzero(m0) == 2
    assert m0[int(np.flatnonzero(c == 0.0)[0])] == pytest.approx(0.5)
    assert m0[int(np.flatnonzero(c == 45.0)[0])] == pytest.approx(0.5)
    # torsion 1 occupies one bin, 90 deg
    assert np.count_nonzero(m1) == 1
    assert m1[int(np.flatnonzero(c == 90.0)[0])] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        analyze.marginal(H, 2)


def test_histogram_normalises_to_one():
    rng = np.random.RandomState(0)
    H = analyze.histogram2d(rng.uniform(-180, 180, size=(500, 2)))
    assert H.sum() == pytest.approx(1.0)


def test_distances_are_zero_identical_and_bounded():
    rng = np.random.RandomState(1)
    p = analyze.histogram2d(rng.uniform(-180, 180, size=(2000, 2)))
    q = analyze.histogram2d(rng.uniform(-180, 180, size=(2000, 2)))
    assert analyze.jsd_bits(p, p) == pytest.approx(0.0, abs=1e-12)
    assert analyze.total_variation(p, p) == pytest.approx(0.0, abs=1e-12)
    for d in (analyze.jsd_bits(p, q), analyze.total_variation(p, q)):
        assert 0.0 <= d <= 1.0


def test_distances_are_symmetric():
    """Both reported distances are symmetric, which is why the report has no
    "other way round" column."""
    rng = np.random.RandomState(2)
    p = analyze.histogram2d(rng.normal(0, 40, size=(1000, 2)))
    q = analyze.histogram2d(rng.normal(90, 60, size=(1000, 2)))
    assert analyze.jsd_bits(p, q) == pytest.approx(analyze.jsd_bits(q, p))
    assert analyze.total_variation(p, q) == pytest.approx(
        analyze.total_variation(q, p)
    )


def test_disjoint_support_gives_the_maximum():
    """Two maps with no bin in common are at JSD = 1 bit and TV = 1."""
    p = np.zeros((24, 24))
    q = np.zeros((24, 24))
    p[0, 0] = 1.0
    q[5, 5] = 1.0
    assert analyze.jsd_bits(p, q) == pytest.approx(1.0)
    assert analyze.total_variation(p, q) == pytest.approx(1.0)


def test_well_assignment_and_cores():
    a = np.array([180.0, -175.0, 60.0, 59.0, -60.0, 0.0, 119.0])
    assert list(analyze.well_labels(a)) == [0, 0, 1, 1, 2, 1, 1]
    # 0 and 119 deg are more than 30 deg from every centre -> no core
    assert list(analyze.core_labels(a)) == [0, 0, 1, 1, 2, -1, -1]


def test_dividing_surfaces_break_ties_deterministically():
    """0 and +-120 deg are exactly equidistant from two well centres.

    The populations are reported from a nearest-centre assignment, so the
    behaviour on a measure-zero tie has to be *fixed* rather than left to
    floating point: ``argmin`` takes the first matching well in the declared
    order (anti, gauche+, gauche-).  No reported number depends on it -- a
    tie is one bin boundary wide -- but a silent change would move every
    population by a hair, so it is pinned.
    """
    assert list(analyze.well_labels(np.array([120.0, -120.0, 0.0]))) == [0, 0, 1]
    # and no tie point is ever inside a core, so no *transition* count can
    # depend on the tie-break at all
    assert list(analyze.core_labels(np.array([120.0, -120.0, 0.0]))) == [-1, -1, -1]


def test_transitions_ignore_dividing_surface_jitter():
    """Rattling across a boundary is not a transition; a core-to-core move is.

    This is why the reported transition counts are core-to-core: with
    nearest-centre labelling, a trajectory sitting on the 0 deg dividing
    surface manufactures arbitrarily many "transitions".
    """
    jitter = np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    assert analyze.count_transitions(jitter)["core_to_core"] == 0
    assert analyze.count_transitions(jitter)["nearest_centre"] > 0

    real = np.array([180.0, 178.0, 120.0, 62.0, 60.0, 58.0])
    assert analyze.count_transitions(real)["core_to_core"] == 1


def test_boltzmann_map_prefers_the_minimum():
    target = np.array([[0.0, 0.0], [60.0, 60.0]])
    energies = np.array([0.0, 5.0])
    m = analyze.boltzmann_map(target, energies, 300.0)
    assert m.sum() == pytest.approx(1.0)
    c = analyze.bin_centres()
    i0 = int(np.flatnonzero(c == 0.0)[0])
    i60 = int(np.flatnonzero(c == 60.0)[0])
    assert m[i0, i0] > 0.99
    assert m[i60, i60] < 0.01


def test_friction_unit_conversion():
    """ps^-1 -> ASE inverse-time units, pinned.

    ASE's time unit is 10.18 fs, so a friction quoted in ps^-1 has to be
    multiplied by 1e-3/units.fs before ``Langevin`` sees it.  Get this wrong
    and every leg still runs, at a silently different coupling strength --
    and the friction was *chosen* by measuring barrier-crossing rates, so a
    wrong conversion would invalidate that choice.
    """
    pytest.importorskip("ase")
    from ase import units

    from benchmarks.md_populations import engine

    gamma = engine._friction_ase(1.0)  # 1 ps^-1
    # one ASE time unit is 1/units.fs femtoseconds
    assert 1.0 / units.fs == pytest.approx(10.18, abs=0.02)
    assert gamma == pytest.approx(1e-3 / units.fs, rel=1e-12)
    assert gamma == pytest.approx(0.010180, abs=1e-5)
    # and it is linear, so a 10x friction is 10x the ASE number
    assert engine._friction_ase(10.0) == pytest.approx(10.0 * gamma)


def test_settings_derived_step_counts():
    """The step counts the report quotes come from the settings, so pin them."""
    from benchmarks.md_populations import engine

    s = engine.MDSettings(
        timestep_fs=1.0, production_ps=30.0, equilibration_ps=5.0,
        sample_interval_fs=20.0,
    )
    assert s.n_production_steps == 30_000
    assert s.n_equilibration_steps == 5_000
    assert s.sample_every == 20
    half = engine.MDSettings(timestep_fs=0.5, production_ps=30.0,
                             sample_interval_fs=20.0)
    assert half.n_production_steps == 60_000
    assert half.sample_every == 40


def test_rotamer_starts_seed_every_well_and_cycle_the_hydroxyl():
    """9 starts covering the 3x3 driven wells, with the non-driven rotamer
    cycled through its own three wells three times each.

    Starting every replica at the same O-H orientation would be the MD
    version of defect 1 in ``reports/CHANGES_PRE_AUDIT.md`` -- the frozen
    non-driven rotamer - so the coverage is asserted rather than assumed.
    """
    from benchmarks.md_populations import engine

    starts = engine.ROTAMER_STARTS
    assert len(starts) == 9
    driven = {tuple(t) for _label, t, _oh in starts}
    assert len(driven) == 9
    wells = set(engine.ROTAMER_ANGLES.values())
    for _label, target, oh in starts:
        assert set(target) <= wells
        assert oh in wells
    counts = {w: sum(1 for _l, _t, oh in starts if oh == w) for w in wells}
    assert set(counts.values()) == {3}


def _write_fake_run(tmp_path, tag="TFAKE", n_frames=400, shift=25.0):
    """A synthetic production run on disk: ANI-2x plus one shifted potential.

    No backend involved.  ``ani2x`` samples three starting wells; ``gaff2``
    samples the same three shifted by ``shift`` degrees, so the
    cross-potential distance is real and the same-potential split-half null
    is pure sampling noise.

    The replica layout mirrors ``run.run_all``: replica ``v * n_starts + s``,
    so **each velocity-seed half covers every start**.  That is what makes
    the null a sampling-noise estimate rather than a comparison of different
    starting rotamers -- if the halves had disjoint starts, the null would
    come out at the maximum and the diagnostic would be worthless.
    """
    import json

    rng = np.random.RandomState(4)
    starts = [("anti", 180.0), ("gauche-", -60.0), ("gauche+", 60.0)]
    arrays = {}
    runs = []
    replicas = []
    for v in range(2):
        for s, (label, centre) in enumerate(starts):
            r = v * len(starts) + s
            replicas.append(
                {
                    "replica": r,
                    "start_label": label,
                    "velocity_seed_index": v,
                    "seed": 1000 + r,
                    "start_info": {},
                }
            )
            for pot, off in (("ani2x", 0.0), ("gaff2", shift)):
                a = np.column_stack(
                    [
                        rng.normal(centre + off, 12.0, n_frames),
                        rng.normal(60.0 + off, 12.0, n_frames),
                    ]
                )
                arrays[f"angles_{pot}_r{r:02d}"] = a.astype(np.float32)
                arrays[f"temperature_{pot}_r{r:02d}"] = np.full(
                    n_frames, 300.0, dtype=np.float32
                )
                runs.append(
                    {
                        "potential": pot,
                        "replica": r,
                        "start_label": label,
                        "seed": 1000 + r,
                        "ok": True,
                        "reason": "",
                        "diagnostics": {"n_frames": n_frames},
                        "wall_time": 1.0,
                    }
                )
    # one leg that could not be integrated at all
    runs.append(
        {
            "potential": "fitted",
            "replica": 0,
            "start_label": "start0",
            "seed": 1000,
            "ok": False,
            "reason": "kinetic temperature 1e9 K ... cannot be integrated",
            "diagnostics": {"n_frames": 1},
            "wall_time": 0.1,
        }
    )
    meta = {
        "molecule": "butanol",
        "potentials": ["ani2x", "gaff2", "fitted"],
        "leg_descriptions": {"ani2x": "ref", "gaff2": "mm", "fitted": "mm"},
        "settings": {
            "temperature_K": 300.0,
            "production_ps": 8.0,
            "sample_interval_fs": 20.0,
        },
        "replicas": replicas,
        "runs": runs,
        "dihedral_labels": ["C-C-C-C", "C-C-C-O"],
        "dihedrals": [[0, 1, 2, 3], [1, 2, 3, 4]],
    }
    np.savez_compressed(
        str(tmp_path / f"md_populations_butanol_{tag}.npz"), **arrays
    )
    with open(tmp_path / f"md_populations_butanol_{tag}_runs.json", "w") as fh:
        json.dump(meta, fh)
    return tag


def test_analyze_end_to_end_on_synthetic_runs(tmp_path):
    """The whole analysis path, with no backend and no MD.

    Checks the structure every number in the fragment is read out of, and
    the one relationship the comparison depends on: a real difference
    between two potentials must come out larger than the same-potential
    split-half null.
    """
    tag = _write_fake_run(tmp_path)
    res = analyze.analyze(tag, "butanol", str(tmp_path), with_grid=False)

    # the leg that could not be integrated is reported, not dropped
    assert res["integration_failures"]["fitted"]["n_failed"] == 1
    assert "cannot be integrated" in (
        res["integration_failures"]["fitted"]["reasons"][0]
    )
    assert res["per_potential"]["fitted"]["n_replicas_ok"] == 0
    assert "fitted" not in res["maps"]

    d = res["map_distances"]["gaff2_vs_ani2x"]
    null = res["nulls"]["ani2x"]["jsd_bits"]
    assert d["symmetric"] is True
    assert d["jsd_bits"] > null, "a real difference must beat the null"
    assert d["jsd_bits_jackknife"]["jackknife_se"] >= 0.0
    assert set(d["jsd_bits_half_split"]["estimates"]) == {
        "A0_vs_B0", "A0_vs_B1", "A1_vs_B0", "A1_vs_B1"
    }
    for lab in res["dihedral_labels"]:
        assert 0.0 <= d[f"marginal_{lab}"]["jsd_bits"] <= 1.0

    # populations, transitions and the convergence block are all populated
    pops = res["per_potential"]["ani2x"]["well_populations"]["C-C-C-C"]
    assert sum(v["mean_pct"] for v in pops.values()) == pytest.approx(100.0)
    assert all(v["sem_pct"] >= 0.0 for v in pops.values())
    assert "core_to_core_total" in res["per_potential"]["ani2x"]["transitions"][
        "C-C-C-C"
    ]
    blocks = res["convergence"]["ani2x"]["blocks"]
    assert [b["fraction"] for b in blocks] == [0.125, 0.25, 0.375, 0.5, 0.75]
    # using more of each replica must not take the map further from the full map
    assert blocks[-1]["jsd_bits_vs_full"] < blocks[0]["jsd_bits_vs_full"]

    # the three starts occupy three cells of the 3x3 joint map, not nine, so
    # the joint populations must be far from the uniform 1/9 seeding
    bias = res["per_potential"]["ani2x"]["initialisation_bias"]
    assert bias["tv_from_uniform_seeding"] > 0.3


def test_initialisation_bias_is_zero_for_uniform_seeding():
    """The honesty metric: a perfectly non-ergodic run reports 1/9 per cell.

    The nine starting rotamers are seeded equally, so a run that never
    crosses a barrier reproduces its own initial condition and the
    total-variation distance from uniform is zero.  A non-zero value is the
    only evidence that the dynamics added information.
    """
    uniform = np.full((1, 3, 3), 1.0 / 9.0)
    res = analyze._initialisation_bias(uniform)
    assert res["tv_from_uniform_seeding"] == pytest.approx(0.0, abs=1e-12)
    assert res["uniform_seed_pct"] == pytest.approx(100.0 / 9.0)


# ==========================================================================
# 2. the near-degeneracy of the reference `shared` fit
# ==========================================================================


def _have_fit_inputs() -> bool:
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
        from benchmarks.validation.systems import cached_only
    except Exception:  # noqa: BLE001  pragma: no cover
        return False
    if cached_only("butanol") is None:
        return False
    try:
        load_ground_truth("butanol", zeroing="type", with_geometries=True)
    except Exception:  # noqa: BLE001  pragma: no cover
        return False
    return True


needs_fit_inputs = pytest.mark.skipif(
    not _have_fit_inputs(),
    reason="needs the committed butanol grid and its cached GAFF2 topology",
)

#: the reference fit's own numbers, as measured on this grid.  Loose bounds:
#: the point is the order of magnitude, not the digits.
#:
#: Re-measured 2026-12-08 when the type-level ``E_MM`` sidecar became a single
#: point at ``geom_mm`` (audit A-P1, ``reports/changes/ap1_sidecar.md``).  The
#: previous values were 0.2158 and 0.3567 on the re-minimised surface.  The
#: GAFF2 baseline is unchanged, because ``gaff2_baseline_rmse`` reads
#: ``e_gaff2``, which the type-level loader does not substitute -- which is
#: also why it is a useful control in the test below.
#:
#: Re-measured again 2026-12-09 after the branch-consistency fix
#: (``reports/changes/branch_consistent_emm.md``), which lowered 1-butanol's
#: ``E_MM`` at 254 of 576 nodes to the lowest restrained minimum found there:
#: 0.2182 -> 0.2087 and 0.3220 -> 0.2796.  ``e_gaff2`` was not touched by that
#: fix either, so the GAFF2 baseline is still 0.7615.
#:
#: And again 2026-12-10, when the CV folds became a function of the points
#: rather than of their row positions (audit items 5/13,
#: ``reports/changes/row_order_invariance.md``): the greedy ``shared`` fit
#: 0.2087 -> 0.2098 (43 columns).  ``nominal`` did not move.  Provisional:
#: re-derived by the reference-side regeneration.
#:
#: Re-derived 2026-12-10 by that regeneration (the fourth floor change,
#: ``reports/changes/branch_consistent_eref.md``), which re-minimised one of
#: 1-butanol's 576 ``e_ref`` nodes (by 0.128 kcal/mol) and recomputed
#: ``e_gaff2`` as the lowest restrained minimum over ``e_mm``'s own starts
#: (244 nodes moved): ``shared`` 0.2098 -> 0.2092, ``nominal`` 0.2796 ->
#: 0.2792, GAFF2 baseline 0.7615 -> 0.7126.  The GAFF2 baseline is no longer
#: an untouched control: it moved with ``e_gaff2``.
REFERENCE_FIT_RMSE = 0.2092
NOMINAL_FIT_RMSE = 0.2792
GAFF2_BASELINE_RMSE = 0.7126


@needs_rdkit
@needs_fit_inputs
def test_reference_fit_reproduces_the_published_floor():
    """0.2087 kcal/mol, the unregularised greedy ``shared`` fit on butanol.

    Everything in item 9 is downstream of this fit, so if the fit moves the
    item's numbers are not comparable with the report's -- which is what
    happened on 2026-12-08: A-P1 moved it from 0.2158, and the item 9
    fragment is annotated accordingly.  It moved again on 2026-12-09,
    0.2182 -> 0.2087, with the branch-consistency fix, and on 2026-12-10,
    0.2087 -> 0.2098, with the keyed CV folds, then 0.2098 -> 0.2092 with
    the branch-consistent reference side (GAFF2 baseline 0.7615 -> 0.7126).
    """
    from benchmarks.md_populations.forcefield import reference_fit

    gt, _sysinfo, _res, rmse = reference_fit("butanol")
    assert rmse == pytest.approx(REFERENCE_FIT_RMSE, abs=5e-4)
    assert float(gt.gaff2_baseline_rmse()) == pytest.approx(
        GAFF2_BASELINE_RMSE, abs=5e-4
    )


@needs_rdkit
@needs_fit_inputs
def test_reference_shared_fit_is_near_degenerate_and_nominal_is_not():
    """**The item 9 headline, as an invariant.**

    The reference ``shared`` fit reaches 0.2087 kcal/mol with exported
    torsion barriers of order 1e3 kcal/mol that cancel to a correction of
    order 1e1.  That is not a cosmetic observation: the cancellation holds
    only as far as the ideal 120 deg torsion offsets on a central bond hold,
    so it is undone by thermal bond-angle fluctuation, and the exported
    force field cannot be integrated.  The ``nominal`` fit of the same grid
    reaches 0.2796 with GAFF-sized barriers and no cancellation.

    If a future change makes the reference fit well conditioned, this test
    fails and must be *rewritten with the new numbers* -- not deleted.  The
    MD conclusions in ``reports/changes/item9_md_populations.md`` would no
    longer hold either.

    **Rewritten once, on 2026-12-08** (A-P1, ``reports/changes/ap1_sidecar.md``),
    exactly as that paragraph requires.  Single-pointing the type-level sidecar
    at ``geom_mm`` moved butanol from 0.2158/0.3567 to 0.2182/0.3220 and
    softened the amplitudes from max\\|PK\\| 1632.96 / sum 7300 to
    **951.30 / 3864.79**, with ``cond`` 5.291e4 -> 3.252e4.  Butanol is still
    decisively near-degenerate -- 559x cancellation against a
    ``cancellation_warn`` of 10 -- so the invariant survives here; the bounds
    below were lowered to the measured values rather than removed.  On
    **butane** the same fix removed the near-degeneracy outright, which is why
    the sibling test had to be rewritten more deeply.

    **Re-measured 2026-12-09** (branch-consistency fix,
    ``reports/changes/branch_consistent_emm.md``): 0.2182/0.3220 ->
    **0.2087/0.2796**, max\\|PK\\| 951.30 -> **985.64**, sum 3864.79 ->
    **3921.12**, ``cond`` 3.252e4 -> **3.88e4**, cancellation 559x -> 590x.
    The amplitudes grew, so every bound below still holds unchanged; the
    nominal fit is still GAFF-sized (max 1.45, sum 4.23).

    **Re-measured 2026-12-10** (keyed CV folds, then the branch-consistent
    reference side, ``reports/changes/branch_consistent_eref.md``):
    **0.2092/0.2792**, max\\|PK\\| 985.64 -> **946.90**, sum 3921.12 ->
    **3770.14**, ``cond`` 3.88e4 (3.8776e4), cancellation 590x -> 570x.
    Every bound below still holds unchanged.
    """
    from benchmarks.md_populations.forcefield import nominal_fit, reference_fit

    _gt, _sysinfo, shared, shared_rmse = reference_fit("butanol")
    _gt2, _s2, nominal, nominal_rmse = nominal_fit("butanol")

    def max_pk(res):
        return max(abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms)

    def sum_pk(res):
        return sum(abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms)

    # the shared fit is the more accurate of the two on energies ...
    assert shared_rmse < nominal_rmse
    assert nominal_rmse == pytest.approx(NOMINAL_FIT_RMSE, abs=5e-4)
    # ... and carries kilocalorie-scale barriers to get there (measured
    # 951.30 and 3864.79 on the post-A-P1 surface, down from 1632.96/7300;
    # 985.64 and 3921.12 after the 2026-12-09 branch-consistency fix; 946.90
    # and 3770.14 on 2026-12-10)
    assert max_pk(shared) > 900.0
    assert sum_pk(shared) > 3500.0
    # the nominal fit is GAFF-sized
    assert max_pk(nominal) < 5.0
    assert sum_pk(nominal) < 20.0
    # and is formally well conditioned where the shared fit is not
    assert nominal.condition_number < 10.0
    assert shared.condition_number > 1.0e4
    # both are full rank, so no rank warning would have caught this
    assert not shared.rank_deficient
    assert not nominal.rank_deficient


@needs_rdkit
@needs_fit_inputs
def test_cancellation_ratio_separates_the_two_fits():
    """``sum|PK|`` against the energy range the series actually produces.

    The amplification factor any geometric distortion receives.  Measured:
    1043x for the reference fit, 0.6x for the nominal one.
    """
    from parametrizani2.fitting import amber_correction
    from benchmarks.md_populations.forcefield import nominal_fit, reference_fit
    from benchmarks.validation.gtfit import (
        angle_blocks,
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
    )

    gt, sysinfo, shared, _ = reference_fit("butanol")
    _, _, nominal, _ = nominal_fit("butanol")
    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    table = measure_instance_angles(gt, instances, side="mm")

    def ratio(res, blocks):
        e = amber_correction(res.parameter_sets, blocks)
        amp = float(np.nanmax(e) - np.nanmin(e))
        s = sum(abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms)
        return s / amp

    r_shared = ratio(shared, angle_blocks_for(instances, table))
    r_nominal = ratio(nominal, angle_blocks(gt, "nominal", "mm"))
    assert r_shared > 500.0
    assert r_nominal < 5.0


def _have_butane() -> bool:
    try:
        from benchmarks.ground_truth.loader import load_ground_truth
        from benchmarks.validation.systems import cached_only
    except Exception:  # noqa: BLE001  pragma: no cover
        return False
    if cached_only("butane") is None:
        return False
    try:
        load_ground_truth("butane", zeroing="type", with_geometries=True)
    except Exception:  # noqa: BLE001  pragma: no cover
        return False
    return True


@needs_rdkit
@pytest.mark.skipif(
    not _have_butane(), reason="needs the committed butane grid and topology"
)
def test_butanes_shared_mode_degeneracy_was_an_artefact_of_the_old_sidecar():
    """**A claim that did not survive A-P1**, pinned in the direction it fell.

    As filed, this test asserted that butane corroborated 1-butanol: its
    consistent ``shared`` fit reached **0.0092** kcal/mol with
    ``max|PK| = 1103.66`` at condition number **9.2e5**, so near-degeneracy
    looked like a property of the ``shared`` design mode rather than something
    peculiar to 1-butanol.

    On 2026-12-08 the type-level ``E_MM`` sidecar became a single point at
    ``geom_mm`` instead of a re-minimisation to an unshipped geometry
    (``reports/changes/ap1_sidecar.md``).  **Butane's near-degeneracy went with
    it**: ``cond`` 9.169e5 -> **1.165e3**, ``max|PK|`` 1103.66 -> **17.51**,
    the automatic ridge stops firing, and the unregularised and ridged fits
    collapse onto the same number.  Most of what butane was witnessing was the
    sidecar's own geometry inconsistency being absorbed by near-collinear
    columns, not the collinearity itself.

    So butane no longer supports the generalisation, and this test says so
    rather than being deleted.  The mechanism is **still real on 1-butanol**
    (``cond`` 3.252e4, ``max|PK|`` 951.30, 559x cancellation -- the sibling
    test above) and on ccssco, which is where the claim now rests.  What butane
    still shows, and what is asserted here, is the *ordering*: ``shared`` is
    more accurate on energies than ``nominal`` and carries larger amplitudes
    to get there, just no longer by three orders of magnitude.

    **The amplitude half did not survive the keyed CV folds** (2026-12-10,
    audit items 5/13, ``reports/changes/row_order_invariance.md``;
    provisional: re-derived by the reference-side regeneration).  With the
    folds a function of the points, butane's greedy ``shared`` search keeps a
    different 11-column model: 0.0154 -> **0.0168** kcal/mol, still below
    ``nominal``'s 0.0173 (by 0.0005 rather than 0.0019), but ``max|PK|`` is
    now **1.30** against ``nominal``'s **1.49**, cancellation ratio 0.49 and
    ``cond`` 145.  So on butane ``shared`` no longer needs the larger
    amplitudes either; the stored-order model it used to report was one of
    the high-cancellation draws (ratio 8.33) of the row-order lottery.  Pins
    old -> new: ``shared_rmse`` 0.0154 -> 0.0168; ``max_pk(shared) >
    max_pk(nominal)`` -> both pinned, ``max_pk(shared) < max_pk(nominal)``.

    Confirmed 2026-12-10 by the reference-side regeneration (the provisional
    note above is resolved): butane's reference side did not move (0 of 36
    nodes), and the values are unchanged -- ``shared`` 0.0168, ``nominal``
    0.0173, ``max|PK|`` 1.30 against 1.49, ``cond`` 145.
    """
    from benchmarks.md_populations.forcefield import nominal_fit, reference_fit

    _gt, _si, shared, shared_rmse = reference_fit("butane")
    _gt2, _si2, nominal, nominal_rmse = nominal_fit("butane")
    assert shared_rmse == pytest.approx(0.0168, abs=5e-4)
    assert nominal_rmse == pytest.approx(0.0173, abs=5e-4)
    assert shared_rmse < nominal_rmse

    def max_pk(res):
        return max(abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms)

    # the ordering did NOT survive: shared now carries the SMALLER amplitudes
    assert max_pk(shared) == pytest.approx(1.30, abs=0.01)
    assert max_pk(nominal) == pytest.approx(1.49, abs=0.01)
    assert max_pk(shared) < max_pk(nominal)
    assert max_pk(nominal) < 5.0
    # ... but butane is NO LONGER near-degenerate, and that is the finding.
    # If either bound is ever crossed again the artefact is back and the
    # fragment's section 6 has to be re-measured.
    assert max_pk(shared) < 100.0, (
        "butane's exported amplitudes are kilocalorie-scale again; the A-P1 "
        "sidecar fix is not in effect"
    )
    assert shared.condition_number < 1.0e4, (
        f"butane's shared fit is ill-conditioned again (cond "
        f"{shared.condition_number:.3e}); A-P1 may have regressed"
    )
    assert nominal.condition_number < 10.0
    assert not shared.rank_deficient


# ==========================================================================
# 3. the integrator
# ==========================================================================

openmm = pytest.importorskip("openmm", reason="OpenMM not available")


def _exported(leg: str):
    from parametrizani2.topology import ambertools_available

    if not _have_fit_inputs():
        pytest.skip("needs the committed butanol grid and cached topology")
    if not ambertools_available():
        pytest.skip("needs AmberTools (tleap) to rebuild the topology")
    from benchmarks.md_populations.forcefield import build_force_fields

    return build_force_fields("butanol", check_grid=False)[leg]


@needs_openmm
@needs_ambertools
@needs_rdkit
def test_gas_phase_nonbonded_settings_are_what_the_report_says():
    """No box, no cutoff, no constraints -- asserted, not assumed.

    The report states the nonbonded treatment explicitly, and a prmtop that
    quietly carried a box would silently change it to a cutoff method.
    """
    from benchmarks.md_populations.engine import OpenMMCalculator

    calc = OpenMMCalculator(_exported("fitted_nominal").prmtop)
    nb = calc.nonbonded
    assert nb["periodic"] is False
    assert nb["nonbonded_method"] == "NoCutoff"
    assert nb["n_constraints"] == 0
    assert nb["uses_switching"] is False


@needs_openmm
@needs_ambertools
@needs_rdkit
def test_openmm_calculator_reports_ev_and_matches_the_prmtop_energy():
    """The ASE calculator's unit conversion, against ``mm.py``'s own number.

    ``engine.OpenMMCalculator`` exists so that every leg shares one
    integrator; if its eV conversion were wrong, every MM trajectory would be
    run at the wrong temperature and nothing downstream would notice.
    """
    from ase import Atoms

    from parametrizani2.mm import MMSettings, RestrainedMinimizer
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.md_populations.engine import EV_TO_KCAL, OpenMMCalculator
    from benchmarks.validation.systems import cached_only

    ff = _exported("fitted_nominal")
    sysinfo = cached_only("butanol")
    gt = load_ground_truth("butanol", zeroing="type", with_geometries=True)
    pos = np.asarray(gt.geometries["geom_mm"][0], dtype=float)

    calc = OpenMMCalculator(ff.prmtop)
    atoms = Atoms(numbers=[int(z) for z in sysinfo.numbers], positions=pos)
    atoms.calc = calc
    calc.atoms = atoms
    e_ase = float(atoms.get_potential_energy()) * EV_TO_KCAL

    mini = RestrainedMinimizer(
        ff.prmtop, inventory=sysinfo.inventory, zero_driven=False,
        settings=MMSettings(check_structure=False),
    )
    mini.set_targets([float(x) for x in gt.arrays["angles_mm"][0]])
    mini._set_positions(pos)
    total, penalty, _ = mini._state()
    assert e_ase == pytest.approx(float(total - penalty), abs=1e-4)

    # and the forces are the analytic negative gradient, to a finite difference
    f = np.asarray(atoms.get_forces()) * EV_TO_KCAL
    h = 1e-4
    for atom, axis in ((0, 0), (4, 2), (14, 1)):
        plus, minus = pos.copy(), pos.copy()
        plus[atom, axis] += h
        minus[atom, axis] -= h
        atoms.set_positions(plus)
        e_plus = float(atoms.get_potential_energy()) * EV_TO_KCAL
        atoms.set_positions(minus)
        e_minus = float(atoms.get_potential_energy()) * EV_TO_KCAL
        assert f[atom, axis] == pytest.approx(
            -(e_plus - e_minus) / (2 * h), rel=1e-3, abs=1e-3
        )
    atoms.set_positions(pos)


@needs_openmm
@needs_rdkit
def test_langevin_is_not_asases_deprecated_fixcm_path():
    """The thermostat setting that was costing 15% of the temperature.

    ``MDSettings.as_dict()`` is what the report quotes, so it has to say
    ``fixcm=False``; and ASE's ``fixcm=True`` deprecation warning must not
    be emitted by a replica.
    """
    import warnings

    from benchmarks.md_populations import engine

    assert "fixcm=False" in engine.MDSettings().as_dict()["integrator"]

    pytest.importorskip("ase")
    from ase import Atoms

    # a two-atom harmonic toy: no force field needed, so this never skips on
    # AmberTools, and the warning check is about the integrator only
    from ase.calculators.emt import EMT

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [0, 0, 2.6]])
    atoms.calc = EMT()
    settings = engine.MDSettings(
        production_ps=0.02, equilibration_ps=0.0, sample_interval_fs=10.0
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine.run_replica(
            atoms.calc, atoms.get_atomic_numbers(), atoms.get_positions(),
            [(0, 1, 0, 1)], settings, potential="toy",
        )
    assert not [w for w in caught if "fixcm" in str(w.message)]


@needs_openmm
@needs_ambertools
@needs_rdkit
def test_reference_fit_export_is_not_integrable_and_says_so():
    """**The item 9 result, as an invariant.**

    The force field exported from the project's reference fit destroys
    1-butanol inside the first recorded frame of 300 K Langevin dynamics, and
    ``run_replica`` must report that as ``ok=False`` with a reason rather
    than returning a trajectory of noise.  Default GAFF2, run identically,
    holds its temperature.

    If this ever stops failing, the finding has changed and the fragment must
    be rewritten -- this test must not be relaxed to accommodate it.
    """
    from benchmarks.md_populations import engine
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only("butanol")
    settings = engine.MDSettings(
        production_ps=0.5, equilibration_ps=0.0, sample_interval_fs=20.0
    )
    pos, info = engine.rotamer_start(
        sysinfo, (180.0, 180.0), seed=1700, rotamer_presets=(180.0,)
    )
    assert info["max_angle_error_deg"] < 1e-3

    outcomes = {}
    for leg in ("fitted", "gaff2"):
        calc, _ = engine.make_potential(leg, prmtop=_exported(leg).prmtop)
        outcomes[leg] = engine.run_replica(
            calc, sysinfo.numbers, pos, sysinfo.dihedrals, settings,
            potential=leg, replica=0,
        )

    assert outcomes["fitted"].ok is False
    assert "cannot be integrated" in outcomes["fitted"].reason
    assert outcomes["gaff2"].ok is True
    assert outcomes["gaff2"].diagnostics["mean_temperature_K"] < 20 * 300.0


@needs_openmm
@needs_ambertools
@needs_rdkit
def test_one_femtosecond_timestep_conserves_energy_on_the_legs_that_run():
    """The timestep is justified by a measurement, so pin the measurement.

    NVE Velocity-Verlet with no constraints on C-H/O-H: the total energy must
    stay inside ~0.1 kcal/mol/atom over 0.8 ps, which is what makes 1 fs an
    acceptable choice for the legs that integrate at all.
    """
    from benchmarks.md_populations import engine
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only("butanol")
    pos, _ = engine.rotamer_start(
        sysinfo, (180.0, 180.0), seed=1700, rotamer_presets=(180.0,)
    )
    calc, _ = engine.make_potential(
        "fitted_nominal", prmtop=_exported("fitted_nominal").prmtop
    )
    drift = engine.energy_drift(
        calc, sysinfo.numbers, pos, timestep_fs=1.0, n_steps=800
    )
    assert drift["finite"]
    assert drift["etot_range_kcal"] < 1.5
    assert abs(drift["drift_kcal_per_ps_per_atom"]) < 0.05
