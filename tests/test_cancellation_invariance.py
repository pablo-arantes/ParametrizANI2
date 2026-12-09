"""Audit item 4 (M-F2): the cancellation ratio must be a property of the potential.

The audit's attack, verbatim: split every exported line ``PK`` at ``PHASE``
into ``PK*(1+s)`` at ``PHASE`` plus ``PK*s`` at ``PHASE + 180``.  The two lines
sum to the original, so the potential, its gradient and every relative energy
are unchanged -- and the as-written ``sum|PK|/IDIVF`` grows by ``1 + 2s``.  On
the shipped 1-butanol ridge export that drove the ratio from 4.83 (clean) to
4,835 ("assume NOT INTEGRABLE").

``fitting._cancellation_diagnostics`` now measures the **canonical** series:
one phasor ``Z_n = sum (PK/IDIVF) exp(i PHASE)`` per torsion type and ``|n|``
(``fitting.canonical_torsion_series``).  ``|Z_n|`` is a Fourier amplitude of
the potential, so no rewrite that preserves the potential can move it.

These tests assert **invariance and structure**, never freshly pinned values:
the grids and frcmods they read are about to be regenerated, and the property
being guarded must hold for any of them.  Three kinds of rewrite are covered,
the three the brief named: line splits of one ``|n|`` (negative-``PN``
continuation lines in a file), ``IDIVF`` redistribution, and the same quartet
spelled in reverse order.

**Two potentials, because there are two readers, and they disagree.**

* In memory -- a ``FitResult``'s parameter sets, ``amber_correction``, the
  audit's own evaluator -- terms are **additive**, and the split is an exact
  identity.  ``_cancellation_diagnostics`` canonicalises by phasor sum.
* In an **frcmod built by tleap**, they are not.  Measured (section 1b of
  ``reports/changes/cancellation_invariance.md``): tleap keeps the *first*
  record per (type, ``|PN|``) and silently drops the rest, so the split
  *written to a file* is a different force field whose prmtop carries
  ``(1+s)`` times every amplitude.  The witness that measures files,
  ``cancellation_table.pk_from_frcmod``, therefore reads them tleap's way,
  and the attack that *does* preserve a tleap force field -- appending dead
  records tleap ignores -- cannot move it.

And the scoping result: **every fit this package produces writes one term per
(type, ``|n|``)**, so for every shipped export the canonical and as-written
numbers are bit-identical and tleap ignores nothing.  The ratio was never
gamed by anything this project shipped; it was gameable by anyone handed a
frcmod.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
import warnings

import numpy as np
import pytest

from parametrizani2 import fitting
from parametrizani2.types import FitSettings, FitTerm, ParameterSet

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

EXPORTED = os.path.join(REPO, "benchmarks", "md_populations", "exported")
BUTANOL_RIDGE = os.path.join(EXPORTED, "butanol_fitted_ridge.frcmod")
BUTANOL_GRID = os.path.join(REPO, "benchmarks", "ground_truth", "butanol_grid.npz")

#: the audit's split factors; 500 is the one that read 4,835
SPLITS = (1.0, 5.0, 50.0, 500.0)


# --------------------------------------------------------------------------
# an independent AMBER evaluator: |PN|, PK/IDIVF per term, additive
# --------------------------------------------------------------------------


def _canon(types):
    fwd = "-".join(types)
    rev = "-".join(reversed(types))
    return min(fwd, rev)


def _amber_energy(parameter_sets, angles_by_type):
    """``sum_t (PK/IDIVF)(1 + cos(|n| phi - PHASE))`` over every instance.

    ``angles_by_type`` is keyed by the canonical type quartet, i.e. by what
    AMBER matches a torsion on, so two spellings of one quartet act on the
    same torsions.  Written here rather than imported so the test does not
    trust the code it checks.
    """
    total = None
    for ps in parameter_sets.values():
        types = ps.atom_types or tuple(ps.quartet_key.split("-"))
        block = angles_by_type.get(_canon(types))
        if block is None:
            continue
        phi = np.radians(np.asarray(block, dtype=float))
        e = np.zeros(phi.shape[0])
        for t in ps.terms:
            n = abs(int(t.periodicity))
            e += (t.pk / t.idivf) * (
                1.0 + np.cos(n * phi - math.radians(t.phase))
            ).sum(axis=1)
        total = e if total is None else total + e
    return total


def _shape_deviation(a, b):
    """Max deviation after removing the mean: the constant is not a force."""
    return float(np.max(np.abs((a - a.mean()) - (b - b.mean()))))


def _audit_split(parameter_sets, s):
    """M-F2's rewrite: ``PK(1+s)`` at PHASE plus ``PK s`` at PHASE + 180."""
    out = {}
    for key, ps in parameter_sets.items():
        terms = []
        for t in ps.terms:
            terms.append(FitTerm(t.periodicity, t.pk * (1.0 + s), t.phase, t.idivf))
            terms.append(FitTerm(t.periodicity, t.pk * s,
                                 (t.phase + 180.0) % 360.0, t.idivf))
        out[key] = ParameterSet(ps.quartet_key, ps.atom_types, terms)
    return out


def _synthetic(seed=20261209, n_types=4, n_points=300):
    """A random multi-quartet series and random instance angles."""
    rng = np.random.default_rng(seed)
    types = [("c3", "c3", "c3", "hc"), ("hc", "c3", "c3", "oh"),
             ("c3", "c3", "oh", "ho"), ("c3", "c3", "c3", "c3")][:n_types]
    sets, angles = {}, {}
    for ty in types:
        key = _canon(ty)
        terms = [
            FitTerm(int(n), float(rng.uniform(0.05, 40.0)),
                    float(rng.uniform(0.0, 360.0)), 1)
            for n in (1, 2, 3, 4, 6) if rng.random() < 0.8
        ]
        sets[key] = ParameterSet(key, tuple(key.split("-")), terms)
        angles[key] = rng.uniform(-180.0, 180.0, size=(n_points, int(rng.integers(1, 4))))
    return sets, angles


def _verdict(diag):
    """What the shipped thresholds say, independent of how the text prints."""
    if any("NOT INTEGRABLE" in m for m in diag["messages"]):
        return "severe"
    return "warn" if diag["messages"] else "clean"


def _diag(parameter_sets, angles):
    corr = _amber_energy(parameter_sets, angles)
    return fitting._cancellation_diagnostics(
        parameter_sets, corr, FitSettings(), quiet=True
    ), corr


# --------------------------------------------------------------------------
# 1. the audit's attack, in memory
# --------------------------------------------------------------------------


@pytest.mark.parametrize("s", SPLITS)
def test_the_audit_split_moves_the_written_sum_but_not_the_ratio(s):
    sets, angles = _synthetic()
    base, corr0 = _diag(sets, angles)
    split = _audit_split(sets, s)
    got, corr1 = _diag(split, angles)

    # the potential really is unchanged: same shape, so same forces
    assert _shape_deviation(corr0, corr1) < 1e-9 * max(1.0, s)
    assert got["correction_range"] == pytest.approx(base["correction_range"], rel=1e-10)
    # and the attack really does inflate what is written ...
    assert got["sum_abs_pk_as_written"] == pytest.approx(
        (1.0 + 2.0 * s) * base["sum_abs_pk_as_written"], rel=1e-12
    )
    assert got["n_terms_as_written"] == 2 * base["n_terms_as_written"]
    # ... and the canonical diagnostic does not move
    assert got["n_canonical_terms"] == base["n_canonical_terms"]
    assert got["sum_abs_pk"] == pytest.approx(base["sum_abs_pk"], rel=1e-10)
    assert got["max_abs_pk"] == pytest.approx(base["max_abs_pk"], rel=1e-10)
    assert got["cancellation_ratio"] == pytest.approx(
        base["cancellation_ratio"], rel=1e-9
    )
    assert _verdict(got) == _verdict(base)


def test_the_split_of_a_real_export_on_its_real_grid():
    """The audit's own case: the shipped 1-butanol ridge export on its grid.

    Whatever is on disk -- it is about to be re-exported -- the potential is
    unchanged to ~1e-10 at every node and the ratio does not move.
    """
    from parametrizani2.topology import read_frcmod

    if not (os.path.exists(BUTANOL_RIDGE) and os.path.exists(BUTANOL_GRID)):
        pytest.skip("butanol ridge export or grid not in this checkout")
    sets = read_frcmod(BUTANOL_RIDGE)
    z = np.load(BUTANOL_GRID, allow_pickle=True)
    meta = json.loads(str(z["meta_json"]))
    ok = z["ok"].astype(bool)
    ang = np.asarray(z["angles_instances_mm"], dtype=float)[ok]
    types = meta["atom_types"]
    cols = {}
    for j, quad in enumerate(meta["instances"]):
        cols.setdefault(_canon([types[i] for i in quad]), []).append(ang[:, j])
    angles = {k: np.column_stack(v) for k, v in cols.items()}
    assert set(sets) & set(angles), "no exported quartet matches a grid instance"

    base, corr0 = _diag(sets, angles)
    assert base["sum_abs_pk"] == base["sum_abs_pk_as_written"]
    for s in SPLITS:
        got, corr1 = _diag(_audit_split(sets, s), angles)
        assert _shape_deviation(corr0, corr1) < 1e-10 * max(1.0, s)
        assert got["sum_abs_pk_as_written"] > (1.0 + s) * base["sum_abs_pk"]
        assert got["cancellation_ratio"] == pytest.approx(
            base["cancellation_ratio"], rel=1e-9
        )
        # the verdict the shipped thresholds give is the verdict of the
        # potential: no rewrite can push a clean export into SEVERE
        assert _verdict(got) == _verdict(base)


# --------------------------------------------------------------------------
# 2. the other rewrites the brief named
# --------------------------------------------------------------------------


def test_idivf_redistribution_is_absorbed():
    """``PK=2, IDIVF=1`` == ``PK=9, IDIVF=3`` at PHASE + ``PK=1`` at PHASE+180."""
    one = {"a": ParameterSet("c3-c3-c3-hc", ("c3", "c3", "c3", "hc"),
                             [FitTerm(3, 2.0, 30.0, 1)])}
    two = {"a": ParameterSet("c3-c3-c3-hc", ("c3", "c3", "c3", "hc"),
                             [FitTerm(3, 9.0, 30.0, 3),
                              FitTerm(3, 1.0, 210.0, 1)])}
    phi = {"c3-c3-c3-hc": np.linspace(-180, 180, 73)[:, None]}
    a, ca = _diag(one, phi)
    b, cb = _diag(two, phi)
    assert _shape_deviation(ca, cb) < 1e-12
    assert b["sum_abs_pk_as_written"] == pytest.approx(4.0)
    assert a["sum_abs_pk"] == pytest.approx(2.0)
    assert b["sum_abs_pk"] == pytest.approx(2.0, abs=1e-12)
    assert b["cancellation_ratio"] == pytest.approx(a["cancellation_ratio"], rel=1e-12)


def test_a_negative_pk_is_the_same_potential_as_a_shifted_phase():
    """``-A`` at PHASE and ``A`` at PHASE+180 are one cosine (plus a constant)."""
    neg = {"a": ParameterSet("x", ("ca", "c", "ns", "hn"), [FitTerm(2, -3.5, 40.0)])}
    pos = {"a": ParameterSet("x", ("ca", "c", "ns", "hn"), [FitTerm(2, 3.5, 220.0)])}
    phi = {_canon(("ca", "c", "ns", "hn")): np.linspace(-180, 180, 91)[:, None]}
    a, ca = _diag(neg, phi)
    b, cb = _diag(pos, phi)
    assert _shape_deviation(ca, cb) < 1e-12
    assert a["sum_abs_pk"] == pytest.approx(b["sum_abs_pk"], rel=1e-12)


def test_a_quartet_split_across_its_two_spellings_is_one_type():
    """``a-b-c-d`` and ``d-c-b-a`` are one AMBER type, and grouped as one.

    As parameter sets they are additive -- which is what
    ``fitting.amber_correction`` does with sets -- so half of a series under
    each spelling is the whole series.
    """
    whole = {"q": ParameterSet("c3-c3-c3-oh", ("c3", "c3", "c3", "oh"),
                               [FitTerm(1, 6.0, 10.0), FitTerm(3, 2.0, 0.0)])}
    halves = {
        "fwd": ParameterSet("c3-c3-c3-oh", ("c3", "c3", "c3", "oh"),
                            [FitTerm(1, 9.0, 10.0), FitTerm(3, 1.0, 0.0)]),
        "rev": ParameterSet("oh-c3-c3-c3", ("oh", "c3", "c3", "c3"),
                            [FitTerm(1, 3.0, 190.0), FitTerm(3, 1.0, 0.0)]),
    }
    phi = {"c3-c3-c3-oh": np.random.default_rng(1).uniform(-180, 180, (200, 2))}
    a, ca = _diag(whole, phi)
    b, cb = _diag(halves, phi)
    assert _shape_deviation(ca, cb) < 1e-12
    assert b["n_canonical_terms"] == a["n_canonical_terms"] == 2
    assert b["sum_abs_pk_as_written"] == pytest.approx(14.0)
    assert b["sum_abs_pk"] == pytest.approx(a["sum_abs_pk"], rel=1e-12)
    assert b["max_abs_pk"] == pytest.approx(6.0, rel=1e-12)


def test_the_sign_of_pn_is_a_flag_not_a_periodicity():
    """AMBER reads ``PN = -3`` as "periodicity 3, another term follows"."""
    signed = {"a": ParameterSet("x", ("c3", "c3", "c3", "hc"),
                                [FitTerm(-3, 4.0, 15.0), FitTerm(3, 1.0, 195.0)])}
    plain = {"a": ParameterSet("x", ("c3", "c3", "c3", "hc"),
                               [FitTerm(3, 3.0, 15.0)])}
    series = fitting.canonical_torsion_series(signed)
    assert list(series) == [("c3-c3-c3-hc", 3)]
    z, count = series[("c3-c3-c3-hc", 3)]
    assert count == 2
    assert abs(z) == pytest.approx(3.0, rel=1e-12)
    assert math.degrees(math.atan2(z.imag, z.real)) == pytest.approx(15.0, abs=1e-9)
    phi = {"c3-c3-c3-hc": np.linspace(-180, 180, 61)[:, None]}
    assert fitting._cancellation_diagnostics(
        signed, _amber_energy(signed, phi), FitSettings(), quiet=True
    )["sum_abs_pk"] == pytest.approx(
        fitting._cancellation_diagnostics(
            plain, _amber_energy(plain, phi), FitSettings(), quiet=True
        )["sum_abs_pk"], rel=1e-12)


def test_a_constant_term_carries_no_amplitude():
    """``n = 0`` is a constant: no gradient, and not a legal AMBER record."""
    sets = {"a": ParameterSet("x", ("c3", "c3", "c3", "hc"),
                              [FitTerm(0, 50.0, 0.0), FitTerm(3, 1.0, 0.0)])}
    out = fitting._cancellation_diagnostics(
        sets, np.linspace(0, 2, 10), FitSettings(), quiet=True
    )
    assert out["sum_abs_pk"] == pytest.approx(1.0)
    assert out["sum_abs_pk_as_written"] == pytest.approx(51.0)


# --------------------------------------------------------------------------
# 3. files: what tleap builds, not what the lines say
# --------------------------------------------------------------------------


def _write(path, parameter_sets):
    from parametrizani2.topology import write_frcmod

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_frcmod(path, parameter_sets)


def _dihe_file(path, records):
    """A minimal frcmod holding only the given DIHE records."""
    path.write_text(
        "title\nMASS\n\nBOND\n\nANGLE\n\nDIHE\n"
        + "".join(f"{r}\n" for r in records)
        + "\nIMPROPER\n\nNONBON\n\n"
    )
    return str(path)


def _exact_sets(seed):
    """A synthetic series whose values the 4-decimal format holds exactly."""
    sets, angles = _synthetic(seed=seed)
    sets = {
        k: ParameterSet(ps.quartet_key, ps.atom_types,
                        [FitTerm(t.periodicity, round(t.pk, 4),
                                 round(t.phase, 4), 1) for t in ps.terms])
        for k, ps in sets.items()
    }
    return sets, angles


def test_the_audit_split_written_to_a_file_is_a_different_force_field(tmp_path):
    """On disk the split is a chain of negative-``PN`` lines -- and tleap
    keeps the first line of each ``|n|``.

    So the file's force field is the original with every amplitude multiplied
    by ``1 + s``, and the witness says exactly that.  The audit's "4,835" file
    is not the shipped potential rewritten; it is a 501x stronger one.  (The
    prmtop-level measurement is ``test_tleap_keeps_the_first_record_...``.)
    """
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    sets, _ = _exact_sets(seed=7)
    plain = str(tmp_path / "plain.frcmod")
    _write(plain, sets)
    a = pk_from_frcmod(plain)
    assert a["n_ignored_by_tleap"] == 0
    for s in (1.0, 50.0):
        split = str(tmp_path / f"split_{int(s)}.frcmod")
        _write(split, _audit_split(sets, s))
        dihe = [ln for ln in open(split).read().splitlines()
                if ln[:2].strip() and "-" in ln[:11]]
        n_neg = sum(1 for ln in dihe if float(ln.split()[4]) < 0)
        assert n_neg == len(dihe) - len(sets), "every line but each type's last continues"

        b = pk_from_frcmod(split)
        assert b["n_terms"] == 2 * a["n_terms"]
        assert b["n_ignored_by_tleap"] == a["n_terms"]
        assert b["n_canonical_terms"] == a["n_canonical_terms"]
        assert b["sum_abs_pk_as_written"] == pytest.approx(
            (1.0 + 2.0 * s) * a["sum_abs_pk"], rel=1e-9
        )
        assert b["sum_abs_pk"] == pytest.approx((1.0 + s) * a["sum_abs_pk"], rel=1e-9)


def test_dead_records_tleap_ignores_cannot_move_the_witness(tmp_path):
    """The attack that *does* preserve a tleap force field, and its defeat.

    Appending a second record for an (type, ``|n|``) already written changes
    nothing tleap builds -- it is ignored -- and inflated the pre-2026-12-09
    numerator without bound.
    """
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    sets, _ = _exact_sets(seed=11)
    plain = str(tmp_path / "plain.frcmod")
    _write(plain, sets)
    lines = open(plain).read().splitlines()
    i = lines.index("DIHE")
    dead = []
    for ps in sets.values():
        for t in ps.terms:
            dead.append(f"{ps.quartet_key:<11s}   1 999.0000        0.0000"
                        f"           {t.periodicity:d}.000")
    padded = str(tmp_path / "padded.frcmod")
    with open(padded, "w") as fh:
        fh.write("\n".join(lines[:i + 1] + [ln for ln in lines[i + 1:]
                                            if ln.strip() and "-" in ln[:11]]
                           + dead + ["", "IMPROPER", "", "NONBON", ""]) + "\n")
    a = pk_from_frcmod(plain)
    b = pk_from_frcmod(padded)
    assert b["n_ignored_by_tleap"] == len(dead) == a["n_terms"]
    assert b["sum_abs_pk_as_written"] == pytest.approx(
        a["sum_abs_pk"] + 999.0 * len(dead), rel=1e-12
    )
    assert b["sum_abs_pk"] == a["sum_abs_pk"]
    assert b["max_abs_pk"] == a["max_abs_pk"]


def test_reverse_spelling_with_a_new_periodicity_accumulates(tmp_path):
    """``c3-c3-c3-oh`` n=1 then ``oh-c3-c3-c3`` n=3: one type, two terms."""
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    got = pk_from_frcmod(_dihe_file(tmp_path / "rev.frcmod", [
        "c3-c3-c3-oh   1   9.0000       10.0000          -1.000",
        "oh-c3-c3-c3   1   3.0000      190.0000           3.000",
    ]))
    assert got["n_ignored_by_tleap"] == 0
    assert got["n_canonical_terms"] == 2
    assert got["sum_abs_pk"] == pytest.approx(12.0)


@pytest.mark.parametrize("pn_first", ["-1.000", "1.000"])
def test_reverse_spelling_with_the_same_periodicity_is_ignored(tmp_path, pn_first):
    """Same type, same ``|n|``, either spelling, chained or not: first wins."""
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    got = pk_from_frcmod(_dihe_file(tmp_path / "dup.frcmod", [
        f"c3-c3-c3-oh   1   9.0000       10.0000 {pn_first:>15s}",
        "oh-c3-c3-c3   1   3.0000      190.0000           1.000",
    ]))
    assert got["n_terms"] == 2
    assert got["n_ignored_by_tleap"] == 1
    assert got["sum_abs_pk_as_written"] == pytest.approx(12.0)
    assert got["sum_abs_pk"] == pytest.approx(9.0)


def test_a_finished_type_with_a_new_periodicity_is_extended_not_replaced(tmp_path):
    """tleap accumulates distinct ``|PN|`` across separately finished records.

    ``topology.read_frcmod`` would *replace* here (its docstring calls that
    AMBER's rule); the witness follows what tleap actually builds.
    """
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    got = pk_from_frcmod(_dihe_file(tmp_path / "two.frcmod", [
        "c3-c3-c3-c3   1   1.0000        0.0000           1.000",
        "c3-c3-c3-c3   1   0.5000        0.0000           3.000",
    ]))
    assert got["n_ignored_by_tleap"] == 0
    assert got["sum_abs_pk"] == pytest.approx(1.5)


def test_idivf_is_applied_per_record(tmp_path):
    """``PK=3, IDIVF=3`` is the same record as ``PK=1, IDIVF=1``."""
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    a = pk_from_frcmod(_dihe_file(tmp_path / "a.frcmod", [
        "c3-c3-c3-c3   3   3.0000        0.0000           1.000"]))
    b = pk_from_frcmod(_dihe_file(tmp_path / "b.frcmod", [
        "c3-c3-c3-c3   1   1.0000        0.0000           1.000"]))
    assert a["sum_abs_pk"] == pytest.approx(b["sum_abs_pk"]) == pytest.approx(1.0)


@pytest.mark.needs_ambertools
def test_tleap_keeps_the_first_record_per_type_and_periodicity(tmp_path):
    """The rule the witness depends on, measured on the real tleap.

    If a future AmberTools changes it, ``tleap_dihedral_series`` is stale and
    this fails rather than the witness drifting silently.
    """
    pytest.importorskip("parmed")
    from parametrizani2.topology import ambertools_available, generate_amber

    if not ambertools_available(("tleap",)):
        pytest.skip("tleap not available")
    try:
        from benchmarks.md_populations.forcefield import md_system
    except Exception:  # pragma: no cover
        pytest.skip("MD harness unavailable")
    import parmed

    from benchmarks.validation.cancellation_table import tleap_dihedral_series

    sysinfo = md_system("butanol")
    cases = {
        "chain_repeat": ["c3-c3-c3-c3   1   1.0000        0.0000          -1.000",
                         "c3-c3-c3-c3   1   0.5000       90.0000           1.000"],
        "records_new_n": ["c3-c3-c3-c3   1   1.0000        0.0000           1.000",
                          "c3-c3-c3-c3   1   0.5000        0.0000           3.000"],
        "reverse_same_n": ["oh-c3-c3-c3   1   0.5000       90.0000           1.000",
                           "c3-c3-c3-oh   1   1.0000        0.0000           1.000"],
        "dead_record": ["c3-c3-c3-oh   1   1.0000        0.0000           1.000",
                        "c3-c3-c3-oh   1 999.0000        0.0000           1.000"],
    }
    for name, records in cases.items():
        frc = _dihe_file(tmp_path / f"{name}.frcmod", records)
        built = generate_amber(sysinfo.mol2, frc, str(tmp_path / name),
                               prefix=name, force_field="gaff2")
        prm = parmed.load_file(built["prmtop"])
        expect, _ = tleap_dihedral_series(frc)
        for key, ps in expect.items():
            types = tuple(key.split("-"))
            got = {
                (round(d.type.per), round(d.type.phi_k, 4), round(d.type.phase % 360, 2))
                for d in prm.dihedrals
                if tuple(a.type for a in (d.atom1, d.atom2, d.atom3, d.atom4))
                in (types, types[::-1])
            }
            want = {(t.periodicity, round(t.pk / t.idivf, 4), round(t.phase % 360, 2))
                    for t in ps.terms}
            assert got == want, (name, key, got, want)


# --------------------------------------------------------------------------
# 4. structure
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_canonical_never_exceeds_as_written(seed):
    """Triangle inequality: collapsing phasors can only cancel, never add."""
    rng = np.random.default_rng(seed)
    sets = {}
    for q in range(3):
        types = ("c3", "c3", f"x{q}", "hc")
        terms = [
            FitTerm(int(rng.choice([1, -1, 2, 3, -3, 4, 6])),
                    float(rng.normal(0.0, 20.0)),
                    float(rng.uniform(0.0, 360.0)),
                    int(rng.integers(1, 4)))
            for _ in range(int(rng.integers(1, 9)))
        ]
        sets[f"k{q}"] = ParameterSet(_canon(types), types, terms)
    out = fitting._cancellation_diagnostics(
        sets, np.linspace(-1, 1, 10), FitSettings(), quiet=True
    )
    assert out["sum_abs_pk"] <= out["sum_abs_pk_as_written"] + 1e-12
    assert out["n_canonical_terms"] <= out["n_terms_as_written"]
    assert out["cancellation_ratio"] <= out["sum_abs_pk_as_written"] / 2.0 + 1e-12


def test_a_fit_writes_one_term_per_type_and_periodicity():
    """So, for a fit, canonical == as written, bit for bit.

    This is why canonicalising moves **no** number this project has
    published: every ``FitResult`` -- and therefore every frcmod exported
    from one -- carries at most one term per (type, ``|n|``).
    """
    rng = np.random.default_rng(3)
    phi = rng.uniform(-180, 180, size=(200, 2))
    r = np.radians(phi)
    e_ref = (3.0 * np.cos(r[:, 0]) + 1.2 * np.cos(3 * r[:, 1] - 0.4)
             + 0.6 * np.cos(2 * r[:, 0]) + rng.normal(0, 0.01, 200))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fitting.fit_surface(phi, e_ref, keys=["c3-c3-c3-hc", "c3-c3-oh-ho"])
    seen = [(k, abs(t.periodicity)) for k, ps in res.parameter_sets.items()
            for t in ps.terms]
    assert len(seen) == len(set(seen))
    corr = res.fitted - res.constant if res.fitted is not None else np.zeros(1)
    out = fitting._cancellation_diagnostics(
        res.parameter_sets, corr, res.settings, quiet=True
    )
    assert out["sum_abs_pk"] == out["sum_abs_pk_as_written"]
    assert out["sum_abs_pk"] == res.sum_abs_pk
    assert out["max_abs_pk"] == res.max_abs_pk


def test_every_shipped_frcmod_is_already_canonical():
    """The scoping result: nothing this project exported could game the ratio.

    Every committed fitted frcmod writes one line per (type, ``|n|``), so its
    canonical and as-written sums are **equal**, not merely close.  The ratio
    was gameable by a rewritten file, never by a shipped one.
    """
    from benchmarks.validation.cancellation_table import pk_from_frcmod

    paths = sorted(glob.glob(os.path.join(EXPORTED, "*_fitted*.frcmod")))
    if not paths:
        pytest.skip("no exported frcmods in this checkout")
    for path in paths:
        got = pk_from_frcmod(path)
        assert got["n_ignored_by_tleap"] == 0, path
        assert got["n_canonical_terms"] == got["n_terms"], path
        assert got["sum_abs_pk"] == got["sum_abs_pk_as_written"], path
        # and the project's own reader agrees with tleap on every one of them,
        # which it would not on a rewritten file
        from parametrizani2.topology import read_frcmod

        mine = read_frcmod(path)
        assert sum(len(ps.terms) for ps in mine.values()) == got["n_terms"], path
