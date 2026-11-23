"""Basis construction and design-matrix assembly."""

from __future__ import annotations

import numpy as np
import pytest

from parametrizani2.basis import (
    GAFF_PERIODICITIES,
    HOPKINS_PERIODICITIES,
    ROTPROF_RUN_SEQUENCES,
    V1_MULTIPLICITIES,
    V1_PHASE_OFFSETS,
    V1_RUN_SEQUENCES,
    BasisColumn,
    TorsionBasis,
    basis_periodicities,
    default_term_priority,
    duplicate_column_pairs,
    legacy_design_matrix,
    nested_term_sequences,
)


# --------------------------------------------------------------------------
# the default Fourier basis
# --------------------------------------------------------------------------


def test_column_count_asymmetric_and_symmetric():
    term_sets = {"q1": GAFF_PERIODICITIES, "q2": GAFF_PERIODICITIES}
    asym = TorsionBasis.fourier(term_sets)
    sym = TorsionBasis.fourier(term_sets, phase_mode="symmetric")
    # 1 global constant + 2 columns per periodicity per quartet
    assert asym.n_columns == 1 + 2 * 5 * 2
    assert sym.n_columns == 1 + 5 * 2
    assert asym.labels[0] == "const"
    assert asym.constant_index == 0
    assert sym.constant_index == 0
    assert asym.quartet_keys == ["q1", "q2"]


def test_single_global_constant_only():
    """The fix for issue 1: exactly one constant column, whatever d is."""
    for d in (1, 2, 3, 5):
        basis = TorsionBasis.fourier({f"q{i}": (1, 3) for i in range(d)})
        consts = [c for c in basis.columns if c.kind == "const"]
        assert len(consts) == 1
        assert basis.n_columns == 1 + 4 * d


def test_no_global_constant_option():
    basis = TorsionBasis.fourier({"q": (3,)}, global_constant=False)
    assert basis.constant_index is None
    assert basis.n_columns == 2


def test_zero_periodicity_rejected():
    with pytest.raises(ValueError, match="not allowed"):
        TorsionBasis.fourier({"q": (0, 1, 3)})


def test_duplicate_periodicity_rejected():
    with pytest.raises(ValueError, match="duplicate periodicity"):
        TorsionBasis.fourier({"q": (3, 3)})


def test_bad_phase_mode():
    with pytest.raises(ValueError, match="phase_mode"):
        TorsionBasis.fourier({"q": (3,)}, phase_mode="free")


def test_basis_periodicities_named():
    assert basis_periodicities("gaff") == (1, 2, 3, 4, 6)
    assert basis_periodicities("hopkins") == (1, 2, 3, 4, 5)
    with pytest.raises(ValueError):
        basis_periodicities("made-up")


# --------------------------------------------------------------------------
# the design matrix: sum over torsion instances
# --------------------------------------------------------------------------


def test_design_matrix_sums_over_instances():
    """`shared` mode: a column is the sum over every instance of the quartet."""
    basis = TorsionBasis.fourier({"q": (3,)})
    phi = np.array([[10.0, 130.0, -110.0], [0.0, 120.0, -120.0]])
    A = basis.design_matrix({"q": phi})
    assert A.shape == (2, 3)
    expect_cos = np.sum(np.cos(np.radians(3 * phi)), axis=1)
    expect_sin = np.sum(np.sin(np.radians(3 * phi)), axis=1)
    assert np.allclose(A[:, 0], 1.0)
    assert np.allclose(A[:, 1], expect_cos)
    assert np.allclose(A[:, 2], expect_sin)


def test_design_matrix_1d_input_is_one_instance():
    basis = TorsionBasis.fourier({"q": (2,)})
    phi = np.array([30.0, 60.0])
    A = basis.design_matrix({"q": phi})
    assert np.allclose(A[:, 1], np.cos(np.radians(2 * phi)))


def test_design_matrix_wraps_on_entry():
    """190 deg and -170 deg are the same point and must give the same row."""
    basis = TorsionBasis.fourier({"q": GAFF_PERIODICITIES})
    a = basis.design_matrix({"q": np.array([190.0])})
    b = basis.design_matrix({"q": np.array([-170.0])})
    assert np.allclose(a, b, atol=1e-12)


def test_design_matrix_rejects_nan():
    basis = TorsionBasis.fourier({"q": (3,)})
    with pytest.raises(ValueError, match="non-finite"):
        basis.design_matrix({"q": np.array([0.0, np.nan])})


def test_design_matrix_rejects_missing_quartet():
    basis = TorsionBasis.fourier({"q1": (3,), "q2": (3,)})
    with pytest.raises(KeyError, match="q2"):
        basis.design_matrix({"q1": np.array([0.0])})


def test_design_matrix_rejects_ragged_blocks():
    basis = TorsionBasis.fourier({"q1": (3,), "q2": (3,)})
    with pytest.raises(ValueError, match="points"):
        basis.design_matrix({"q1": np.zeros(3), "q2": np.zeros(2)})


def test_design_matrix_rejects_empty():
    basis = TorsionBasis.fourier({"q": (3,)})
    with pytest.raises(ValueError, match="no points"):
        basis.design_matrix({"q": np.zeros((0, 1))})


def test_symmetric_methyl_kills_odd_periodicities():
    """Three instances at phi, phi+120, phi-120: only n=3 and n=6 survive.

    This is physics, not a bug: a symmetric methyl rotor has no 1-, 2-, 4- or
    5-fold Fourier component.  The engine must notice (zero columns) rather
    than return arbitrary coefficients for them.
    """
    basis = TorsionBasis.fourier({"q": (1, 2, 3, 4, 6)})
    phi0 = np.linspace(-180, 180, 37)
    phi = np.column_stack([phi0, phi0 + 120.0, phi0 - 120.0])
    A = basis.design_matrix({"q": phi})
    norms = np.linalg.norm(A, axis=0)
    labels = basis.labels
    zero = {labels[j] for j in np.flatnonzero(norms < 1e-9)}
    for n in (1, 2, 4):
        assert f"q|cos n={n}" in zero
        assert f"q|sin n={n}" in zero
    assert norms[labels.index("q|cos n=3")] > 1.0
    assert norms[labels.index("q|cos n=6")] > 1.0


# --------------------------------------------------------------------------
# nested term ladders (model selection)
# --------------------------------------------------------------------------


def test_default_term_priority():
    assert default_term_priority(GAFF_PERIODICITIES) == (3, 1, 2, 4, 6)
    assert default_term_priority(HOPKINS_PERIODICITIES) == (3, 1, 2, 4, 5)


def test_nested_term_sequences_are_nested():
    ladder = nested_term_sequences(GAFF_PERIODICITIES)
    assert ladder == ((3,), (1, 3), (1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 4, 6))
    for lo, hi in zip(ladder, ladder[1:]):
        assert set(lo) < set(hi)


def test_nested_term_sequences_custom_priority():
    ladder = nested_term_sequences((1, 2, 3), priority=(2, 1, 3))
    assert ladder == ((2,), (1, 2), (1, 2, 3))


def test_nested_term_sequences_rejects_incomplete_priority():
    with pytest.raises(ValueError, match="does not cover"):
        nested_term_sequences((1, 2, 3), priority=(1, 2))


# --------------------------------------------------------------------------
# issue 2: duplicate columns
# --------------------------------------------------------------------------


def test_duplicate_detection_rotprof_convention():
    """cos(3*(phi-120)) == cos(3*phi): an exact duplicate column."""
    basis = TorsionBasis(
        (
            BasisColumn("legacy", "q", 3, 0.0, 1.0, "rotprof"),
            BasisColumn("legacy", "q", 3, 120.0, 1.0, "rotprof"),
        )
    )
    assert duplicate_column_pairs(basis)
    phi = np.linspace(-180, 180, 24)
    A = basis.design_matrix({"q": phi})
    assert np.allclose(A[:, 0], A[:, 1], atol=1e-12)
    assert np.linalg.matrix_rank(A) == 1


def test_no_duplicate_under_amber_convention():
    """cos(3*phi - 120) is a genuine phase shift, not a duplicate."""
    basis = TorsionBasis(
        (
            BasisColumn("legacy", "q", 3, 0.0, 1.0, "amber"),
            BasisColumn("legacy", "q", 3, 120.0, 1.0, "amber"),
        )
    )
    assert duplicate_column_pairs(basis) == []
    phi = np.linspace(-180, 180, 24)
    A = basis.design_matrix({"q": phi})
    assert np.linalg.matrix_rank(A) == 2


def test_amber_convention_duplicate_at_offset_360():
    basis = TorsionBasis(
        (
            BasisColumn("legacy", "q", 3, 0.0, 1.0, "amber"),
            BasisColumn("legacy", "q", 3, 360.0, 1.0, "amber"),
        )
    )
    assert duplicate_column_pairs(basis)


def test_shipped_rotprof_basis_has_no_live_duplicates():
    """CONFIRMS the latent-hazard claim for the basis rotprof.py ships.

    With ``mult=[0,1,1,2,2,3,6]`` / ``offsets=[0,0,120,0,120,0,0]`` none of
    the seven run sequences ever activates two analytically identical
    columns, for any d, as long as the ``mult=0`` term is kept on one
    dihedral only.  The hazard is real but dormant: it would fire the moment
    a ``mult=3`` or ``mult=6`` term with ``offset=120`` were added to the list.
    """
    for sequence in ROTPROF_RUN_SEQUENCES:
        for d in (1, 2, 3):
            basis = TorsionBasis.legacy(
                [f"dih{i + 1}" for i in range(d)],
                sequence,
                convention="rotprof",
                mult0_rule="first",
            )
            assert duplicate_column_pairs(basis) == [], (sequence, d)


def test_mult0_on_every_dihedral_is_detected_as_duplicate():
    with pytest.raises(ValueError, match="identical columns"):
        TorsionBasis.legacy(["a", "b"], (0, 3), mult0_rule="all")


def test_mult0_rules_change_the_column_count():
    for rule, expected in (("first", 7), ("all", 8), ("none", 6)):
        basis = TorsionBasis.legacy(
            ["a", "b"], (0, 3, 5, 6), mult0_rule=rule,
            allow_duplicate_columns=True,
        )
        assert basis.n_columns == expected, rule


def test_legacy_column_matches_v1_formula():
    phi = np.array([17.0, -133.0])
    basis = TorsionBasis.legacy(["q"], (2,), convention="amber")
    A = basis.design_matrix({"q": phi})
    n = V1_MULTIPLICITIES[2]
    off = V1_PHASE_OFFSETS[2]
    assert np.allclose(A[:, 0], 1.0 + np.cos(np.radians(n * phi - off)))


def test_legacy_design_matrix_column_order_is_dihedral_major():
    phis = np.zeros((3, 2))
    _A, labels = legacy_design_matrix(phis, (0, 3, 5), mult0_rule="first")
    assert labels[0].startswith("dih1")
    assert labels[-1].startswith("dih2")
    # dihedral 1 gets mult 0, 2, 3 and dihedral 2 only 2, 3
    assert len(labels) == 5


def test_v1_never_activates_the_mult2_offset120_term():
    """The reason v1 and rotprof.py can agree term-for-term (see report)."""
    assert all(4 not in seq for seq in V1_RUN_SEQUENCES)
    assert 4 in ROTPROF_RUN_SEQUENCES[-1]
