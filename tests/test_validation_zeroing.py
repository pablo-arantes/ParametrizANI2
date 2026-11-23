"""Phase 3 task 5: the DESIGN 6.1 zeroing invariant, as a hard assertion.

The invariant that was never checked anywhere: the GAFF torsion energy
``mm.py`` removes when it computes ``E_MM`` must be exactly the GAFF torsion
energy the **written frcmod** removes.  ``mm.py`` already asserts a
term-level invariant internally, but against the *predicted*
``TorsionInventory.zero_targets()``.  These tests close the loop to
``topology.update_frcmod``, which is a different code path and the one that
ships.

Stated **per torsion term**, not per quartet key: a key-set comparison is
strictly weaker, and ``test_key_set_equality_is_too_weak`` proves it by
exhibiting a configuration that passes the key test and fails the term test.

Needs AmberTools (to have built the topology) and OpenMM (to enumerate the
prmtop's torsion terms), so every test skips cleanly without them.
"""

from __future__ import annotations

import pytest

pytest.importorskip("openmm", reason="OpenMM not available")

from benchmarks.validation.systems import cached_only  # noqa: E402
from benchmarks.validation.zeroing import zeroing_audit  # noqa: E402

needs_openmm = pytest.mark.needs_openmm
needs_ambertools = pytest.mark.needs_ambertools

MOLECULES = ["butanol", "ccssco", "butane"]


def _audit(name: str, zeroing: str = "atom_types"):
    if cached_only(name) is None:
        pytest.skip(
            f"no cached GAFF2 topology for {name!r}; build it with "
            "`python -c \"from benchmarks.validation.systems import "
            f"get_system; get_system('{name}')\"`"
        )
    return zeroing_audit(name, zeroing)


# --------------------------------------------------------------------------
# the invariant itself
# --------------------------------------------------------------------------


@needs_openmm
@needs_ambertools
@pytest.mark.parametrize("name", MOLECULES)
def test_mm_and_frcmod_remove_the_same_gaff_terms(name):
    """DESIGN 6.1, per TERM: the single most important cross-module invariant.

    ``mm.py`` zeroes a set of ``PeriodicTorsionForce`` terms; the frcmod
    removes the GAFF energy of a set of quartets (some by writing an
    explicit zero, the fitted ones by overwriting with fitted terms).  The
    two must cover the same terms, or the fitted series absorbs the
    difference with no diagnostic.
    """
    rec = _audit(name, "atom_types")
    assert rec["mm_error"] is None, rec["mm_error"]
    assert rec["mm_checked"] is True
    assert rec["key_sets_equal"], (
        f"{name}: mm.py zeroed {rec['mm_zeroed_quartet_keys']} but the frcmod "
        f"removes GAFF from {rec['frcmod_gaff_removed_quartets']}"
    )
    assert rec["term_counts_equal"], (
        f"{name}: mm.py zeroed {rec['mm_n_zeroed_terms']} term(s) but the "
        f"frcmod removes GAFF from {rec['n_terms_gaff_removed_by_frcmod']} "
        f"term(s)"
    )
    assert rec["n_terms_left_alive_by_mm"] == 0
    assert rec["n_terms_over_zeroed_by_mm"] == 0
    # the per-term count is recomputed independently of mm.py's own counter,
    # from the documented rule, so this is a cross-check and not a restatement
    assert rec["independent_count_matches_mm"], (
        f"{name}: mm.py reports {rec['mm_n_zeroed_terms']} zeroed term(s) but "
        f"an independent application of the rule gives "
        f"{rec['n_terms_independently_recomputed']}"
    )


@needs_openmm
@needs_ambertools
@pytest.mark.parametrize("name", MOLECULES)
def test_the_invariant_is_the_union_with_the_fitted_quartets(name):
    """``FrcmodUpdate.zeroed_quartets`` alone is NOT the right-hand side.

    ``update_frcmod`` reports the fitted quartets separately, because they
    receive fitted terms rather than an explicit zero line -- but their GAFF
    energy is gone just the same.  So the invariant is against
    ``zeroed_quartets | fitted_quartets``.  Asserting against
    ``zeroed_quartets`` alone, as DESIGN 6.1 and the Phase 3 brief both
    spell it, fails on every molecule even when everything is correct.

    This test pins that distinction so nobody "fixes" the invariant by
    dropping the union back out.
    """
    rec = _audit(name, "atom_types")
    assert rec["key_sets_equal"] is True
    assert rec["key_sets_equal_naive_zeroed_only"] is False
    assert set(rec["frcmod_fitted_quartets"]) == set(rec["driven_quartet_keys"])
    assert (
        rec["n_terms_gaff_removed_by_frcmod"]
        == rec["n_terms_the_frcmod_zeroes"] + rec["n_terms_carrying_fitted_quartets"]
    )


@needs_openmm
@needs_ambertools
@pytest.mark.parametrize("name", MOLECULES)
def test_mm_internal_check_agrees_with_the_inventory_prediction(name):
    """``mm.py``'s own term-level check and the frcmod agree on the count."""
    rec = _audit(name, "atom_types")
    assert rec["mm_n_zeroed_terms"] == rec["mm_n_terms_on_zero_targets"]
    assert rec["mm_n_terms_on_zero_targets"] == rec["n_terms_gaff_removed_by_frcmod"]


# --------------------------------------------------------------------------
# why the key-set formulation is not good enough
# --------------------------------------------------------------------------


@needs_openmm
@needs_ambertools
def test_key_set_equality_is_too_weak_on_butanol():
    """v1's index-level zeroing: all 7 keys match, 9 terms still carry GAFF.

    This is the measurement behind DESIGN 6.1's insistence on a per-term
    invariant, reproduced here as a test so the weaker formulation can never
    be substituted back in.
    """
    rec = _audit("butanol", "atom_indices")
    # the key sets agree ...
    assert rec["key_sets_equal"] is True
    # ... and the term counts do not
    assert rec["term_counts_equal"] is False
    assert rec["mm_n_zeroed_terms"] == 18
    assert rec["n_terms_gaff_removed_by_frcmod"] == 27
    assert rec["n_terms_left_alive_by_mm"] == 9


@needs_openmm
@needs_ambertools
def test_key_set_equality_is_too_weak_on_butane():
    """The same failure, larger: 3 keys match, 18 terms left carrying GAFF."""
    rec = _audit("butane", "atom_indices")
    assert rec["key_sets_equal"] is True
    assert rec["term_counts_equal"] is False
    assert rec["mm_n_zeroed_terms"] == 9
    assert rec["n_terms_gaff_removed_by_frcmod"] == 27
    assert rec["n_terms_left_alive_by_mm"] == 18


@needs_openmm
@needs_ambertools
def test_index_level_zeroing_is_harmless_only_when_each_bond_is_unique():
    """ccssco does not expose the weakness, and that is the point.

    Each fitted type bond there carries exactly one instance, so index-level
    and type-level zeroing coincide.  A validation suite that only tested
    ccssco would have concluded the key-set comparison was adequate.
    """
    rec = _audit("ccssco", "atom_indices")
    assert rec["key_sets_equal"] is True
    assert rec["term_counts_equal"] is True
    assert rec["n_terms_left_alive_by_mm"] == 0


@needs_openmm
@needs_ambertools
def test_mm_raises_by_default_on_a_zeroing_mismatch():
    """The guard is a hard failure, not a warning, in the shipped default."""
    from parametrizani2.mm import MMSettings, RestrainedMinimizer, ZeroingMismatchError

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    assert MMSettings().on_zeroing_mismatch == "raise"
    with pytest.raises(ZeroingMismatchError):
        RestrainedMinimizer(
            sysinfo.prmtop,
            inventory=sysinfo.inventory,
            settings=MMSettings(zeroing="atom_indices", check_structure=False),
        )


@needs_openmm
@needs_ambertools
def test_default_zeroing_mode_builds_without_raising():
    """And the default configuration passes its own guard."""
    from parametrizani2.mm import MMSettings, RestrainedMinimizer

    sysinfo = cached_only("butanol")
    if sysinfo is None:
        pytest.skip("no cached butanol topology")
    minimizer = RestrainedMinimizer(
        sysinfo.prmtop,
        inventory=sysinfo.inventory,
        settings=MMSettings(check_structure=False),
    )
    assert minimizer.zeroing.checked is True
    assert minimizer.zeroing.n_zeroed_terms == 27
