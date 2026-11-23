# The production chemistry layer

Phase 2, items 1 and 2.  Three new modules - `parametrizani2/conformers.py`,
`parametrizani2/reference.py`, `parametrizani2/mm.py` - plus
`tests/test_chemistry_layer.py` (35 tests, 7.7 s on this machine, all passing).

This is the Phase 1 benchmark's winning strategy turned into production code.
Nothing here re-opens the decisions of DESIGN.md 4.1, 6 or 11.1/11.3; what it
does do is state them as code, assert them at runtime, and name the three
places where the specification turned out to need sharpening (section 5).

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/python
$PY -m pytest tests/test_chemistry_layer.py -q          # 35 passed
$PY -m pytest -q                                        # 363 passed, whole repo
```

---

## 1. The public API

### `conformers.py`

| name | purpose |
|---|---|
| `MoleculeContext` | the molecule, its driven torsions and everything derived (ring flags, stereocentres, template fingerprint, atomic numbers).  Picklable: carries a molblock, rebuilds RDKit lazily.  `from_smiles` / `from_rdkit` / `from_specs` |
| `ConformerSettings` | every scientific knob, with the measured justification for each default in its docstring |
| `GenerationResult` | `ok`, `reason`, positions, achieved angles, angles *after* `SetDihedralDeg`, per-candidate results, `meta` |
| `RDKitSequentialGenerator` | strategy (a), one member of the multi-start set |
| `WarmStartGenerator` | strategy (b), an **extra** member - `twist_mode` `"mm"` or `"rdkit"` |
| `MultiStartGenerator` | strategy (c), the default; `score_candidate`, `last_result` |
| `make_generator(ctx, scorer=, mm_driver=, n_starts=)` | assembles the decided default and enforces the ring policy before any compute |
| `check_ring_policy`, `driven_ring_memberships`, `RingPolicy`, `RingPolicyError` | DESIGN 11.3's refusal and requirements |
| `ring_reachability_prescan` | the mandatory pre-scan for endocyclic torsions |
| `discover_rotamers`, `RotamerTorsion`, `nondriven_rotamer_torsions`, `recommended_n_starts`, `build_starts`, `StartSpec` | the hidden variables and the multi-start set |
| `fingerprint`, `compare_structures`, `StructureDiff`, `potential_stereocenters`, `min_nonbonded_distance`, `measure_quartets`, `max_angle_error`, `verify_generated` | structural integrity, shared with `reference.py` and `mm.py` |
| `GeneratorFailure` | raised by `geometry_at`, carries the logged `reason` |

Every generator exposes both `generate(target, hint) -> GenerationResult`
(failure as data) and `geometry_at(target, hint) -> ndarray` (the
`driver.GeometrySource` protocol, which signals failure by raising).

### `reference.py`

| name | purpose |
|---|---|
| `ReferenceOptimizer(ctx, instances=, settings=, **overrides)` | the n-D constrained optimization.  `run` -> `ReferenceResult`, `optimize` -> `driver.ReferenceOutcome`, `score` -> the multi-start selector, `energy` -> single point, `cached_result` -> the memo |
| `ReferenceSettings` | backend, `fmax`, `steps`, optimizer, dtype, `energy_unit`, `input_tol_deg`, `angle_tol_deg`, `check_structure`, `calculator_factory`, `cache_size` |
| `ReferenceResult` | energy, geometry, achieved angles, **every instance angle**, `input_offset_deg`, `converged`, `n_steps`, `fmax_reached` |
| `SUPPORTED_BACKENDS`, `TORCHANI_MODELS`, `normalize_backend`, `make_calculator`, `AIMNet2Calculator` | all four v1 backends, selected by v1's method strings |
| `pull_range_deg(d)` | 45 deg at `d <= 2`, 30 deg at `d >= 3` |
| `ReferencePullRangeError`, `BackendUnavailableError` | loud refusals |

### `mm.py`

| name | purpose |
|---|---|
| `RestrainedMinimizer(prmtop, inventory=, ctx=, zero_driven=, reference=)` | `run` -> `MMResult`, `minimize` -> `driver.MMOutcome`, `relax_to` / `drive` -> the warm-start driver, `set_targets` |
| `MMSettings` | `force_constant_kj`, `tolerance_kj_nm`, `max_iterations`, `mm_mode`, `zeroing`, `on_zeroing_mismatch`, `angle_tol_deg`, `penalty_warn_kcal`, platform |
| `MMResult` | `e_mm` (restraint removed), `e_total`, `e_restraint`, geometry, achieved angles, **every instance angle** |
| `ZeroingReport` + `RestrainedMinimizer.zeroed_quartet_keys` / `expected_zero_targets()` | the DESIGN 6.1 invariant, exposed for Phase 3 to assert from outside |
| `read_prmtop_atom_types` | `AMBER_ATOM_TYPE`, which the type-level zeroing is keyed on |
| `ZeroingMismatchError`, `MMConfigurationError`, `MMError` | loud refusals |

Wiring a complete point (this is what the end-to-end test does):

```python
inventory = topology.build_torsion_inventory(prep.topology, specs)
ctx       = conformers.MoleculeContext.from_specs(smiles, specs)
ref       = reference.ReferenceOptimizer(ctx, instances=[i.indices for i in inventory.instances])
generator = conformers.make_generator(ctx, scorer=ref.score)          # same `ref` object
mm        = mm.RestrainedMinimizer(prep.prmtop, inventory=inventory, ctx=ctx)
point     = driver.PointComputer(generator, ref, mm).compute(0, target)
```

Passing the *same* `ReferenceOptimizer` to `make_generator` and to
`PointComputer` matters: its memo is what makes a multi-start point cost
`n_starts` reference optimizations instead of `n_starts + 1`.  That is asserted
in the end-to-end test (exactly 4 optimizations for `n_starts = 4`).

---

## 2. What was lifted from the benchmark, and what changed

### Lifted essentially as-is

* **`benchmarks/conformer_bench/geometry.py`** - the whole structural-integrity
  layer: `StructureFingerprint`, `fingerprint`, `StructureDiff.problems`,
  `compare_structures`, `_chiral_parity`, `min_nonbonded_distance`,
  `potential_stereocenters`, and the strain/clash thresholds (ring 10%, bond
  15%, clash ratio 1.0).  The `parity_atoms` split - and the comment explaining
  why it exists - carried over verbatim; it is the trap that flagged 100% of
  points in the benchmark's first run.
* **`strategies.RdkitSequential`** - the embed / preset / `SetDihedralDeg` /
  verify / restrained-MMFF sequence, including the per-torsion ring branch and
  the `while ff.Minimize(...) and rounds > 0` loop.
* **`strategies.WarmStart`** - the stepped driving, the `"mm"` and `"rdkit"`
  twist modes, the anchor selection by `types.periodic_distance`.
* **`reference.ReferenceOptimizer`** - the single `FixInternals(dihedrals_deg)`
  over all `d`, the BFGS call, the `ValueError`/`"did not converge"` →
  `constraint_shake_failed` mapping, and all three finite-value guards with the
  `nan > tol` reasoning intact.
* **`mm.RestrainedMinimizer`** - the `CustomTorsionForce("k*(1-cos(theta-theta0))")`
  with `theta0` per torsion, the dedicated force group, the subtraction,
  `constraints=None`, and `drive()`.
* **`benchmarks/ground_truth/generate.py`** (Agent C) - the `driver` protocol
  shapes: `geometry_at` / `optimize` / `minimize`, `meta` contents, and the
  `angles_instances` keying.

The benchmark package is untouched and still passes (`tests/test_conformer_bench.py`
runs green inside the 363-test suite), so Phase 3 can re-run it.

### Changed, and why

1. **Type-level zeroing, and the invariant is checked per term.**  The
   benchmark zeroed every torsion sharing a driven central bond *by atom
   index*.  The frcmod zeroes by atom **type**.  `mm.py` now zeroes by central
   type bond and asserts set equality against
   `topology.TorsionInventory.zero_targets()` at build time.  This is section 4.
2. **Rotamers are discovered, not hand-listed.**  `discover_rotamers` finds
   every non-driven acyclic single bond and classifies a rotor as *symmetric*
   when one end carries three or more equivalent terminal substituents (a
   methyl's 120 deg period makes three of the four presets identical).
   Excluding those leaves exactly the torsions the benchmark chose by hand:
   `(2, 3, 4, 14)` on 1-butanol and `(3, 4, 5, 13)` on `CH3CH2SSCH2OH`.
3. **The input-offset assertion.**  `FixInternals` cannot drive, so
   `reference.run` measures the input geometry's angles first.  Beyond
   `pull_range_deg(d)` it **raises** `ReferencePullRangeError` (a contract
   violation by the generator, not a hard-to-reach point); between
   `input_tol_deg` and the pull range it returns `ok=False` with
   `ref_input_off_target:<offset>`.  The benchmark relied on the generator's own
   verification and on `FixInternals` happening to raise.
4. **A memo on the reference optimizer.**  The benchmark ran the reference
   optimization once per candidate inside its own loop.  Production has to go
   through `driver.PointComputer`, which re-runs the reference on the winning
   start; memoizing `(target, positions) -> ReferenceResult` (a deterministic
   function) removes that extra optimization and is also how
   `mm_mode="single_point_at_reference"` finds the reference geometry.
5. **`position_constraints="ring_relaxed"`** replaces v1's split as the
   automatic choice for ring systems - see section 5.3.
6. **Backends.**  All four v1 families, selected with v1's method strings and
   v1's normalization (`lower()`, `-`/space → `_`, membership in v1's
   `SUPPORTED_METHODS`), plus the hyphenated spellings v1 would reject
   (`"ANI-2x"`).  Differences: BFGS not LBFGS (DESIGN 6); eV → kcal/mol for all
   four, since all four are ASE calculators (section 5.4); and the AIMNet2
   model file is **located**, never git-cloned - production code must not fetch
   weights from the network.
7. **`ase_a4` is not reproduced.**  The benchmark kept a bug-faithful port of
   v1's maskless `ase.Atoms.set_dihedral` (which moves only atom 4, stretching
   bonds by 5-31%) as a control.  `WarmStartGenerator` refuses
   `twist_mode="ase_a4"` with a message saying why.  The control stays in the
   benchmark, where it belongs.
8. **`mm_mode="single_point_at_reference"`** is new (DESIGN 11.1 option (ii));
   the benchmark only had independent relaxation.

---

## 3. The decided default, re-measured by the production code

`conformers.make_generator` → `n_starts = 4` RDKit sequential members with a
fresh ETKDG seed *and* a preset of every asymmetric non-driven rotamer, keeping
the lowest `E_ref`.  Five targets on the benchmark's 15 deg grid, 1-butanol
`d = 2`, ANI-2x, `fmax = 0.01` eV/A, `steps = 500`:

| quantity | this implementation | Phase 1 benchmark |
|---|---|---|
| `E_ref` spread over the 4 starts | mean **0.775**, max 1.175 | median 0.783, max 1.932 |
| start 0 alone, gap above the best branch | mean **0.358**, max 0.863 | mean 0.280-0.412, max 1.933 |
| fit tolerance for comparison | 0.05 | 0.05 |

So the production code reproduces the benchmark's central finding
independently: a single start is a third of a kcal/mol off the best branch on
average, seven times the fit tolerance, and multi-start removes it by
construction.  The unit test asserts the weaker, deterministic form of this -
the multi-start result equals the minimum over the starts, and the branch
spread exceeds 0.05 kcal/mol - scored on MMFF so it needs no ML potential.

`n_starts` is configurable, `n_starts="auto"` calls `recommended_n_starts`, and
both the constant and the function carry the "validated at `d = 2`, **not** at
`d = 3`" warning in their docstrings.

---

## 4. The zeroing invariant, and a correction to how DESIGN 6.1 states it

DESIGN 6.1 says `mm.py` must zero "exactly the same set" as the frcmod.  Read
as a set of **quartet keys**, that test is too weak to catch the failure it
exists to catch.

On 1-butanol at `d = 2`, both driven central bonds are `c3-c3`, so
`topology.zero_targets` returns seven quartet keys and the type-level zeroing
hits 27 of the molecule's 30 proper torsion terms (only the three about the
`c3-oh` bond survive):

```
zeroed = expected = c3-c3-c3-c3, c3-c3-c3-h1, c3-c3-c3-hc, c3-c3-c3-oh,
                    h1-c3-c3-hc, hc-c3-c3-hc, hc-c3-c3-oh
```

v1's index-level zeroing hits **the same seven keys** - and leaves **nine
torsion terms** about the `C0-C1` bond carrying their GAFF energy, which the
frcmod removes.  A key-set comparison passes; `E_MM` is wrong.

So the invariant is implemented and asserted **per torsion term**: every proper
term whose quartet key is in `zero_targets` must be zeroed, and no other term
may be.  `ZeroingReport` reports `n_zeroed_terms` and
`n_terms_on_zero_targets` alongside the key sets, and
`tests/test_chemistry_layer.py::test_index_level_zeroing_is_detected_as_a_mismatch`
pins the behaviour.  Phase 3 item 5 should assert the term counts, not only the
key sets.

Three related details:

* **Impropers are excluded.**  AMBER puts improper dihedrals in the same
  `PeriodicTorsionForce`.  Their middle pair is not a bond and the frcmod's
  `DIHE` section never touches them, so a term is treated as proper only when
  all three of its bonds exist in `prmtop.topology.bonds()`.
* **DESIGN 6.1's "25 of the molecule's 30 torsions"** is ambiguous rather than
  wrong: the measured figure is **27 of 30** terms zeroed, of which 25 are not
  one of the two driven instances.  Worth making explicit, because 27 is the
  number the code and the tests use.
* **The invariant cannot be checked without an inventory.**  Constructing a
  `RestrainedMinimizer` without one logs a prominent warning naming the set it
  zeroed, and `ZeroingReport.checked` stays `False`.

It also holds on the ring system (cyclohexylmethanol, one exocyclic + one
endocyclic torsion, two distinct central type bonds `c3-c6` and `c6-c6`, nine
quartet keys) - that is a separate test.

---

## 5. What I think is wrong, or under-specified, in DESIGN 4.1 / 6

### 5.1 The key-set form of the 6.1 invariant is insufficient

Section 4.  This is the substantive one.

### 5.2 The rotamer-count explanation of the `d = 3` shortfall does not hold

DESIGN 4.1 and the benchmark's section 5.2 attribute `n_starts = 4` falling
short at `d = 3` to rotor count: *"`CH3CH2SSCH2OH` has two non-driven rotamers;
4 presets of one of them is not enough"*, and conclude that `n_starts` should
scale with that count.

But 1-butanol also has two non-driven rotors - the hydroxyl **and** the terminal
methyl - and the benchmark preset only the hydroxyl on both molecules.
Automatic discovery finds one *effective* (asymmetric) rotor on each system:
butanol's `C-C-O-H` and `CH3CH2SSCH2OH`'s `S-C-O-H`.  The second rotor on each
is a methyl, whose 120 deg period makes three of the four presets the same
conformer.  The two systems therefore have the **same** effective rotor count,
and whatever makes `d = 3` harder (more branches intrinsic to the extra
dimension, or the pull range shrinking from 45 to 30 deg) is not the rotor
count.

Consequence: `recommended_n_starts` is implemented and documented, but its
docstring says plainly that it cannot be trusted to fix `d >= 3` and that the
8/16-start sweep locating the knee was never run.  At `d >= 3`, raise
`n_starts` deliberately.

### 5.3 DESIGN 6 and DESIGN 11.3 pull in opposite directions on position constraints

DESIGN 6 says position constraints are "off by default, enabled only for ring
torsions".  DESIGN 11.3 item 2 says v1's split needs rethinking precisely
*because* its strict `(0.05, 200)` on non-ring atoms "pins an acyclic driven
torsion's terminals so the ring cannot relax against it".  Enabling v1's split
verbatim for rings therefore enables the thing 11.3 asks to be fixed.

Resolved with a third mode, `"ring_relaxed"`, which is what `"auto"` selects
when a driven torsion is endocyclic: a weak `(0.5 A, 20)` constraint on ring
atoms that are **not** part of a driven torsion, and nothing else pinned.
`"v1"` remains available verbatim for comparison, and `"off"` stays the
automatic choice for acyclic systems.  This is an interpretation of the spec,
not a measurement - the benchmark did not compare `"ring_relaxed"` against
`"v1"` on the ring grid, so it is a Phase 3 comparison.

### 5.4 v1's AIMNet2 unit conversion looks wrong (flagged, not verified)

v1's `_calc_aimnet2` computes `atoms.get_potential_energy() * HARTREE_TO_KCAL`,
i.e. it treats an ASE calculator's energy as Hartree.  ASE's contract is eV and
the released AIMNet2 `.jpt` models emit eV, which would make v1's AIMNet2
energies wrong by a factor of ~27.  No AIMNet2 model file was available on this
machine, so **this is flagged and not verified**.  `ReferenceSettings.energy_unit`
is explicit, defaults to `"eV"` for every backend, and accepts `"hartree"` for
anyone reproducing v1's numbers.  (v1's TorchANI path is self-consistent: it
takes the energy from the model in Hartree, not from the ASE calculator.)

### 5.5 The silent-NaN mode is version-dependent

DESIGN 6 describes a diverging SHAKE that "does not raise": ASE warns about
overflow, continues with NaN coordinates, and `nan > tol` is `False`.  On
ASE 3.28.0 I could not reach the *silent* variant through NaN forces -
`FixInternals.adjust_positions` runs its 50 sweeps (because `nan < epsilon` is
also `False`) and then raises `ValueError: ... did not converge`, which the code
maps to `ref_constraint_shake_failed`.  The benchmark hit the silent variant for
real on the ring system, so the guard stays mandatory; the test exercises it at
its seam (an optimization that reports success and leaves NaN behind) plus a
second test asserting that NaN forces never yield `ok=True` by any route.  The
`nan > tol` trap itself has its own one-line test.

### 5.6 Smaller notes for the coordinator

* `driver.ReferenceOutcome` has no `angles_instances` field and `driver.py` is
  frozen, so the reference side's instance angles travel in
  `meta["angles_instances"]` → `SamplePoint.meta["ref_angles_instances"]`.  It
  is a **list** keyed by position, not a dict: `store.py`'s `_jsonable`
  stringifies dict keys, so a dict would come back with `"0"` instead of `0`.
  `SamplePoint.angles_instances` (the MM side, which is what
  `angle_source="mm"` uses) has a typed path in the store and keeps integer
  keys.  A Phase 3 `angle_source="ref"` comparison must read the list.
* `MultiStartGenerator.meta["branch_gap"]` - second best minus best, the
  benchmark's decisive metric, free at every point - cannot reach the
  `SamplePoint`, because `GeometrySource` returns only coordinates.  It is
  logged per point and kept on `MultiStartGenerator.last_result`.  If it is
  wanted in the table, that needs a `driver.py` change.
* `energy_cap` is required for endocyclic torsions by `check_ring_policy` but
  is *applied* by `FitSettings.energy_cap`, since a cap is only meaningful
  against the global minimum of the surface, which a single point cannot know.

---

## 6. Known limitations

* **`n_starts = 4` is validated at `d = 2` only** - 5.2 above, and the
  benchmark's own first follow-up.
* **Ring coverage is still poor and that is a property of the problem.**  Two
  fitted torsions in one ring are refused.  For one endocyclic torsion, warm
  start plus multi-start is implemented and the pre-scan is available, but no
  policy reached more than 16 of 24 target points in Phase 1 and the reachable
  set spans 88 kcal/mol.  `ring_reachability_prescan` defaults to the cheap
  generator-only scan; the benchmark's 33%/81% figures came from
  generator + reference, which this function also supports via `scorer`.
* **The MM-side hysteresis is not addressed.**  At `d = 3` warm start showed
  `E_ref` hysteresis 0.001 kcal/mol and `E_MM` hysteresis 2.70 at p95, giving
  1.06 in `delta`: reference-degenerate geometries relax to different minima on
  the zeroed-torsion surface.  `mm_mode="single_point_at_reference"` is the
  lever and is implemented, but it is not the default (DESIGN 11.1) and I did
  not measure whether it removes the effect.
* **Only ANI-2x was exercised.**  AIMNet2 (no model file), MACE and GFN2-xTB are
  wired and selected the way v1 selects them, but not run here.  `xtb` and
  `mace-torch` are installed, so a smoke test is cheap for whoever needs them.
* **`fmax = 0.01` / `steps = 500` were not varied**, as in Phase 1.
* **`position_constraints="ring_relaxed"` is unmeasured** - 5.3 above.
* **The structural checks cost a full distance matrix per geometry**
  (`min_nonbonded_distance` is `O(n^2)` in Python).  At 15-25 atoms that is
  noise next to one ANI-2x optimization; on a 100-atom ligand it will show, and
  `check_structure=False` is the escape hatch.
* **`MoleculeContext` carries a V2000 molblock**, so it is limited to 999
  atoms.
* **The whole layer assumes the atom order survives antechamber and tleap.**
  It is asserted rather than hoped for - prmtop atomic numbers against the
  molecule, prmtop atom types against the mol2's, and the driven quartets
  against the prmtop's bond list - and a mismatch raises `MMError`.
