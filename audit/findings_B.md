# Auditor B — bookkeeping bugs of the instance-keying class

Independent adversarial audit of `ParametrizANI2`. I did not write this code.
Everything below was measured by me, through the package's **public API only**,
with code in `audit/B_*.py` and raw numbers in `audit/data/B_*.json`. Nothing
from `tests/**` or `benchmarks/**` was imported, copied or executed; those files
were read only to find out how a reported number was produced.

Environment: `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`
(Python 3.12.13, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.09.5, ParmEd 4.3.1,
ASE 3.28.0, torch 2.8.0, OpenMM 8.5.1, AmberTools 24.8, `tleap`/`antechamber`/
`parmchk2` from the same prefix). `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OPENMM_CPU_THREADS=2`, CPU only. Seeds are in each script's docstring
(`numpy.random.default_rng(0..4)`; `antechamber` at the package default
`random_seed=0xF00D`).

**Headline: no claim in my ten assignments is falsified in a way that changes a
physical result, and the four invariants I could attack hardest (reversal,
relabelling, wildcard default, IDIVF) are confirmed more strongly than the
reports claim them. Three real bookkeeping defects are new, all of the "silent"
family, none of them blocking: an IDIVF override that rescales the exported
amplitudes, a 0-/1-based off-by-one that is silently accepted on two of the
three shipped molecules, and a fitted wildcard parameter set that reaches no
torsion at all without a warning.**

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "reversed dihedral `a-b-c-d` vs `d-c-b-a` end to end" (CHANGES_PRE_AUDIT §3) | invariant | keys reversal-invariant for 10 quartets incl. `X` wildcards; a **reversed non-zero baseline line** (`hc-c3-c3-c3  5.000`) is removed and zeroed (prmtop: 2 non-zero c3-c3 terms, both fitted); a **reversed fitted set** (`oh-c3-c3-c3`) reaches the prmtop with identical terms, exported-energy difference **exactly 0.0** | CONFIRMED |
| "all four index conventions (mol2 1-based, prmtop/ParmEd/OpenMM/RDKit/ASE 0-based) agreeing atom for atom" (CHANGES_PRE_AUDIT §3) | agree | 6 readers (my own mol2 parser, `read_mol2`, ParmEd, `mm.read_prmtop_atom_types`, the RDKit molblock in `work/*/topology.json`, `*_geoms.npz` `numbers`) agree atom for atom on butane/butanol/ccssco; bonds agree as 0-based sets; also agree on a molecule I rebuilt with `ho` at index 0 and `oh` at index 1 | CONFIRMED |
| "Handing the 1-based spelling of butane's central torsion must fail … the inventory says so instead of fitting a torsion the caller did not mean" (`test_one_based_dihedral_indices_are_refused_not_silently_shifted`) | refused | refused on **butane** only. On **1-butanol** `(1,2,3,4)` is accepted as `c3-c3-c3-oh` instead of `c3-c3-c3-c3` **and the zero-target set is byte-identical**, so no downstream guard can notice; on **ccssco** accepted as `c3-ss-ss-c3` instead of `c3-c3-ss-ss` | NOT REPRODUCED |
| "Model selection keyed on atom numbering … fixed (driven-first, sorted) -> 7.4e-15" (bug 2) | 7.4e-15 | 40 relabellings (butane+butanol × shared+nominal × full/non-driven-only × seeds 0-4): **term sets identical in 40/40**; `nominal` bit-identical (0.0e+00); `shared` max \|dPK/IDIVF\| **3.6e-10**, max \|dE\| **3.8e-10** kcal/mol, max \|d rmse_train\| 3.3e-12 | CONFIRMED |
| "`zero_wildcards=False` leaks … **1.100 kcal/mol** on 26 of butane's 27 `c3-c3` terms" (bug 11) | 1.100 / 26 of 27 | prmtop after the update: 54 proper terms on `c3-c3`, **28 non-zero**, of which **26 carry PK/IDIVF = 1.100000 exactly** (10 × `c3-c3-c3-hc` + 16 × `hc-c3-c3-hc`), the other 2 being the fitted `c3-c3-c3-c3` | CONFIRMED |
| "`zero_wildcards=True` (the default) … Use the default" / "the in-place wildcard zeroing is load-bearing" | default safe | default safe in **4** configurations: as written (2 non-zero terms, both fitted); with the baseline wildcard moved above the inserted zeros; with the non-zero wildcard arriving in a **second frcmod loaded after** the default file; and loaded **before** it | CONFIRMED |
| "`tleap`'s merge of a wildcard against a specific entry is decided by **file order**" | file order | the *within-file* order effect is exactly reproduced, but it is not the whole rule: a non-zero `X -c3-c3-X` in a **second frcmod loaded after** the default file does **not** leak (0 extra non-zero terms), so "file order" alone does not predict the outcome | CONFIRMED BUT MISLEADING |
| "`shared` summation over a methyl's three instances, through `tleap`, to <1e-5 kcal/mol at IDIVF 1 and 3" | <1e-5 | the prmtop is **bit-identical at IDIVF 1 and 3** (`pk` 0.728/0.3, `idivf` folded to 1); a full refit at IDIVF 1 vs 3 gives identical coefficients and \|d(PK/IDIVF)\| = **4.4e-16**. Through `update_frcmod`'s default 4 decimals my one-instance round-trip error is **1.13e-05** kcal/mol, i.e. just above 1e-5 and entirely explained by PK truncation (0.7280109889 → `0.7280`), not by IDIVF | CONFIRMED BUT MISLEADING (the "<1e-5" is a function of the written decimals, not of the IDIVF bookkeeping) |
| "four distinct quartets on one central bond each getting exactly one explicit zero" (CHANGES_PRE_AUDIT §3) | invariant | N-methylformamide: 4 quartets on the `c-ns` bond, 1 fitted + 3 zeroed, **exactly one zero line each**, 0 keys both fitted and zeroed, 0 zeroed keys carrying a non-zero line, prmtop has exactly one non-zero proper key on that bond; same on 1-butanol with **two** fitted sets sharing the `c3-c3` type bond (2 fitted + 5 zeroed) and on acetanilide's ring `ca-ca` bond (1 + 4) | CONFIRMED |
| "proper-vs-improper spelling collisions not suppressing a zero" (CHANGES_PRE_AUDIT §3) | invariant | tested on a **real** collision — acetanilide has `ca-ca-ca-ha` and `ca-ca-ca-ns` as **both** proper and improper. After zeroing: propers 0.0, impropers unchanged at (n=2, 1.1, 180.0), IMPROPER section byte-identical, `verify_frcmod_round_trip` ok | CONFIRMED |
| "Exported `PHASE` could render `360.0000`, and `+0`/`-0` depended on numbering … fixed" (bug 8) | fixed | 15 seam probes (359.99994/5/6, 359.9999999999996, 360.0, -1e-13, -1e-9, -0.0, 540, 719.99999 …): **none** renders `360.0000`/`-0.0000` at 4 dp or `360.000000`/`-0.000000` at 6 dp, in either writer | CONFIRMED |
| "keeps the exported file identical when the input atoms are relabelled" (`phase_in_range` docstring) | identical | `topology.update_frcmod` (4 dp, the production file): **whole file byte-identical in 10/10** relabellings of 1-butanol. `fitting.to_frcmod` (7 dp PK / 6 dp PHASE, what the CLI writes to `fitted.frcmod`): **differs in 8/10** — the title's `instances per set {...}` is a dict repr in atom-order-dependent insertion order (7/10), and one PHASE digit moves (`0.837659` vs `0.837660`, 5/10) | NOT REPRODUCED (for `fitting.to_frcmod`) |
| "Periodic de-dup bucket key was not periodic (`+180-1e-7` vs `-180`) … fixed" (bug 7) | fixed | `+180`/`-180`, `360`/`0`, `-1e-13`/`0`, `-180+1e-9`/`-180`, `180-1e-7`/`-180+1e-7` and the three names of one node all collapse to one point; a genuine 0.002°-apart pair stays two. `wrap_deg` is in `[-180,180)` for all 17 probes including `540`, `-540`, `1e300` | CONFIRMED |
| "indices grouped by identical (within `tol_deg`) wrapped angle rows" (`_duplicate_groups` docstring, reached through `fit`) | within tol | the implementation buckets by rounding, so pairs **within** tol are missed when they straddle a bucket edge: at `dedup_tol_deg=1.0`, `178.9` vs `179.2` (0.3° apart) are **not** collapsed while `179.2` vs `179.9` (0.7° apart) are. Harmless at the shipped `1e-6`; no over-collapse was ever observed | CONFIRMED BUT MISLEADING |
| mirror symmetry as "independent confirmation, needing no reference recomputation: all three molecules are achiral, so `E(-phi) = E(phi)` must hold exactly" (CHANGES_PRE_AUDIT §0) | used on the grids | the check exists for the **reference surfaces** only (`test_ground_truth_quality`, `test_acetanilide_24deg`); **nothing enforces or checks it on a fit**. Measured: butanol data asymmetry 7.5e-03 RMS, the `shared` fit's exported series **6.7e-03** RMS / 2.3e-02 max with the worst PHASE **6.7°** off the symmetry-allowed {0,180} and total sine norm 0.109, against `nominal`'s 7.8e-04 / 0.14° / 5.5e-04. Injecting 0.50 kcal/mol of pure `sin(phi)` into a perfectly symmetric profile is absorbed **exactly** (training RMSE 0.00000) with **0 warnings** | CONFIRMED BUT MISLEADING |
| `fitting.to_frcmod(result, idivf=k)` / `frcmod_dihe_lines(..., idivf=k)` — "``idivf`` is written through as ``pk = A * idivf`` so that AMBER's ``PK/IDIVF`` is the fitted amplitude" (`amber_terms_from_coefficients` docstring) | — | the **constructor** honours it (exported energy exact to 5.6e-16 at IDIVF 1/2/3/6); the **override** does not: `to_frcmod(result, idivf=3)` on terms built at IDIVF 1 writes `IDIVF=3` with `PK` unchanged, so the exported series is **3x too small** (range ratio 0.3333, 0.576 kcal/mol error on a 1.73 kcal/mol correction) | NOT REPRODUCED |

---

## 2. Findings in prose

### 2.1 What I could not break

**Reversal (item 1).** I attacked four boundaries the existing tests do not:
a non-zero *baseline* line written backwards on a bond being zeroed
(`hc-c3-c3-c3`), a *fitted* parameter set written backwards (`oh-c3-c3-c3`), the
reversed bond key (`oh-c3` vs `c3-oh`), and the merge of two reversed spellings
of one type inside one file. All four hold, and the reversed fitted set survives
`tleap` into the prmtop with an exported-energy difference of **exactly 0.0**
over a 181-point grid. The only residue is cosmetic: `update_frcmod` writes the
caller's spelling, so a hand-built reversed `ParameterSet` produces a textually
different (but physically identical) file while `FrcmodUpdate.fitted_quartets`
reports the canonical key.

**Atom reordering and model selection (items 3, 10).** This is the strongest
confirmation in my set, and it is a genuinely harder test than the shipped one:
`tests/test_validation_invariance.py` relabels a synthetic molecule with one
hard-coded permutation and synthetic geometries, whereas I permuted the **mol2**
of the shipped molecules (my own writer: ATOM block reordered, serials and every
BOND record renumbered), permuted the **stored ANI-2x geometries** to match,
re-measured every instance angle from the permuted geometry, and refitted —
40 fits, 2 molecules, both design modes, 5 seeds, in both the *full* and the
*non-driven-only* permutation family (the family that slipped through before).
Term sets identical 40/40; `nominal` bit-identical; `shared` agrees to 3.6e-10
kcal/mol in PK and 3.8e-10 in exported energy, with `rmse_train` moving by at
most 3.3e-12. The one thing that is *not* invariant is the text of
`fitting.to_frcmod` (§2.5).

**The wildcard default (item 4).** Bug 11's number reproduces exactly: 26 terms
at 1.100000 kcal/mol, 10 on `c3-c3-c3-hc` and 16 on `hc-c3-c3-hc`, the 27th
being the fitted quartet. I then attacked the default from three further
directions and could not make it leak — including the case the report's own
mechanism ("file order") predicts should leak, a non-zero wildcard in a second
frcmod loaded *after* the updated one. So the default is safer than its stated
justification; the justification is the part that is incomplete.

**One bond, many quartets (item 6).** Checked on three molecules with 4, 5 and
7 quartets in the zero set, including the case where **two fitted sets share one
central type bond** (1-butanol's two driven torsions are both `c3-c3`). In every
case: exactly one zero line per zeroed quartet, no key both fitted and zeroed,
no zeroed key carrying a non-zero line, and exactly the fitted keys non-zero in
the rebuilt prmtop. Double-zeroing is structurally impossible here because a
quartet key has one central pair and `zero_keys` is de-duplicated as it is built.

**Proper vs improper (item 7).** The collision is real, not hypothetical:
acetanilide's `ca-ca-ca-ha` and `ca-ca-ca-ns` occur as both a proper torsion and
an improper. `mm.py` classifies impropers *geometrically* (all three bonds must
exist) rather than by ParmEd's flag, and `IMPROPER` is not in
`_DIHE_SECTION_NAMES`, so the two namespaces stay separate through the whole
chain: propers → 0.0, impropers untouched at (n=2, 1.1, 180.0), IMPROPER section
byte-identical.

**Periodic seams (item 8).** `wrap_deg`, `periodic_distance`, `phase_in_range`
and the de-dup bucket all behave at ±180, ±360, ±1e-13 and across the seam.

**IDIVF (item 5).** A full refit at IDIVF 1 and 3 gives identical coefficients,
identical ridge escalation and identical cancellation ratio, and the rebuilt
prmtop is bit-identical — so IDIVF is applied exactly once in the fit→export→
`tleap` chain. `_cancellation_diagnostics` divides by IDIVF correctly, which is
what keeps `ridge_auto` from selecting a different penalty at a different IDIVF.

### 2.2 `to_frcmod(idivf=k)` silently rescales the exported amplitudes — **should fix**

`fitting.frcmod_dihe_lines(parameter_sets, idivf=k)` substitutes `k` into the
IDIVF column (`div = idivf if idivf is not None else t.idivf`) but writes
`t.pk` unchanged. Since AMBER's energy is `PK/IDIVF`, overriding IDIVF without
rescaling PK multiplies every exported amplitude by `t.idivf / k`. With terms
built at the shipped default `idivf = 1` and `to_frcmod(result, idivf=3)` the
exported series is **3x too small**: peak-to-peak 0.5755 instead of 1.7265
kcal/mol, max centred error **0.5762 kcal/mol** on this two-term probe, and the
error scales with the amplitude. The function logs its usual constant-offset
warning and nothing else.

Two things keep this out of the "blocks publication" column, and I state them
because they matter: `parametrizani2/cli.py:1580` passes
`idivf=used_settings.idivf`, i.e. the same value the fit used, so the shipped
pipeline's override is a no-op; and `verify_frcmod_round_trip` does catch it
(`ok=False`, `|dPK| = 0.485`) if the caller runs it. `topology.write_frcmod` /
`parameter_set_lines` have no override and are unaffected.

Affects: the IDIVF claim ("`shared` summation … at IDIVF 1 and 3") and the
`amber_terms_from_coefficients` contract it rests on.

Minimal reproduction:
```bash
cd /Users/pabloarantes/Downloads/ParametrizANI2
OMP_NUM_THREADS=2 /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/B_02_idivf.py
# audit/data/B_02_idivf.json -> frcmod_dihe_lines_idivf_override["3"]
#   ratio_written_over_intended = 0.3333, max_abs_dE_centered = 0.5762
```

### 2.3 The 0-/1-based guard is a coincidence of connectivity — **should fix**

`resolve_dihedral_specs` refuses an index outside range and
`build_torsion_inventory` refuses a quartet that is not a bonded path. Nothing
checks the *convention*. The shipped test asserts that butane's 1-based
`(1,2,3,4)` is refused — and it is, because C2-C3-C4-H1 is not bonded. But on
the project's own d=2 reference molecule the same mistake is silently accepted:

| molecule | intended (0-based) | 1-based spelling read as 0-based | accepted? |
|---|---|---|---|
| butane | `c3-c3-c3-c3` | not a bonded path | refused |
| **1-butanol** | `c3-c3-c3-c3` | **`c3-c3-c3-oh`** | **accepted** |
| **ccssco** | `c3-c3-ss-ss` | **`c3-ss-ss-c3`** | **accepted** |

On 1-butanol the damage is maximally quiet: the wrong spec lands on the same
`c3-c3` central bond, so `TorsionInventory.zero_targets` returns the **identical
7-quartet list**, and therefore `update_frcmod`'s zero set and `mm.py`'s
DESIGN 6.1 zeroing cross-check are both satisfied. The fit then writes a frcmod
for `c3-c3-c3-oh` when the user asked for `c3-c3-c3-c3`, and no diagnostic in
the pipeline can distinguish the two runs. On ccssco the zero set does differ
(1 quartet instead of 4), so a careful reader of the run report would see it.
The documented protection — declaring `atom_types` on the `DihedralSpec` — does
work (it raises on all three molecules); it is simply not required.

Affects: "all four index conventions agree atom for atom" (which is true as
stated, and which this does not contradict — but the off-by-one it is supposed
to protect against is reachable) and the `test_one_based_dihedral_indices_are_
refused_not_silently_shifted` docstring's generalisation.

```bash
OMP_NUM_THREADS=2 AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit \
PATH=$AMBERHOME/bin:$PATH /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python \
  audit/B_07_index_conventions.py
# audit/data/B_07_index_conventions.json -> C_one_based_guard.butanol
```

### 2.4 A fitted wildcard parameter set reaches no torsion, silently — **should fix**

`update_frcmod` accepts a `ParameterSet` whose key is a wildcard
(`X-c3-c3-X`), reports it in `FrcmodUpdate.fitted_quartets`, writes it as a
non-zero DIHE line — and, because the function also writes an explicit specific
zero for every molecular quartet on that bond (which is exactly the right thing
to do, and which a frcmod wildcard cannot override), the fit reaches **0 of
butane's 27 proper torsion terms**. `FrcmodUpdate.warnings` is **empty**. The
whole fitted force field is discarded with a success report.

The module docstring explains why a wildcard cannot win; what is missing is the
warning on the one code path where the caller has asked for something that
cannot work. `verify_frcmod_round_trip` catches it only if the caller passes
`prmtop_file` (`ok=False`, `missing_quartets=['prmtop:X-c3-c3-X']`); against the
frcmod alone it reports `ok=True`.

Affects: "zeroing a torsion requires an explicit specific zero line for every
quartet" (§4.4 of `topology_export.md`) — the rule is right; its consequence for
a *fitted* wildcard is not reported to the caller.

```bash
OMP_NUM_THREADS=2 python audit/B_09_leftovers.py   # fitted_wildcard_set
# n_warnings = 0, prmtop_nonzero_proper_terms = 0 of 27
```

### 2.5 `fitting.to_frcmod` is not reproducible under relabelling — **minor**

Bug 8's fix is justified by "keeps the exported file identical when the input
atoms are relabelled". That holds for the production writer: 10/10 relabellings
of 1-butanol give a **byte-identical whole file** from
`topology.update_frcmod`. It does not hold for `fitting.to_frcmod`, which the
CLI writes to `fitted.frcmod` (`cli.py:1580`): 8 of 10 differ, from two causes.

1. The title line prints `instances per set {...}` — a **dict repr**, whose
   order is `FitResult.instances_per_set`'s insertion order, which is the
   instance-list order, which is the atom numbering. 7 of 10.
2. One PHASE digit at the 6th decimal: `hc-c3-c3-hc … 0.837659` vs `0.837660`.
   5 of 10. On that term's 0.0444 kcal/mol amplitude this is ~1e-9 kcal/mol.

No physics moves (§2.1), and `update_frcmod`'s 4 decimals absorb both. But a
user who diffs two runs of the same molecule written in a different atom order
gets a diff, which is precisely what the fix set out to prevent. `sorted(...)`
in the title would remove the larger half.

### 2.6 Smaller things

* **`PK = -0.0` renders `-0.0000` and round-trips** — *minor*.
  `format_dihe_line`'s guard is `pk < 0.0`, which `-0.0` passes;
  `fold_to_positive_pk`'s `term.pk >= 0` is also True for `-0.0`, so it is not
  normalised; `parse_dihe_line` reads `-0.0000` back as negative zero and the
  text is stable. Energy impact nil. I could **not** reach `-0.0` from
  `amber_terms_from_coefficients` (`math.hypot` is never negative and sub-`pk_tol`
  terms are dropped), so this needs a hand-built `FitTerm` or a file that
  already contains `-0.0000`.
* **`fit(data, settings, specs=...)` accepts `specs` and never reads it** —
  *minor*. `fingerprint(fit(data, fs))`, `fit(data, fs, specs=specs)` and
  `fit(data, fs, specs=<a quartet from another molecule>)` are identical in
  every field. The driven-first scan order comes from `FitData.driven_keys`, not
  from `specs`. The project's own tests pass `specs=specs` here, which reads as
  if it carried the driven set. (I could not make the dead argument change an
  answer: on 1-butanol, dropping `driven_keys` entirely left the selection
  unchanged, so the hazard is latent, not demonstrated.)
* **`amber_torsion_parameter_sets(prmtop, include_impropers=True)` unions a
  proper and an improper that share a type quartet** — *minor*. On acetanilide
  the returned `ca-ca-ca-ns` set carries both the zeroed proper and the
  improper's (n=2, 1.1, 180), and `torsion_energy_at_angles(..., include_impropers=True)`
  therefore reports a **2.20 kcal/mol** range for a quartet whose proper torsion
  is exactly zero. A warning is logged ("not assigned uniformly across its 3
  instances … the union is reported") and the default is `include_impropers=False`,
  so this is a documentation/API sharpness issue, not a wrong shipped number.
* **`update_frcmod`'s docstring says matching wildcards are "zeroed in place,
  never deleted"** — *minor*. They are in fact removed from their original
  position and re-inserted as a zero line at the top of the DIHE section. The
  net content is equivalent (a zero wildcard is present), but the stated
  mechanism is not what happens, and file position is exactly what this
  function's own bug-11 analysis says decides the merge.
* **`_duplicate_groups` promises "within `tol_deg`" and delivers bucket
  rounding** — *minor*. See the claims table. At the shipped `1e-6` this cannot
  matter; it would matter to anyone who loosened the tolerance.

---

## 3. Coverage: what the existing tests already pin, and what they do not

| # | my item | already covered by | left uncovered (and now measured by me) |
|---|---|---|---|
| 1 | reversed quartets | `test_measuring_a_dihedral_is_reversal_invariant`, `test_a_reversed_driven_dihedral_is_the_same_fit_and_the_same_frcmod`, `test_a_reversed_parameter_set_cannot_be_exported_twice`, `test_read_frcmod_canonicalizes_reversed_types`, `test_canonical_keys_are_reversal_invariant` | a reversed **baseline** line on a zeroed bond; a reversed **fitted** set through `tleap` into the prmtop; reversed central-bond keys |
| 2 | 0- vs 1-based | `test_mol2_bond_records_are_one_based_and_the_topology_is_zero_based`, `test_one_based_dihedral_indices_are_refused_not_silently_shifted`, `test_an_out_of_range_atom_index_is_refused`, `test_prmtop_parmed_and_mol2_agree_atom_for_atom`, `test_a_shifted_atom_order_is_refused_by_the_minimizer` | the RDKit **molblock** stored in `work/*/topology.json` and the `*_geoms.npz` `numbers` vs mol2/prmtop; a molecule where atom 0 and atom 1 have different types; **the 1-based spelling on butanol and ccssco** (§2.3) |
| 3 | atom reordering | `test_relabelling_the_atoms_leaves_the_inventory_unchanged` / `…_fitted_parameters_unchanged` / `…_exported_frcmod_identical` (one hard-coded butane permutation, synthetic geometries) | 5 seeds × 2 families × 2 molecules × 2 modes on the **shipped grids with real geometries**; non-driven-only permutation of the **atom order** (as opposed to the instance list) |
| 4 | wildcard precedence | `test_the_shipped_zeroing_survives_a_loud_nonzero_wildcard`, `test_leaving_the_wildcard_alone_leaks_and_says_so`, `test_the_order_of_the_dihe_lines_is_what_decides_the_merge`, `test_update_frcmod_can_leave_wildcards_alone` | the exact 1.100 / 26-of-27 count from the prmtop; a **second frcmod** loaded after/before; a **fitted** wildcard (§2.4) |
| 5 | IDIVF | `test_the_exported_pk_idivf_reproduce_the_shared_mode_total` (in-memory, `<1e-10`), `test_the_rebuilt_prmtop_reproduces_the_shared_mode_total` (through `tleap`) | IDIVF-invariance of a **real refit** (coefficients, ridge, cancellation ratio); **the `to_frcmod(idivf=)` override** (§2.2) |
| 6 | one bond, many quartets | `test_one_central_bond_carries_several_quartets_and_all_are_zeroed`, `test_update_frcmod_emits_exactly_one_zero_line_per_quartet` | two **fitted** sets sharing one central type bond; a per-key census of zero vs non-zero lines; the prmtop side on three molecules |
| 7 | proper vs improper | `test_an_improper_record_cannot_take_the_place_of_a_proper_zero`, `test_improper_record_does_not_suppress_a_needed_zero`, `test_zeroing_the_propers_on_a_bond_leaves_the_impropers_alone` | a molecule with a **genuine** proper/improper type-quartet collision (acetanilide); the two public readers' behaviour on it |
| 8 | periodic duplicates | `test_plus_and_minus_180_are_the_same_point…`, `test_the_duplicate_key_is_periodic_at_the_seam`, `test_a_genuine_near_seam_pair_is_still_two_points`, `test_minus180_and_plus180_are_collapsed`, `test_dedup_*` | `360`, `-1e-13`, `1e300`, `±540` through `wrap_deg`/`periodic_distance`; `phase_in_range` at 15 seam values through **both** writers; the bucket-edge artefact; signed-zero PK |
| 9 | a symmetric molecule | **nothing on the fit.** Mirror symmetry is asserted on the *reference surfaces* only (`test_ground_truth_quality.py::test_surface_respects_the_mirror_symmetry`, `test_acetanilide_24deg.py`) | the exported series' mirror asymmetry, the exported phases' distance from {0,180}, and the demonstration that an injected antisymmetric component is absorbed exactly with no warning (§2.1 table row) |
| 10 | selection keyed on numbering | `test_relabelling_the_atoms_leaves_the_fitted_parameters_unchanged`, `test_the_term_search_scan_order_is_canonical_not_positional` | 20 seeded relabellings instead of one; **exact** term-set equality on real grids; the dead `specs=` keyword |

Two items I judged **not reachable as a bug** and did not force, so that the
reasoning is on the record rather than hidden in a null result:

* **Double-zeroing** cannot occur by construction — a quartet key has exactly
  one central pair, and `update_frcmod` builds `zero_keys` with a
  `not in zero_keys` test on both the inventory and the baseline branch. I
  asserted it empirically on three molecules instead.
* **An instance list whose `quartet_key` labels are wrong while its indices are
  right** passes every `verify_instance_keying` check, because check (c)
  re-measures angles from `TorsionInstance.indices` and never compares
  `TorsionInstance.quartet_key` against the molecule's atom types. I could not
  find a public path that produces such a list (`build_torsion_inventory` always
  derives the key from the topology), so I report it as a gap in the guard's
  coverage rather than as a bug. Anyone constructing `TorsionInstance` objects by
  hand — which the `cli.py:_specs_and_instances_from_meta` path does, from a
  stored grid's `instance_quartets` — is outside the guard.

## 4. What I could not check here

* **Whether the `to_frcmod(idivf=)` override has ever produced a shipped
  number.** The CLI passes the matching value, so it cannot have; I did not
  audit the notebooks or `reports/data/*.json` provenance for a direct library
  call with a mismatched IDIVF.
* **An improper misclassified as proper by `mm.py`'s geometric test.** The test
  requires all three bonds of the quartet to exist, which an improper at an sp2
  centre in a **3-membered ring** would satisfy. No shipped molecule has one and
  I did not construct one, so this is a reasoned risk, not a measurement.
* **A permutation among atoms of the same element and the same atom type.**
  `mm.py` cross-checks the prmtop against `ctx.numbers` element-by-element and
  against the mol2 type-by-type, so such a permutation is accepted by both
  guards; `conformers.context_from_prep` checks only the atom **count** at the
  RDKit↔mol2 boundary. I did not build the end-to-end demonstration (it would
  need a run of the conformer+MM stages), and in practice the resulting geometry
  would be energetically obvious rather than silent.
* **The `shared`-mode mirror asymmetry's effect on a trajectory.** I measured the
  exported series' asymmetry (6.7e-3 RMS, worst phase 6.7° off) but not what it
  does to dynamics; that is another auditor's instrument.
* **ccssco (d=3) refits.** I kept to butane and 1-butanol to stay inside the
  shared CPU/disk budget; the d=3 grid is 5,832 nodes and would have dominated
  the runtime of the 40-fit invariance sweep.

---

## Summary (≤10 lines)

1. No falsification that changes a physical result; nothing blocks publication.
2. Reversal, relabelling, the wildcard default and IDIVF are **confirmed harder
   than claimed**: 40 relabellings agree to 3.8e-10 kcal/mol, term sets 40/40
   identical; bug 11's 1.100 kcal/mol on 26 of 27 terms reproduces exactly.
3. **should fix** — `to_frcmod(result, idivf=k)` writes the new IDIVF without
   rescaling PK: exported amplitudes off by `t.idivf/k` (3x, 0.576 kcal/mol here).
4. **should fix** — the 1-based spelling of a driven torsion is silently accepted
   on 1-butanol (as `c3-c3-c3-oh`) and ccssco, with butanol's zero set identical
   so no downstream guard can notice; only declaring `atom_types` catches it.
5. **should fix** — a fitted wildcard parameter set reaches 0 of 27 torsions with
   `FrcmodUpdate.warnings` empty.
6. **minor** — `fitting.to_frcmod` is not reproducible under relabelling (8/10),
   though `update_frcmod` is byte-identical 10/10; plus `PK=-0.0`, the dead
   `fit(specs=)` argument, and proper/improper union in one reader.
7. The mirror symmetry the reports use as an independent check of the *grids* is
   never applied to a *fit*: a 0.50 kcal/mol antisymmetric injection is absorbed
   exactly, silently, and `shared` carries 9x more of it than `nominal`.
