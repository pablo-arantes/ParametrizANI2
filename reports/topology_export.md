# Phase 2, item 5a - `topology.py`: frcmod for several quartets, and export

**Agent D.** Module: `parametrizani2/topology.py`. Tests: `tests/test_topology.py`
(63, all passing; 54 of them need no backend at all).
Measured on AmberTools 24.8, OpenMM 8.5.1, ParmEd 4.3.1, RDKit 2025.09.5 in
`parametrizani_package`.

Everything below was measured on this machine, not inferred.

---

## 1. What this module is for

Everything downstream of the fit: molecule preparation, the torsion inventory
the fitting engine's `shared` design-matrix mode consumes, writing an frcmod for
**several** fitted atom-type quartets at once, rebuilding AMBER/GROMACS/OpenMM
topologies from it, and verifying that what AMBER ends up assigning is what was
fitted.

It is the generalization of v1's `topology_gen.py`, which could export exactly
one dihedral.

## 2. Public API

```python
# ---- defaults, all explicit and documented
DEFAULT_FORCE_FIELD   = "gaff2"   # antechamber -at / parmchk2 -s / leaprc.<ff>
DEFAULT_CHARGE_METHOD = "bcc"     # AM1-BCC, as v1; charges are never refitted
DEFAULT_PK_DECIMALS   = 4         # 1e-4 kcal/mol, keeps the 54-column layout
DEFAULT_PHASE_DECIMALS = 4
CONSTANT_OFFSET_REMARK            # the frcmod title line (see 5)

# ---- errors
ExternalToolError    # tool, command, returncode, stdout, stderr, detail
FrcmodFormatError    # a record that AMBER's fixed-column format cannot hold

# ---- tool discovery
amber_executable(name) -> str              # PATH, $AMBERHOME/bin, next to sys.executable
ambertools_available(tools=(...)) -> bool  # for skipif / graceful degradation

# ---- mol2 and connectivity
Mol2Topology          # atom_names/atom_types/elements/charges/bonds/coords, 0-based
                      # .neighbors, .types_of(indices), .n_atoms
read_mol2(path, *, lowercase_types=True) -> Mol2Topology

# ---- molecule preparation (1)
MoleculePrep          # work_dir, mol2, frcmod, topology, prmtop, inpcrd, pdb, lib, ...
prepare_molecule(source, work_dir, *, force_field="gaff2", charge_method="bcc",
                 net_charge=None, charges_file=None, residue_name="MOL",
                 all_parameters=False, build_topology=True, prefix="SYS",
                 random_seed=0xF00D) -> MoleculePrep
smiles_to_sdf(smiles, out_path, *, random_seed=0xF00D) -> str
run_antechamber(input_file, output_mol2, *, force_field, charge_method, net_charge,
                input_format=None, charges_file=None, residue_name=None,
                acdoctor=True, extra_args=()) -> str
run_parmchk2(mol2_file, output_frcmod, *, force_field, all_parameters=False) -> str

# ---- geometry
measure_dihedral(positions, i, j, k, l) -> float      # degrees, [-180, 180)
measure_dihedrals(positions, quartets) -> np.ndarray

# ---- torsion inventory (2)
canonical_quartet_key(atom_types) -> str    # == DihedralSpec.quartet_key rule
canonical_bond_key(type_a, type_b) -> str
enumerate_torsions(topology) -> list[tuple[int, int, int, int]]
resolve_dihedral_specs(topology, specs) -> list[DihedralSpec]
TorsionInventory      # .instances (TorsionInstance), .by_quartet, .quartet_atom_types,
                      # .driven, .driven_quartet_keys, .driven_central_bond_quartets,
                      # .type_bond_quartets, .idivf, .instances_for(key),
                      # .quartets_on_type_bond(bond), .zero_targets(keys), .describe()
build_torsion_inventory(topology_or_mol2_path, dihedrals=(), *, idivf=1) -> TorsionInventory

# ---- frcmod (3)
DiheRecord            # one parsed record; .quartet_key .central_bond_key .periodicity
                      # .continues .is_wildcard .is_zero .as_term()
format_type_field(atom_types) -> str                   # the 11-character field
format_dihe_line(atom_types, idivf, pk, phase, pn, *, comment="",
                 pk_decimals=4, phase_decimals=4) -> str
parameter_set_lines(parameter_set, *, comment=..., pk_decimals=4, phase_decimals=4)
fold_to_positive_pk(term) -> FitTerm                   # explicit, not silent
write_frcmod(path, parameter_sets, *, title=CONSTANT_OFFSET_REMARK, ...) -> str
read_frcmod(path) -> dict[str, ParameterSet]           # exact inverse of the writer
FrcmodUpdate          # .fitted_quartets .zeroed_quartets .added_zero_quartets
                      # .zeroed_wildcards .central_bonds .removed_lines
                      # .inserted_lines .warnings
update_frcmod(baseline_frcmod, parameter_sets, output_file, *, inventory=None,
              mol2_file=None, dihedrals=(), zero_scope="central_bond",
              zero_wildcards=True, pk_decimals=4, phase_decimals=4,
              title=CONSTANT_OFFSET_REMARK) -> FrcmodUpdate

# ---- export (4)
generate_amber(mol2_file, frcmod_file, out_dir, *, prefix="SYS", force_field="gaff2",
               unit_name="LIG", system_name="SYS", two_stage=True,
               extra_leaprc=(), box=None) -> dict[str, str]
generate_gromacs(prmtop, inpcrd, out_dir, *, prefix="system", via_openmm=False)
generate_openmm(prmtop, inpcrd, out_dir, *, prefix="system", constraints=None,
                nonbonded_cutoff_nm=None)
generate_all(mol2_file, frcmod_file, out_dir, *, formats=("amber","gromacs","openmm"), ...)

# ---- verification (5)
amber_torsion_parameter_sets(prmtop, *, include_impropers=False) -> dict[str, ParameterSet]
prmtop_torsion_energy(prmtop, positions=None, *, inpcrd_file=None, platform="Reference")
analytic_torsion_energy(prmtop, positions=None, *, inpcrd_file=None,
                        include_impropers=True, quartet_keys=None) -> float
torsion_energy_at_angles(prmtop, quartet_key, angles_deg, *, include_impropers=False)
RoundTripReport       # .ok .max_pk_error .max_phase_error_deg .missing_quartets
                      # .term_count_mismatch .residual_nonzero .messages
verify_frcmod_round_trip(parameter_sets, *, frcmod_file=None, prmtop_file=None,
                         zeroed_quartets=(), pk_tol=1e-4, phase_tol_deg=1e-3)
```

`types.py` was **not** changed. The module consumes `ParameterSet`, `FitTerm`,
`DihedralSpec` and `TorsionInstance` as committed, and produces
`TorsionInstance` objects whose `quartet_key` is built with exactly
`DihedralSpec.quartet_key`'s rule (a test asserts the two agree).

## 3. What was generalized, and how

### Torsion inventory (item 2)

`build_torsion_inventory` enumerates every proper torsion `i-j-k-l` in the
molecule from the mol2 connectivity, keeps each one once in its canonical index
orientation, and maps it to the reversal-invariant atom-type quartet key. For
1-butanol with `d = 2` (`C-C-C-C` and `C-C-C-O` driven simultaneously):

```
30 proper torsions, 9 distinct atom-type quartets, IDIVF=1
  c3-c3-c3-c3        1 instance(s)  <- driven
  c3-c3-c3-h1        2 instance(s)
  c3-c3-c3-hc        7 instance(s)
  c3-c3-c3-oh        1 instance(s)  <- driven
  c3-c3-oh-ho        1 instance(s)
  h1-c3-c3-hc        4 instance(s)
  h1-c3-oh-ho        2 instance(s)
  hc-c3-c3-hc       10 instance(s)
  hc-c3-c3-oh        2 instance(s)
  driven CCCC central bond (1, 2): 3 quartet(s): c3-c3-c3-c3, c3-c3-c3-hc, hc-c3-c3-hc
  driven CCCO central bond (2, 3): 4 quartet(s): c3-c3-c3-h1, c3-c3-c3-oh, h1-c3-c3-hc, hc-c3-c3-oh
```

Both requested properties hold and are tested: a methyl contributes **three**
instances (n-butane, `c3-c3-c3-hc` on the C1-C2 bond: exactly 3, the three
methyl hydrogens), and several distinct quartets share one central bond (the
N-methylformamide amide C-N bond carries **four**: `c3-ns-c-o`, `hn-ns-c-o`,
`c3-ns-c-h5`, `h5-c-ns-hn`). `IDIVF = 1` everywhere, by design: in `shared`
mode the sum over instances is explicit, so dividing again would double-count
(DESIGN.md 3.4).

Two reports come out, and the distinction matters:

* `driven_central_bond_quartets` - per driven dihedral, the quartets sharing
  **that exact bond** (instance level). This is the "what rides along" answer.
* `type_bond_quartets` - per central-bond **type** pair, the quartets anywhere
  in the molecule. This is what actually has to be zeroed, because an additive
  type-based force field cannot zero one `c3-c3` torsion and keep another.

`resolve_dihedral_specs` fills in missing `atom_types` from the molecule and
**raises** if a spec declares a quartet the molecule does not have at those
indices - silently trusting a stale quartet would mis-key every parameter set
downstream.

### frcmod for several quartets (item 3)

`update_frcmod` takes a baseline frcmod plus `{quartet_key: ParameterSet}` and,
for each fitted quartet, (a) zeroes every record matching that quartet or
sharing its central atom-type bond, and (b) inserts the fitted terms. The
whole fitted set is handled in one pass, so two quartets sharing a central bond
(which is the normal case for `d >= 2` on a chain: 1-butanol's two driven
torsions both sit on a `c3-c3` bond) do not fight each other.

The DIHE block written for the 1-butanol `d = 2` case above:

```
c3-c3-c3-c3   1   0.7310       12.5000          -1.000      PANI2 fit (relative E only)
c3-c3-c3-c3   1   0.4128      180.0000          -2.000      PANI2 fit (relative E only)
c3-c3-c3-c3   1   0.2061        0.0000          -3.000      PANI2 fit (relative E only)
c3-c3-c3-c3   1   0.0317       60.0000           6.000      PANI2 fit (relative E only)
c3-c3-c3-oh   1   1.2475       43.7500          -1.000      PANI2 fit (relative E only)
c3-c3-c3-oh   1   0.6188      135.0000          -2.000      PANI2 fit (relative E only)
c3-c3-c3-oh   1   0.3094        0.0000           3.000      PANI2 fit (relative E only)
c3-c3-c3-h1   1   0.0000        0.0000           1.000      PANI2 zeroed
c3-c3-c3-hc   1   0.0000        0.0000           1.000      PANI2 zeroed
h1-c3-c3-hc   1   0.0000        0.0000           1.000      PANI2 zeroed
hc-c3-c3-hc   1   0.0000        0.0000           1.000      PANI2 zeroed
hc-c3-c3-oh   1   0.0000        0.0000           1.000      PANI2 zeroed
```

`zero_scope` makes the choice explicit rather than implicit:
`"central_bond"` (default, v1's behaviour and what DESIGN.md 6 says `mm.py`
does), `"quartet"` (fitted quartets only), `"all"` (every torsion type in the
molecule - a diagnostic, used by the end-to-end test).

### Export (item 4)

`generate_amber` keeps v1's two-stage `saveoff`/`loadoff` shape. Two deliberate
deviations, both documented in the docstring:

* only `leaprc.<force_field>` is sourced by default. v1 also sourced ff19SB,
  DNA.OL15, RNA.OL3 and GLYCAM, which a single small molecule does not need;
  `extra_leaprc` puts them back for a complex.
* no periodic box unless `box` is given. v1 always set `{50,50,50}`; torsion
  parameterization is gas-phase, and a box changes OpenMM's default nonbonded
  handling downstream.

`generate_gromacs` defaults to loading the prmtop with ParmEd directly (one
conversion instead of two, and it keeps the 1-4 scaling factors that the OpenMM
round trip has to re-derive); `via_openmm=True` is v1's path, kept as a
cross-check. `generate_openmm` serializes the `System` to XML plus a PDB, with
`constraints=None` and no cutoff so the X-H bonds stay flexible (DESIGN.md 6).

### Verification (item 5)

* `read_frcmod` is the exact inverse of the writer: `FitTerm.pk` is the file's
  `PK` and `FitTerm.idivf` its `IDIVF`, so `read(write(x)) == x` term for term
  and in order. (ParmEd, by contrast, folds `IDIVF` into `phi_k` and loses it.)
* `amber_torsion_parameter_sets(prmtop)` reads back what AMBER *actually*
  assigned, as `ParameterSet` objects - the end of the round trip.
* `torsion_energy_at_angles(prmtop, quartet_key, angles)` is the "what torsion
  energy does AMBER assign at these angles" probe Phase 3 asked for.
* `prmtop_torsion_energy` isolates OpenMM's `PeriodicTorsionForce` in its own
  force group; `analytic_torsion_energy` sums the same thing from ParmEd's view.
  Two independent evaluators that can be diffed.
* `verify_frcmod_round_trip` compares fitted sets against the frcmod and/or the
  prmtop and asserts the zeroed quartets carry nothing non-zero.

---

## 4. AMBER format pitfalls

All of these were established empirically, not from memory.

### 4.1 PN signs - and the two readers disagree

All but the last term of a type must carry a **negative** `PN`; a positive `PN`
means "this type is finished". Writing the same three-term series both ways:

| frcmod | `tleap` -> prmtop | ParmEd `AmberParameterSet` |
|---|---|---|
| `-1, -2, +3` (correct) | 3 terms | 3 terms |
| `+1, +2, +3` (wrong) | **3 terms** | **1 term** |

`tleap` is permissive and appends anyway. **ParmEd truncates to the last line.**
Since the GROMACS export and any direct ParmEd/OpenMM workflow go through
ParmEd, a wrong sign would silently throw away every term but one *in those
outputs while the prmtop looked fine* - the worst possible failure mode. Pinned
down by `test_parmed_would_truncate_a_wrongly_signed_series`, which also asserts
`n_bad == 1` so that a future ParmEd change is noticed rather than absorbed.

`parameter_set_lines` preserves the caller's term order and signs everything but
the last term negative. Tested for 1, 2, 3 and 5 terms, and the count that
survives `frcmod -> tleap -> prmtop` is asserted term by term.

### 4.2 The type field is 11 fixed columns, 2 characters per type

`A2,1X,A2,1X,A2,1X,A2` - `c3-c3-c3-oh`, `o -c -ns-c3`, `X -c3-c3-X `. GAFF2
really does have one-character types (`c n o s f i`, e.g. the amide carbonyl
carbon) and `parmchk2` really does emit `X` wildcards, so the padding is not
cosmetic. `format_type_field` pads to exactly 11 characters and **refuses** a
type longer than two characters with a clear error, because the record has no
room for it and truncating would write a different parameter than asked for.

Measured aside: both `tleap` and ParmEd actually tokenize the type field
leniently (their regex equivalent is `(..?)-(..?)-(..?)-(..?)`), so an unpadded
`o-c-ns-hn` happens to parse. We still always write the padded form - it is what
`gaff2.dat` and `parmchk2` emit, and it is the only spelling the documented
format permits.

### 4.3 Column layout after column 11 is free-format - but the separator is not

The `gaff2.dat`/`parmchk2` layout is `11 / 4 / 9 / 14 / 16` (54 characters), and
`format_dihe_line` reproduces it byte for byte at 3 decimals:

```
c3-c3-c3-c3   1    0.520         0.000           3.000
```

The first version of the writer used plain fixed-width f-strings, and
`test_write_read_round_trip_is_exact` caught the resulting bug immediately:
`IDIVF = 4` next to `PK = 10.000000` at 6 decimals produced
`o -c -ns-c3   410.000000` - a 9-character value exactly filling its
9-character field, with the two numbers run together and the record
unparseable. `_right_field` now guarantees one separating space and widens the
field rather than losing it.

### 4.4 A frcmod wildcard does not override a specific `gaff2.dat` entry

Loading only `X -c3-c3-X  1  0.000  0.000  1.000` against 1-butanol:

| quartet | source of the surviving parameter | result |
|---|---|---|
| `c3-c3-c3-c3` | gaff2.dat specific | **0.52 kcal/mol, unaffected** |
| `c3-c3-c3-oh` | gaff2.dat specific | **0.18, unaffected** |
| `hc-c3-c3-hc` | gaff2.dat specific | **0.12, unaffected** |
| `c3-c3-c3-h1` | gaff2.dat wildcard only | zero term **appended** as a second term next to gaff2's 1.400/9 |

So zeroing a torsion requires an **explicit specific zero line for every
quartet the molecule actually contains** on that bond - v1's
`_get_all_central_bond_quartets` idea, which is why it is kept and generalized.
Supplying the `inventory` is what makes that set knowable; without it
`update_frcmod` records a loud warning saying the zeroing is incomplete and why.

Specific zeros *do* override `gaff2.dat`. Matching wildcard lines are zeroed in
place, and zeroed rather than deleted, because deleting one could leave `tleap`
with no parameter for a torsion at all.

> **CORRECTION (pre-audit, item 6).** This section previously claimed that "a
> leftover non-zero wildcard does **not** leak once every molecular quartet has
> one", and called the in-place wildcard zeroing a "second line of defence".
> **Both statements are false.** `tleap`'s merge of a wildcard against a
> specific entry is decided by **file order**, and `update_frcmod` writes its
> lines in the losing position. With a baseline carrying
> `X -c3-c3-X   9   9.900` and `zero_wildcards=False`, butane's
> `c3-c3-c3-hc` and `hc-c3-c3-hc` come back from `tleap` carrying
> **1.100 kcal/mol** (= `9.900 / 9`) *on top of* their explicit zero - so **26
> of butane's 27 `c3-c3` terms keep GAFF torsion energy that `E_MM` had
> removed**, which is precisely the DESIGN section 6.1 invariant being
> violated.
>
> The original "0 residual non-zero `c3-c3` torsions" verification was run with
> wildcards zeroed, i.e. in the default configuration, which is why it saw no
> leak. **The in-place wildcard zeroing is load-bearing, not a backstop**, and
> `zero_wildcards=False` produces a wrong force field on any baseline with a
> non-zero wildcard on a fitted central bond.
>
> This is **not fixed**: reordering the file to win the merge would depend on
> the same undocumented `tleap` behaviour, and refusing the flag outright would
> break a documented option. `FrcmodUpdate.warnings` now carries a loud
> quantified warning when `zero_wildcards=False` is used, and three tests pin
> the default's safety, the leak itself, and its order-dependence. See
> `reports/changes/item6_invariance.md`.

The appended-rather-replaced behaviour in the last row above is also why
`amber_torsion_parameter_sets` groups per 4-atom path first and **warns** when
one atom-type quartet is not assigned uniformly across its instances, instead of
quietly reporting the union.

### 4.5 `tleap` exits 0 after a `Fatal Error`

Observed: `tleap -f input` with a missing `loadamberparams` target printed
`Fatal Error!` / `Errors = 1` and returned **0** when its output was piped.
`_check_tleap_log` therefore checks the return code **and** the `Fatal Error`
string **and** the `Errors = N` banner **and** the expected output files, and
raises `ExternalToolError` with the captured stdout/stderr. v1 only checked that
the output file existed and was non-empty.

### 4.6 `PK = 0` records survive into the prmtop

They must: AMBER builds its 1-4 nonbonded list from the dihedral list, so a
dropped zero torsion would drop a 1-4 interaction. Verified - every zeroed
quartet comes back as `(pk=0.0, per=1, phase=0.0)` in the prmtop.

### 4.7 `PHASE` is not exact through a prmtop

AMBER stores the phase in radians, so `180.000` comes back as
`180.00007714362235` - a `7.714e-05` degree round-trip error. That is why
`verify_frcmod_round_trip` has a separate `phase_tol_deg = 1e-3`, documented
rather than papered over.

---

## 5. The constant-offset caveat

The fit is `E_fit = c0 + E_MM^zeroed + sum_q sum_n A cos(n phi - delta)`, while
AMBER can only express `sum PK/IDIVF (1 + cos(PN phi - PHASE))`. Every AMBER
term carries its own `+PK` constant, so

```
E_fit - (E_MM^zeroed + E_amber) = c0 - sum_{q,n} A_{q,n} = const.
```

`FitResult.constant` has no slot in an frcmod and is deliberately not written: a
`PN = 0` term is not a portable way to smuggle one in (v1's
`_format_frcmod_params` silently skipped exactly such a term - DESIGN.md 7).
**All validation must therefore be on relative energies.**

This is stated in three places: a banner in the module docstring, the
`CONSTANT_OFFSET_REMARK` written as the frcmod title line, and a trailing
`PANI2 fit (relative E only)` comment on every inserted record. A test asserts
all three.

The frcmod format has exactly **one** free-text line (line 1). A second
non-blank, non-section line before `MASS` is parsed as parameter data by ParmEd,
and a comment line inside a section raises `ParameterError`, so the caveat
cannot go anywhere else - hence the title line plus per-record trailing
comments. The idiom is also `parmchk2`'s own (`Remark line goes here`).

For the 1-butanol `d = 2` example the unexportable constant is
`sum PK/IDIVF` over all fitted terms and instances = **3.5573 kcal/mol**, plus
whatever `c0` the fit produced.

---

## 6. Round-trip verification numbers

1-butanol, `d = 2`, both `c3-c3-c3-c3` (4 terms) and `c3-c3-c3-oh` (3 terms)
injected at once, rebuilt with `tleap`, read back:

| hop | result |
|---|---|
| `ParameterSet -> frcmod -> ParameterSet` | `max abs(dPK) = 0`, `max abs(dPHASE) = 0` (exact) |
| `frcmod -> tleap -> prmtop` | `max abs(dPK) = 0`, `max abs(dPHASE) = 7.714e-05 deg` |
| term counts | `c3-c3-c3-c3`: 4 fitted -> 4 in frcmod -> 4 in prmtop; `c3-c3-c3-oh`: 3 -> 3 -> 3 |
| GROMACS `.top` rows | `c3-c3-c3-c3`: 1 instance x 4 terms = 4 rows, got 4; `c3-c3-c3-oh`: 3 rows, got 3 |

The GROMACS row counts matter: that export goes through ParmEd, so they are the
direct proof that the `PN` signs are right end to end.

Torsion energy, rotating about the C3-C4 bond and comparing OpenMM's isolated
`PeriodicTorsionForce` with the analytic `sum PK (1 + cos(n phi - phase))` over
every instance of the fitted quartets, at 8 angles:

| `zero_scope` | non-zero types besides the fitted ones | max abs(E_openmm - E_series) | offset spread | max abs relative |
|---|---|---|---|---|
| `"all"` | none | **1.113e-06 kcal/mol** | 1.469e-06 | **1.021e-06 kcal/mol** |
| `"central_bond"` (default) | `c3-c3-oh-ho` (0.06), `h1-c3-oh-ho` (0.123) | 9.627e-04 | **1.469e-06** | **1.021e-06 kcal/mol** |

Reading of the second row: with the default scope the `c3-oh` torsions are
correctly left alone, so OpenMM's total torsion energy is the fitted series plus
their contribution. A rigid rotation about `C3-C4` leaves those angles
unchanged, so that contribution is a **constant** - the offset varies by only
`1.5e-06 kcal/mol` across the scan - and the relative energies agree to
`1.0e-06 kcal/mol`. This is the constant-offset caveat of section 5 showing up
in a measurement.

Both are far inside the `1e-4 kcal/mol` target. The residual `~1e-06` is the
`7.7e-05` degree phase round trip of section 4.7 propagating into energy.

Separately, `prmtop_torsion_energy` (OpenMM) and `analytic_torsion_energy`
(ParmEd + our `measure_dihedral`) agree to **4.4e-16 kcal/mol** over all 30
torsion instances of 1-butanol - which is also a strong independent check that
`measure_dihedral`'s sign convention matches OpenMM's. `measure_dihedral` is
additionally checked against RDKit's `GetDihedralDeg` to `1e-6` degrees.

---

## 7. v1 bugs and latent bugs found

### 7.1 `_contains_central_pattern` also matches the *outer* bond (real bug)

```python
for i in range(1, len(elements) - 1):          # i = 1, 2 for a quartet
    segment = f"{elements[i]}-{elements[i + 1]}"
```

For `elements = [c3, c3, c3, oh]` the loop tests `c3-c3` (the central bond,
correct) **and** `c3-oh` (the outer bond, wrong). Measured against v1 directly:

```
v1 _contains_central_pattern('c3-c3-c3-oh', central='c3-oh') -> True
```

So fitting a `c3-oh` torsion (e.g. the C-C-O-H rotation of 1-butanol) also
zeroes `c3-c3-c3-oh`, whose central bond is `c3-c3`. Two consequences: torsion
energy is thrown away that `mm.py` did not remove from `E_MM`, so the fit and
the export disagree; and the `C-C-C-O` torsion of the *same molecule* is
silently flattened. `_quartet_key_central_bond` in ParametrizANI2 looks only at
`types[1]-types[2]`, and `test_update_frcmod_does_not_zero_the_outer_bond` is
the regression.

### 7.2 `_zero_out_line` cannot handle a padded type field (latent bug)

It splits on whitespace, but the correct 11-column type field *contains*
spaces. Measured:

```
v1 _zero_out_line('o -c -ns-hn   1    2.500       180.000          -2.000')
  -> 'o   -c    0.000       0.000           1.0      180.000  -2.000'
```

The type became `o`, `-c` landed where `IDIVF` belongs, and the old `PHASE`/`PN`
were appended as a trailing comment. The output is garbage.

It does not bite in v1's actual flow only because `update_frcmod` first does
`content = content.replace(' -', '-')` over the **whole file**, collapsing
`o -c -ns-hn` to `o-c-ns-hn` so that the whitespace split happens to work. The
two behaviours are coupled: either one alone is broken. The collapse also
violates the documented fixed-column `parm.dat` record and survives only because
both `tleap` and ParmEd tokenize leniently (section 4.2), and it is applied to
MASS/BOND/ANGLE/IMPROPER/NONBON as well, where it shifts one space out of every
negative number.

ParametrizANI2 never collapses and never splits a padded type field on
whitespace: records are parsed with the same `(..?)-(..?)-(..?)-(..?)` form the
readers use, and written with `format_type_field`.

### 7.3 IMPROPER records can suppress a needed zero line (latent bug)

v1 builds its "already handled" set from **every** output line:

```python
for line in modified_lines:            # the whole file, all sections
    if stripped and '-' in stripped:
        existing_patterns.add(parts[0])
```

MASS/BOND/ANGLE/NONBON tokens have the wrong number of `-`-separated fields and
are harmless, but **IMPROPER records have four**, and AMBER writes impropers as
`i-j-k-l` with the central atom third - so the two namespaces collide. This is
not hypothetical: `parmchk2 -s gaff2 -a Y` on N-methylacetamide emits

```
IMPROPER
c3-ns-c -o         10.5          180.0         2.0
```

and `c3-ns-c-o` is simultaneously the canonical spelling of that molecule's
proper amide torsion `CH3-N-C=O`. When such a quartet needs a zero but lives
only in the force-field parameter file (not in the frcmod's DIHE block), v1
skips its explicit zero line and the torsion keeps its GAFF value while `mm.py`
has zeroed it. `update_frcmod` only ever looks at the DIHE section;
`test_improper_record_does_not_suppress_a_needed_zero` is the regression, and it
also asserts the IMPROPER record itself is left untouched.

### 7.4 Confirmed, already in DESIGN.md 7

* `_format_frcmod_params` skips `periodicity <= 0`, so v1's fitted `mult=0`
  coefficient (13.399 in the captured baseline, ~26.8 kcal/mol of constant)
  never reaches the force field. ParametrizANI2 keeps the constant in
  `FitResult.constant`, **raises** if a caller tries to write a `PN = 0` term,
  and documents the caveat in the file itself.
* v1 writes negative `PK`. Legal AMBER, but `format_dihe_line` refuses it and
  points at `fold_to_positive_pk`, which is explicit because the fold shifts the
  unexportable constant by `2|PK|` (asserted by a test).

### 7.5 Smaller things

* `_run_parmchk2` and `_generate_mol2_with_charges` check only that the output
  file exists, never the return code or stderr. `_run_tleap`/`_run_parmchk2` use
  `shell=True` with unquoted paths, so a work directory containing a space
  breaks them. ParametrizANI2 uses argument lists, no shell, and checks return
  code + expected files + (for `tleap`) the log banner.
* `_prepare_optimized_param_lines` rewrites the type field to the *reversed*
  mol2 orientation while splicing the rest of the line by character offset
  (`line[len(parts[0]):]`), so a replacement of a different length shifts every
  following column. Harmless for AMBER (free-format after column 11) but it is
  how misaligned frcmods get produced.

---

## 8. Tests

`tests/test_topology.py`, 63 tests. `needs_ambertools`, `needs_openmm` and
`needs_rdkit` are the markers declared in `pyproject.toml`, applied together
with a `skipif` so that `-m "not needs_ambertools"` deselects *and* a machine
without the backend skips cleanly. Verified both ways: 63 passed with
everything present, 54 passed / 9 deselected with all three markers excluded
(0.66 s).

ParmEd has no declared marker - it is part of the same optional `chem` extra as
OpenMM - so the ParmEd-only tests use a plain `skipif`. `pyproject.toml` was
deliberately not touched, to avoid a merge conflict with the other agents.

The format and inventory tests need **no backend at all**: the molecules are
hand-written mol2 strings for n-butane (symmetric, has a methyl) and
N-methylformamide (one-character GAFF types `o`/`c`, four quartets on one
central bond), plus a baseline frcmod with content in every section, a wildcard
and a multi-term type.

Coverage against the brief:

| requested | test |
|---|---|
| write -> parse round trip, exact | `test_write_read_round_trip_is_exact` (also re-writes and diffs the file byte for byte) |
| PN sign, single and multi term | `test_pn_sign_convention[1,2,3,5]` |
| `parmed`/`tleap` read back every term, counted | `test_parmed_reads_back_every_term[1,2,3,5]`, `test_parmed_would_truncate_a_wrongly_signed_series`, `test_tleap_reads_back_every_term_we_wrote` |
| no residual non-zero DIHE line on a fitted quartet or its central bond | `test_update_frcmod_zeroes_and_inserts`, `test_no_residual_nonzero_torsion_after_update` (asserted in the rebuilt prmtop, not just the frcmod) |
| unrelated types untouched byte for byte outside the DIHE block | `test_update_frcmod_leaves_other_sections_byte_for_byte` |
| inventory: methyl gives three instances | `test_inventory_methyl_contributes_three_instances` |
| inventory: symmetric molecule | `test_inventory_symmetric_molecule_collapses_reversed_spellings` |
| end to end on 1-butanol to ~1e-4 kcal/mol on relative energies | `test_end_to_end_butanol_torsion_energy` |
| idempotence | `test_update_frcmod_is_idempotent` (three passes, in place) |

Plus: wildcard and one-character-type handling, the three `zero_scope` modes,
the no-inventory warning, `ExternalToolError` on `antechamber`/`tleap` failure,
the `tleap`-exits-0-after-Fatal-Error guard, `measure_dihedral` against RDKit,
OpenMM against ParmEd, and the three v1 regressions above.

---

## 9. Limitations

1. **Zeroing is at the level of atom types, not instances.** An additive
   type-based force field cannot zero one `c3-c3` torsion and keep another, so
   zeroing a fitted central bond removes GAFF torsion energy from *every*
   instance of every quartet on that type pair - in 1-butanol that is 25 of the
   30 torsions. This is correct only as long as `mm.py` zeroes exactly the same
   set when it computes `E_MM` (DESIGN.md 6). `FrcmodUpdate.zeroed_quartets`
   and `TorsionInventory.zero_targets()` exist so the two sides can be asserted
   equal rather than assumed equal. **This is the single most important
   cross-module invariant in the project and nothing currently checks it** - it
   should be a Phase 3 assertion.
2. **Transferability.** The exported parameters are molecule-specific by
   construction: zeroing `hc-c3-c3-hc` to fit `c3-c3-c3-c3` is fine for this
   molecule and wrong for anything else that uses those types. The frcmod is a
   per-system artefact, not a force-field contribution. This is inherited from
   v1 and from the method, not from this module.
3. **The global constant is not exportable** (section 5). Absolute energies will
   disagree; relative energies are the contract.
4. **Ring torsions.** The inventory enumerates ring torsions correctly and
   `DihedralSpec.in_ring` is carried through, but nothing here refuses to zero a
   ring torsion whose closure makes the parameters meaningless. DESIGN.md 11.3
   leaves that to Agent A / the driver.
5. **`PK`/`PHASE` resolution.** The default 4 decimals give `1e-4 kcal/mol` and
   `1e-4 deg`, which keeps the classic 54-column layout. A fit that needs more
   must pass `pk_decimals`; `verify_frcmod_round_trip`'s default `pk_tol = 1e-4`
   matches the default precision and will not catch a tighter requirement
   silently - it is a parameter.
6. **`prepare_molecule` from SMILES does one ETKDG embed.** Enough to give
   `antechamber` a sane geometry; it is not conformer generation, which is
   `conformers.py`'s job. The charges that come out depend on that one
   conformer, and charges are never refitted (DESIGN.md 11.6).
7. **`parmchk2` with `all_parameters=False` (the default) can emit an frcmod
   with an empty DIHE block** - which is exactly what happens for 1-butanol with
   GAFF2, and the reason explicit zero lines are the load-bearing mechanism.
   `all_parameters=True` makes the baseline self-contained and the zeroing
   visible in a diff, at the cost of pinning every parameter.
8. **`Mol2Topology.elements` is a heuristic** (SYBYL suffix, else the leading
   letters of the atom name against a two-letter symbol list). Nothing in this
   module uses it; `atom_types` is the authoritative typing.
9. **Type comparison is case-sensitive**, as AMBER's is. `read_mol2` lower-cases
   atom types by default (v1 behaviour, harmless for GAFF/GAFF2 which is
   all-lowercase); pass `lowercase_types=False` for an upper-case force field so
   that the keys match the frcmod spelling.
10. **`parametrizani2/__init__.py` was not modified**, so the module is reached
    as `parametrizani2.topology`. Adding it to the package namespace is a
    one-line change left to the coordinator, to avoid a merge conflict with the
    three agents working concurrently.
